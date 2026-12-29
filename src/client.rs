//! `chconn.Client`: a pool of connections, shared by any number of threads.

use std::cell::{Cell, RefCell};
use std::sync::{Arc, Mutex, OnceLock, PoisonError, Weak};
use std::time::Duration;

use arrow_schema::{DataType, Schema};
use chconn::{Config, Error, Pool, PoolOptions, PooledConn, Query};
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList, PyMapping};

use crate::config::{self, Args, duration, pairs};
use crate::driver::{Lease, Session, Sink, settle, spawn_select};
use crate::errors::{err, to_py, usage};
use crate::progress::OnProgress;
use crate::rows::RowStream;
use crate::runtime::{block_on_interruptible, generation, rt};
use crate::schema::{CH_TYPE, Layout, Strings};
use crate::stream::{ArrowStream, Cancel, Channel, SETTLE};

#[pyclass(module = "chconn", frozen, subclass)]
pub struct Client {
    cfg: Config,
    opts: PoolOptions,
    /// `None` once closed.
    state: Mutex<Option<Live>>,
    server_timezone: OnceLock<String>,
    /// Set for a `Connection`: every call runs on this one connection.
    pin: Option<Pin>,
}

/// A `Client` pinned to one connection, from `Client.connection()`: it has
/// every query, insert and command method, all run on the same connection.
#[pyclass(module = "chconn", frozen, extends = Client)]
pub struct Connection;

/// A connection from the pool, held for a `Connection`'s lifetime and
/// closed after it, never returned: its session state never reaches another
/// call.
struct Pin {
    /// Locked by each call (by the driver, for a stream) while it runs;
    /// closed once the `Connection` is.
    conn: Arc<tokio::sync::Mutex<Session>>,
    /// The stream last started on it, so close can cancel it, and whether a
    /// call must not wait for it: the caller may hold it open.
    stream: Arc<Mutex<(Weak<Cancel>, bool)>>,
    /// The fork generation it was taken under: another process's socket.
    generation: u64,
}

thread_local! {
    /// The pinned connections that this thread's inserts hold, and what they
    /// run Python code for.
    static INSERTS: RefCell<Vec<(usize, &'static str)>> = const { RefCell::new(Vec::new()) };
}

/// What an insert runs Python code for.
const DATA: &str = "is reading its data";
const PROGRESS: &str = "calls on_progress";

/// An insert of this thread on a pinned connection, until dropped.
struct Inserting;

impl Drop for Inserting {
    fn drop(&mut self) {
        INSERTS.with_borrow_mut(Vec::pop);
    }
}

/// Where a call's connection comes from.
pub enum Source {
    Pool(Pool),
    Pinned(Arc<tokio::sync::Mutex<Session>>),
}

impl Source {
    /// Waits for the connection.
    pub async fn lease(self) -> Result<Lease, Error> {
        match self {
            Source::Pool(p) => p.get().await.map(|c| Lease::Pooled(Box::new(c))),
            Source::Pinned(conn) => {
                let guard = conn.lock_owned().await;
                if guard.0.is_none() {
                    return Err(Error::Usage("the connection is closed".into()));
                }
                Ok(Lease::Pinned(guard))
            }
        }
    }
}

impl Pin {
    /// The pinned connection, free once the call or stream before has
    /// released it. A stream still open is an error, not a wait: it may be
    /// the caller's own.
    fn source(&self) -> PyResult<Source> {
        if self.generation != generation() {
            return Err(usage(
                "the connection was opened in another process (before a fork); \
                 use the client's own methods here",
            ));
        }
        // Locked without one, the call before is settling or ending.
        if self.conn.try_lock().is_err() {
            if self.open_stream().is_some_and(|(_, lent)| lent) {
                return Err(usage(
                    "a stream on this connection is still open; \
                     read it to the end or close it first",
                ));
            }
            // It would wait for ever: the insert goes on when it returns.
            if let Some(why) = self.inserting() {
                return Err(usage(format!(
                    "an insert on this connection {why}, which makes this call; \
                     use another connection for it"
                )));
            }
        }
        Ok(Source::Pinned(self.conn.clone()))
    }

    fn id(&self) -> usize {
        Arc::as_ptr(&self.conn) as usize
    }

    /// Why an insert of this thread on it is running Python code, if one is.
    fn inserting(&self) -> Option<&'static str> {
        INSERTS.with_borrow(|v| v.iter().find(|i| i.0 == self.id()).map(|i| i.1))
    }

    fn open_stream(&self) -> Option<(Arc<Cancel>, bool)> {
        let s = self.stream.lock().unwrap_or_else(PoisonError::into_inner);
        let c = s.0.upgrade().filter(|c| c.is_open())?;
        Some((c, s.1))
    }

    /// Cancels a stream left open; the connection is closed when the last
    /// holder (this pin, or that stream once settled) lets go. Never
    /// blocks. `false` in a forked child, where the connection is the
    /// parent's and is leaked, never touched.
    fn abandon(&self) -> bool {
        if self.generation != generation() {
            std::mem::forget(self.conn.clone());
            return false;
        }
        if let Some((c, _)) = self.open_stream() {
            c.cancel();
        }
        true
    }

    /// As `abandon`, then waits (GIL released, up to the settle limit) for
    /// the connection to be free and closes it. Later calls see it closed.
    /// Called by an insert on it, which goes on only then, it does not wait.
    fn close(&self, py: Python<'_>) {
        if self.abandon() {
            let closed = close_pinned(self.conn.clone());
            if self.inserting().is_some() {
                rt().spawn(closed);
            } else {
                py.detach(|| rt().block_on(closed));
            }
        }
    }
}

/// Waits up to the settle limit for the connection to be free, and closes it.
async fn close_pinned(conn: Arc<tokio::sync::Mutex<Session>>) {
    let Ok(mut g) = tokio::time::timeout(SETTLE, conn.clone().lock_owned()).await else {
        // Still held by a stream that has not settled: close it as soon as
        // that lets go.
        rt().spawn(async move { conn.lock().await.close() });
        return;
    };
    g.close();
}

/// The pool and the fork generation it was built under.
struct Live {
    pool: Pool,
    generation: u64,
}

/// What one query adds to the client's settings.
pub struct QueryOpts {
    pub params: Vec<(String, String)>,
    pub settings: Vec<(String, String)>,
    pub timeout: Option<Duration>,
    pub query_id: Option<String>,
    /// The `session_timezone` the query, else the client, sets.
    pub zone: Option<String>,
    pub progress: Option<Arc<OnProgress>>,
}

impl QueryOpts {
    /// `parameters` values are formatted by `chconn._params.format_param`.
    pub fn new(
        cfg: &Config,
        parameters: Option<&Bound<'_, PyMapping>>,
        settings: Option<&Bound<'_, PyMapping>>,
        timeout: Option<f64>,
        query_id: Option<String>,
    ) -> PyResult<QueryOpts> {
        let params = match parameters {
            None => Vec::new(),
            Some(d) => {
                let format = d.py().import("chconn._params")?.getattr("format_param")?;
                d.items()?
                    .iter()
                    .map(|kv| {
                        let (k, v): (Bound<'_, PyAny>, Bound<'_, PyAny>) = kv.extract()?;
                        Ok((k.str()?.to_string(), format.call1((v,))?.extract()?))
                    })
                    .collect::<PyResult<_>>()?
            }
        };
        let settings = settings.map(pairs).transpose()?.unwrap_or_default();
        let zone = |s: &[(String, String)]| {
            s.iter()
                .rev()
                .find(|(k, v)| k == "session_timezone" && !v.is_empty())
                .map(|(_, v)| v.clone())
        };
        let zone = zone(&settings).or_else(|| zone(&cfg.settings));
        Ok(QueryOpts {
            params,
            settings,
            timeout: timeout.map(|t| duration(t, "timeout")).transpose()?,
            query_id,
            zone,
            progress: None,
        })
    }

    /// The query id, a random one if none was given.
    pub fn with_id(&mut self, py: Python<'_>) -> PyResult<String> {
        if self.query_id.is_none() {
            let id = py.import("uuid")?.call_method0("uuid4")?;
            self.query_id = Some(id.str()?.to_string());
        }
        Ok(self.query_id.clone().unwrap_or_default())
    }

    pub fn on_progress(mut self, f: Option<&Bound<'_, PyAny>>) -> PyResult<QueryOpts> {
        self.progress = f.map(OnProgress::new).transpose()?.map(Arc::new);
        Ok(self)
    }

    /// `q` with these parameters, settings, timeout, query id and progress.
    pub fn apply<'c>(&self, mut q: Query<'c>) -> Query<'c> {
        for (k, v) in &self.params {
            q = q.param(k, v);
        }
        for (k, v) in &self.settings {
            q = q.setting(k, v);
        }
        if let Some(t) = self.timeout {
            q = q.timeout(t);
        }
        if let Some(id) = &self.query_id {
            q = q.query_id(id);
        }
        if let Some(p) = self.progress.clone() {
            q = q.on_progress(move |r| p.add(*r));
        }
        q
    }
}

impl Client {
    /// The pool, rebuilt in a forked child. The parent's pool is leaked: its
    /// state may have been mid-change in a thread that did not survive.
    fn pool(&self) -> PyResult<Pool> {
        let mut state = self.state.lock().unwrap_or_else(PoisonError::into_inner);
        let live = state
            .as_mut()
            .ok_or_else(|| usage("the client is closed"))?;
        let now = generation();
        if live.generation != now {
            let fresh = Pool::new(self.cfg.clone(), self.opts.clone()).map_err(to_py)?;
            std::mem::forget(std::mem::replace(&mut live.pool, fresh));
            live.generation = now;
        }
        Ok(live.pool.clone())
    }

    /// A connection for one call: the pinned one, or one from the pool.
    fn lease(&self, py: Python<'_>) -> PyResult<Lease> {
        block_on_interruptible(py, self.source()?.lease())?.map_err(to_py)
    }

    /// [`Self::lease`] for an insert of this thread, which runs Python code
    /// (see `why`): `held` marks it, only from here on, as the call before may
    /// still hold the connection.
    fn lease_insert(
        &self,
        py: Python<'_>,
        why: &'static str,
        held: &Cell<Option<Inserting>>,
    ) -> PyResult<Lease> {
        let conn = self.lease(py)?;
        if let Some(pin) = &self.pin {
            INSERTS.with_borrow_mut(|v| v.push((pin.id(), why)));
            held.set(Some(Inserting));
        }
        Ok(conn)
    }

    pub fn source(&self) -> PyResult<Source> {
        match &self.pin {
            Some(pin) => {
                self.check_open()?;
                pin.source()
            }
            None => self.pool().map(Source::Pool),
        }
    }

    /// Tells a pinned connection about the stream that holds it; `lent` if
    /// calls must not wait for it.
    pub fn tracker(&self, lent: bool) -> impl FnOnce(&Channel) + Send + use<> {
        let stream = self.pin.as_ref().map(|p| p.stream.clone());
        move |chan| {
            if let Some(s) = stream {
                *s.lock().unwrap_or_else(PoisonError::into_inner) =
                    (Arc::downgrade(chan.cancel_handle()), lent);
            }
        }
    }

    pub fn cfg(&self) -> &Config {
        &self.cfg
    }

    /// The pool a new `Connection` takes its connection from.
    pub fn pool_to_pin(&self) -> PyResult<Pool> {
        if self.pin.is_some() {
            return Err(usage("this is already a pinned connection"));
        }
        self.pool()
    }

    /// A `Connection` of `conn`, taken from `pool`.
    pub fn pinned<'py>(
        &self,
        py: Python<'py>,
        pool: Pool,
        conn: PooledConn,
    ) -> PyResult<Bound<'py, Connection>> {
        let now = generation();
        let base = Client {
            cfg: self.cfg.clone(),
            opts: self.opts.clone(),
            state: Mutex::new(Some(Live {
                pool,
                generation: now,
            })),
            server_timezone: self.server_timezone.clone(),
            pin: Some(Pin {
                conn: Arc::new(tokio::sync::Mutex::new(Session(Some(conn)))),
                stream: Default::default(),
                generation: now,
            }),
        };
        Bound::new(py, PyClassInitializer::from(base).add_subclass(Connection))
    }

    /// The server's time zone, once a call has asked for it.
    pub fn timezone(&self) -> &OnceLock<String> {
        &self.server_timezone
    }

    /// As `close`, for a coroutine: what is left to wait for.
    pub fn close_async(&self) -> impl Future<Output = ()> + Send + use<> {
        self.close_pool();
        let conn = self
            .pin
            .as_ref()
            .filter(|p| p.abandon())
            .map(|p| p.conn.clone());
        async move {
            if let Some(conn) = conn {
                close_pinned(conn).await;
            }
        }
    }

    fn check_open(&self) -> PyResult<()> {
        match *self.state.lock().unwrap_or_else(PoisonError::into_inner) {
            Some(_) => Ok(()),
            None if self.pin.is_some() => Err(usage("the connection is closed")),
            None => Err(usage("the client is closed")),
        }
    }

    /// Starts `sql` on a lease, telling a pinned connection about the
    /// stream that holds it.
    fn spawn(&self, py: Python<'_>, sql: &str, o: QueryOpts, sink: Sink) -> PyResult<Channel> {
        let chan = spawn_select(self.lease(py)?, sql.to_string(), o, sink);
        // Also a call's own stream: its `on_progress` may make another call.
        self.tracker(true)(&chan);
        Ok(chan)
    }

    /// Starts `sql` as an `ArrowStream`, then hands it to `chconn._arrow`'s
    /// function `then` unless that is `None`.
    fn arrow<'py>(
        &self,
        py: Python<'py>,
        then: Option<&str>,
        sql: &str,
        o: QueryOpts,
        strings: &str,
        low_cardinality: &str,
    ) -> PyResult<Bound<'py, PyAny>> {
        arrow(py, then, strings, low_cardinality, |sink| {
            self.spawn(py, sql, o, sink)
        })
    }

    /// Starts `sql` as a `RowStream`. Without a `query_id` it gets a random
    /// one, so the result can report it.
    fn rows(&self, py: Python<'_>, sql: &str, mut o: QueryOpts) -> PyResult<RowStream> {
        let query_id = o.with_id(py)?;
        let chan = self.spawn(py, sql, o, Sink::Raw)?;
        RowStream::start(py, chan, query_id)
    }
}

/// The stream `start` starts, as an `ArrowStream`, or what `chconn._arrow`'s
/// function `then` makes of it.
pub fn arrow<'py>(
    py: Python<'py>,
    then: Option<&str>,
    strings: &str,
    low_cardinality: &str,
    start: impl FnOnce(Sink) -> PyResult<Channel>,
) -> PyResult<Bound<'py, PyAny>> {
    let layout = layout(strings, low_cardinality)?;
    if let Some(f) = then {
        // A missing pyarrow, pandas or polars raises before the query.
        py.import("chconn._arrow")?.call_method1("imports", (f,))?;
    }
    let stream = Bound::new(py, ArrowStream::start(py, start(Sink::Arrow(layout))?)?)?;
    let Some(f) = then else {
        return Ok(stream.into_any());
    };
    if f == "to_polars" {
        for_polars(py, stream.get().arrow_schema())?;
    }
    let r = py.import("chconn._arrow")?.call_method1(f, (&stream,));
    stream.get().finish(py, r.is_ok());
    r
}

/// The rows of `s`, as a `QueryResult`.
pub fn query_result(py: Python<'_>, s: RowStream) -> PyResult<Bound<'_, PyAny>> {
    let list = PyList::empty(py);
    let read = (|| {
        while let Some(cols) = s.next_columns(py)? {
            s.append(py, &list, &cols)?;
        }
        Ok::<_, PyErr>(())
    })();
    s.finish(py, read.is_ok());
    read?;
    let s = Bound::new(py, s)?;
    py.import("chconn._result")?.getattr("QueryResult")?.call1((
        s.getattr("column_names")?,
        s.getattr("column_types")?,
        list,
        s.getattr("query_id")?,
    ))
}

/// A client dropped in a forked child must not drop the parent's pool: its
/// sockets' deregistration would reach the epoll instance the parent shares.
impl Drop for Client {
    fn drop(&mut self) {
        self.close_pool();
        if let Some(pin) = &self.pin {
            pin.abandon();
        }
    }
}

#[pymethods]
impl Client {
    #[new]
    #[pyo3(
        signature = (url = None, *, host = None, port = None, username = None, password = None,
            database = None, secure = None, http = None, http_path = None, ca_cert = None,
            server_name = None, compression = None, pool_size = 10, settings = None,
            connect_timeout = None, query_timeout = None),
        text_signature = "(url=None, *, host='localhost', port=None, username='default', \
            password='', database='default', secure=None, http=None, http_path='', \
            ca_cert=None, server_name=None, compression=None, pool_size=10, settings=None, connect_timeout=10, \
            query_timeout=None)"
    )]
    #[allow(clippy::too_many_arguments)]
    fn new<'py>(
        url: Option<&str>,
        host: Option<String>,
        port: Option<u16>,
        username: Option<String>,
        password: Option<String>,
        database: Option<String>,
        secure: Option<bool>,
        http: Option<bool>,
        http_path: Option<String>,
        ca_cert: Option<String>,
        server_name: Option<String>,
        compression: Option<String>,
        pool_size: i64,
        settings: Option<Bound<'py, PyMapping>>,
        connect_timeout: Option<f64>,
        query_timeout: Option<f64>,
    ) -> PyResult<Client> {
        let args = Args {
            host,
            port,
            username,
            password,
            database,
            secure,
            http,
            http_path,
            ca_cert,
            server_name,
            compression,
            settings,
            connect_timeout,
            query_timeout,
        };
        if pool_size < 1 {
            return Err(usage(format!(
                "pool_size must be at least 1, got {pool_size}"
            )));
        }
        let cfg = config::build(url, args)?;
        let mut opts = PoolOptions::default();
        opts.max_size = usize::try_from(pool_size).map_err(|e| usage(e.to_string()))?;
        let pool = Pool::new(cfg.clone(), opts.clone()).map_err(to_py)?;
        Ok(Client {
            cfg,
            opts,
            state: Mutex::new(Some(Live {
                pool,
                generation: generation(),
            })),
            server_timezone: OnceLock::new(),
            pin: None,
        })
    }

    /// Checks that a connection can be opened and runs a query on it.
    fn ping(&self, py: Python<'_>) -> PyResult<()> {
        let mut conn = self.lease(py)?;
        let r = block_on_interruptible(py, conn.exec("SELECT 1"));
        settle_unless_ok(conn, &r);
        r?.map_err(to_py)
    }

    /// Runs `sql` and returns the first value of its first row, or `None`
    /// when it returns no rows. An INSERT (`... SELECT`, or `... VALUES`
    /// with the values inline) runs to its end and returns `None`.
    #[pyo3(signature = (sql, *, parameters = None, settings = None, timeout = None, query_id = None,
        on_progress = None))]
    #[allow(clippy::too_many_arguments)]
    fn command(
        &self,
        py: Python<'_>,
        sql: &str,
        parameters: Option<&Bound<'_, PyMapping>>,
        settings: Option<&Bound<'_, PyMapping>>,
        timeout: Option<f64>,
        query_id: Option<String>,
        on_progress: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<Py<PyAny>> {
        let o = QueryOpts::new(&self.cfg, parameters, settings, timeout, query_id)?
            .on_progress(on_progress)?;
        if is_insert(sql) {
            let held = Cell::new(None);
            let mut conn = self.lease_insert(py, PROGRESS, &held)?;
            let run = o.apply(conn.query(sql)).exec();
            let r = match &o.progress {
                Some(p) => p.wait(py, run),
                None => block_on_interruptible(py, run),
            };
            settle_unless_ok(conn, &r);
            r?.map_err(to_py)?;
            return Ok(py.None());
        }
        let s = self.rows(py, sql, o)?;
        let read = (|| {
            let first = match s.next_columns(py)? {
                Some(cols) => s.first_value(py, &cols)?,
                None => return Ok(py.None()),
            };
            // Read to the end, so the connection goes back idle without a
            // cancel.
            while s.next_columns(py)?.is_some() {}
            Ok(first)
        })();
        s.finish(py, read.is_ok());
        read
    }

    /// Runs `sql` and returns a `QueryResult` of its rows as tuples.
    #[pyo3(signature = (sql, *, parameters = None, settings = None, timeout = None, query_id = None,
        on_progress = None))]
    #[allow(clippy::too_many_arguments)]
    fn query<'py>(
        &self,
        py: Python<'py>,
        sql: &str,
        parameters: Option<&Bound<'py, PyMapping>>,
        settings: Option<&Bound<'py, PyMapping>>,
        timeout: Option<f64>,
        query_id: Option<String>,
        on_progress: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<Bound<'py, PyAny>> {
        let o = QueryOpts::new(&self.cfg, parameters, settings, timeout, query_id)?
            .on_progress(on_progress)?;
        let s = self.rows(py, sql, o)?;
        query_result(py, s)
    }

    /// Runs `sql` and returns a `RowStream` of its rows as tuples, made one
    /// block at a time.
    #[pyo3(signature = (sql, *, parameters = None, settings = None, timeout = None, query_id = None,
        on_progress = None))]
    #[allow(clippy::too_many_arguments)]
    fn query_rows_stream(
        &self,
        py: Python<'_>,
        sql: &str,
        parameters: Option<&Bound<'_, PyMapping>>,
        settings: Option<&Bound<'_, PyMapping>>,
        timeout: Option<f64>,
        query_id: Option<String>,
        on_progress: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<RowStream> {
        let o = QueryOpts::new(&self.cfg, parameters, settings, timeout, query_id)?
            .on_progress(on_progress)?;
        self.rows(py, sql, o)
    }

    /// Runs `sql` and returns an `ArrowStream` of its result, one batch per
    /// block. Strings are `large_string`, `string_view` with
    /// `strings="view"`, or `large_binary`, not checked as UTF-8, with
    /// `strings="binary"`. LowCardinality columns of text are dictionaries, or
    /// plain values with `low_cardinality="values"`.
    #[pyo3(signature = (sql, *, parameters = None, settings = None, timeout = None,
        query_id = None, on_progress = None, strings = "utf8", low_cardinality = "dictionary"))]
    #[allow(clippy::too_many_arguments)]
    fn query_arrow_stream<'py>(
        &self,
        py: Python<'py>,
        sql: &str,
        parameters: Option<&Bound<'py, PyMapping>>,
        settings: Option<&Bound<'py, PyMapping>>,
        timeout: Option<f64>,
        query_id: Option<String>,
        on_progress: Option<&Bound<'_, PyAny>>,
        strings: &str,
        low_cardinality: &str,
    ) -> PyResult<Bound<'py, PyAny>> {
        let o = QueryOpts::new(&self.cfg, parameters, settings, timeout, query_id)?
            .on_progress(on_progress)?;
        self.arrow(py, None, sql, o, strings, low_cardinality)
    }

    /// Runs `sql` and returns its result as a `pyarrow.Table`.
    #[pyo3(signature = (sql, *, parameters = None, settings = None, timeout = None,
        query_id = None, on_progress = None, strings = "utf8", low_cardinality = "dictionary"))]
    #[allow(clippy::too_many_arguments)]
    fn query_arrow<'py>(
        &self,
        py: Python<'py>,
        sql: &str,
        parameters: Option<&Bound<'py, PyMapping>>,
        settings: Option<&Bound<'py, PyMapping>>,
        timeout: Option<f64>,
        query_id: Option<String>,
        on_progress: Option<&Bound<'_, PyAny>>,
        strings: &str,
        low_cardinality: &str,
    ) -> PyResult<Bound<'py, PyAny>> {
        let f = Some("read_all");
        let o = QueryOpts::new(&self.cfg, parameters, settings, timeout, query_id)?
            .on_progress(on_progress)?;
        self.arrow(py, f, sql, o, strings, low_cardinality)
    }

    /// Runs `sql` and returns its result as a `pandas.DataFrame`.
    #[pyo3(signature = (sql, *, parameters = None, settings = None, timeout = None,
        query_id = None, on_progress = None, strings = "utf8", low_cardinality = "dictionary"))]
    #[allow(clippy::too_many_arguments)]
    fn query_df<'py>(
        &self,
        py: Python<'py>,
        sql: &str,
        parameters: Option<&Bound<'py, PyMapping>>,
        settings: Option<&Bound<'py, PyMapping>>,
        timeout: Option<f64>,
        query_id: Option<String>,
        on_progress: Option<&Bound<'_, PyAny>>,
        strings: &str,
        low_cardinality: &str,
    ) -> PyResult<Bound<'py, PyAny>> {
        let f = Some("to_pandas");
        let o = QueryOpts::new(&self.cfg, parameters, settings, timeout, query_id)?
            .on_progress(on_progress)?;
        self.arrow(py, f, sql, o, strings, low_cardinality)
    }

    /// Runs `sql` and returns its result as a `polars.DataFrame`. Strings
    /// arrive as views, polars' own layout.
    #[pyo3(signature = (sql, *, parameters = None, settings = None, timeout = None,
        query_id = None, on_progress = None, strings = "view", low_cardinality = "dictionary"))]
    #[allow(clippy::too_many_arguments)]
    fn query_polars<'py>(
        &self,
        py: Python<'py>,
        sql: &str,
        parameters: Option<&Bound<'py, PyMapping>>,
        settings: Option<&Bound<'py, PyMapping>>,
        timeout: Option<f64>,
        query_id: Option<String>,
        on_progress: Option<&Bound<'_, PyAny>>,
        strings: &str,
        low_cardinality: &str,
    ) -> PyResult<Bound<'py, PyAny>> {
        let f = Some("to_polars");
        let o = QueryOpts::new(&self.cfg, parameters, settings, timeout, query_id)?
            .on_progress(on_progress)?;
        self.arrow(py, f, sql, o, strings, low_cardinality)
    }

    /// Runs `sql` and returns its result as a dict of column name to
    /// `numpy.ndarray`: integers, floats and Bool in the dtype of their
    /// width, a Nullable one of them as a masked array; dates as
    /// `datetime64` in UTC and Time as `timedelta64`, with NaT for NULL; any
    /// other type as an object array of the values `query` gives.
    #[pyo3(signature = (sql, *, parameters = None, settings = None, timeout = None, query_id = None,
        on_progress = None))]
    #[allow(clippy::too_many_arguments)]
    fn query_np<'py>(
        &self,
        py: Python<'py>,
        sql: &str,
        parameters: Option<&Bound<'py, PyMapping>>,
        settings: Option<&Bound<'py, PyMapping>>,
        timeout: Option<f64>,
        query_id: Option<String>,
        on_progress: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<Bound<'py, PyDict>> {
        // A missing NumPy raises before the query.
        py.import("chconn._numpy")?;
        let o = QueryOpts::new(&self.cfg, parameters, settings, timeout, query_id)?
            .on_progress(on_progress)?;
        let s = self.rows(py, sql, o)?;
        let r = s.numpy(py);
        s.finish(py, r.is_ok());
        r
    }

    /// Inserts `data` into `table` and returns the number of rows.
    ///
    /// `data` is a list of tuples (with `column_names`), a list of dicts
    /// (the names are the first dict's keys), or a dict of columns, each
    /// any sequence (a list, `array.array`, a NumPy array, a `range`); a
    /// one-dimensional, C-contiguous buffer of numbers is read straight
    /// from memory. The INSERT names exactly these columns, so the table's
    /// others get their defaults. The server's insert header says what each value must be:
    /// an `int` (or anything with `__index__`) for an integer, range-checked;
    /// a `float` (one too large for Float32 is an error); `str` or `bytes`;
    /// `date`; `datetime` (naive is UTC) or epoch seconds as `int` (ticks
    /// for DateTime64); `Decimal` or `int`; `UUID`, `IPv4Address` and
    /// `IPv6Address` or `str`; an enum's name or value; `list`, `tuple`,
    /// `dict`; `None` for NULL. A bad value raises `UsageError` naming its
    /// column and row.
    ///
    /// Rows are sent in blocks of 65,536 rows or 16 MiB. The insert is not
    /// atomic: if it fails part-way (an error, a bad value, Ctrl-C), the
    /// blocks sent before may be stored; the error says which block failed.
    ///
    /// LowCardinality(String) and LowCardinality(Nullable(String)) are sent
    /// dictionary-encoded. With a LowCardinality column of any other type the
    /// insert is asked for again with
    /// `low_cardinality_allow_in_native_format=0` and its LowCardinality
    /// columns go as plain values, converted by the server.
    #[pyo3(signature = (table, data, *, column_names = None, settings = None, timeout = None,
        query_id = None))]
    #[allow(clippy::too_many_arguments)]
    fn insert(
        &self,
        py: Python<'_>,
        table: &str,
        data: &Bound<'_, PyAny>,
        column_names: Option<Vec<String>>,
        settings: Option<&Bound<'_, PyMapping>>,
        timeout: Option<f64>,
        query_id: Option<String>,
    ) -> PyResult<usize> {
        let o = QueryOpts::new(&self.cfg, None, settings, timeout, query_id)?;
        let held = Cell::new(None);
        let data = crate::insert::Data::read(data)?;
        crate::insert::insert(
            py,
            || self.lease_insert(py, DATA, &held),
            o,
            table,
            &data,
            column_names,
        )
    }

    /// Inserts Arrow data into `table` and returns the number of rows.
    ///
    /// `data` is anything with `__arrow_c_stream__` (a `pyarrow.Table` or
    /// `RecordBatchReader`, a polars `DataFrame`, ...) or
    /// `__arrow_c_array__` (one record batch); pyarrow is not needed. Its
    /// columns are matched to the table's by name, and the INSERT names
    /// exactly them. The server's insert header says what each column must
    /// be; an Arrow type that fits is converted: integers of any width
    /// (range-checked), Float64 into Float32, any string or binary layout or
    /// a dictionary of one into String, FixedString (padded),
    /// LowCardinality and Enum (by name), timestamps of any unit (naive is
    /// UTC) and Date32/Date64, rescaled and range-checked, Decimal128
    /// rescaled exactly, FixedSizeBinary(16) into UUID and IPv6, UInt32
    /// into IPv4, lists into Array, maps into Map, structs into Tuple. A
    /// null is only accepted by a Nullable column. A bad value raises
    /// `UsageError` naming its column and row.
    ///
    /// Batches are re-cut into blocks of 65,536 rows. As with `insert`, the
    /// insert is not atomic. An error raised by the data's producer arrives
    /// as `chconn.Error` carrying the producer's message; from a chconn
    /// stream, its own exception (or `KeyboardInterrupt`) is raised.
    #[pyo3(signature = (table, data, *, settings = None, timeout = None, query_id = None))]
    fn insert_arrow(
        &self,
        py: Python<'_>,
        table: &str,
        data: &Bound<'_, PyAny>,
        settings: Option<&Bound<'_, PyMapping>>,
        timeout: Option<f64>,
        query_id: Option<String>,
    ) -> PyResult<usize> {
        let o = QueryOpts::new(&self.cfg, None, settings, timeout, query_id)?;
        let held = Cell::new(None);
        let Some(data) = crate::insert::ArrowData::read(data, false)? else {
            return Ok(0);
        };
        crate::insert::insert_arrow(py, || self.lease_insert(py, DATA, &held), o, table, data)
    }

    /// Inserts a pandas or polars `DataFrame` into `table`, as
    /// `insert_arrow`; returns the number of rows. pandas goes through
    /// `pyarrow.Table.from_pandas` (without the index); polars exports its
    /// own Arrow data. pandas marks NaN as missing, so a NaN or None goes
    /// into a Nullable column as NULL and into a Float32/Float64 column as
    /// NaN.
    #[pyo3(signature = (table, df, *, settings = None, timeout = None, query_id = None))]
    fn insert_df(
        &self,
        py: Python<'_>,
        table: &str,
        df: &Bound<'_, PyAny>,
        settings: Option<&Bound<'_, PyMapping>>,
        timeout: Option<f64>,
        query_id: Option<String>,
    ) -> PyResult<usize> {
        let o = QueryOpts::new(&self.cfg, None, settings, timeout, query_id)?;
        let held = Cell::new(None);
        let Some(data) = crate::insert::ArrowData::of_df(df)? else {
            return Ok(0);
        };
        crate::insert::insert_arrow(py, || self.lease_insert(py, DATA, &held), o, table, data)
    }

    /// A `Connection` pinned to one connection, for session state:
    /// temporary tables, `SET`. The connection is taken from the pool (it
    /// counts toward `pool_size` while the `Connection` is open) and closed
    /// when the `Connection` is, never returned to the pool: its session
    /// state never reaches another call. Use it as a context manager; on
    /// exit a stream left open is cancelled and the connection closed.
    /// Using it after that raises `UsageError`.
    ///
    /// It runs one call at a time: a call while a stream from it is still
    /// open raises `UsageError`, so read or close the stream first. Share a
    /// `Connection` between threads only with that in mind; the `Client`
    /// itself has no such limit.
    ///
    /// The zone of a `DateTime` without one is decided from the query's and
    /// the client's `settings` only: a `SET session_timezone` run on the
    /// connection changes what the server returns but not the zone the
    /// result is labelled with. Pass `session_timezone` in `settings`
    /// instead.
    ///
    /// After a fork, the child cannot use a `Connection` made in the
    /// parent (`UsageError`); it uses the client's methods, which open
    /// connections of its own.
    fn connection<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, Connection>> {
        let pool = self.pool_to_pin()?;
        let p = pool.clone();
        let conn = block_on_interruptible(py, async move { p.get().await })?.map_err(to_py)?;
        self.pinned(py, pool, conn)
    }

    /// The server's time zone, from its hello.
    #[getter]
    fn server_timezone(&self, py: Python<'_>) -> PyResult<String> {
        if let Some(tz) = self.server_timezone.get() {
            return Ok(tz.clone());
        }
        let tz = self.lease(py)?.server().timezone.clone();
        Ok(self.server_timezone.get_or_init(|| tz).clone())
    }

    /// Closes the idle connections; on a `Connection`, cancels a stream
    /// left open and closes the connection. Later calls raise
    /// `UsageError`.
    fn close(&self, py: Python<'_>) {
        self.close_pool();
        if let Some(pin) = &self.pin {
            pin.close(py);
        }
    }

    fn __enter__(slf: Py<Self>) -> Py<Self> {
        slf
    }

    fn __exit__(
        &self,
        py: Python<'_>,
        _ty: Option<Bound<'_, PyAny>>,
        _value: Option<Bound<'_, PyAny>>,
        _tb: Option<Bound<'_, PyAny>>,
    ) {
        self.close(py);
    }
}

/// After a call that failed, timed out or was interrupted (Ctrl-C) on
/// `conn`, cancels its query now, in the background, rather than at the
/// connection's next use.
fn settle_unless_ok<T, E>(conn: Lease, r: &PyResult<Result<T, E>>) {
    if !matches!(r, Ok(Ok(_))) {
        rt().spawn(settle(conn));
    }
}

/// The statement starts with INSERT, after whitespace and comments (as
/// chconn decides it, which refuses an INSERT on its select paths).
#[pyfunction(name = "_is_insert")]
pub fn is_insert(sql: &str) -> bool {
    let mut s = sql;
    loop {
        let t = s.trim_start();
        s = if let Some(rest) = t.strip_prefix("--").or_else(|| t.strip_prefix('#')) {
            rest.split_once('\n').map_or("", |(_, r)| r)
        } else if let Some(rest) = t.strip_prefix("/*") {
            rest.split_once("*/").map_or("", |(_, r)| r)
        } else {
            break;
        };
    }
    let s = s.trim_start();
    s.get(..6).is_some_and(|w| w.eq_ignore_ascii_case("insert"))
        && !s[6..].starts_with(|c: char| c.is_alphanumeric() || c == '_')
}

impl Client {
    fn close_pool(&self) {
        let live = self
            .state
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .take();
        if let Some(live) = live {
            if live.generation == generation() {
                let _rt = rt().enter();
                drop(live.pool);
            } else {
                std::mem::forget(live.pool);
            }
        }
    }
}

/// The layout that the arguments `strings` and `low_cardinality` ask for.
pub fn layout(strings: &str, low_cardinality: &str) -> PyResult<Layout> {
    let strings = match strings {
        "utf8" => Strings::Utf8,
        "view" => Strings::View,
        "binary" => Strings::Binary,
        s => {
            return Err(usage(format!(
                "strings must be 'utf8', 'view' or 'binary', got {s:?}"
            )));
        }
    };
    let dictionary = match low_cardinality {
        "dictionary" => true,
        "values" => false,
        s => {
            return Err(usage(format!(
                "low_cardinality must be 'dictionary' or 'values', got {s:?}"
            )));
        }
    };
    Ok(Layout {
        strings,
        dictionary,
    })
}

/// Refuses what polars cannot load: at a Decimal256 it panics.
pub fn for_polars(py: Python<'_>, schema: &Schema) -> PyResult<()> {
    let fields = schema.fields();
    let Some(field) = fields.iter().find(|f| has_decimal256(f.data_type())) else {
        return Ok(());
    };
    let ty = field.metadata().get(CH_TYPE).map_or("?", String::as_str);
    Err(err(
        py,
        "UnsupportedError",
        format!(
            "column `{}` of type {ty} is a Decimal256 in Arrow, which polars \
             cannot load; use query_arrow or query_df, or cast it in the query",
            field.name()
        ),
    ))
}

/// Whether `dt` is or holds a Decimal256.
fn has_decimal256(dt: &DataType) -> bool {
    match dt {
        DataType::Decimal256(..) => true,
        DataType::LargeList(f) | DataType::Map(f, _) => has_decimal256(f.data_type()),
        DataType::Struct(fields) => fields.iter().any(|f| has_decimal256(f.data_type())),
        DataType::Dictionary(_, v) => has_decimal256(v),
        _ => false,
    }
}

#[cfg(test)]
mod insert_tests {
    use super::is_insert;

    #[test]
    fn finds_insert_after_comments() {
        assert!(is_insert("INSERT INTO t SELECT 1"));
        assert!(is_insert("  -- c\n/* x */ # y\n insert into t values (1)"));
        assert!(is_insert("Insert\tINTO t VALUES"));
        assert!(!is_insert("SELECT 1"));
        assert!(!is_insert("inserted"));
        assert!(!is_insert("insert_x"));
        assert!(!is_insert("/* insert */ SELECT 1"));
        assert!(!is_insert(""));
    }
}
