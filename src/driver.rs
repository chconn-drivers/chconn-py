//! The driver task: one per query, on the runtime. It owns the pooled
//! connection and the `Select`, hands each block to the blocking pool for
//! conversion and sends it through a bounded channel. It never touches
//! Python.

use std::mem;
use std::ops::{Deref, DerefMut};
use std::sync::Arc;

use arrow_array::RecordBatch;
use arrow_schema::{Schema, SchemaRef};
use chconn::codec::column::AnyColumn;
use chconn::{ColumnHeader, Conn, Error, NativeReader, PooledConn};
use tokio::sync::OwnedMutexGuard;
use tokio::sync::mpsc::{self, Sender};
use tokio::sync::oneshot;
use tokio::task::{JoinError, JoinHandle};

use crate::arrow::convert;
use crate::client::QueryOpts;
use crate::runtime::{rt, with_python};
use crate::schema::{Layout, arrow_field, supported};
use crate::stream::Channel;

/// A pinned connection's pool connection; `None` once closed. It never
/// goes back to the pool: closing or dropping it discards it, so its
/// session state reaches no other call.
pub struct Session(pub Option<PooledConn>);

impl Session {
    /// Discards the connection; later calls see it closed.
    pub fn close(&mut self) {
        if let Some(c) = self.0.take() {
            let _rt = rt().enter();
            c.discard();
        }
    }
}

impl Drop for Session {
    fn drop(&mut self) {
        self.close();
    }
}

/// A connection held for one call: taken from the pool, or a pinned
/// connection's, locked until the lease drops.
pub enum Lease {
    /// Boxed: a `PooledConn` is large, the guard a pointer.
    Pooled(Box<PooledConn>),
    /// Always open: a pinned connection is only lent while it has one.
    Pinned(OwnedMutexGuard<Session>),
}

impl Deref for Lease {
    type Target = Conn;
    fn deref(&self) -> &Conn {
        match self {
            Lease::Pooled(c) => c,
            Lease::Pinned(g) => g.0.as_ref().expect("a pinned lease holds its connection"),
        }
    }
}

impl DerefMut for Lease {
    fn deref_mut(&mut self) -> &mut Conn {
        match self {
            Lease::Pooled(c) => c,
            Lease::Pinned(g) => g.0.as_mut().expect("a pinned lease holds its connection"),
        }
    }
}

/// Cancels and drains what `conn` left unfinished (a select or insert that
/// ended early) now, rather than at its next use. A connection that cannot
/// be settled is closed, not reused.
pub async fn settle(mut conn: Lease) {
    if conn.settle().await.is_ok() {
        return;
    }
    match conn {
        Lease::Pooled(c) => c.discard(),
        Lease::Pinned(mut g) => g.close(),
    }
}

/// What the driver makes of each block.
pub enum Sink {
    /// `Schema`, then each block `Pending` its conversion to Arrow.
    Arrow(Layout),
    /// `Headers`, then each block's raw `Columns`, for the row path.
    Raw,
}

/// The driver's messages: `Schema` or `Headers` first, then `Pending`s or
/// `Columns`, then `End` or `Err`.
pub enum Msg {
    Schema(SchemaRef),
    /// The result's columns and the zone of a `DateTime` without one.
    Headers(Vec<ColumnHeader>, String),
    Columns(Vec<AnyColumn>),
    /// A block being converted to Arrow; they arrive in result order.
    Pending(JoinHandle<Result<RecordBatch, Error>>),
    /// A `Pending` that was waited for.
    Batch(Result<Result<RecordBatch, Error>, JoinError>),
    End,
    Err(Error),
}

/// One block's columns as a batch of `schema`.
fn to_batch(schema: &SchemaRef, cols: Vec<AnyColumn>) -> Result<RecordBatch, Error> {
    let arrays = cols
        .into_iter()
        .zip(schema.fields())
        .map(|(col, f)| convert(col, f))
        .collect::<Result<Vec<_>, _>>()?;
    RecordBatch::try_new(schema.clone(), arrays).map_err(|e| Error::Corrupt(e.to_string()))
}

/// Starts `sql` on `conn`. Closing or cancelling the channel cancels the
/// query; the channel ends (all senders gone) once the connection is
/// settled and released.
pub fn spawn_select(mut conn: Lease, sql: String, o: QueryOpts, sink: Sink) -> Channel {
    let (tx, rx) = mpsc::channel(2);
    let (cancel, mut stop) = oneshot::channel();
    let progress = o.progress.clone();
    rt().spawn(async move {
        // The connection first: a channel that ended means it is free.
        match select(&mut conn, &sql, &o, sink, &tx, &mut stop).await {
            Ok(true) => drop(conn),
            Ok(false) => settle(conn).await,
            Err(e) => {
                send(&tx, &mut stop, Msg::Err(e)).await;
                settle(conn).await;
            }
        }
        drop(tx);
    });
    Channel::new(rx, cancel, progress)
}

/// Resolves once the stream went away or cancelled the query.
async fn stopped(tx: &Sender<Msg>, stop: &mut oneshot::Receiver<()>) {
    tokio::select! {
        () = tx.closed() => {}
        _ = stop => {}
    }
}

/// Sends `msg`; `false` if the stream went away or cancelled first.
async fn send(tx: &Sender<Msg>, stop: &mut oneshot::Receiver<()>, msg: Msg) -> bool {
    tokio::select! {
        r = tx.send(msg) => r.is_ok(),
        () = stopped(tx, stop) => false,
    }
}

/// The zone of a `DateTime` without one: the `session_timezone` the query
/// or the client set, else the server's, else UTC.
fn zone(o: &QueryOpts, server: &str) -> String {
    match (&o.zone, server) {
        (Some(z), _) => z.clone(),
        (None, "") => "UTC".to_string(),
        (None, s) => s.to_string(),
    }
}

/// Streams the result; `Ok(false)` when the receiver went away first.
async fn select(
    conn: &mut Conn,
    sql: &str,
    o: &QueryOpts,
    sink: Sink,
    tx: &Sender<Msg>,
    stop: &mut oneshot::Receiver<()>,
) -> Result<bool, Error> {
    let tz = zone(o, &conn.server().timezone);
    // A query that sends nothing for a long time (a CREATE ... AS SELECT,
    // say) is cancelled while it is waited on too.
    let mut sel = tokio::select! {
        r = o.apply(conn.query(sql)).select_any() => r?,
        () = stopped(tx, stop) => return Ok(false),
    };
    let out = Output::new(sel.schema().unwrap_or_default(), sink, tz)?;
    if !send(tx, stop, out.first()).await {
        return Ok(false);
    }
    loop {
        let more = tokio::select! {
            r = sel.next() => r?,
            () = stopped(tx, stop) => return Ok(false),
        };
        if !more {
            break;
        }
        let msg = out.block(sel.columns_mut())?;
        if !send(tx, stop, msg).await {
            return Ok(false);
        }
    }
    send(tx, stop, Msg::End).await;
    Ok(true)
}

/// Reads `data`, in the Native format, as [`spawn_select`] reads a result.
pub fn spawn_native(data: impl AsRef<[u8]> + Send + 'static, tz: String, sink: Sink) -> Channel {
    let (tx, rx) = mpsc::channel(2);
    let (cancel, mut stop) = oneshot::channel();
    rt().spawn(async move {
        if let Err(e) = native(data.as_ref(), tz, sink, &tx, &mut stop).await {
            send(&tx, &mut stop, Msg::Err(e)).await;
        }
        // Without the GIL, a last reference to the data would be kept until the
        // next call of this module.
        tokio::task::block_in_place(|| with_python(|_| drop(data)));
    });
    Channel::new(rx, cancel, None)
}

async fn native(
    data: &[u8],
    tz: String,
    sink: Sink,
    tx: &Sender<Msg>,
    stop: &mut oneshot::Receiver<()>,
) -> Result<(), Error> {
    let mut blocks = NativeReader::new(data);
    // Decoding a large block would keep other queries waiting.
    let next = |b: &mut NativeReader<'_>| tokio::task::block_in_place(|| b.next());
    let mut more = next(&mut blocks)?;
    let out = Output::new(blocks.schema().unwrap_or_default(), sink, tz)?;
    let mut msg = out.first();
    while send(tx, stop, msg).await {
        if !more {
            send(tx, stop, Msg::End).await;
            break;
        }
        msg = out.block(blocks.columns_mut())?;
        more = next(&mut blocks)?;
    }
    Ok(())
}

/// What a result's blocks are sent as.
struct Output {
    headers: Vec<ColumnHeader>,
    /// `None` for the row path.
    schema: Option<SchemaRef>,
    tz: String,
}

impl Output {
    /// For a result of the columns `headers`, or an error for one of a type
    /// outside this version's set.
    fn new(headers: &[ColumnHeader], sink: Sink, tz: String) -> Result<Output, Error> {
        let schema = match sink {
            Sink::Arrow(layout) => {
                let fields = headers
                    .iter()
                    .map(|h| arrow_field(&h.name, &h.ty, &tz, layout))
                    .collect::<Result<Vec<_>, _>>()?;
                Some(Arc::new(Schema::new(fields)))
            }
            Sink::Raw => {
                for h in headers {
                    supported(&h.name, &h.ty)?;
                }
                None
            }
        };
        Ok(Output {
            headers: headers.to_vec(),
            schema,
            tz,
        })
    }

    fn first(&self) -> Msg {
        match &self.schema {
            Some(s) => Msg::Schema(s.clone()),
            None => Msg::Headers(self.headers.clone(), self.tz.clone()),
        }
    }

    /// Takes a block's columns, leaving empty ones.
    fn block(&self, columns: &mut [AnyColumn]) -> Result<Msg, Error> {
        let mut cols = Vec::with_capacity(self.headers.len());
        for (c, h) in columns.iter_mut().zip(&self.headers) {
            cols.push(mem::replace(c, AnyColumn::for_type(&h.ty)?));
        }
        // Arrow conversion runs on the blocking pool, so blocks convert in
        // parallel with each other and with reading the next block.
        Ok(match &self.schema {
            Some(schema) => {
                let schema = schema.clone();
                Msg::Pending(tokio::task::spawn_blocking(move || to_batch(&schema, cols)))
            }
            None => Msg::Columns(cols),
        })
    }
}
