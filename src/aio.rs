//! What `chconn._async` awaits: calls that run on the runtime, or on a
//! blocking thread, and tell the event loop when they are done.

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};

use pyo3::gc::{PyTraverseError, PyVisit};
use pyo3::prelude::*;
use pyo3::types::PyMapping;
use tokio::sync::watch;
use tokio::task::AbortHandle;

use crate::client::{Client, QueryOpts, Source, for_polars, is_insert, layout};
use crate::driver::{Lease, Msg, Sink, settle, spawn_select};
use crate::errors::{err, to_py, usage};
use crate::progress::OnProgress;
use crate::rows::RowStream;
use crate::runtime::{check, generation, notify, rt, stop_with, with_python};
use crate::stream::{ArrowStream, Channel};
use crate::wake::Done;

/// Makes a call's result, on the event loop's thread.
type Make = Box<dyn FnOnce(Python<'_>) -> PyResult<Py<PyAny>> + Send>;

/// Where a call leaves its result.
struct Out {
    result: Mutex<Slot>,
    done: watch::Sender<bool>,
}

enum Slot {
    /// None yet, or taken.
    Empty,
    Ready(Make),
    /// The call was cancelled: a result it still gets is dropped.
    Cancelled,
}

impl Out {
    /// Puts `new` in the slot, and returns what was there.
    fn replace(&self, new: Slot) -> Slot {
        let mut slot = self.result.lock().unwrap_or_else(PoisonError::into_inner);
        match *slot {
            Slot::Cancelled => new,
            _ => std::mem::replace(&mut *slot, new),
        }
    }
}

/// What runs a call holds this: the call is done when it is dropped, also
/// when it was aborted and left no result.
struct Running(Arc<Out>);

impl Running {
    fn set(self, r: Make) {
        // What it returns, `r` itself after a cancel, is dropped unlocked.
        drop(self.0.replace(Slot::Ready(r)));
    }
}

impl Drop for Running {
    fn drop(&mut self) {
        self.0.done.send_replace(true);
    }
}

/// A call under way. Dropping it stops it.
#[pyclass(module = "chconn", frozen)]
pub struct Call {
    out: Arc<Out>,
    /// `None` once the result was taken: a stream has it then, and Python's
    /// collector must count what it holds once.
    progress: Mutex<Option<Arc<OnProgress>>>,
    task: AbortHandle,
    /// Stops a call that runs on a blocking thread.
    stop: Arc<AtomicBool>,
    /// The fork generation it was started under: the parent's runtime runs
    /// it.
    generation: u64,
}

impl Call {
    fn new(
        progress: Option<Arc<OnProgress>>,
        run: impl FnOnce(Running, Arc<AtomicBool>) -> AbortHandle,
    ) -> Call {
        let out = Arc::new(Out {
            result: Mutex::new(Slot::Empty),
            done: watch::Sender::new(false),
        });
        let stop = Arc::new(AtomicBool::new(false));
        Call {
            task: run(Running(out.clone()), stop.clone()),
            out,
            progress: Mutex::new(progress),
            stop,
            generation: generation(),
        }
    }

    /// Runs `fut` on the runtime.
    fn spawn(
        progress: Option<Arc<OnProgress>>,
        fut: impl Future<Output = Result<Make, chconn::Error>> + Send + 'static,
    ) -> Call {
        Call::new(progress, |out, _| {
            let task = async move {
                let r = fut.await;
                out.set(r.unwrap_or_else(|e| Box::new(|_| Err(to_py(e)))));
            };
            rt().spawn(task).abort_handle()
        })
    }

    /// Runs `read`, then `f` with what it gave and a connection of `source`,
    /// each on a blocking thread: they read Python values, and wait as the
    /// sync client does. `None` of `read` is no rows: no connection is taken
    /// then. No thread is held to wait for it, whose error `failed` may add
    /// to.
    fn thread<T: Send + 'static>(
        source: Source,
        read: impl FnOnce(Python<'_>) -> PyResult<Option<T>> + Send + 'static,
        failed: impl FnOnce(Python<'_>, T, PyErr) -> PyErr + Send + 'static,
        f: impl FnOnce(Python<'_>, T, Lease) -> PyResult<usize> + Send + 'static,
    ) -> Call {
        Call::new(None, |out, stop| {
            let task = async move {
                let flag = stop.clone();
                // The thread holds `out`: the call is not done, also when it
                // is cancelled, while its data is read.
                let ahead = tokio::task::spawn_blocking(move || {
                    stop_with(flag);
                    let r = with_python(|py| {
                        let t = read(py)?;
                        check(py)?;
                        Ok(t)
                    });
                    match r? {
                        Ok(Some(t)) => Some((Held(Some(t)), out)),
                        Ok(None) => {
                            out.set(Box::new(|py| {
                                Ok(0usize.into_pyobject(py)?.into_any().unbind())
                            }));
                            None
                        }
                        Err(e) => {
                            out.set(Box::new(|_| Err(e)));
                            None
                        }
                    }
                });
                let Ok(Some((t, out))) = ahead.await else {
                    return;
                };
                let conn = match source.lease().await {
                    Ok(c) => c,
                    Err(e) => {
                        return out.set(Box::new(|py| Err(failed(py, t.take(), to_py(e)))));
                    }
                };
                tokio::task::spawn_blocking(move || {
                    stop_with(stop);
                    // `None` when Python is exiting: nobody waits then.
                    if let Some(r) = with_python(|py| f(py, t.take(), conn)) {
                        let make =
                            move |py: Python<'_>| Ok(r?.into_pyobject(py)?.into_any().unbind());
                        out.set(Box::new(make));
                    }
                });
            };
            rt().spawn(task).abort_handle()
        })
    }
}

/// What an insert read, while it waits for its connection. Dropped then, by a
/// cancel, it is freed on a blocking thread with the GIL, which the Arrow data
/// of a Python library may need; never once Python is exiting.
struct Held<T: Send + 'static>(Option<T>);

impl<T: Send + 'static> Held<T> {
    fn take(mut self) -> T {
        self.0.take().expect("held until taken")
    }
}

impl<T: Send + 'static> Drop for Held<T> {
    fn drop(&mut self) {
        let Some(t) = self.0.take() else { return };
        rt().spawn_blocking(move || {
            let mut t = std::mem::ManuallyDrop::new(t);
            // SAFETY: dropped once, here, and not used after.
            with_python(|_| unsafe { std::mem::ManuallyDrop::drop(&mut t) });
        });
    }
}

impl Drop for Call {
    fn drop(&mut self) {
        // Not `cancel`: a stream it gave goes on with the same `on_progress`.
        self.stop();
    }
}

#[pymethods]
impl Call {
    /// Calls `done` once the call is done, or `report` has something.
    fn _notify(&self, done: Done) -> PyResult<()> {
        if self.generation != generation() {
            return Err(usage("the call belongs to the parent process"));
        }
        let mut end = self.out.done.subscribe();
        let progress = self.progress().clone();
        notify(done, async move {
            let end = end.wait_for(|d| *d);
            match &progress {
                None => drop(end.await),
                Some(p) => tokio::select! {
                    _ = end => {}
                    () = p.some() => {}
                },
            }
        })
    }

    fn done(&self) -> bool {
        *self.out.done.borrow()
    }

    fn _report(&self, py: Python<'_>) -> PyResult<()> {
        // Called unlocked: that runs Python code.
        let progress = self.progress().clone();
        progress.map_or(Ok(()), |p| p.call(py))
    }

    /// The call's result, or its error; once.
    fn result(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        match self.out.replace(Slot::Empty) {
            Slot::Ready(make) => {
                let progress = self.progress().take();
                drop(progress);
                make(py)
            }
            _ => Err(usage("the call has no result")),
        }
    }

    /// Stops the call. One on the runtime is gone at once and its query
    /// cancelled; one on a thread is done soon after. A result that is there
    /// already is dropped, with the query or connection it holds: the
    /// exception that the caller keeps may keep this call.
    fn cancel(&self) {
        self.stop();
        // It may hold the exception this call raises, whose frames hold this.
        let progress = self.progress().take();
        if let Some(p) = progress {
            p.end();
        }
    }

    fn __traverse__(&self, visit: PyVisit<'_>) -> Result<(), PyTraverseError> {
        match self.progress.try_lock() {
            Ok(p) => p.as_ref().map_or(Ok(()), |p| p.traverse(&visit)),
            Err(_) => Ok(()),
        }
    }

    fn __clear__(&self) {
        self.cancel();
    }
}

impl Call {
    fn progress(&self) -> MutexGuard<'_, Option<Arc<OnProgress>>> {
        self.progress.lock().unwrap_or_else(PoisonError::into_inner)
    }

    fn stop(&self) {
        self.stop.store(true, Ordering::Release);
        drop(self.out.replace(Slot::Cancelled));
        if self.generation == generation() {
            self.task.abort();
        }
    }
}

/// A connection that is settled, not only returned, when dropped: a query on
/// it was stopped.
struct Unfinished(Option<Lease>);

impl Drop for Unfinished {
    fn drop(&mut self) {
        if let Some(conn) = self.0.take() {
            rt().spawn(settle(conn));
        }
    }
}

/// Starts `sql` and reads the first message; `make` makes the stream of it,
/// which is `lent` to the caller, or read by the call itself.
fn select(
    c: &Client,
    sql: String,
    o: QueryOpts,
    sink: Sink,
    lent: bool,
    make: impl FnOnce(Python<'_>, Channel, Option<Msg>) -> PyResult<Py<PyAny>> + Send + 'static,
) -> PyResult<Call> {
    let (source, track) = (c.source()?, c.tracker(lent));
    Ok(Call::spawn(o.progress.clone(), async move {
        let chan = spawn_select(source.lease().await?, sql, o, sink);
        track(&chan);
        let first = chan.first().await;
        Ok(Box::new(move |py: Python<'_>| make(py, chan, first)) as Make)
    }))
}

/// A `RowStream` of `sql`; `None` for an INSERT if `command`, which then ran
/// to its end.
#[pyfunction]
#[allow(clippy::too_many_arguments)]
pub fn _start_rows(
    py: Python<'_>,
    client: &Bound<'_, Client>,
    sql: String,
    parameters: Option<&Bound<'_, PyMapping>>,
    settings: Option<&Bound<'_, PyMapping>>,
    timeout: Option<f64>,
    query_id: Option<String>,
    on_progress: Option<&Bound<'_, PyAny>>,
    command: bool,
    lent: bool,
) -> PyResult<Call> {
    let c = client.get();
    let mut o = QueryOpts::new(c.cfg(), parameters, settings, timeout, query_id)?
        .on_progress(on_progress)?;
    if command && is_insert(&sql) {
        let source = c.source()?;
        return Ok(Call::spawn(o.progress.clone(), async move {
            let mut conn = Unfinished(Some(source.lease().await?));
            if let Some(c) = &mut conn.0 {
                o.apply(c.query(&sql)).exec().await?;
            }
            conn.0 = None;
            Ok(Box::new(|py: Python<'_>| Ok(py.None())) as Make)
        }));
    }
    let id = o.with_id(py)?;
    select(c, sql, o, Sink::Raw, lent, |py, chan, first| {
        Ok(Py::new(py, RowStream::new(py, chan, first, id)?)?.into_any())
    })
}

/// An `ArrowStream` of `sql`, for `chconn._arrow`'s function `then`.
#[pyfunction]
#[allow(clippy::too_many_arguments)]
pub fn _start_arrow(
    client: &Bound<'_, Client>,
    sql: String,
    parameters: Option<&Bound<'_, PyMapping>>,
    settings: Option<&Bound<'_, PyMapping>>,
    timeout: Option<f64>,
    query_id: Option<String>,
    on_progress: Option<&Bound<'_, PyAny>>,
    strings: &str,
    low_cardinality: &str,
    then: Option<&str>,
) -> PyResult<Call> {
    let c = client.get();
    let sink = Sink::Arrow(layout(strings, low_cardinality)?);
    let o = QueryOpts::new(c.cfg(), parameters, settings, timeout, query_id)?
        .on_progress(on_progress)?;
    let polars = then == Some("to_polars");
    select(c, sql, o, sink, then.is_none(), move |py, chan, first| {
        let s = ArrowStream::new(py, chan, first)?;
        if polars {
            for_polars(py, s.arrow_schema())?;
        }
        Ok(Py::new(py, s)?.into_any())
    })
}

/// The `Client` method `method`, one of the inserts.
#[pyfunction]
#[allow(clippy::too_many_arguments)]
pub fn _start_insert(
    py: Python<'_>,
    client: &Bound<'_, Client>,
    method: &str,
    table: String,
    data: Py<PyAny>,
    column_names: Option<Vec<String>>,
    settings: Option<&Bound<'_, PyMapping>>,
    timeout: Option<f64>,
    query_id: Option<String>,
) -> PyResult<Call> {
    use crate::insert::{ArrowData, Data, insert, insert_arrow};
    let c = client.get();
    let o = QueryOpts::new(c.cfg(), None, settings, timeout, query_id)?;
    let source = c.source()?;
    Ok(match method {
        "insert" => {
            let names = column_names.clone();
            Call::thread(
                source,
                move |py| {
                    let mut data = Data::read(data.bind(py))?;
                    Ok(data.check(py, names)?.then_some(data))
                },
                |py, data, e| data.no_connection(py, e),
                move |py, data, conn| insert(py, || Ok(conn), o, &table, &data, column_names),
            )
        }
        "insert_arrow" | "insert_df" => {
            let df = method == "insert_df";
            Call::thread(
                source,
                move |py| match df {
                    true => ArrowData::of_df(data.bind(py)),
                    false => ArrowData::read(data.bind(py), false),
                },
                |_, _, e| e,
                move |py, data, conn| insert_arrow(py, || Ok(conn), o, &table, data),
            )
        }
        m => return Err(err(py, "Error", format!("no insert method {m}"))),
    })
}

/// A new `Connection` of `client`.
#[pyfunction]
pub fn _start_connection(client: &Bound<'_, Client>) -> PyResult<Call> {
    let pool = client.get().pool_to_pin()?;
    let client = client.clone().unbind();
    Ok(Call::spawn(None, async move {
        let conn = pool.get().await?;
        Ok(Box::new(move |py: Python<'_>| {
            Ok(client.get().pinned(py, pool, conn)?.into_any().unbind())
        }) as Make)
    }))
}

/// `client.server_timezone`.
#[pyfunction]
pub fn _start_timezone(client: &Bound<'_, Client>) -> PyResult<Call> {
    let c = client.get();
    let cached = c.timezone().get().cloned();
    let source = match cached {
        Some(_) => None,
        None => Some(c.source()?),
    };
    let client = client.clone().unbind();
    Ok(Call::spawn(None, async move {
        let tz = match source {
            Some(s) => s.lease().await?.server().timezone.clone(),
            None => cached.unwrap_or_default(),
        };
        Ok(Box::new(move |py: Python<'_>| {
            let tz = client.get().timezone().get_or_init(|| tz);
            Ok(tz.into_pyobject(py)?.into_any().unbind())
        }) as Make)
    }))
}

/// Closes `client`; calls `done`, if given, once it is closed.
#[pyfunction]
#[pyo3(signature = (client, done = None))]
pub fn _close(client: &Bound<'_, Client>, done: Option<Done>) -> PyResult<()> {
    let Some(done) = done else {
        rt().spawn(client.get().close_async());
        return Ok(());
    };
    notify(done, client.get().close_async())
}
