//! `ArrowStream`: the receiving end of a driver, exported as an Arrow C stream.

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, PoisonError};
use std::time::Duration;

use arrow_array::ffi::FFI_ArrowArray;
use arrow_array::ffi_stream::FFI_ArrowArrayStream;
use arrow_array::{Array, RecordBatch, RecordBatchIterator, RecordBatchReader, StructArray};
use arrow_schema::ffi::FFI_ArrowSchema;
use arrow_schema::{ArrowError, SchemaRef};
use pyo3::exceptions::PyBaseException;
use pyo3::gc::{PyTraverseError, PyVisit};
use pyo3::prelude::*;
use pyo3::types::{PyCapsule, PyList};
use tokio::sync::Mutex;
use tokio::sync::mpsc::Receiver;
use tokio::sync::oneshot;
use tokio::time::timeout;

use crate::driver::Msg;
use crate::errors::{err, to_py, usage};
use crate::progress::OnProgress;
use crate::runtime::{block_on_interruptible, check, generation, not_exiting, notify, rt, tell};

/// How long `close()` waits for the driver to settle the connection.
pub const SETTLE: Duration = Duration::from_secs(10);

/// The stream side's half of a driver's stop signal. Dropping the sender
/// (here, or with the stream) tells the driver to cancel the query. It never
/// waits on the receiver's lock, so any thread can cancel a query another
/// thread is waiting on.
pub struct Cancel {
    tx: std::sync::Mutex<Option<oneshot::Sender<()>>>,
    progress: Option<Arc<OnProgress>>,
}

impl Cancel {
    /// Tells the driver to stop; it cancels the query unless it already
    /// ended. `on_progress` is not called again.
    pub fn cancel(&self) {
        self.tx
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .take();
        if let Some(p) = &self.progress {
            p.end();
        }
    }

    /// Whether the stream is still open: not ended, failed or closed.
    pub fn is_open(&self) -> bool {
        self.tx
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .is_some()
    }
}

/// The receiving end of a driver: what every stream object waits on, and
/// how it cancels the query and waits for the connection to settle.
pub struct Channel {
    /// `None` once `close()` took it.
    rx: Mutex<Option<Receiver<Msg>>>,
    cancel: Arc<Cancel>,
    /// Set once `End` was received: a reader waiting at the same time then
    /// gets `End` too, not the closed channel.
    ended: AtomicBool,
    progress: Option<Arc<OnProgress>>,
    /// For a coroutine: the message `fill` received, until `take`. It stays
    /// here when the coroutine is cancelled in between.
    slot: Mutex<Option<Msg>>,
    /// The coroutines that wait for `fill`, or for a report.
    waiters: std::sync::Mutex<Waiters>,
    /// Set once `fill` found that no message is left.
    over: AtomicBool,
    /// The fork generation of its driver.
    generation: u64,
}

#[derive(Default)]
struct Waiters {
    /// What to call for each.
    done: Vec<Py<PyAny>>,
    /// Whether a task waits for them all; one at a time.
    task: bool,
}

/// What a coroutine finds in a channel.
pub enum Taken {
    NotYet,
    /// As `recv` returns it.
    Msg(Option<Msg>),
}

impl Channel {
    pub fn new(
        rx: Receiver<Msg>,
        cancel: oneshot::Sender<()>,
        progress: Option<Arc<OnProgress>>,
    ) -> Channel {
        Channel {
            cancel: Arc::new(Cancel {
                tx: std::sync::Mutex::new(Some(cancel)),
                progress: progress.clone(),
            }),
            progress,
            slot: Mutex::new(None),
            waiters: Default::default(),
            over: AtomicBool::new(false),
            generation: generation(),
            rx: Mutex::new(Some(rx)),
            ended: AtomicBool::new(false),
        }
    }

    /// The stop signal, for a pinned connection to cancel the stream it
    /// lent its connection to.
    pub fn cancel_handle(&self) -> &Arc<Cancel> {
        &self.cancel
    }

    /// Tells the driver to cancel the query; `close()` still finds the
    /// receiver and waits for the settle. Never blocks.
    pub fn close_channel(&self) {
        self.cancel.cancel();
    }

    /// `close_channel`, called by the consumer of a C stream.
    fn close_with(&self, py: Python<'_>) {
        if let Some(p) = &self.progress {
            p.end_with(py);
        }
        self.close_channel();
    }

    /// Whether the driver runs in this process, not in a parent it forked
    /// from: nothing arrives from there.
    fn is_ours(&self) -> bool {
        self.generation == generation()
    }

    fn check_process(&self) -> PyResult<()> {
        if self.is_ours() {
            return Ok(());
        }
        Err(usage("the stream belongs to the parent process"))
    }

    /// The next message; `None` when the channel ended. A stream that
    /// `close()` took, or that was cancelled under a waiting reader, is a
    /// `UsageError`. Calls `on_progress` meanwhile, with the receiver free.
    pub fn recv(&self, py: Python<'_>) -> PyResult<Option<Msg>> {
        self.check_process()?;
        let recv = async || {
            let mut g = self.rx.lock().await;
            let m = g.as_mut()?.recv().await;
            if matches!(m, Some(Msg::End)) {
                self.ended.store(true, Ordering::Release);
            }
            Some(m)
        };
        let got = match &self.progress {
            None => block_on_interruptible(py, recv())?,
            Some(p) => loop {
                let got = block_on_interruptible(py, async {
                    tokio::select! {
                        biased;
                        m = recv() => Some(m),
                        () = p.some() => None,
                    }
                })?;
                p.call(py)?;
                if let Some(m) = got {
                    break m;
                }
            },
        };
        self.resolve(got)
    }

    /// What `recv` returns for `got`: `None` when the receiver is gone, else
    /// what it gave.
    fn resolve(&self, got: Option<Option<Msg>>) -> PyResult<Option<Msg>> {
        match got {
            Some(None) if self.ended.load(Ordering::Acquire) => Ok(Some(Msg::End)),
            Some(None) if !self.cancel.is_open() => Err(usage("the stream was closed")),
            Some(m) => Ok(m),
            None => Err(usage("the stream was closed")),
        }
    }

    /// The first message, for a coroutine.
    pub async fn first(&self) -> Option<Msg> {
        self.rx.lock().await.as_mut()?.recv().await
    }

    /// Receives a message for `take`, converted, unless there is one. When
    /// dropped while it waits, nothing is lost.
    async fn fill(&self) {
        let mut slot = self.slot.lock().await;
        if slot.is_none() {
            if let Some(rx) = self.rx.lock().await.as_mut() {
                *slot = rx.recv().await;
            }
            match *slot {
                Some(Msg::End) => self.ended.store(true, Ordering::Release),
                None => self.over.store(true, Ordering::Release),
                _ => {}
            }
        }
        if let Some(Msg::Pending(h)) = &mut *slot {
            let batch = h.await;
            *slot = Some(Msg::Batch(batch));
        }
    }

    fn waiters(&self) -> std::sync::MutexGuard<'_, Waiters> {
        self.waiters.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// Calls `done` once `take` has something, unless `forget` was called.
    pub fn notify(self: &Arc<Self>, done: Py<PyAny>) -> PyResult<()> {
        self.check_process()?;
        not_exiting()?;
        {
            let mut w = self.waiters();
            w.done.push(done);
            if std::mem::replace(&mut w.task, true) {
                return Ok(());
            }
        }
        let chan = self.clone();
        rt().spawn(async move {
            match &chan.progress {
                None => chan.fill().await,
                Some(p) => tokio::select! {
                    () = chan.fill() => {}
                    () = p.some() => {}
                },
            }
            // Together: who waits from now on starts another task.
            let done = std::mem::take(&mut *chan.waiters()).done;
            tell(done);
        });
        Ok(())
    }

    /// Lets go of `done`, whose coroutine was cancelled. The task goes on, and
    /// keeps what it receives for the next `take`.
    pub fn forget(&self, done: &Bound<'_, PyAny>) {
        let mut w = self.waiters();
        let at = w.done.iter().position(|d| d.is(done));
        let gone = at.map(|i| w.done.swap_remove(i));
        // Freed unlocked: that may run Python code.
        drop(w);
        drop(gone);
    }

    /// For the collector: a stream left open whose `on_progress` holds it.
    pub fn traverse(&self, visit: &PyVisit<'_>) -> Result<(), PyTraverseError> {
        self.progress.as_ref().map_or(Ok(()), |p| p.traverse(visit))
    }

    /// The message `fill` received, after `on_progress` was called with the
    /// reports there are. Never blocks.
    pub fn take(&self, py: Python<'_>) -> PyResult<Taken> {
        let taken = self.take_msg()?;
        if let Some(p) = &self.progress {
            p.call(py)?;
        }
        Ok(taken)
    }

    fn take_msg(&self) -> PyResult<Taken> {
        self.check_process()?;
        // Locked: another `fill` is waiting.
        let Ok(mut slot) = self.slot.try_lock() else {
            return Ok(Taken::NotYet);
        };
        match slot.take() {
            pending @ Some(Msg::Pending(_)) => {
                *slot = pending;
                Ok(Taken::NotYet)
            }
            Some(m) => Ok(Taken::Msg(Some(m))),
            None if self.over.load(Ordering::Acquire) => {
                let got = match self.rx.try_lock() {
                    Ok(g) if g.is_none() => None,
                    _ => Some(None),
                };
                self.resolve(got).map(Taken::Msg)
            }
            None => Ok(Taken::NotYet),
        }
    }

    /// Cancels the query if it is still running, and calls `done` once
    /// [`Channel::settled`] returns.
    pub fn close_notify(self: &Arc<Self>, done: Py<PyAny>) -> PyResult<()> {
        self.cancel.cancel();
        let chan = self.clone();
        notify(done, async move { chan.settled().await })
    }

    /// Waits for the blocks in flight to finish converting and for the
    /// driver to settle the connection, up to `SETTLE`.
    async fn settled(&self) {
        if !self.is_ours() {
            return;
        }
        // The channel ends once the driver dropped its sender, which it does
        // after the settle.
        let _ = timeout(SETTLE, async {
            let kept = self.slot.lock().await.take();
            let Some(mut rx) = self.rx.lock().await.take() else {
                return;
            };
            let mut next = kept;
            loop {
                if let Some(Msg::Pending(h)) = next {
                    let _ = h.await;
                }
                next = rx.recv().await;
                if next.is_none() {
                    return;
                }
            }
        })
        .await;
    }

    /// Ends a call that read the stream: after the end, `close()`, which
    /// only waits for the driver to return; after an error (a Ctrl-C, say)
    /// only the cancel, so the error is raised at once. The driver then
    /// settles the connection in the background and holds it until then.
    pub fn finish(&self, py: Python<'_>, ok: bool) {
        if ok {
            self.close(py);
        } else {
            self.close_channel();
        }
    }

    /// Cancels the query if it is still running, then waits for the blocks
    /// in flight to finish converting and for the driver to settle the
    /// connection (up to 10 s), with the GIL released.
    pub fn close(&self, py: Python<'_>) {
        // Before taking the lock: a reader in another thread may hold it,
        // waiting for a block; the cancel ends its wait.
        self.cancel.cancel();
        py.detach(|| rt().block_on(self.settled()));
    }
}

/// State shared by the Python object and an exported C stream, so `close()`
/// works after the capsule was handed out.
struct Shared {
    chan: Arc<Channel>,
    /// The error that ended the C stream, kept as a Python exception (a
    /// `KeyboardInterrupt`, say): pyarrow can only report it as text.
    err: std::sync::Mutex<Option<Py<PyBaseException>>>,
}

#[pyclass(module = "chconn", frozen)]
pub struct ArrowStream {
    schema: SchemaRef,
    shared: Arc<Shared>,
    exported: AtomicBool,
    /// The batches a coroutine read for `_kept`.
    kept: std::sync::Mutex<Vec<RecordBatch>>,
    /// How the stream ended for a coroutine: every later `_take` gives it.
    end: std::sync::Mutex<Option<Result<(), Py<PyBaseException>>>>,
}

impl ArrowStream {
    /// Waits for the driver behind `rx` to send the result's schema.
    pub fn start(py: Python<'_>, chan: Channel) -> PyResult<ArrowStream> {
        let first = chan.recv(py)?;
        ArrowStream::new(py, chan, first)
    }

    /// The stream of a driver that sent `first`.
    pub fn new(py: Python<'_>, chan: Channel, first: Option<Msg>) -> PyResult<ArrowStream> {
        let schema = match first {
            Some(Msg::Schema(s)) => s,
            Some(Msg::Err(e)) => return Err(to_py(e)),
            _ => return Err(err(py, "Error", "the query ended without a schema")),
        };
        Ok(ArrowStream {
            schema,
            shared: Arc::new(Shared {
                chan: Arc::new(chan),
                err: Default::default(),
            }),
            exported: AtomicBool::new(false),
            kept: Default::default(),
            end: Default::default(),
        })
    }

    /// The result's schema.
    pub fn arrow_schema(&self) -> &SchemaRef {
        &self.schema
    }
}

/// Dropping the stream unread cancels the query; it never blocks.
impl Drop for ArrowStream {
    fn drop(&mut self) {
        self.shared.chan.close_channel();
    }
}

#[pymethods]
impl ArrowStream {
    #[pyo3(signature = (requested_schema = None))]
    fn __arrow_c_stream__<'py>(
        &self,
        py: Python<'py>,
        requested_schema: Option<Bound<'py, PyAny>>,
    ) -> PyResult<Bound<'py, PyCapsule>> {
        let _ = requested_schema;
        if self.exported.swap(true, Ordering::Relaxed) {
            return Err(usage("the stream was already consumed"));
        }
        let reader = Reader {
            schema: self.schema.clone(),
            shared: self.shared.clone(),
            done: false,
        };
        let stream = FFI_ArrowArrayStream::new(Box::new(reader));
        PyCapsule::new_with_value(py, stream, c"arrow_array_stream")
    }

    /// The result's `pyarrow.Schema`.
    #[getter]
    fn schema<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        let ffi = FFI_ArrowSchema::try_from(self.schema.as_ref())
            .map_err(|e| err(py, "Error", e.to_string()))?;
        let capsule = PyCapsule::new_with_value(py, ffi, c"arrow_schema")?;
        py.import("chconn._arrow")?
            .call_method1("schema", (capsule,))
    }

    /// The batches as `pyarrow.RecordBatch`es, one per block.
    fn __iter__<'py>(slf: &Bound<'py, Self>) -> PyResult<Bound<'py, PyAny>> {
        slf.py()
            .import("chconn._arrow")?
            .call_method1("batches", (slf,))
    }

    /// Cancels the query if it is still running, then waits for the blocks
    /// in flight to finish converting and for the driver to settle the
    /// connection (up to 10 s), with the GIL released.
    fn close(&self, py: Python<'_>) {
        self.shared.chan.close(py);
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

    fn __traverse__(&self, visit: PyVisit<'_>) -> Result<(), PyTraverseError> {
        self.shared.chan.traverse(&visit)?;
        if let Ok(e) = self.shared.err.try_lock() {
            visit.call(&*e)?;
        }
        match self.end.try_lock() {
            Ok(end) => match &*end {
                Some(Err(e)) => visit.call(e),
                _ => Ok(()),
            },
            Err(_) => Ok(()),
        }
    }

    fn __clear__(&self) {
        self.shared.chan.close_channel();
        let end = self.end().take();
        drop(end);
        let e = self.take_error();
        drop(e);
    }

    /// See [`Channel::notify`].
    fn _notify(&self, done: Py<PyAny>) -> PyResult<()> {
        self.shared.chan.notify(done)
    }

    /// See [`Channel::forget`].
    fn _forget(&self, done: &Bound<'_, PyAny>) {
        self.shared.chan.forget(done);
    }

    /// Appends the next batch to `into`, or keeps it for `_kept`: `True`.
    /// `False` when it is not there yet, `None` at the end.
    fn _take(&self, py: Python<'_>, into: Option<&Bound<'_, PyList>>) -> PyResult<Option<bool>> {
        if let Some(end) = &*self.end() {
            return match end {
                Ok(()) => Ok(None),
                Err(e) => Err(PyErr::from_value(e.bind(py).clone().into_any())),
            };
        }
        let b = match self.shared.chan.take(py).and_then(|t| batch(py, t)) {
            Ok(Some(Some(b))) => b,
            Ok(Some(None)) => return Ok(Some(false)),
            // Stops the query now, as `RowStream` does.
            Ok(None) => {
                *self.end() = Some(Ok(()));
                self.shared.chan.close_channel();
                return Ok(None);
            }
            Err(e) => {
                *self.end() = Some(Err(e.clone_ref(py).into_value(py)));
                self.shared.chan.close_channel();
                return Err(e);
            }
        };
        match into {
            Some(l) => l.append(Bound::new(py, Batch(std::sync::Mutex::new(Some(b))))?)?,
            None => self.batches().push(b),
        }
        Ok(Some(true))
    }

    /// The batches `_take` kept.
    fn _kept(&self) -> Batches {
        Batches::new(self.schema.clone(), std::mem::take(&mut *self.batches()))
    }

    fn _cancel(&self) {
        self.shared.chan.close_channel();
    }

    /// See [`Channel::close_notify`].
    fn _close(&self, done: Py<PyAny>) -> PyResult<()> {
        self.shared.chan.close_notify(done)
    }

    /// The exception that ended the exported C stream, if any (once).
    fn _take_error(&self) -> Option<Py<PyBaseException>> {
        self.take_error()
    }
}

/// The batch in what a coroutine found: `Some(None)` when there is nothing
/// yet, `None` at the end.
fn batch(py: Python<'_>, t: Taken) -> PyResult<Option<Option<RecordBatch>>> {
    match t {
        Taken::NotYet => Ok(Some(None)),
        Taken::Msg(Some(Msg::Batch(Ok(b)))) => b.map(|b| Some(Some(b))).map_err(to_py),
        Taken::Msg(Some(Msg::Batch(Err(e)))) => {
            Err(err(py, "Error", format!("converting a block: {e}")))
        }
        Taken::Msg(Some(Msg::End)) => Ok(None),
        Taken::Msg(Some(Msg::Err(e))) => Err(to_py(e)),
        Taken::Msg(None) => Err(err(py, "Error", "the query ended unexpectedly")),
        Taken::Msg(Some(_)) => Err(err(py, "Error", "unexpected message from the query")),
    }
}

impl ArrowStream {
    fn end(&self) -> std::sync::MutexGuard<'_, Option<Result<(), Py<PyBaseException>>>> {
        self.end.lock().unwrap_or_else(PoisonError::into_inner)
    }

    fn batches(&self) -> std::sync::MutexGuard<'_, Vec<RecordBatch>> {
        self.kept.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// Ends a call that read the stream: see [`Channel::finish`].
    pub fn finish(&self, py: Python<'_>, ok: bool) {
        self.shared.chan.finish(py, ok);
    }

    /// The exception that ended the exported C stream, if any (once).
    pub fn take_error(&self) -> Option<Py<PyBaseException>> {
        self.shared
            .err
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .take()
    }
}

/// Batches that a coroutine read, for Arrow consumers. It offers only a
/// stream: polars takes an array first, and would read one batch.
#[pyclass(module = "chconn", frozen)]
pub struct Batches {
    schema: SchemaRef,
    batches: std::sync::Mutex<Vec<RecordBatch>>,
}

impl Batches {
    fn new(schema: SchemaRef, batches: Vec<RecordBatch>) -> Batches {
        Batches {
            schema,
            batches: std::sync::Mutex::new(batches),
        }
    }

    fn take(&self) -> Vec<RecordBatch> {
        std::mem::take(&mut *self.batches.lock().unwrap_or_else(PoisonError::into_inner))
    }
}

#[pymethods]
impl Batches {
    #[pyo3(signature = (requested_schema = None))]
    fn __arrow_c_stream__<'py>(
        &self,
        py: Python<'py>,
        requested_schema: Option<Bound<'py, PyAny>>,
    ) -> PyResult<Bound<'py, PyCapsule>> {
        let _ = requested_schema;
        let batches = self.take().into_iter().map(Ok);
        let reader = RecordBatchIterator::new(batches, self.schema.clone());
        let stream = FFI_ArrowArrayStream::new(Box::new(reader));
        PyCapsule::new_with_value(py, stream, c"arrow_array_stream")
    }

    /// As `ArrowStream._take_error`: reading these cannot fail.
    fn _take_error(&self) -> Option<Py<PyAny>> {
        None
    }
}

/// A batch that a coroutine read, for Arrow consumers.
#[pyclass(module = "chconn", frozen)]
struct Batch(std::sync::Mutex<Option<RecordBatch>>);

#[pymethods]
impl Batch {
    #[pyo3(signature = (requested_schema = None))]
    fn __arrow_c_array__<'py>(
        &self,
        py: Python<'py>,
        requested_schema: Option<Bound<'py, PyAny>>,
    ) -> PyResult<(Bound<'py, PyCapsule>, Bound<'py, PyCapsule>)> {
        let _ = requested_schema;
        let batch = self.0.lock().unwrap_or_else(PoisonError::into_inner).take();
        let batch = batch.ok_or_else(|| usage("the batch was already consumed"))?;
        let schema = FFI_ArrowSchema::try_from(batch.schema_ref().as_ref())
            .map_err(|e| err(py, "Error", e.to_string()))?;
        let array = FFI_ArrowArray::new(&StructArray::from(batch).to_data());
        Ok((
            PyCapsule::new_with_value(py, schema, c"arrow_schema")?,
            PyCapsule::new_with_value(py, array, c"arrow_array")?,
        ))
    }
}

/// The C stream's view of the driver. pyarrow may call it with or without
/// the GIL; it takes the GIL only to release it while waiting and to check
/// signals.
struct Reader {
    schema: SchemaRef,
    shared: Arc<Shared>,
    /// Set at `End` or the first error: nothing is read after either.
    done: bool,
}

impl Iterator for Reader {
    type Item = Result<RecordBatch, ArrowError>;

    fn next(&mut self) -> Option<Self::Item> {
        if self.done {
            return None;
        }
        with_gil(|py| {
            // Checked on every batch too: a wait checks only between slices,
            // and blocks arriving faster than a slice would never reach it.
            let err = match check(py).and_then(|()| self.shared.chan.recv(py)) {
                Ok(Some(Msg::Pending(h))) => match block_on_interruptible(py, h) {
                    Ok(Ok(Ok(b))) => return Some(Ok(b)),
                    Ok(Ok(Err(e))) => to_py(e),
                    Ok(Err(e)) => err(py, "Error", format!("converting a block: {e}")),
                    Err(e) => e,
                },
                Ok(Some(Msg::End)) => {
                    self.done = true;
                    self.shared.chan.close_with(py);
                    return None;
                }
                // The driver ends with `End` or `Err`; a channel closed
                // without either (the task panicked, say) lost blocks.
                Ok(None) => err(py, "Error", "the query ended unexpectedly"),
                Ok(Some(Msg::Err(e))) => to_py(e),
                Ok(Some(_)) => err(py, "Error", "unexpected message from the query"),
                Err(e) => e,
            };
            // Stop the query now; keep the exception for `_take_error`.
            self.done = true;
            self.shared.chan.close_with(py);
            let text = err.to_string();
            *self
                .shared
                .err
                .lock()
                .unwrap_or_else(PoisonError::into_inner) = Some(err.into_value(py));
            Some(Err(ArrowError::ExternalError(text.into())))
        })
    }
}

/// Runs `f` holding the GIL. pyarrow may call the C stream after releasing
/// the GIL in its own C code, inside a pyo3 call (`Client.query_arrow`)
/// that still counts it as held; `Python::attach` would then not take it.
/// `PyGILState_Ensure` checks the real state.
fn with_gil<R>(f: impl for<'py> FnOnce(Python<'py>) -> R) -> R {
    /// Releases what `PyGILState_Ensure` took, even if `f` unwinds.
    struct Release(pyo3::ffi::PyGILState_STATE);
    impl Drop for Release {
        fn drop(&mut self) {
            // SAFETY: pairs with the Ensure below, on the same thread.
            unsafe { pyo3::ffi::PyGILState_Release(self.0) }
        }
    }
    // SAFETY: the GIL is held from Ensure until `_g` drops, after `f`.
    let _g = Release(unsafe { pyo3::ffi::PyGILState_Ensure() });
    f(unsafe { Python::assume_attached() })
}

/// A consumer that drops the stream early (pyarrow's reader garbage
/// collected, say) cancels the query.
impl Drop for Reader {
    fn drop(&mut self) {
        self.shared.chan.close_channel();
    }
}

impl RecordBatchReader for Reader {
    fn schema(&self) -> SchemaRef {
        self.schema.clone()
    }
}
