//! `ArrowStream`: the receiving end of a driver, exported as an Arrow C stream.

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, PoisonError};
use std::time::Duration;

use arrow_array::ffi_stream::FFI_ArrowArrayStream;
use arrow_array::{RecordBatch, RecordBatchReader};
use arrow_schema::ffi::FFI_ArrowSchema;
use arrow_schema::{ArrowError, SchemaRef};
use pyo3::prelude::*;
use pyo3::types::PyCapsule;
use tokio::sync::Mutex;
use tokio::sync::mpsc::Receiver;
use tokio::sync::oneshot;
use tokio::time::timeout;

use crate::driver::Msg;
use crate::errors::{err, to_py, usage};
use crate::progress::OnProgress;
use crate::runtime::{block_on_interruptible, rt};

/// How long `close()` waits for the driver to settle the connection.
pub const SETTLE: Duration = Duration::from_secs(10);

/// The stream side's half of a driver's stop signal. Dropping the sender
/// (here, or with the stream) tells the driver to cancel the query. It never
/// waits on the receiver's lock, so any thread can cancel a query another
/// thread is waiting on.
pub struct Cancel(std::sync::Mutex<Option<oneshot::Sender<()>>>);

impl Cancel {
    pub fn new(tx: oneshot::Sender<()>) -> Cancel {
        Cancel(std::sync::Mutex::new(Some(tx)))
    }

    /// Tells the driver to stop; it cancels the query unless it already
    /// ended.
    pub fn cancel(&self) {
        self.0.lock().unwrap_or_else(PoisonError::into_inner).take();
    }

    /// Whether the stream is still open: not ended, failed or closed.
    pub fn is_open(&self) -> bool {
        self.0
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
}

impl Channel {
    pub fn new(
        rx: Receiver<Msg>,
        cancel: oneshot::Sender<()>,
        progress: Option<Arc<OnProgress>>,
    ) -> Channel {
        Channel {
            progress,
            rx: Mutex::new(Some(rx)),
            cancel: Arc::new(Cancel::new(cancel)),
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

    /// The next message; `None` when the channel ended. A stream that
    /// `close()` took, or that was cancelled under a waiting reader, is a
    /// `UsageError`. Calls `on_progress` meanwhile, with the receiver free.
    pub fn recv(&self, py: Python<'_>) -> PyResult<Option<Msg>> {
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
        match got {
            Some(None) if self.ended.load(Ordering::Acquire) => Ok(Some(Msg::End)),
            Some(None) if !self.cancel.is_open() => Err(usage("the stream was closed")),
            Some(m) => Ok(m),
            None => Err(usage("the stream was closed")),
        }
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
        py.detach(|| {
            rt().block_on(async {
                // The channel ends once the driver dropped its sender, which
                // it does after the settle.
                let _ = timeout(SETTLE, async {
                    let Some(mut rx) = self.rx.lock().await.take() else {
                        return;
                    };
                    while let Some(msg) = rx.recv().await {
                        if let Msg::Pending(h) = msg {
                            let _ = h.await;
                        }
                    }
                })
                .await;
            })
        });
    }
}

/// State shared by the Python object and an exported C stream, so `close()`
/// works after the capsule was handed out.
struct Shared {
    chan: Channel,
    /// The error that ended the C stream, kept as a Python exception (a
    /// `KeyboardInterrupt`, say): pyarrow can only report it as text.
    err: std::sync::Mutex<Option<PyErr>>,
}

#[pyclass(module = "chconn", frozen)]
pub struct ArrowStream {
    schema: SchemaRef,
    shared: Arc<Shared>,
    exported: AtomicBool,
}

impl ArrowStream {
    /// Waits for the driver behind `rx` to send the result's schema.
    pub fn start(py: Python<'_>, chan: Channel) -> PyResult<ArrowStream> {
        let schema = match chan.recv(py)? {
            Some(Msg::Schema(s)) => s,
            Some(Msg::Err(e)) => return Err(to_py(e)),
            _ => return Err(err(py, "Error", "the query ended without a schema")),
        };
        Ok(ArrowStream {
            schema,
            shared: Arc::new(Shared {
                chan,
                err: Default::default(),
            }),
            exported: AtomicBool::new(false),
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

    /// The exception that ended the exported C stream, if any (once).
    fn _take_error(&self, py: Python<'_>) -> Option<Py<PyAny>> {
        Some(self.take_error()?.into_value(py).into_any())
    }
}

impl ArrowStream {
    /// Ends a call that read the stream: see [`Channel::finish`].
    pub fn finish(&self, py: Python<'_>, ok: bool) {
        self.shared.chan.finish(py, ok);
    }

    /// The exception that ended the exported C stream, if any (once).
    pub fn take_error(&self) -> Option<PyErr> {
        self.shared
            .err
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .take()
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
            let err = match py.check_signals().and_then(|()| self.shared.chan.recv(py)) {
                Ok(Some(Msg::Pending(h))) => match block_on_interruptible(py, h) {
                    Ok(Ok(Ok(b))) => return Some(Ok(b)),
                    Ok(Ok(Err(e))) => to_py(e),
                    Ok(Err(e)) => err(py, "Error", format!("converting a block: {e}")),
                    Err(e) => e,
                },
                Ok(Some(Msg::End)) => {
                    self.done = true;
                    self.shared.chan.close_channel();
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
            self.shared.chan.close_channel();
            let text = err.to_string();
            *self
                .shared
                .err
                .lock()
                .unwrap_or_else(PoisonError::into_inner) = Some(err);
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
