//! Progress reports, from the runtime to the thread that waits on a query.

use std::sync::{Mutex, PoisonError};

use pyo3::exceptions::PyTypeError;
use pyo3::prelude::*;
use tokio::sync::Notify;

use crate::runtime::block_on_interruptible;

/// One progress report of a running query. Each field is what was added since
/// the report before, not a total.
#[pyclass(module = "chconn", frozen, get_all)]
pub struct Progress {
    /// Rows read.
    rows: u64,
    /// Bytes read.
    bytes: u64,
    /// Rows the server found it has to read, as it finds them.
    total_rows: u64,
    /// Rows written, by an INSERT ... SELECT.
    written_rows: u64,
    /// Bytes written, by an INSERT ... SELECT.
    written_bytes: u64,
    /// Time the query ran on the server, in nanoseconds.
    elapsed_ns: u64,
}

#[pymethods]
impl Progress {
    fn __repr__(&self) -> String {
        format!(
            "Progress(rows={}, bytes={}, total_rows={}, written_rows={}, written_bytes={}, \
             elapsed_ns={})",
            self.rows,
            self.bytes,
            self.total_rows,
            self.written_rows,
            self.written_bytes,
            self.elapsed_ns
        )
    }
}

/// A query's `on_progress`, and the reports it was not yet called with.
pub struct OnProgress {
    f: Py<PyAny>,
    reports: Mutex<Vec<chconn::Progress>>,
    added: Notify,
}

impl OnProgress {
    pub fn new(f: &Bound<'_, PyAny>) -> PyResult<OnProgress> {
        if !f.is_callable() {
            return Err(PyTypeError::new_err("on_progress must be callable"));
        }
        Ok(OnProgress {
            f: f.clone().unbind(),
            reports: Mutex::default(),
            added: Notify::new(),
        })
    }

    fn reports(&self) -> std::sync::MutexGuard<'_, Vec<chconn::Progress>> {
        self.reports.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// Adds a report; on the runtime.
    pub fn add(&self, p: chconn::Progress) {
        self.reports().push(p);
        self.added.notify_one();
    }

    /// Waits until there is a report.
    pub async fn some(&self) {
        while self.reports().is_empty() {
            self.added.notified().await;
        }
    }

    /// Calls the function with each report, on this thread.
    pub fn call(&self, py: Python<'_>) -> PyResult<()> {
        let reports = std::mem::take(&mut *self.reports());
        for p in reports {
            self.f.call1(
                py,
                (Progress {
                    rows: p.rows,
                    bytes: p.bytes,
                    total_rows: p.total_rows,
                    written_rows: p.written_rows,
                    written_bytes: p.written_bytes,
                    elapsed_ns: p.elapsed_ns,
                },),
            )?;
        }
        Ok(())
    }

    /// `block_on_interruptible(fut)`, calling the function meanwhile. An
    /// exception from it drops `fut`.
    pub fn wait<F: Future + Send>(&self, py: Python<'_>, fut: F) -> PyResult<F::Output>
    where
        F::Output: Send,
    {
        let mut fut = Box::pin(fut);
        loop {
            let out = block_on_interruptible(py, async {
                tokio::select! {
                    biased;
                    r = &mut fut => Some(r),
                    () = self.some() => None,
                }
            })?;
            self.call(py)?;
            if let Some(r) = out {
                return Ok(r);
            }
        }
    }
}
