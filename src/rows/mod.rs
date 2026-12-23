//! The row path: a result as tuples. Rows are made on the caller's thread,
//! GIL held, one block at a time and column by column, while the driver
//! decodes the next block.

mod numpy;
mod to_py;

pub use to_py::tzinfo;

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Mutex, PoisonError};

use chconn::ColumnHeader;
use chconn::codec::column::{AnyColumn, Column};
use pyo3::ffi;
use pyo3::prelude::*;
use pyo3::types::{PyList, PyTuple};

use crate::driver::Msg;
use crate::errors::{err, to_py};
use crate::stream::Channel;
use to_py::{Ctx, column, tuple};

#[pyclass(module = "chconn", frozen)]
pub struct RowStream {
    headers: Vec<ColumnHeader>,
    query_id: String,
    cx: Ctx,
    chan: Channel,
    /// Set at `End` or the first error: nothing is read after either.
    done: AtomicBool,
    /// The error that ended the stream, raised again by every later read.
    err: Mutex<Option<PyErr>>,
}

impl RowStream {
    /// Waits for the driver behind `rx` to send the result's columns.
    pub fn start(py: Python<'_>, chan: Channel, query_id: String) -> PyResult<RowStream> {
        let (headers, tz) = match chan.recv(py)? {
            Some(Msg::Headers(h, tz)) => (h, tz),
            Some(Msg::Err(e)) => return Err(to_py(e)),
            _ => return Err(err(py, "Error", "the query ended without its columns")),
        };
        let cx = Ctx::new(py, headers.iter().map(|h| &h.ty), tz)?;
        Ok(RowStream {
            headers,
            query_id,
            cx,
            chan,
            done: AtomicBool::new(false),
            err: Mutex::new(None),
        })
    }

    /// The next block with rows; `None` after the last.
    pub fn next_columns(&self, py: Python<'_>) -> PyResult<Option<Vec<AnyColumn>>> {
        // `done` is set only after any error is stored, so a reader that
        // sees it finds the error. The lock is held only briefly, never
        // across the wait below, which releases the GIL: another reader
        // blocked on it would hold the GIL.
        if self.done.load(Ordering::Acquire) {
            return match self.err().as_ref() {
                Some(e) => Err(e.clone_ref(py)),
                None => Ok(None),
            };
        }
        let r = self.recv_columns(py);
        if !matches!(r, Ok(Some(_))) {
            // The end, or an error: stop the query now.
            if let Err(e) = &r {
                self.err().get_or_insert_with(|| e.clone_ref(py));
            }
            self.done.store(true, Ordering::Release);
            self.chan.close_channel();
        }
        r
    }

    fn err(&self) -> std::sync::MutexGuard<'_, Option<PyErr>> {
        self.err.lock().unwrap_or_else(PoisonError::into_inner)
    }

    fn recv_columns(&self, py: Python<'_>) -> PyResult<Option<Vec<AnyColumn>>> {
        loop {
            // Checked on every block too: a wait checks only between
            // slices, and blocks arriving faster than a slice never reach it.
            py.check_signals()?;
            match self.chan.recv(py)? {
                Some(Msg::Columns(cols)) => {
                    if cols.first().is_some_and(|c| c.len() > 0) {
                        return Ok(Some(cols));
                    }
                }
                Some(Msg::End) => return Ok(None),
                Some(Msg::Err(e)) => return Err(to_py(e)),
                // The driver ends with `End` or `Err`; a channel closed
                // without either (the task panicked, say) lost blocks.
                None => return Err(err(py, "Error", "the query ended unexpectedly")),
                Some(_) => return Err(err(py, "Error", "unexpected message from the query")),
            }
        }
    }

    /// Each column of one block as Python values.
    fn values(&self, py: Python<'_>, cols: &[AnyColumn]) -> PyResult<Vec<to_py::Objs>> {
        cols.iter()
            .zip(&self.headers)
            .map(|(c, h)| column(py, &self.cx, &h.name, c, &h.ty, None))
            .collect()
    }

    /// Appends one block's rows to `list` as tuples.
    pub fn append(
        &self,
        py: Python<'_>,
        list: &Bound<'_, PyList>,
        cols: &[AnyColumn],
    ) -> PyResult<()> {
        let rows = cols.first().map_or(0, Column::len);
        let mut values = self.values(py, cols)?;
        for i in 0..rows {
            let t = tuple(&mut values, i);
            if t.is_null() {
                return Err(PyErr::fetch(py));
            }
            // SAFETY: GIL held; `t` is an owned reference, released after
            // the list took its own.
            let rc = unsafe {
                let rc = ffi::PyList_Append(list.as_ptr(), t);
                ffi::Py_DECREF(t);
                rc
            };
            if rc != 0 {
                return Err(PyErr::fetch(py));
            }
        }
        Ok(())
    }

    /// Ends a call that read the stream: see [`Channel::finish`].
    pub fn finish(&self, py: Python<'_>, ok: bool) {
        self.chan.finish(py, ok);
    }

    /// Row 0 of the first column of `cols`.
    pub fn first_value(&self, py: Python<'_>, cols: &[AnyColumn]) -> PyResult<Py<PyAny>> {
        let (Some(col), Some(h)) = (cols.first(), self.headers.first()) else {
            return Ok(py.None());
        };
        let mut v = column(py, &self.cx, &h.name, col, &h.ty, None)?;
        let o = std::mem::replace(&mut v.0[0], std::ptr::null_mut());
        // SAFETY: GIL held; `o` is the owned reference taken out of `v`.
        Ok(unsafe { Bound::from_owned_ptr(py, o) }.unbind())
    }
}

/// Dropping the stream unread cancels the query; it never blocks.
impl Drop for RowStream {
    fn drop(&mut self) {
        self.chan.close_channel();
    }
}

#[pymethods]
impl RowStream {
    #[getter]
    fn column_names<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyTuple>> {
        PyTuple::new(py, self.headers.iter().map(|h| h.name.as_str()))
    }

    /// The ClickHouse type of each column.
    #[getter]
    fn column_types<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyTuple>> {
        PyTuple::new(py, self.headers.iter().map(|h| h.ty.to_string()))
    }

    #[getter]
    fn query_id(&self) -> &str {
        &self.query_id
    }

    /// The next block's rows as a list of tuples; `None` after the last.
    fn _next_block<'py>(&self, py: Python<'py>) -> PyResult<Option<Bound<'py, PyList>>> {
        let Some(cols) = self.next_columns(py)? else {
            return Ok(None);
        };
        let list = PyList::empty(py);
        self.append(py, &list, &cols)?;
        Ok(Some(list))
    }

    /// Each block's rows, as a list of tuples.
    fn blocks<'py>(slf: &Bound<'py, Self>) -> PyResult<Bound<'py, PyAny>> {
        slf.py()
            .import("chconn._result")?
            .call_method1("blocks", (slf,))
    }

    /// The rows, as tuples.
    fn __iter__<'py>(slf: &Bound<'py, Self>) -> PyResult<Bound<'py, PyAny>> {
        slf.py()
            .import("chconn._result")?
            .call_method1("rows", (slf,))
    }

    /// Cancels the query if it is still running, then waits for the driver
    /// to settle the connection (up to 10 s), with the GIL released.
    pub fn close(&self, py: Python<'_>) {
        self.chan.close(py);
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
