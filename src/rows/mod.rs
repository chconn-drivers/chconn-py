//! The row path: a result as tuples. Rows are made on the caller's thread,
//! GIL held, one block at a time and column by column, while the driver
//! decodes the next block.

mod numpy;
mod to_py;

pub use to_py::tzinfo;

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, PoisonError};

use chconn::ColumnHeader;
use chconn::codec::column::{AnyColumn, Column};
use pyo3::exceptions::PyBaseException;
use pyo3::ffi;
use pyo3::gc::{PyTraverseError, PyVisit};
use pyo3::prelude::*;
use pyo3::types::{PyList, PyTuple};

use crate::driver::Msg;
use crate::errors::{err, to_py};
use crate::runtime::check;
use crate::stream::{Channel, Taken};
use crate::wake::Done;
pub use numpy::Arrays;
use to_py::{Ctx, column, tuple};

#[pyclass(module = "chconn", frozen)]
pub struct RowStream {
    headers: Vec<ColumnHeader>,
    query_id: String,
    cx: Ctx,
    chan: Arc<Channel>,
    /// Set at `End` or the first error: nothing is read after either.
    done: AtomicBool,
    /// The error that ended the stream, raised again by every later read.
    err: Mutex<Option<Py<PyBaseException>>>,
}

impl RowStream {
    /// Waits for the driver behind `rx` to send the result's columns.
    pub fn start(py: Python<'_>, chan: Channel, query_id: String) -> PyResult<RowStream> {
        let first = chan.recv(py)?;
        RowStream::new(py, chan, first, query_id)
    }

    /// The stream of a driver that sent `first`.
    pub fn new(
        py: Python<'_>,
        chan: Channel,
        first: Option<Msg>,
        query_id: String,
    ) -> PyResult<RowStream> {
        let (headers, tz) = match first {
            Some(Msg::Headers(h, tz)) => (h, tz),
            Some(Msg::Err(e)) => return Err(to_py(e)),
            _ => return Err(err(py, "Error", "the query ended without its columns")),
        };
        let cx = Ctx::new(py, headers.iter().map(|h| &h.ty), tz)?;
        Ok(RowStream {
            headers,
            query_id,
            cx,
            chan: Arc::new(chan),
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
            return self.outcome(py);
        }
        let r = self.recv_columns(py);
        if !matches!(r, Ok(Some(_))) {
            self.end(py, r.as_ref().err());
        }
        r
    }

    /// What every read after the last gives.
    fn outcome(&self, py: Python<'_>) -> PyResult<Option<Vec<AnyColumn>>> {
        match self.err().as_ref() {
            Some(e) => Err(PyErr::from_value(e.bind(py).clone().into_any())),
            None => Ok(None),
        }
    }

    /// The end, or an error: stops the query now.
    fn end(&self, py: Python<'_>, e: Option<&PyErr>) {
        if let Some(e) = e {
            let e = e.clone_ref(py).into_value(py);
            self.err().get_or_insert(e);
        }
        self.done.store(true, Ordering::Release);
        self.chan.close_channel();
    }

    /// `r`, of making a block's values: an error ends the stream too.
    fn or_end(&self, py: Python<'_>, r: PyResult<()>) -> PyResult<()> {
        r.inspect_err(|e| self.end(py, Some(e)))
    }

    fn err(&self) -> std::sync::MutexGuard<'_, Option<Py<PyBaseException>>> {
        self.err.lock().unwrap_or_else(PoisonError::into_inner)
    }

    fn recv_columns(&self, py: Python<'_>) -> PyResult<Option<Vec<AnyColumn>>> {
        loop {
            // Checked on every block too: a wait checks only between
            // slices, and blocks arriving faster than a slice never reach it.
            check(py)?;
            let cols = columns(py, self.chan.recv(py)?)?;
            if cols.as_ref().is_none_or(|c| has_rows(c)) {
                return Ok(cols);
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

/// The block in a message; `None` at the end.
fn columns(py: Python<'_>, m: Option<Msg>) -> PyResult<Option<Vec<AnyColumn>>> {
    match m {
        Some(Msg::Columns(cols)) => Ok(Some(cols)),
        Some(Msg::End) => Ok(None),
        Some(Msg::Err(e)) => Err(to_py(e)),
        // The driver ends with `End` or `Err`; a channel closed without
        // either (the task panicked, say) lost blocks.
        None => Err(err(py, "Error", "the query ended unexpectedly")),
        Some(_) => Err(err(py, "Error", "unexpected message from the query")),
    }
}

fn has_rows(cols: &[AnyColumn]) -> bool {
    cols.first().is_some_and(|c| c.len() > 0)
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
        self.or_end(py, self.append(py, &list, &cols))?;
        Ok(Some(list))
    }

    fn __traverse__(&self, visit: PyVisit<'_>) -> Result<(), PyTraverseError> {
        self.chan.traverse(&visit)?;
        match self.err.try_lock() {
            Ok(e) => visit.call(&*e),
            Err(_) => Ok(()),
        }
    }

    fn __clear__(&self) {
        self.chan.close_channel();
        let e = self.err().take();
        drop(e);
    }

    /// See [`Channel::notify`].
    fn _notify(&self, done: Done) -> PyResult<()> {
        self.chan.notify(done)
    }

    /// See [`Channel::forget`].
    fn _forget(&self, done: Done) {
        self.chan.forget(&done);
    }

    /// Adds the next block to `into`: its rows to a list, or only its first
    /// value if `first`; its columns to an `Arrays`; nothing to `None`.
    /// `True` when it did, `False` when no block is there yet, `None` at the
    /// end.
    #[pyo3(signature = (into, first = false))]
    fn _take(
        &self,
        py: Python<'_>,
        into: Option<&Bound<'_, PyAny>>,
        first: bool,
    ) -> PyResult<Option<bool>> {
        if self.done.load(Ordering::Acquire) {
            return self.outcome(py).map(|_| None);
        }
        let m = match self.chan.take(py) {
            Ok(Taken::NotYet) => return Ok(Some(false)),
            Ok(Taken::Msg(m)) => columns(py, m),
            Err(e) => Err(e),
        };
        let cols = match m {
            Ok(Some(cols)) if has_rows(&cols) => cols,
            Ok(Some(_)) => return Ok(Some(false)),
            Ok(None) => {
                self.end(py, None);
                return Ok(None);
            }
            Err(e) => {
                self.end(py, Some(&e));
                return Err(e);
            }
        };
        let Some(into) = into else {
            return Ok(Some(true));
        };
        let put = || {
            if let Ok(a) = into.cast::<Arrays>() {
                a.borrow_mut().append(py, self, &cols)
            } else if first {
                into.cast::<PyList>()?.append(self.first_value(py, &cols)?)
            } else {
                self.append(py, into.cast()?, &cols)
            }
        };
        self.or_end(py, put())?;
        Ok(Some(true))
    }

    /// The arrays of a `query_np`, still empty.
    fn _arrays(&self, py: Python<'_>) -> PyResult<Arrays> {
        Arrays::new(py, self)
    }

    fn _cancel(&self) {
        self.chan.close_channel();
    }

    /// See [`Channel::close_notify`].
    fn _close(&self, done: Done) -> PyResult<()> {
        self.chan.close_notify(done)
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
