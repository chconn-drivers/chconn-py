//! `NativeData`: the Native format from memory, without a server.

use std::sync::mpsc;

use pyo3::buffer::PyBuffer;
use pyo3::prelude::*;
use pyo3::types::PyDict;

use crate::client::{arrow, query_result};
use crate::driver::{Sink, spawn_native};
use crate::rows::RowStream;
use crate::stream::Channel;

/// Data in the `Native` format: a file's bytes, or what clickhouse-local or
/// chDB give for a query. Each method reads it from its start.
#[pyclass(module = "chconn", frozen)]
pub struct NativeData {
    data: PyBuffer<u8>,
    timezone: String,
}

/// The bytes of a buffer, lent to the driver. Dropping it, and so `_lent`,
/// tells the lender that they are free again.
struct Lent {
    ptr: *const u8,
    len: usize,
    _lent: mpsc::Sender<()>,
}

// SAFETY: read-only memory that `NativeData::lend` keeps alive until this is
// dropped; the driver is its only reader.
unsafe impl Send for Lent {}

impl AsRef<[u8]> for Lent {
    fn as_ref(&self) -> &[u8] {
        if self.len == 0 {
            return &[];
        }
        // SAFETY: `ptr` is valid for `len` bytes, which nobody writes, while
        // `self` lives (see `lend`).
        unsafe { std::slice::from_raw_parts(self.ptr, self.len) }
    }
}

impl NativeData {
    /// Runs `f` with a function that starts a driver over the data, and
    /// returns once that driver let go of it.
    fn lend<T>(
        &self,
        py: Python<'_>,
        f: impl FnOnce(&dyn Fn(Sink) -> Channel) -> PyResult<T>,
    ) -> PyResult<T> {
        /// Waits also when `f` panics.
        struct Back<'py>(Python<'py>, Option<mpsc::Receiver<()>>);
        impl Drop for Back<'_> {
            fn drop(&mut self) {
                if let Some(rx) = self.1.take() {
                    // An error: every sender is gone.
                    self.0.detach(move || rx.recv().ok());
                }
            }
        }
        let (tx, rx) = mpsc::channel();
        let back = Back(py, Some(rx));
        let r = f(&|sink| {
            let data = Lent {
                ptr: self.data.buf_ptr().cast(),
                len: self.data.len_bytes(),
                _lent: tx.clone(),
            };
            spawn_native(data, self.timezone.clone(), sink)
        });
        drop(tx);
        drop(back);
        r
    }

    fn arrow_as<'py>(
        &self,
        py: Python<'py>,
        then: &str,
        strings: &str,
        low_cardinality: &str,
    ) -> PyResult<Bound<'py, PyAny>> {
        self.lend(py, |start| {
            arrow(py, Some(then), strings, low_cardinality, |s| Ok(start(s)))
        })
    }
}

#[pymethods]
impl NativeData {
    /// `data` is any bytes-like object. `timezone` is the zone of
    /// every `DateTime`: the format drops it, also that of a
    /// `DateTime('Asia/Tokyo')`. A `DateTime64` keeps its own.
    #[new]
    #[pyo3(signature = (data, *, timezone = "UTC"))]
    fn new(py: Python<'_>, data: &Bound<'_, PyAny>, timezone: &str) -> PyResult<NativeData> {
        let mut buf = PyBuffer::<u8>::get(data)?;
        // Memory that can change is copied: it is read without the GIL.
        if !buf.readonly() || !buf.is_c_contiguous() {
            let copy = pyo3::types::PyBytes::new(py, &buf.to_vec(py)?);
            buf = PyBuffer::get(&copy)?;
        }
        Ok(NativeData {
            data: buf,
            timezone: timezone.to_string(),
        })
    }

    /// The rows as a `QueryResult`, as `Client.query` gives them.
    fn rows<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        self.lend(py, |start| {
            query_result(py, RowStream::start(py, start(Sink::Raw), String::new())?)
        })
    }

    /// A `pyarrow.Table`, as `Client.query_arrow` gives it.
    #[pyo3(signature = (*, strings = "utf8", low_cardinality = "dictionary"))]
    fn arrow<'py>(
        &self,
        py: Python<'py>,
        strings: &str,
        low_cardinality: &str,
    ) -> PyResult<Bound<'py, PyAny>> {
        self.arrow_as(py, "read_all", strings, low_cardinality)
    }

    /// A `pandas.DataFrame`, as `Client.query_df` gives it.
    #[pyo3(signature = (*, strings = "utf8", low_cardinality = "dictionary"))]
    fn df<'py>(
        &self,
        py: Python<'py>,
        strings: &str,
        low_cardinality: &str,
    ) -> PyResult<Bound<'py, PyAny>> {
        self.arrow_as(py, "to_pandas", strings, low_cardinality)
    }

    /// A `polars.DataFrame`, as `Client.query_polars` gives it.
    #[pyo3(signature = (*, strings = "view", low_cardinality = "dictionary"))]
    fn polars<'py>(
        &self,
        py: Python<'py>,
        strings: &str,
        low_cardinality: &str,
    ) -> PyResult<Bound<'py, PyAny>> {
        self.arrow_as(py, "to_polars", strings, low_cardinality)
    }

    /// A dict of column name to `numpy.ndarray`, as `Client.query_np` gives it.
    fn np<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        py.import("chconn._numpy")?;
        self.lend(py, |start| {
            let s = RowStream::start(py, start(Sink::Raw), String::new())?;
            let r = s.numpy(py);
            s.finish(py, r.is_ok());
            r
        })
    }
}
