//! `NativeData`: the Native format from memory, without a server.

use std::sync::Arc;

use pyo3::prelude::*;
use pyo3::pybacked::PyBackedBytes;
use pyo3::types::{PyBytes, PyDict, PyMemoryView};

use crate::client::{arrow, query_result};
use crate::driver::{Sink, spawn_native};
use crate::rows::{RowStream, tzinfo};
use crate::stream::Channel;

/// Data in the `Native` format: a file's bytes, or what clickhouse-local or
/// chDB give for a query. Each method reads it from its start.
#[pyclass(module = "chconn", frozen)]
pub struct NativeData {
    data: Arc<PyBackedBytes>,
    timezone: String,
}

/// What a driver reads: a `bytes` object, which nobody can change.
struct Data(Arc<PyBackedBytes>);

impl AsRef<[u8]> for Data {
    fn as_ref(&self) -> &[u8] {
        &self.0
    }
}

impl NativeData {
    /// Starts a driver over the data.
    fn start(&self, sink: Sink) -> Channel {
        spawn_native(Data(self.data.clone()), self.timezone.clone(), sink)
    }

    fn arrow_as<'py>(
        &self,
        py: Python<'py>,
        then: &str,
        strings: &str,
        low_cardinality: &str,
    ) -> PyResult<Bound<'py, PyAny>> {
        arrow(py, Some(then), strings, low_cardinality, |s| {
            Ok(self.start(s))
        })
    }
}

#[pymethods]
impl NativeData {
    /// `data` is any bytes-like object; `bytes` is not copied. `timezone` is the zone of
    /// every `DateTime` without its own: the format drops that of a
    /// `DateTime('Asia/Tokyo')`. A `DateTime64` keeps its own.
    #[new]
    #[pyo3(signature = (data, *, timezone = "UTC"))]
    fn new(data: &Bound<'_, PyAny>, timezone: &str) -> PyResult<NativeData> {
        tzinfo(data.py(), timezone)?;
        // The driver reads it without the GIL: memory that can change, also
        // behind a read-only view, is copied.
        let bytes = match data.cast::<PyBytes>() {
            Ok(b) => b.clone(),
            Err(_) => PyMemoryView::from(data)?
                .call_method0("tobytes")?
                .cast_into()?,
        };
        Ok(NativeData {
            data: Arc::new(bytes.into()),
            timezone: timezone.to_string(),
        })
    }

    /// The rows as a `QueryResult`, as `Client.query` gives them.
    fn rows<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        let s = RowStream::start(py, self.start(Sink::Raw), String::new())?;
        query_result(py, s)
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
        let s = RowStream::start(py, self.start(Sink::Raw), String::new())?;
        let r = s.numpy(py);
        s.finish(py, r.is_ok());
        r
    }
}
