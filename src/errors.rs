//! chconn-rs errors as the exceptions defined in `chconn/__init__.py`.

use chconn::Error;
use pyo3::call::PyCallArgs;
use pyo3::prelude::*;

/// The `chconn` exception class `name`, called with `args`.
fn new_err<'py>(py: Python<'py>, name: &str, args: impl PyCallArgs<'py>) -> PyErr {
    let made = py
        .import("chconn")
        .and_then(|m| m.getattr(name))
        .and_then(|cls| cls.call1(args));
    match made {
        Ok(e) => PyErr::from_value(e),
        Err(e) => e,
    }
}

/// The `chconn` exception `name` with message `msg`.
pub fn err(py: Python<'_>, name: &str, msg: impl Into<String>) -> PyErr {
    new_err(py, name, (msg.into(),))
}

/// `UsageError(msg)`.
pub fn usage(msg: impl Into<String>) -> PyErr {
    Python::attach(|py| err(py, "UsageError", msg))
}

/// The Python exception for a chconn-rs error.
pub fn to_py(e: Error) -> PyErr {
    Python::attach(|py| match e {
        Error::Server(s) => new_err(
            py,
            "ServerError",
            (s.code, s.name, s.message, s.stack_trace),
        ),
        Error::Io(_)
        | Error::Broken
        | Error::Protocol(_)
        | Error::Corrupt(_)
        | Error::Http { .. } => err(py, "NetworkError", e.to_string()),
        Error::Timeout { .. } => err(py, "TimeoutError", e.to_string()),
        Error::Schema { .. } => err(py, "SchemaError", e.to_string()),
        Error::Usage(_) | Error::Config(_) => err(py, "UsageError", e.to_string()),
        Error::Unsupported(_) => err(py, "UnsupportedError", e.to_string()),
        Error::Limit { .. } => err(py, "LimitError", e.to_string()),
        Error::InsertOutcomeUnknown(inner) => {
            let msg = format!("insert outcome unknown: {inner}");
            let pe = err(py, "InsertOutcomeUnknown", msg);
            pe.set_cause(py, Some(to_py(*inner)));
            pe
        }
        // `Error` is non-exhaustive.
        e => err(py, "Error", e.to_string()),
    })
}
