use pyo3::prelude::*;

mod aio;
mod arrow;
mod client;
mod config;
mod driver;
mod errors;
mod insert;
mod native;
mod paths;
mod progress;
mod rows;
mod runtime;
mod schema;
mod stream;
mod text;
mod wake;

#[pymodule]
fn _native(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<client::Client>()?;
    m.add_class::<client::Connection>()?;
    m.add_class::<stream::ArrowStream>()?;
    m.add_class::<rows::RowStream>()?;
    m.add_class::<progress::Progress>()?;
    m.add_class::<native::NativeData>()?;
    #[cfg(unix)]
    m.add_class::<wake::socket::Waker>()?;
    m.add_function(wrap_pyfunction!(aio::_start_rows, m)?)?;
    m.add_function(wrap_pyfunction!(aio::_start_arrow, m)?)?;
    m.add_function(wrap_pyfunction!(aio::_start_insert, m)?)?;
    m.add_function(wrap_pyfunction!(aio::_start_connection, m)?)?;
    m.add_function(wrap_pyfunction!(aio::_start_timezone, m)?)?;
    m.add_function(wrap_pyfunction!(aio::_close, m)?)?;
    m.add_function(wrap_pyfunction!(client::is_insert, m)?)?;
    m.add_function(wrap_pyfunction!(runtime::_after_fork_in_child, m)?)?;
    m.add_function(wrap_pyfunction!(runtime::_at_exit, m)?)?;
    Ok(())
}
