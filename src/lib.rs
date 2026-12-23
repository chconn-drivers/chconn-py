use pyo3::prelude::*;

mod arrow;
mod client;
mod config;
mod driver;
mod errors;
mod insert;
mod paths;
mod progress;
mod rows;
mod runtime;
mod schema;
mod stream;
mod text;

#[pymodule]
fn _native(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<client::Client>()?;
    m.add_class::<client::Connection>()?;
    m.add_class::<stream::ArrowStream>()?;
    m.add_class::<rows::RowStream>()?;
    m.add_class::<progress::Progress>()?;
    m.add_function(wrap_pyfunction!(runtime::_after_fork_in_child, m)?)?;
    Ok(())
}
