//! Python bindings for Revolta.

use pyo3::prelude::*;

mod error;
mod output;
mod parse;
mod verify;

use error::{EquivalenceError, GraphCheckError, RevoltaError};

#[pymodule]
fn revolta(py: Python<'_>, m: &Bound<'_, PyModule>) -> PyResult<()> {
    if env_logger::Builder::new()
        .filter_level(log::LevelFilter::Trace)
        .format_timestamp_secs()
        .format_target(false)
        .try_init()
        .is_ok()
    {
        log::set_max_level(log::LevelFilter::Warn);
    }

    m.add_class::<output::RaceVerificationPy>()?;
    m.add_class::<output::KernelVerificationPy>()?;
    m.add_class::<output::LeanCheckPy>()?;
    m.add_class::<output::LeanProofPy>()?;

    m.add_function(wrap_pyfunction!(verify::verify_race, m)?)?;
    m.add_function(wrap_pyfunction!(verify::verify_kernel, m)?)?;
    m.add_function(wrap_pyfunction!(verify::check_lean_proof, m)?)?;
    m.add_function(wrap_pyfunction!(verify::serve_lean_tools, m)?)?;
    m.add("DEFAULT_PROVE_MODEL", revolta_lean::DEFAULT_MODEL)?;

    m.add("RevoltaError", py.get_type::<RevoltaError>())?;
    m.add("GraphCheckError", py.get_type::<GraphCheckError>())?;
    m.add("EquivalenceError", py.get_type::<EquivalenceError>())?;

    Ok(())
}
