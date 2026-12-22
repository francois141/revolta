//! Python bindings for Revolta.

use pyo3::prelude::*;

mod error;
mod lean_tools;
mod parse;
mod result;
mod verify;

use error::{EquivalenceError, GraphCheckError, RevoltaError};

#[pymodule]
fn revolta(py: Python<'_>, module: &Bound<'_, PyModule>) -> PyResult<()> {
    if env_logger::Builder::new()
        .filter_level(log::LevelFilter::Trace)
        .format_timestamp_secs()
        .format_target(false)
        .try_init()
        .is_ok()
    {
        log::set_max_level(log::LevelFilter::Warn);
    }

    module.add_class::<result::RaceVerificationPy>()?;
    module.add_class::<result::KernelVerificationPy>()?;
    module.add_class::<result::LeanCheckPy>()?;
    module.add_class::<result::LeanProofPy>()?;

    module.add_function(wrap_pyfunction!(verify::verify_race, module)?)?;
    module.add_function(wrap_pyfunction!(verify::verify_kernel, module)?)?;
    module.add_function(wrap_pyfunction!(lean_tools::check_lean_proof, module)?)?;
    module.add_function(wrap_pyfunction!(lean_tools::serve_lean_tools, module)?)?;
    module.add("DEFAULT_PROVE_MODEL", revolta_lean::DEFAULT_MODEL)?;

    let equivalence_error = py.get_type::<EquivalenceError>();
    equivalence_error.setattr("proof", py.None())?;
    equivalence_error.setattr("lean", py.None())?;
    equivalence_error.setattr("statements", py.None())?;

    module.add("RevoltaError", py.get_type::<RevoltaError>())?;
    module.add("GraphCheckError", py.get_type::<GraphCheckError>())?;
    module.add("EquivalenceError", equivalence_error)?;

    Ok(())
}
