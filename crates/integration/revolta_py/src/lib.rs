//! Python bindings for the Revolta analysis engine: the pipeline's two entry points,
//! `verify_race` and `verify_kernel`, over a kernel file of any ISA, and `check_lean_proof`
//! for a Lean proof of `verify_kernel`'s obligations.

use pyo3::prelude::*;

mod config;
mod error;
mod logging;
mod prove;
mod verify;

use error::{EquivalenceError, GraphCheckError, RevoltaError};

#[pymodule]
fn revolta(py: Python<'_>, m: &Bound<'_, PyModule>) -> PyResult<()> {
    logging::install();

    m.add_class::<verify::RaceVerificationPy>()?;
    m.add_class::<verify::KernelVerificationPy>()?;
    m.add_class::<prove::LeanCheckPy>()?;
    m.add_class::<prove::LeanProofPy>()?;

    m.add_function(wrap_pyfunction!(verify::verify_race, m)?)?;
    m.add_function(wrap_pyfunction!(verify::verify_kernel, m)?)?;
    m.add_function(wrap_pyfunction!(prove::check_lean_proof, m)?)?;
    m.add_function(wrap_pyfunction!(prove::serve_lean_tools, m)?)?;
    m.add("DEFAULT_PROVE_MODEL", revolta_lean::DEFAULT_MODEL)?;

    m.add("RevoltaError", py.get_type::<RevoltaError>())?;
    m.add("GraphCheckError", py.get_type::<GraphCheckError>())?;
    m.add("EquivalenceError", py.get_type::<EquivalenceError>())?;

    Ok(())
}
