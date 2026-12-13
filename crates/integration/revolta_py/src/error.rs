//! Revolta's errors as Python exceptions, each carrying the error's text (a parse error's
//! names its source line, as `revolta_pipeline` renders it).

use pyo3::PyErr;
use pyo3::create_exception;
use pyo3::exceptions::PyException;
use revolta_pipeline::PipelineError;

create_exception!(
    revolta,
    RevoltaError,
    PyException,
    "Base exception for Revolta errors."
);

create_exception!(
    revolta,
    GraphCheckError,
    RevoltaError,
    "The graph checks did not pass: a race, a deadlock, or a check that could not decide."
);

create_exception!(
    revolta,
    EquivalenceError,
    RevoltaError,
    "The graph checks passed, but the outputs were not proved equal to the spec."
);

pub fn pipeline_error(err: PipelineError) -> PyErr {
    let text = err.to_string();

    match err {
        PipelineError::GraphCheck(_) => GraphCheckError::new_err(text),
        PipelineError::Equivalence { .. } => EquivalenceError::new_err(text),
        _ => RevoltaError::new_err(text),
    }
}

pub fn other_error_to_py(err: impl std::fmt::Display) -> PyErr {
    RevoltaError::new_err(err.to_string())
}
