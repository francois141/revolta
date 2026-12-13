//! Python exceptions and pipeline error conversion.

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
    "Raised when an event-graph check fails (data race, deadlock, or undecided rule)."
);

create_exception!(
    revolta,
    EquivalenceError,
    RevoltaError,
    "Raised when event-graph checks pass, but outputs are not proved equal to the spec."
);

pub(crate) fn revolta_error(err: impl std::fmt::Display) -> PyErr {
    RevoltaError::new_err(err.to_string())
}

pub(crate) fn pipeline_error(err: PipelineError) -> PyErr {
    let text = err.to_string();

    match err {
        PipelineError::GraphCheck(_) => GraphCheckError::new_err(text),
        PipelineError::Equivalence { .. } => EquivalenceError::new_err(text),
        _ => RevoltaError::new_err(text),
    }
}
