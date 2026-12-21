//! Python exceptions and pipeline error conversion.

use pyo3::PyErr;
use pyo3::create_exception;
use pyo3::exceptions::PyException;
use revolta_pipeline::{EquivalenceFailure, ListedChecks, PipelineError};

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

pub(crate) fn to_revolta_error(err: impl std::fmt::Display) -> PyErr {
    RevoltaError::new_err(err.to_string())
}

pub(crate) fn to_py_error(err: PipelineError) -> PyErr {
    match err {
        PipelineError::GraphCheckFailed(kernel) => {
            GraphCheckError::new_err(kernel.format_graph(ListedChecks::Failing))
        }
        PipelineError::EquivalenceFailed {
            cause: EquivalenceFailure::LeanProve(err),
            ..
        } => RevoltaError::new_err(err.to_string()),
        PipelineError::EquivalenceFailed { cause, .. } => {
            EquivalenceError::new_err(cause.to_string())
        }
        other => RevoltaError::new_err(other.to_string()),
    }
}
