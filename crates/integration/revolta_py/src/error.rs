//! Python exceptions and pipeline error conversion.

use std::time::Duration;

use pyo3::create_exception;
use pyo3::exceptions::PyException;
use pyo3::prelude::*;
use revolta_lean::LeanProof;
use revolta_pipeline::{EquivalenceFailure, LeanModule, ListedChecks, PipelineError};

use crate::result::LeanProofPy;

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

pub(crate) fn to_py_error(py: Python<'_>, err: PipelineError, elapsed: Duration) -> PyErr {
    match err {
        PipelineError::GraphCheckFailed(kernel) => {
            GraphCheckError::new_err(kernel.format_graph(ListedChecks::Failing))
        }
        PipelineError::EquivalenceFailed {
            cause: EquivalenceFailure::LeanProve(err),
            ..
        } => RevoltaError::new_err(err.to_string()),
        PipelineError::EquivalenceFailed { cause, .. } => {
            let err = EquivalenceError::new_err(cause.to_string());
            if let EquivalenceFailure::LeanUnproved { module, proof } = cause
                && let Err(attach_err) = attach_lean_proof(py, &err, module, *proof, elapsed)
            {
                return attach_err;
            }
            err
        }
        PipelineError::KernelsDiffer { .. } => EquivalenceError::new_err(err.to_string()),
        other => RevoltaError::new_err(other.to_string()),
    }
}

fn attach_lean_proof(
    py: Python<'_>,
    err: &PyErr,
    module: LeanModule,
    proof: LeanProof,
    elapsed: Duration,
) -> PyResult<()> {
    let value = err.value(py);
    let proof_py = Py::new(py, LeanProofPy::from_proof(proof, elapsed))?;
    value.setattr("lean", module.text)?;
    value.setattr("statements", module.statements)?;
    value.setattr("proof", proof_py)
}
