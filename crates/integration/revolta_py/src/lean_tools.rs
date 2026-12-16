//! Lean proof checking and tool server entry points.

use std::path::PathBuf;

use pyo3::prelude::*;

use crate::error::to_revolta_error;
use crate::result::LeanCheckPy;

/// Check an existing Lean proof directory.
#[pyfunction]
#[pyo3(signature = (directory, lean_project=None))]
pub(crate) fn check_lean_proof(
    py: Python<'_>,
    directory: PathBuf,
    lean_project: Option<PathBuf>,
) -> PyResult<LeanCheckPy> {
    py.detach(|| revolta_lean::check_lean_proof(&directory, lean_project.as_deref()))
        .map(LeanCheckPy::from)
        .map_err(to_revolta_error)
}

/// Internal stdio MCP server spawned for the Lean proving agent.
#[pyfunction(name = "_serve_lean_tools")]
pub(crate) fn serve_lean_tools(py: Python<'_>, config: PathBuf) -> PyResult<()> {
    py.detach(|| revolta_lean::serve_stdio(&config))
        .map_err(to_revolta_error)
}
