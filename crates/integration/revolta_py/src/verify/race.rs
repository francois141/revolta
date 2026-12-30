//! Kernel race verification entry point.

use std::path::PathBuf;
use std::time::Duration;

use pyo3::prelude::*;

use crate::error::to_py_error;
use crate::parse::{LaunchConfig, parse_kernel_input, set_log_level};
use crate::result::RaceVerificationPy;

/// Check a kernel for data races and synchronization errors.
/// Trainium tracing executes Python code. Use only trusted files.
#[pyfunction]
#[pyo3(signature = (path, config=None, *, kernel=None, log_level="warn"))]
pub(crate) fn verify_race(
    py: Python<'_>,
    path: PathBuf,
    config: Option<LaunchConfig>,
    kernel: Option<String>,
    log_level: &str,
) -> PyResult<RaceVerificationPy> {
    set_log_level(log_level)?;
    let kernel_input = parse_kernel_input(py, path, kernel, config)?;
    let analyzed_kernel = py
        .detach(|| revolta_pipeline::verify_race(&kernel_input))
        .map_err(|err| to_py_error(py, err, Duration::ZERO))?;
    Ok(RaceVerificationPy::from_analyzed(analyzed_kernel))
}
