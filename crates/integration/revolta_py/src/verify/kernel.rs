//! Kernel race and equivalence verification entry points.

use std::collections::HashMap;
use std::path::PathBuf;
use std::time::Instant;

use pyo3::prelude::*;
use revolta_pipeline::{CanonicalBackend, KernelInput, LeanBackend, SpecInput};

use crate::error::pipeline_error;
use crate::output::{KernelVerificationPy, RaceVerificationPy};
use crate::parse::{
    BackendConfig, CanonicalArgs, LaunchArg, LeanArgs, parse_backend, parse_kernel_input,
    parse_spec_input, set_log_level,
};

/// Check a kernel for data races and synchronization errors.
#[pyfunction]
#[pyo3(signature = (path, config=None, *, kernel=None, log_level="warn"))]
pub(crate) fn verify_race(
    py: Python<'_>,
    path: PathBuf,
    config: Option<LaunchArg>,
    kernel: Option<String>,
    log_level: &str,
) -> PyResult<RaceVerificationPy> {
    set_log_level(log_level)?;
    let input = parse_kernel_input(py, path, kernel, config)?;
    let analyzed = py
        .detach(|| revolta_pipeline::verify_race(&input))
        .map_err(pipeline_error)?;
    Ok(RaceVerificationPy::from_analyzed(analyzed))
}

/// Check a kernel for race freedom and equivalence against a spec.
#[pyfunction]
#[pyo3(signature = (
    path, spec, config=None, *, kernel=None, dims=None, backend="canonical", sample=0,
    verify_numeric=false, rewrites=true, tolerance=None, input_bound=None, output_dir=None,
    lean_project=None, model=revolta_lean::DEFAULT_MODEL, effort="high", max_turns=60,
    claude=None, log_level="warn"
))]
#[allow(clippy::too_many_arguments)]
pub(crate) fn verify_kernel(
    py: Python<'_>,
    path: PathBuf,
    spec: String,
    config: Option<LaunchArg>,
    kernel: Option<String>,
    dims: Option<HashMap<String, u64>>,
    backend: &str,
    sample: u64,
    verify_numeric: bool,
    rewrites: bool,
    tolerance: Option<String>,
    input_bound: Option<String>,
    output_dir: Option<PathBuf>,
    lean_project: Option<PathBuf>,
    model: &str,
    effort: &str,
    max_turns: u32,
    claude: Option<PathBuf>,
    log_level: &str,
) -> PyResult<Py<KernelVerificationPy>> {
    set_log_level(log_level)?;
    let input = parse_kernel_input(py, path, kernel, config)?;
    let spec = parse_spec_input(spec, dims);
    let canonical_args = CanonicalArgs {
        sample,
        verify_numeric,
        rewrites,
    };
    let lean_args = LeanArgs {
        tolerance,
        input_bound,
        output_dir,
        lean_project,
        claude,
        model: model.to_string(),
        effort: effort.to_string(),
        max_turns,
    };

    match parse_backend(py, backend, canonical_args, lean_args)? {
        BackendConfig::Canonical(backend) => verify_with_canonical(py, &input, &spec, &backend),
        BackendConfig::Lean(backend) => verify_with_lean(py, &input, &spec, &backend),
    }
}

fn verify_with_canonical(
    py: Python<'_>,
    input: &KernelInput,
    spec: &SpecInput,
    backend: &CanonicalBackend,
) -> PyResult<Py<KernelVerificationPy>> {
    let verified = py
        .detach(|| revolta_pipeline::verify_kernel(input, spec, backend))
        .map_err(pipeline_error)?;
    KernelVerificationPy::from_canonical(py, verified)
}

fn verify_with_lean(
    py: Python<'_>,
    input: &KernelInput,
    spec: &SpecInput,
    backend: &LeanBackend,
) -> PyResult<Py<KernelVerificationPy>> {
    // Measure total runtime so LeanProof can compute pre-prover preparation time.
    let started = Instant::now();
    let verified = py
        .detach(|| revolta_pipeline::verify_kernel(input, spec, backend))
        .map_err(pipeline_error)?;
    KernelVerificationPy::from_lean(py, verified, started.elapsed())
}
