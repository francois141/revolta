//! Kernel equivalence verification entry point.

use std::collections::HashMap;
use std::path::PathBuf;
use std::time::Instant;

use pyo3::prelude::*;
use revolta_pipeline::{CanonicalBackend, KernelInput, LeanBackend, SpecInput};

use crate::error::to_py_error;
use crate::parse::{
    CanonicalArgs, LaunchConfig, LeanArgs, SolverBackend, parse_kernel_input, parse_solver_backend,
    parse_spec_input, set_log_level,
};
use crate::result::KernelVerificationPy;

/// Check a kernel for race freedom and equivalence against a spec.
#[pyfunction]
#[pyo3(signature = (
    path, spec, config=None, *, kernel=None, dims=None, backend="canonical", sample=0,
    verify_numeric=false, rewrites=false, tolerance=None, input_bound=None, output_dir=None,
    lean_project=None, model=revolta_lean::DEFAULT_MODEL, effort="high", max_turns=60,
    claude=None, log_level="warn"
))]
#[allow(clippy::too_many_arguments)]
pub(crate) fn verify_kernel(
    py: Python<'_>,
    path: PathBuf,
    spec: String,
    config: Option<LaunchConfig>,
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
    let kernel_input = parse_kernel_input(py, path, kernel, config)?;
    let spec_input = parse_spec_input(spec, dims);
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

    match parse_solver_backend(py, backend, canonical_args, lean_args)? {
        SolverBackend::Canonical(canonical) => {
            verify_with_canonical(py, &kernel_input, &spec_input, &canonical)
        }
        SolverBackend::Lean(lean) => verify_with_lean(py, &kernel_input, &spec_input, &lean),
    }
}

fn verify_with_canonical(
    py: Python<'_>,
    kernel_input: &KernelInput,
    spec_input: &SpecInput,
    backend: &CanonicalBackend,
) -> PyResult<Py<KernelVerificationPy>> {
    let verification = py
        .detach(|| revolta_pipeline::verify_kernel_canonical(kernel_input, spec_input, backend))
        .map_err(to_py_error)?;
    KernelVerificationPy::from_canonical(py, verification)
}

fn verify_with_lean(
    py: Python<'_>,
    kernel_input: &KernelInput,
    spec_input: &SpecInput,
    backend: &LeanBackend,
) -> PyResult<Py<KernelVerificationPy>> {
    // Measure total runtime so LeanProof can compute pre-prover preparation time.
    let start_time = Instant::now();
    let verification = py
        .detach(|| revolta_pipeline::verify_kernel_lean(kernel_input, spec_input, backend))
        .map_err(to_py_error)?;
    KernelVerificationPy::from_lean(py, verification, start_time.elapsed())
}
