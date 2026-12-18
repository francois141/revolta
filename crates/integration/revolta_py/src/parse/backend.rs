//! Parse and validate solver backend options.

use std::path::PathBuf;

use pyo3::prelude::*;
use revolta_lean::{ClaudeCode, ToolServer};
use revolta_pipeline::{CanonicalBackend, LeanBackend, LeanProver};

use crate::error::to_revolta_error;

const LEAN_TOOL_SERVER_SCRIPT: &str = "import sys, revolta; revolta._serve_lean_tools(sys.argv[1])";

pub(crate) enum SolverBackend {
    Canonical(CanonicalBackend),
    Lean(Box<LeanBackend>),
}

pub(crate) struct CanonicalArgs {
    pub(crate) sample: u64,
    pub(crate) verify_numeric: bool,
    pub(crate) rewrites: bool,
}

pub(crate) struct LeanArgs {
    pub(crate) tolerance: Option<String>,
    pub(crate) input_bound: Option<String>,
    pub(crate) output_dir: Option<PathBuf>,
    pub(crate) lean_project: Option<PathBuf>,
    pub(crate) claude: Option<PathBuf>,
    pub(crate) model: String,
    pub(crate) effort: String,
    pub(crate) max_turns: u32,
}

pub(crate) fn parse_solver_backend(
    py: Python<'_>,
    backend_name: &str,
    canonical: CanonicalArgs,
    lean: LeanArgs,
) -> PyResult<SolverBackend> {
    let has_lean_options =
        lean.tolerance.is_some() || lean.input_bound.is_some() || lean.output_dir.is_some();
    let has_canonical_options =
        canonical.sample != 0 || canonical.verify_numeric || !canonical.rewrites;

    match backend_name {
        "canonical" if has_lean_options => Err(to_revolta_error(
            "tolerance, input_bound and output_dir need backend=\"lean\"",
        )),
        "lean" if has_canonical_options => Err(to_revolta_error(
            "sample, verify_numeric and rewrites need backend=\"canonical\"",
        )),
        "canonical" => {
            let solver = CanonicalBackend::default()
                .with_sample_limit((canonical.sample > 0).then_some(canonical.sample))
                .with_numeric_verification(canonical.verify_numeric)
                .with_activation_rewrites(canonical.rewrites);
            Ok(SolverBackend::Canonical(solver))
        }
        "lean" => build_lean_backend(py, lean).map(|solver| SolverBackend::Lean(Box::new(solver))),
        other => Err(to_revolta_error(format!(
            "backend `{other}` is not \"canonical\" or \"lean\""
        ))),
    }
}

// Configure the Lean backend and its optional Claude Code prover.
fn build_lean_backend(py: Python<'_>, args: LeanArgs) -> PyResult<LeanBackend> {
    let tolerance = args.tolerance.as_deref();
    let input_bound = args.input_bound.as_deref();

    let Some(output_dir) = args.output_dir else {
        return LeanBackend::new(tolerance, input_bound, None).map_err(to_revolta_error);
    };

    let tool_server = ToolServer {
        program: py.import("sys")?.getattr("executable")?.extract()?,
        args: vec!["-c".to_string(), LEAN_TOOL_SERVER_SCRIPT.to_string()],
    };
    let agent = ClaudeCode::new(
        args.claude.as_deref(),
        &args.model,
        &args.effort,
        args.max_turns,
    )
    .map_err(to_revolta_error)?;
    let prover = LeanProver::resolve_project_and_create_lean_prover(
        output_dir,
        args.lean_project.as_deref(),
        agent,
        tool_server,
    )
    .map_err(to_revolta_error)?;

    LeanBackend::new(tolerance, input_bound, Some(prover)).map_err(to_revolta_error)
}
