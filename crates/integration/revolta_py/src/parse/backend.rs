//! Parse and validate solver backend options.

use std::path::PathBuf;

use pyo3::prelude::*;
use revolta_lean::{ClaudeCode, ToolServer};
use revolta_pipeline::{CanonicalBackend, LeanBackend, LeanProver};

use crate::error::revolta_error;

const SERVE_TOOLS_SNIPPET: &str = "import sys, revolta; revolta._serve_lean_tools(sys.argv[1])";

pub(crate) enum BackendConfig {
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

pub(crate) fn parse_backend(
    py: Python<'_>,
    backend: &str,
    canonical: CanonicalArgs,
    lean: LeanArgs,
) -> PyResult<BackendConfig> {
    let has_lean_opts =
        lean.tolerance.is_some() || lean.input_bound.is_some() || lean.output_dir.is_some();
    let has_canonical_opts =
        canonical.sample != 0 || canonical.verify_numeric || !canonical.rewrites;

    match backend {
        "canonical" if has_lean_opts => Err(revolta_error(
            "tolerance, input_bound and output_dir need backend=\"lean\"",
        )),
        "lean" if has_canonical_opts => Err(revolta_error(
            "sample, verify_numeric and rewrites need backend=\"canonical\"",
        )),
        "canonical" => {
            let backend = CanonicalBackend::new(
                canonical.sample,
                canonical.verify_numeric,
                canonical.rewrites,
            );
            Ok(BackendConfig::Canonical(backend))
        }
        "lean" => build_lean_backend(py, lean).map(|b| BackendConfig::Lean(Box::new(b))),
        other => Err(revolta_error(format!(
            "backend `{other}` is not \"canonical\" or \"lean\""
        ))),
    }
}

// Configure the Lean backend and its optional Claude Code prover.
fn build_lean_backend(py: Python<'_>, args: LeanArgs) -> PyResult<LeanBackend> {
    let tolerance = args.tolerance.as_deref();
    let input_bound = args.input_bound.as_deref();

    let Some(directory) = args.output_dir else {
        return LeanBackend::new(tolerance, input_bound, None).map_err(revolta_error);
    };

    let server = ToolServer {
        program: py.import("sys")?.getattr("executable")?.extract()?,
        args: vec!["-c".to_string(), SERVE_TOOLS_SNIPPET.to_string()],
    };
    let agent = ClaudeCode::new(
        args.claude.as_deref(),
        &args.model,
        &args.effort,
        args.max_turns,
    )
    .map_err(revolta_error)?;
    let prover = LeanProver::new(directory, args.lean_project.as_deref(), agent, server)
        .map_err(revolta_error)?;

    LeanBackend::new(tolerance, input_bound, Some(prover)).map_err(revolta_error)
}
