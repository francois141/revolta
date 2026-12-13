//! `revolta.verify_race` and `revolta.verify_kernel`: the pipeline's two entry points over a
//! kernel file of any ISA (its extension names it). A verified kernel is returned; a graph
//! check failure raises `GraphCheckError`, outputs not proved equal `EquivalenceError`, and a
//! kernel, launch or spec that cannot be read or run `RevoltaError`.

use std::collections::HashMap;
use std::path::PathBuf;
use std::time::{Duration, Instant};

use pyo3::prelude::*;
use pyo3::types::PyDict;
use revolta_equivalence::check::{EquivCheckReport, EquivOutcome};
use revolta_expr::SymbolicOutputs;
use revolta_lean::{ClaudeCode, ToolServer};
use revolta_pipeline::{
    AnalyzedKernel, Backend, CanonicalBackend, DEFAULT_OUTPUTS_SHOWN, KernelInput,
    KernelVerification, LeanBackend, LeanProver, LeanSolution, ListedChecks, OutputsRendering,
    SpecInput, SpecSource,
};

use crate::config::launch_source;
use crate::error::{RevoltaError, other_error_to_py, pipeline_error};
use crate::logging::StderrEcho;
use crate::prove::LeanProofPy;

/// The Python that serves the proving tools to Claude Code, given a workspace file.
const SERVE_TOOLS: &str = "import sys, revolta; revolta._serve_lean_tools(sys.argv[1])";

/// A kernel every graph check passed on: its ISA and its outputs.
#[pyclass(name = "RaceVerification", subclass)]
pub struct RaceVerificationPy {
    /// The interpreter the file's extension chose: `"NVIDIA PTX"`, `"AMD gfx950"` or
    /// `"AWS Trainium NKI"`.
    #[pyo3(get)]
    pub isa: String,
    /// The graph checks' verdict: `"PASS"`, `"FAIL"` or `"UNKNOWN"`.
    #[pyo3(get)]
    pub race_verdict: String,
    /// The run's written outputs, or why it has none, rendered only when read: printing a large
    /// kernel's expression trees can take far longer than solving them.
    written: Result<SymbolicOutputs, String>,
    /// The graph checks as `revolta_pipeline` renders them.
    graph: String,
}

#[pymethods]
impl RaceVerificationPy {
    /// `[(array_name, [(index, pretty_printed_expr), ...]), ...]`; empty when the run wrote none.
    #[getter]
    fn outputs(&self) -> Vec<(String, Vec<(u64, String)>)> {
        let Ok(written) = &self.written else {
            return Vec::new();
        };

        let rendered = |elements: &[(u64, _)]| {
            let element = |&(index, expr)| (index, written.arena.display_expr(expr));
            elements.iter().map(element).collect()
        };

        let array = |(name, elements): &(String, Vec<_>)| (name.clone(), rendered(elements));
        written.outputs.iter().map(array).collect()
    }

    /// `[(array_name, [index, ...]), ...]`: the written elements without their expressions.
    #[getter]
    fn output_indices(&self) -> Vec<(String, Vec<u64>)> {
        let Ok(written) = &self.written else {
            return Vec::new();
        };

        let indices = |elements: &[(u64, _)]| elements.iter().map(|&(index, _)| index).collect();
        let array = |(name, elements): &(String, Vec<_>)| (name.clone(), indices(elements));
        written.outputs.iter().map(array).collect()
    }

    /// The kernel's ISA and graph verdict as indented JSON.
    fn __str__(&self, py: Python<'_>) -> PyResult<String> {
        let summary = PyDict::new(py);
        summary.set_item("isa", &self.isa)?;
        summary.set_item("race_verdict", &self.race_verdict)?;

        pretty_json(&summary)
    }

    /// The kernel's outputs and graph checks, as `revolta verify-race` prints them.
    #[getter]
    fn report(&self) -> String {
        self.text()
    }
}

impl RaceVerificationPy {
    fn of(kernel: AnalyzedKernel) -> Self {
        RaceVerificationPy {
            isa: kernel.isa.to_string(),
            race_verdict: kernel.run.report.verdict_overall().name().to_string(),
            graph: kernel.graph(ListedChecks::Every).to_string(),
            written: kernel.run.outputs,
        }
    }

    fn text(&self) -> String {
        let outputs = OutputsRendering::new(&self.written, DEFAULT_OUTPUTS_SHOWN);

        format!("{} kernel\n{outputs}\n{}", self.isa, self.graph)
    }
}

/// A kernel every graph check passed on, and the backend's solution against the spec.
#[pyclass(name = "KernelVerification", extends = RaceVerificationPy)]
pub struct KernelVerificationPy {
    /// `"canonical"` or `"lean"`.
    #[pyo3(get)]
    pub backend: String,
    /// The canonical comparison's verdict, or Lean's proof status (`"NOT_CHECKED"`
    /// when only proof obligations were extracted).
    #[pyo3(get)]
    pub spec_verdict: String,
    /// The Lean backend's module of proof obligations.
    #[pyo3(get)]
    pub lean: Option<String>,
    #[pyo3(get)]
    pub statements: Option<usize>,
    /// The prover's attempt at `lean`, given an `output_dir`.
    #[pyo3(get)]
    pub proof: Option<Py<LeanProofPy>>,
    /// The backend's solution as `revolta_pipeline` renders it.
    solution: String,
}

#[pymethods]
impl KernelVerificationPy {
    /// The kernel's verdicts and, for Lean, its proof status as indented JSON.
    fn __str__(slf: PyRef<'_, Self>) -> PyResult<String> {
        let summary = PyDict::new(slf.py());
        summary.set_item("isa", &slf.as_super().isa)?;
        summary.set_item("backend", &slf.backend)?;
        summary.set_item("race_verdict", &slf.as_super().race_verdict)?;
        summary.set_item("spec_verdict", &slf.spec_verdict)?;

        if let Some(statements) = slf.statements {
            summary.set_item("statements", statements)?;
        }

        if let Some(proof) = &slf.proof {
            let proof = proof.borrow(slf.py());
            summary.set_item("proved", proof.proved)?;
            summary.set_item("proved_statements", proof.proved_statements)?;
            summary.set_item("proof", proof.proof.display().to_string())?;
        }

        pretty_json(&summary)
    }

    /// The kernel's outputs, graph checks and the backend's solution.
    #[getter]
    fn report(slf: PyRef<'_, Self>) -> String {
        format!("{}\n{}", slf.as_super().text(), slf.solution)
    }
}

fn pretty_json(summary: &Bound<'_, PyDict>) -> PyResult<String> {
    let kwargs = PyDict::new(summary.py());
    kwargs.set_item("indent", 2)?;

    summary
        .py()
        .import("json")?
        .call_method("dumps", (summary,), Some(&kwargs))?
        .extract()
}

/// Run the kernel in `path` (`.ptx`, `.s` or `.py`) under `config`, a launch file's path or a
/// `dict` of its keys (none for an NKI kernel stating its shapes), and check its event graph;
/// raises `GraphCheckError` unless every check passes.
#[pyfunction]
#[pyo3(signature = (path, config=None, *, kernel=None))]
pub fn verify_race(
    py: Python<'_>,
    path: PathBuf,
    config: Option<&Bound<'_, PyAny>>,
    kernel: Option<String>,
) -> PyResult<RaceVerificationPy> {
    let input = KernelInput {
        path,
        kernel,
        launch: launch_source(py, config)?,
    };

    let kernel = py
        .detach(|| revolta_pipeline::verify_race(&input))
        .map_err(pipeline_error)?;

    Ok(RaceVerificationPy::of(kernel))
}

/// `verify_race`, then the outputs against `spec` (file path or text) at `dims` by `backend`; raises
/// `EquivalenceError` unless the backend solves them.
///
/// `"canonical"` decides each element (`sample` elements per array, 0 for all; `verify_numeric`
/// confirms each verdict with the f64 oracle; `rewrites` the activation rewrites). `"lean"`
/// states each element as a Lean proposition, within the rational `tolerance` (else of
/// equality) for inputs within `input_bound`; given an `output_dir`, a Claude Code agent
/// (`model`, `effort`, `max_turns`, `claude=`, else `$REVOLTA_CLAUDE`, `PATH`, then
/// `$CLAUDE_CODE_EXECPATH`) proves them there against `lean_project` (else
/// `$REVOLTA_LEAN_PROJECT`), a Lake project with Mathlib built; `proof.proved` is Revolta's
/// final check, never the agent's. `verbose` echoes Revolta's log to `sys.stderr`.
#[pyfunction]
#[pyo3(signature = (
    path, spec, config=None, *, kernel=None, dims=None, backend="canonical", sample=0,
    verify_numeric=false, rewrites=true, tolerance=None, input_bound=None, output_dir=None,
    lean_project=None, model=revolta_lean::DEFAULT_MODEL, effort="high", max_turns=60,
    claude=None, verbose=false
))]
#[allow(clippy::too_many_arguments)]
pub fn verify_kernel(
    py: Python<'_>,
    path: PathBuf,
    spec: String,
    config: Option<&Bound<'_, PyAny>>,
    kernel: Option<String>,
    dims: Option<HashMap<String, u64>>,
    backend: &str,
    sample: u64,
    verify_numeric: bool,
    rewrites: bool,
    tolerance: Option<&str>,
    input_bound: Option<&str>,
    output_dir: Option<PathBuf>,
    lean_project: Option<PathBuf>,
    model: &str,
    effort: &str,
    max_turns: u32,
    claude: Option<PathBuf>,
    verbose: bool,
) -> PyResult<Py<KernelVerificationPy>> {
    let started = Instant::now();
    let _echo = verbose.then(|| StderrEcho::since(started));

    let input = KernelInput {
        path,
        kernel,
        launch: launch_source(py, config)?,
    };
    let spec = SpecInput {
        source: SpecSource::PathOrText(spec),
        dims: dims.unwrap_or_default(),
    };

    let lean_options = tolerance.is_some() || input_bound.is_some() || output_dir.is_some();
    let canonical_options = sample != 0 || verify_numeric || !rewrites;

    match backend {
        "canonical" if lean_options => Err(RevoltaError::new_err(
            "tolerance, input_bound and output_dir need backend=\"lean\"",
        )),
        "lean" if canonical_options => Err(RevoltaError::new_err(
            "sample, verify_numeric and rewrites need backend=\"canonical\"",
        )),
        "canonical" => {
            let canonical = CanonicalBackend::new(sample, verify_numeric, rewrites);

            let verified = verified(py, &input, &spec, &canonical)?;
            let result = KernelVerificationPy {
                backend: backend.to_string(),
                spec_verdict: canonical_verdict(&verified.solution.report).to_string(),
                lean: None,
                statements: None,
                proof: None,
                solution: verified.report().to_string(),
            };

            Py::new(py, (result, RaceVerificationPy::of(verified.kernel)))
        }
        "lean" => {
            let prover = |directory| {
                let agent = ClaudeCode::new(claude.as_deref(), model, effort, max_turns);
                let server = tool_server(py)?;

                agent
                    .and_then(|agent| {
                        LeanProver::new(directory, lean_project.as_deref(), agent, server)
                    })
                    .map_err(other_error_to_py)
            };
            let prover = output_dir.map(prover).transpose()?;

            let backend =
                LeanBackend::new(tolerance, input_bound, prover).map_err(RevoltaError::new_err)?;
            let verified = verified(py, &input, &spec, &backend)?;

            let base = RaceVerificationPy::of(verified.kernel);
            let result = lean_verification(py, verified.solution, started.elapsed())?;

            Py::new(py, (result, base))
        }
        other => Err(RevoltaError::new_err(format!(
            "backend `{other}` is not \"canonical\" or \"lean\""
        ))),
    }
}

fn canonical_verdict(report: &EquivCheckReport) -> &'static str {
    match &report.outcome {
        EquivOutcome::Equivalent if report.elements_checked == report.elements_total => {
            "EQUIVALENT"
        }
        EquivOutcome::Equivalent => "SAMPLED_EQUIVALENT",
        EquivOutcome::NotEquivalent { .. } => "UNPROVEN",
    }
}

/// `revolta_pipeline::verify_kernel` with the GIL released, so the Rust logs forwarded to
/// Python's `logging` reach it meanwhile.
fn verified<B: Backend + Sync>(
    py: Python<'_>,
    input: &KernelInput,
    spec: &SpecInput,
    backend: &B,
) -> PyResult<KernelVerification<B::Solution>>
where
    B::Solution: Send,
{
    py.detach(|| revolta_pipeline::verify_kernel(input, spec, backend))
        .map_err(pipeline_error)
}

/// This interpreter serving the proving tools: a Python extension cannot exec itself.
fn tool_server(py: Python<'_>) -> PyResult<ToolServer> {
    Ok(ToolServer {
        program: py.import("sys")?.getattr("executable")?.extract()?,
        args: vec!["-c".to_string(), SERVE_TOOLS.to_string()],
    })
}

/// `solution`, `elapsed` into the call that ran the kernel and proved its statements.
fn lean_verification(
    py: Python<'_>,
    solution: LeanSolution,
    elapsed: Duration,
) -> PyResult<KernelVerificationPy> {
    let rendered = solution.to_string();
    let spec_verdict = match &solution.proof {
        Some(proof) if proof.check.proved => "PROVED",
        Some(_) => "UNPROVEN",
        None => "NOT_CHECKED",
    };

    let proof = solution
        .proof
        .map(|proof| Py::new(py, LeanProofPy::of(*proof, elapsed)))
        .transpose()?;

    Ok(KernelVerificationPy {
        backend: "lean".to_string(),
        spec_verdict: spec_verdict.to_string(),
        lean: Some(solution.challenge.module),
        statements: Some(solution.challenge.statements),
        proof,
        solution: rendered,
    })
}
