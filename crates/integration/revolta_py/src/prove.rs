//! The Lean prover's attempt (`verify_kernel(backend="lean", output_dir=...)`'s `proof`),
//! `revolta.check_lean_proof`, the check that accepts a proof (`revolta_lean`), and the tools
//! the proving agent calls.

use std::collections::BTreeMap;
use std::path::PathBuf;
use std::time::Duration;

use pyo3::prelude::*;
use revolta_lean::{LeanCheck, LeanProof, Usage};

use crate::error::other_error_to_py;

/// Revolta's verdict on a `proof.lean`; `report` is the text the proving agent reads.
#[pyclass(name = "LeanCheck")]
pub struct LeanCheckPy {
    #[pyo3(get)]
    pub proved: bool,
    #[pyo3(get)]
    pub statements: usize,
    #[pyo3(get)]
    pub proved_statements: usize,
    #[pyo3(get)]
    pub report: String,
}

impl From<LeanCheck> for LeanCheckPy {
    fn from(check: LeanCheck) -> LeanCheckPy {
        LeanCheckPy {
            proved: check.proved,
            statements: check.statements,
            proved_statements: check.proved_statements,
            report: check.report,
        }
    }
}

/// The prover's attempt; `proved` only when the final check accepted `proof`.
/// `cost_usd` is Claude Code's own estimate of the run at API prices (on a subscription nothing
/// is billed per token).
#[pyclass(name = "LeanProof")]
pub struct LeanProofPy {
    #[pyo3(get)]
    pub proved: bool,
    #[pyo3(get)]
    pub statements: usize,
    #[pyo3(get)]
    pub proved_statements: usize,
    #[pyo3(get)]
    pub challenge: PathBuf,
    #[pyo3(get)]
    pub proof: PathBuf,
    #[pyo3(get)]
    pub report: String,
    #[pyo3(get)]
    pub summary: String,
    #[pyo3(get)]
    pub turns: u64,
    #[pyo3(get)]
    pub duration_seconds: f64,
    /// Running the kernel, stating the claim and compiling `challenge.lean`, before the agent.
    #[pyo3(get)]
    pub preparation_seconds: f64,
    /// Each of the agent's `check_proof` calls, start to result.
    #[pyo3(get)]
    pub check_seconds: Vec<f64>,
    /// The time some `check_proof` call was running (overlapping calls count once).
    #[pyo3(get)]
    pub checking_seconds: f64,
    /// The final check after the session, which reruns the agent's last `check_proof`.
    #[pyo3(get)]
    pub final_check_seconds: f64,
    #[pyo3(get)]
    pub cost_usd: Option<f64>,
    /// Tokens: `input_tokens`, `output_tokens`, `cache_creation_input_tokens`,
    /// `cache_read_input_tokens`.
    #[pyo3(get)]
    pub usage: BTreeMap<String, u64>,
    #[pyo3(get)]
    pub transcript: PathBuf,
}

impl LeanProofPy {
    /// `proof`, made `elapsed` into the call that ran the kernel and proved its statements.
    pub(crate) fn of(proof: LeanProof, elapsed: Duration) -> LeanProofPy {
        let preparation = elapsed.saturating_sub(proof.duration + proof.final_check);
        let check_seconds = proof
            .agent
            .checks
            .iter()
            .map(|span| (span.end - span.start).as_secs_f64())
            .collect();

        LeanProofPy {
            proved: proof.check.proved,
            statements: proof.check.statements,
            proved_statements: proof.check.proved_statements,
            challenge: proof.challenge,
            proof: proof.proof,
            report: proof.check.report,
            summary: proof.agent.summary.clone(),
            turns: proof.agent.turns,
            duration_seconds: proof.duration.as_secs_f64(),
            preparation_seconds: preparation.as_secs_f64(),
            check_seconds,
            checking_seconds: proof.agent.checking().as_secs_f64(),
            final_check_seconds: proof.final_check.as_secs_f64(),
            cost_usd: proof.agent.cost_usd,
            usage: usage_dict(proof.agent.usage),
            transcript: proof.transcript,
        }
    }
}

fn usage_dict(usage: Usage) -> BTreeMap<String, u64> {
    [
        ("input_tokens", usage.input_tokens),
        ("output_tokens", usage.output_tokens),
        (
            "cache_creation_input_tokens",
            usage.cache_creation_input_tokens,
        ),
        ("cache_read_input_tokens", usage.cache_read_input_tokens),
    ]
    .into_iter()
    .map(|(key, tokens)| (key.to_string(), tokens))
    .collect()
}

/// Check `directory`'s `proof.lean` against its `challenge.lean`, as the Lean prover does.
#[pyfunction]
#[pyo3(signature = (directory, lean_project=None))]
pub fn check_lean_proof(
    py: Python<'_>,
    directory: PathBuf,
    lean_project: Option<PathBuf>,
) -> PyResult<LeanCheckPy> {
    py.detach(|| revolta_lean::check_lean_proof(&directory, lean_project.as_deref()))
        .map(LeanCheckPy::from)
        .map_err(other_error_to_py)
}

/// Serve the proving tools on standard input and output for the Lean prover's Claude Code agent.
#[pyfunction(name = "_serve_lean_tools")]
pub fn serve_lean_tools(py: Python<'_>, config: PathBuf) -> PyResult<()> {
    py.detach(|| revolta_lean::serve_stdio(&config))
        .map_err(other_error_to_py)
}
