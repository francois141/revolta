//! Python result classes for Lean proof checking and proving.

use std::collections::BTreeMap;
use std::path::PathBuf;
use std::time::Duration;

use pyo3::prelude::*;
use revolta_lean::{LeanCheck, LeanProof, Usage};

/// Verdict from checking an existing proof file against its generated Lean obligations.
#[pyclass(name = "LeanCheck", get_all)]
pub(crate) struct LeanCheckPy {
    pub(crate) proved: bool,
    pub(crate) statements: usize,
    pub(crate) proved_statements: usize,
    pub(crate) report: String,
}

impl From<LeanCheck> for LeanCheckPy {
    fn from(check: LeanCheck) -> Self {
        Self {
            proved: check.proved,
            statements: check.statements,
            proved_statements: check.proved_statements,
            report: check.report,
        }
    }
}

/// Outcome of an agent Lean-proving run, including the final proof check and run stats.
#[pyclass(name = "LeanProof", get_all)]
pub(crate) struct LeanProofPy {
    pub(crate) proved: bool,
    pub(crate) statements: usize,
    pub(crate) proved_statements: usize,
    pub(crate) challenge: PathBuf,
    pub(crate) proof: PathBuf,
    pub(crate) report: String,
    pub(crate) summary: String,
    pub(crate) turns: u64,
    pub(crate) duration_seconds: f64,
    pub(crate) preparation_seconds: f64,
    pub(crate) check_seconds: Vec<f64>,
    pub(crate) checking_seconds: f64,
    pub(crate) final_check_seconds: f64,
    pub(crate) cost_usd: Option<f64>,
    pub(crate) usage: BTreeMap<String, u64>,
    pub(crate) transcript: PathBuf,
}

impl LeanProofPy {
    pub(crate) fn from_proof(lean_proof: LeanProof, total_elapsed: Duration) -> Self {
        let preparation_time =
            total_elapsed.saturating_sub(lean_proof.duration + lean_proof.final_check);
        let agent = lean_proof.agent;
        let check = lean_proof.check;
        let checking_seconds = agent.checking().as_secs_f64();
        let check_seconds = agent
            .checks
            .iter()
            .map(|span| (span.end - span.start).as_secs_f64())
            .collect();

        Self {
            proved: check.proved,
            statements: check.statements,
            proved_statements: check.proved_statements,
            challenge: lean_proof.challenge,
            proof: lean_proof.proof,
            report: check.report,
            summary: agent.summary,
            turns: agent.turns,
            duration_seconds: lean_proof.duration.as_secs_f64(),
            preparation_seconds: preparation_time.as_secs_f64(),
            check_seconds,
            checking_seconds,
            final_check_seconds: lean_proof.final_check.as_secs_f64(),
            cost_usd: agent.cost_usd,
            usage: token_usage_map(&agent.usage),
            transcript: lean_proof.transcript,
        }
    }
}

fn token_usage_map(usage: &Usage) -> BTreeMap<String, u64> {
    BTreeMap::from([
        ("input_tokens".to_string(), usage.input_tokens),
        ("output_tokens".to_string(), usage.output_tokens),
        (
            "cache_creation_input_tokens".to_string(),
            usage.cache_creation_input_tokens,
        ),
        (
            "cache_read_input_tokens".to_string(),
            usage.cache_read_input_tokens,
        ),
    ])
}
