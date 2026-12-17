//! Generate Lean 4 proof obligations over the reals and optionally run a prover.

use std::fmt;
use std::path::{Path, PathBuf};

use revolta_common::logging::info;
use revolta_expr::SymbolicOutputs;
use revolta_expr::lower::Lowering;
use revolta_lean::{Claim, ClaudeCode, Domain, LeanProof, ToolServer, lean_project, to_lean};
use rug::Rational;

use super::{Backend, NotProved};
use crate::spec::Spec;

const DEFAULT_LEAN_NAMESPACE: &str = "RevoltaChallenge";

#[derive(Debug, Clone)]
pub struct LeanBackend {
    pub claim: Claim,
    pub domain: Domain,
    pub namespace: String,
    pub prover: Option<LeanProver>,
}

/// Settings for running Claude Code to prove generated Lean statements.
#[derive(Debug, Clone)]
pub struct LeanProver {
    /// Directory where `challenge.lean`, `proof.lean`, and transcripts are written.
    pub output_dir: PathBuf,

    /// Lake project directory with Mathlib already built.
    pub lean_project: PathBuf,

    pub agent: ClaudeCode,
    pub tool_server: ToolServer,
}

#[derive(Debug)]
pub struct LeanSolution {
    pub challenge: LeanChallenge,
    pub proof: Option<Box<LeanProof>>,
}

/// Generated Lean 4 module with one `Prop` per distinct output statement.
#[derive(Debug)]
pub struct LeanChallenge {
    pub lean_source: String,
    pub statement_count: usize,
}

impl LeanBackend {
    /// Create a Lean backend. Omit `tolerance` to check exact equality, and omit `input_bound`
    /// to quantify over all real numbers.
    pub fn new(
        tolerance: Option<&str>,
        input_bound: Option<&str>,
        prover: Option<LeanProver>,
    ) -> Result<LeanBackend, String> {
        let claim = match tolerance {
            None => Claim::Equal,
            Some(raw) => Claim::Within(parse_rational(raw, "tolerance", "1/1000")?),
        };
        let domain = match input_bound {
            None => Domain::AllReals,
            Some(raw) => Domain::InputsWithin(parse_rational(raw, "input bound", "88")?),
        };

        Ok(LeanBackend {
            claim,
            domain,
            namespace: DEFAULT_LEAN_NAMESPACE.to_string(),
            prover,
        })
    }
}

impl LeanProver {
    /// Create a prover, resolving `project` (or `$REVOLTA_LEAN_PROJECT`) before running kernels.
    pub fn new(
        output_dir: PathBuf,
        project: Option<&Path>,
        agent: ClaudeCode,
        tool_server: ToolServer,
    ) -> Result<LeanProver, revolta_lean::Error> {
        Ok(LeanProver {
            output_dir,
            lean_project: lean_project(project)?,
            agent,
            tool_server,
        })
    }
}

impl Backend for LeanBackend {
    type Solution = LeanSolution;

    // Keep exact constants so Lean proves claims about the kernel's actual arithmetic.
    const LOWERING: Lowering = Lowering::Exact;

    fn solve(&self, kernel: &mut SymbolicOutputs, spec: &Spec) -> Result<LeanSolution, NotProved> {
        let failed = |reason: String| NotProved::Failed { reason };

        let spec_outputs = spec
            .unfold(0, Self::LOWERING)
            .map_err(|err| failed(format!("building spec: {err}")))?;

        let generated_module = to_lean(
            kernel,
            &spec_outputs,
            spec.arrays(),
            &self.claim,
            &self.domain,
            &self.namespace,
        )
        .map_err(|err| failed(format!("no Lean statements: {err}")))?;
        drop(spec_outputs);

        let challenge = LeanChallenge {
            lean_source: generated_module.text,
            statement_count: generated_module.statements,
        };

        // An unproved agent run still returns Ok(LeanSolution); callers check `proof.check.proved`.
        let proof = match &self.prover {
            Some(prover) => Some(Box::new(
                run_lean_prover(&challenge, &self.claim, prover).map_err(failed)?,
            )),
            None => None,
        };

        Ok(LeanSolution { challenge, proof })
    }
}

impl fmt::Display for LeanSolution {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let statement_count = self.challenge.statement_count;

        match &self.proof {
            Some(proof) => write!(f, "{statement_count} Lean statement(s); {proof}"),
            None => write!(
                f,
                "{statement_count} Lean statement(s), not given to a prover"
            ),
        }
    }
}

fn parse_rational(raw_value: &str, label: &str, example: &str) -> Result<Rational, String> {
    raw_value
        .parse::<Rational>()
        .map_err(|_| format!("{label} `{raw_value}` is not a rational such as {example}"))
}

fn run_lean_prover(
    challenge: &LeanChallenge,
    claim: &Claim,
    prover: &LeanProver,
) -> Result<LeanProof, String> {
    let claim_description = match claim {
        Claim::Equal => "equal to".to_string(),
        Claim::Within(tolerance) => format!("within {tolerance} of"),
    };

    info!(
        "[lean] challenge generated: {} proof obligations, each output {claim_description} \
         the spec",
        challenge.statement_count
    );

    let proof = revolta_lean::prove(
        &challenge.lean_source,
        &prover.output_dir,
        Some(&prover.lean_project),
        &prover.agent,
        &prover.tool_server,
        &|_| {},
    )
    .map_err(|err| format!("Lean prover: {err}"))?;

    info!("[lean] {proof}");
    info!("[lean] tokens: {}", proof.agent.usage);
    Ok(proof)
}
