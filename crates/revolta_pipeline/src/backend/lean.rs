//! Lean: `revolta_lean` states each element of the kernel against the spec's over the reals,
//! and a prover, when the backend has one, attempts the statements.

use std::path::{Path, PathBuf};

use revolta_common::logging::info;
use revolta_expr::SymbolicOutputs;
use revolta_expr::lower::Lowering;
use revolta_lean::{Claim, ClaudeCode, Domain, LeanProof, ToolServer, lean_project, to_lean};
use rug::Rational;

use super::{Backend, NotProved};
use crate::spec::Spec;

/// The namespace of the Lean module the Lean backend writes, unless the caller names one.
pub const DEFAULT_LEAN_NAMESPACE: &str = "RevoltaChallenge";

/// Lean statements of `claim` over `domain`, one per element, proved when given a `prover`.
#[derive(Debug, Clone)]
pub struct LeanBackend {
    pub claim: Claim,
    pub domain: Domain,
    pub namespace: String,
    pub prover: Option<LeanProver>,
}

/// A Claude Code agent proving the statements, with Revolta's final check as the verdict.
#[derive(Debug, Clone)]
pub struct LeanProver {
    /// Where `challenge.lean`, `proof.lean` and the agent's transcript go.
    pub directory: PathBuf,

    /// A Lake project with Mathlib built.
    pub project: PathBuf,

    pub agent: ClaudeCode,

    /// The command serving the proving tools to the agent.
    pub server: ToolServer,
}

/// The Lean backend's statements of a kernel's outputs against the spec, and the prover's
/// attempt at them when it has one.
#[derive(Debug)]
pub struct LeanSolution {
    pub challenge: LeanChallenge,
    pub proof: Option<Box<LeanProof>>,
}

/// A Lean 4 module of one `Prop` per distinct output-element statement.
#[derive(Debug)]
pub struct LeanChallenge {
    pub module: String,
    pub statements: usize,
}

impl LeanBackend {
    /// Statements within the rational `tolerance` (`1/1000`; else of equality) for the inputs
    /// within the rational `input_bound` (`88`; else every real), proved by `prover` if given.
    pub fn new(
        tolerance: Option<&str>,
        input_bound: Option<&str>,
        prover: Option<LeanProver>,
    ) -> Result<LeanBackend, String> {
        Ok(LeanBackend {
            claim: claim(tolerance)?,
            domain: domain(input_bound)?,
            namespace: DEFAULT_LEAN_NAMESPACE.to_string(),
            prover,
        })
    }
}

impl LeanProver {
    /// `agent` proving into `directory` against `project`, else `$REVOLTA_LEAN_PROJECT`, its
    /// tools served by `server`. The project is resolved now, before any kernel runs.
    pub fn new(
        directory: PathBuf,
        project: Option<&Path>,
        agent: ClaudeCode,
        server: ToolServer,
    ) -> Result<LeanProver, revolta_lean::Error> {
        Ok(LeanProver {
            directory,
            project: lean_project(project)?,
            agent,
            server,
        })
    }
}

impl Backend for LeanBackend {
    type Solution = LeanSolution;

    /// A Lean claim is about the kernel's own arithmetic: no constant is read as another.
    const LOWERING: Lowering = Lowering::Exact;

    /// A prover's attempt is a solution whether or not it proved the statements: its verdict is
    /// `proof.check.proved`.
    fn solve(&self, kernel: &mut SymbolicOutputs, spec: &Spec) -> Result<LeanSolution, NotProved> {
        let failed = |reason: String| NotProved::Failed { reason };

        let baseline = spec
            .unfold(0, Self::LOWERING)
            .map_err(|e| failed(format!("building spec: {e}")))?;

        let module = to_lean(
            kernel,
            &baseline,
            spec.arrays(),
            &self.claim,
            &self.domain,
            &self.namespace,
        )
        .map_err(|e| failed(format!("no Lean statements: {e}")))?;
        drop(baseline);

        let challenge = LeanChallenge {
            module: module.text,
            statements: module.statements,
        };

        let proof = match &self.prover {
            Some(prover) => Some(Box::new(
                prove(&challenge, &self.claim, prover).map_err(failed)?,
            )),
            None => None,
        };

        Ok(LeanSolution { challenge, proof })
    }
}

/// `Domain::InputsWithin` the rational `bound` (`88`), or `Domain::AllReals` without one.
fn domain(bound: Option<&str>) -> Result<Domain, String> {
    match bound {
        None => Ok(Domain::AllReals),
        Some(text) => text
            .parse::<Rational>()
            .map(Domain::InputsWithin)
            .map_err(|_| format!("input bound `{text}` is not a rational such as 88")),
    }
}

/// `Claim::Within` the rational `tolerance` (`1/1000`), or `Claim::Equal` without one.
fn claim(tolerance: Option<&str>) -> Result<Claim, String> {
    match tolerance {
        None => Ok(Claim::Equal),
        Some(text) => text
            .parse::<Rational>()
            .map(Claim::Within)
            .map_err(|_| format!("tolerance `{text}` is not a rational such as 1/1000")),
    }
}

/// `prover`'s attempt at `challenge`, a module stating `claim` of each output.
fn prove(
    challenge: &LeanChallenge,
    claim: &Claim,
    prover: &LeanProver,
) -> Result<LeanProof, String> {
    let claimed = match claim {
        Claim::Equal => "equal to".to_string(),
        Claim::Within(tolerance) => format!("within {tolerance} of"),
    };

    info!(
        "[lean] challenge generated: {} proof obligations, each output {claimed} the spec",
        challenge.statements
    );

    // `prove` logs each step itself.
    let proof = revolta_lean::prove(
        &challenge.module,
        &prover.directory,
        Some(&prover.project),
        &prover.agent,
        &prover.server,
        &|_| {},
    )
    .map_err(|e| format!("Lean prover: {e}"))?;

    info!("[lean] {proof}");
    info!("[lean] tokens: {}", proof.agent.usage);
    Ok(proof)
}
