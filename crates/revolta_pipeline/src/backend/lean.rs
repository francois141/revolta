//! Generate Lean 4 proof obligations over the reals and optionally run a prover.

use std::path::{Path, PathBuf};

use revolta_common::logging::info;
use revolta_expr::SymbolicOutputs;
use revolta_expr::lower::Lowering;
use revolta_lean::{
    Claim, ClaudeCode, Domain, LeanError, LeanModule, LeanProof, ToolServer, lean_project, to_lean,
};
use revolta_spec::SpecError;
use rug::Rational;

use super::Backend;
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
pub enum LeanSolution {
    AwaitingProof {
        module: LeanModule,
    },
    Proved {
        module: LeanModule,
        proof: Box<LeanProof>,
    },
}

pub(crate) enum LeanSolveError {
    Spec(SpecError),
    Extract(LeanError),
    Prove(revolta_lean::Error),
    Unproved {
        module: LeanModule,
        proof: Box<LeanProof>,
    },
}

impl LeanSolution {
    pub fn module(&self) -> &LeanModule {
        match self {
            Self::AwaitingProof { module } | Self::Proved { module, .. } => module,
        }
    }
}

impl LeanBackend {
    /// Omit `tolerance` to check exact equality, and omit `input_bound` to quantify over all reals.
    pub fn new(
        tolerance: Option<&str>,
        input_bound: Option<&str>,
        prover: Option<LeanProver>,
    ) -> Result<Self, String> {
        let claim = match tolerance {
            None => Claim::Equal,
            Some(raw) => Claim::Within(parse_nonnegative_rational(raw, "tolerance", "1/1000")?),
        };
        let domain = match input_bound {
            None => Domain::AllReals,
            Some(raw) => {
                Domain::InputsWithin(parse_nonnegative_rational(raw, "input bound", "88")?)
            }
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
    pub fn new(
        output_dir: PathBuf,
        project: Option<&Path>,
        agent: ClaudeCode,
        tool_server: ToolServer,
    ) -> Result<Self, revolta_lean::Error> {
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
    type Error = LeanSolveError;

    // Keep exact constants so Lean proves claims about the kernel's actual arithmetic.
    const LOWERING: Lowering = Lowering::Exact;

    fn solve(
        &self,
        kernel: &mut SymbolicOutputs,
        spec: &Spec,
    ) -> Result<LeanSolution, LeanSolveError> {
        let spec_outputs = spec
            .unfold(0, Self::LOWERING)
            .map_err(LeanSolveError::Spec)?;

        let module = to_lean(
            kernel,
            &spec_outputs,
            &spec.arrays,
            &self.claim,
            &self.domain,
            &self.namespace,
        )
        .map_err(LeanSolveError::Extract)?;
        drop(spec_outputs);

        let Some(prover) = &self.prover else {
            return Ok(LeanSolution::AwaitingProof { module });
        };

        let proof = Box::new(run_lean_prover(&module, &self.claim, prover)?);
        if proof.check.proved {
            Ok(LeanSolution::Proved { module, proof })
        } else {
            Err(LeanSolveError::Unproved { module, proof })
        }
    }
}

fn parse_nonnegative_rational(
    raw_value: &str,
    label: &str,
    example: &str,
) -> Result<Rational, String> {
    let value = raw_value
        .parse::<Rational>()
        .map_err(|_| format!("{label} `{raw_value}` is not a rational such as {example}"))?;
    if value < 0 {
        return Err(format!("{label} must be nonnegative"));
    }
    Ok(value)
}

fn run_lean_prover(
    module: &LeanModule,
    claim: &Claim,
    prover: &LeanProver,
) -> Result<LeanProof, LeanSolveError> {
    let claim_description = match claim {
        Claim::Equal => "equal to".to_string(),
        Claim::Within(tolerance) => format!("within {tolerance} of"),
    };

    info!(
        "[lean] challenge generated: {} proof obligations, each output {claim_description} \
         the spec",
        module.statements
    );

    let proof = revolta_lean::prove(
        &module.text,
        &prover.output_dir,
        Some(&prover.lean_project),
        &prover.agent,
        &prover.tool_server,
        &|_| {},
    )
    .map_err(LeanSolveError::Prove)?;

    info!("[lean] {proof}");
    info!("[lean] tokens: {}", proof.agent.usage);
    Ok(proof)
}
