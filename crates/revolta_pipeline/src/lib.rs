//! The verification pipeline. `verify` holds its two entry points, which call the other
//! modules in the order a kernel flows through them:
//!
//! ```text
//! input     the kernel file, its launch file and the spec, loaded
//! frontend  the kernel executed by its ISA's interpreter (PTX, AMD, NKI): outputs, event graph
//! verify    the ten graph checks on that graph, the outputs lowered: `verify_race` ends here,
//!           with `Err(GraphCheck)` unless every check passes
//! spec      the spec at concrete dims
//! backend   the outputs against the spec (the canonical check, or Lean statements, proved
//!           when given a prover): `verify_kernel` ends here, with `Err(Equivalence)` unless
//!           the backend solves
//! ```
//!
//! `error` is what stops them, `render` the text a wrapper shows of their results.

mod backend;
mod error;
mod frontend;
mod input;
mod render;
mod spec;
mod verify;

pub use verify::{
    AnalyzedKernel, KernelRun, KernelVerification, StageTimes, verify_kernel, verify_race,
};

pub use input::{KernelInput, LaunchSource, SpecInput, SpecSource};

pub use frontend::{FrontendError, Isa};

pub use spec::{InvalidSpec, Spec};

pub use backend::{
    Backend, CanonicalBackend, CanonicalSolution, DEFAULT_LEAN_NAMESPACE, Element,
    EquivalenceVerdict, Equivalent, LeanBackend, LeanChallenge, LeanProver, LeanSolution,
    NotProved, SpecCheckTimes, check_equivalence,
};

pub use error::{Located, PipelineError, SourcePosition};

pub use render::{
    CanonicalReport, DEFAULT_OUTPUTS_SHOWN, GraphRendering, ListedChecks, OutputsRendering,
};
