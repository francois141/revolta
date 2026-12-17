//! Kernel verification pipeline. `verify` holds the two entry points (`verify_race` and
//! `verify_kernel`), which run kernels through these modules:
//!
//! ```text
//! input     load kernel, launch config, and spec sources
//! spec      parse and instantiate the spec at concrete dims
//! frontend  run the ISA interpreter (PTX, AMD, NKI) to get outputs and an event graph
//! verify    run graph checks and lower outputs (`verify_race` ends here)
//! backend   verify outputs via canonicalization or Lean (`verify_kernel` ends here)
//! ```
//!
//! `result` holds the return types, `error` holds failure types, and `render` formats reports.

mod backend;
mod error;
mod frontend;
mod input;
mod render;
mod result;
mod spec;
mod verify;

pub use result::{AnalyzedKernel, KernelVerification, StageTimes};
pub use verify::{verify_kernel, verify_race};

pub use input::{KernelInput, LaunchSource, SpecInput, SpecSource};

pub use frontend::{FrontendError, Isa};

pub use spec::{InvalidSpec, Spec};

pub use backend::{
    Backend, CanonicalBackend, CanonicalSolution, Element, EquivalenceVerdict, Equivalent,
    LeanBackend, LeanChallenge, LeanProver, LeanSolution, NotProved, SpecCheckTimes,
    check_equivalence,
};

pub use error::{LocatedParseError, PipelineError, SourcePosition};

pub use render::{
    DEFAULT_OUTPUTS_SHOWN, ListedChecks, format_canonical_report, format_graph, format_outputs,
};
