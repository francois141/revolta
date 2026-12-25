//! Kernel verification pipeline. `verify` holds the entry points (`verify_race`,
//! `verify_kernel_canonical`, `verify_kernel_lean`, and `verify_against_kernel`), which run kernels through these modules:
//!
//! ```text
//! input     load kernel, launch config, and spec sources
//! spec      parse and instantiate the spec at concrete dims
//! frontend  run the ISA interpreter (PTX, AMD, NKI) to get outputs and an event graph
//! verify    run graph checks and lower outputs (`verify_race` ends here)
//! backend   verify outputs via canonicalization or Lean (`verify_kernel_*` ends here)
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

pub use verify::{verify_against_kernel, verify_kernel_canonical, verify_kernel_lean, verify_race};

pub use input::{KernelInput, LaunchSource, SpecInput, SpecSource};

pub use backend::{
    CanonicalBackend, CanonicalCheckError, CanonicalCoverage, CanonicalSolution, Element,
    EquivCheckOptions, Inequivalence, LeanBackend, LeanProver, LeanSolution, check_equivalence,
};
pub use revolta_lean::LeanModule;

pub use frontend::Isa;
pub use render::{DEFAULT_OUTPUTS_SHOWN, ListedChecks};
pub use result::{AnalyzedKernel, KernelVerification, StageTimes};

pub use error::{EquivalenceFailure, LocatedParseError, PipelineError, SourcePosition};
pub use frontend::FrontendError;
pub use spec::InvalidSpec;
