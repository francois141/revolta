//! Stage 5, the solvers: each `Backend` solves a kernel's outputs, lowered as it reads them,
//! against a spec into its own solution, or the verdict that stopped it.

use revolta_expr::SymbolicOutputs;
use revolta_expr::lower::Lowering;

use crate::spec::Spec;

mod canonical;
mod lean;
mod verdict;

pub use canonical::{CanonicalBackend, CanonicalSolution, SpecCheckTimes, check_equivalence};
pub use lean::{DEFAULT_LEAN_NAMESPACE, LeanBackend, LeanChallenge, LeanProver, LeanSolution};
pub use verdict::{Element, EquivalenceVerdict, Equivalent, NotProved};

/// One solver of a kernel's outputs against a spec.
pub trait Backend {
    /// What the backend makes of a kernel whose outputs it does not reject.
    type Solution;

    /// The lowering of the kernel's outputs the backend reads.
    const LOWERING: Lowering;

    /// `kernel`, which writes exactly `spec`'s elements, against `spec`; `Err` when its outputs
    /// are not shown equal to the spec's. `kernel` is left as given.
    fn solve(&self, kernel: &mut SymbolicOutputs, spec: &Spec)
    -> Result<Self::Solution, NotProved>;
}
