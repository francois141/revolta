//! Solver backends that verify lowered symbolic outputs against a spec.

use revolta_expr::SymbolicOutputs;
use revolta_expr::lower::Lowering;

use crate::spec::Spec;

mod canonical;
mod lean;
mod verdict;

pub use canonical::{CanonicalBackend, CanonicalSolution, check_equivalence};
pub use lean::{LeanBackend, LeanChallenge, LeanProver, LeanSolution};
pub use verdict::{Element, EquivalenceVerdict, Equivalent, NotProved};

pub(crate) trait Backend {
    type Solution;
    const LOWERING: Lowering;

    // Implementations must leave `kernel` unchanged on return.
    fn solve(&self, kernel: &mut SymbolicOutputs, spec: &Spec)
    -> Result<Self::Solution, NotProved>;
}
