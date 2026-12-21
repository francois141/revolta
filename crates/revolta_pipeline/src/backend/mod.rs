//! Solver backends that verify lowered symbolic outputs against a spec.

use revolta_expr::SymbolicOutputs;
use revolta_expr::lower::Lowering;

use crate::spec::Spec;

mod canonical;
mod lean;

pub use canonical::{
    CanonicalBackend, CanonicalCheckError, CanonicalCoverage, CanonicalSolution, Element,
    check_equivalence,
};
pub(crate) use canonical::{CanonicalSolveError, format_first_element};
pub(crate) use lean::LeanSolveError;
pub use lean::{LeanBackend, LeanProver, LeanSolution};

pub(crate) trait Backend {
    type Solution;
    type Error;
    const LOWERING: Lowering;

    // Implementations must leave `kernel` unchanged on return.
    fn solve(
        &self,
        kernel: &mut SymbolicOutputs,
        spec: &Spec,
    ) -> Result<Self::Solution, Self::Error>;
}
