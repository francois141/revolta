//! Solver backends that verify lowered symbolic outputs against a spec.

use revolta_expr::SymbolicOutputs;
use revolta_expr::lower::Lowering;

use crate::spec::Spec;

mod canonical;
mod lean;

pub(crate) use canonical::CanonicalSolveError;
pub use canonical::{
    CanonicalBackend, CanonicalCheckError, CanonicalCoverage, CanonicalSolution, Element,
    EquivCheckOptions, Inequivalence, check_equivalence,
};
pub(crate) use lean::LeanSolveError;
pub use lean::{LeanBackend, LeanProver, LeanSolution};

pub(crate) trait Backend {
    type Solution;
    type Error;
    const LOWERING: Lowering;

    fn solve(&self, kernel: &SymbolicOutputs, spec: &Spec) -> Result<Self::Solution, Self::Error>;
}
