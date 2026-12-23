//! Canonical equivalence backend using `revolta_equivalence`.

use std::fmt;
use std::time::Duration;

use revolta_common::timing::timed;
use revolta_equivalence::{
    EquivCheckError, EquivCheckReport, EquivOutcome, check_output_equivalence,
    check_presampled_output_equivalence,
};
use revolta_expr::SymbolicOutputs;
use revolta_expr::lower::Lowering;
use revolta_spec::SpecError;

use super::Backend;
use crate::spec::Spec;

pub(crate) use revolta_equivalence::format_first_element;
pub use revolta_equivalence::{
    Element, EquivCheckOptions, EquivCoverage as CanonicalCoverage, Inequivalence,
};

#[derive(Debug, Clone, Default)]
pub struct CanonicalBackend {
    pub options: EquivCheckOptions,
}

#[derive(Debug)]
pub struct CanonicalSolution {
    pub equiv_report: EquivCheckReport,
    pub(crate) unfold_time: Duration,
}

#[derive(Debug)]
pub enum CanonicalCheckError {
    NotEquivalent(Inequivalence),
    Equiv(EquivCheckError),
}

pub(crate) enum CanonicalSolveError {
    Spec(SpecError),
    Check(CanonicalCheckError),
}

impl fmt::Display for CanonicalCheckError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::NotEquivalent(inequivalence) => write!(f, "{inequivalence}"),
            Self::Equiv(error) => write!(f, "{error}"),
        }
    }
}

impl std::error::Error for CanonicalCheckError {}

impl Backend for CanonicalBackend {
    type Solution = CanonicalSolution;
    type Error = CanonicalSolveError;

    const LOWERING: Lowering = Lowering::Folded;

    fn solve(
        &self,
        kernel: &SymbolicOutputs,
        spec: &Spec,
    ) -> Result<CanonicalSolution, CanonicalSolveError> {
        let (baseline, unfold_time) = timed(|| spec.unfold(self.options.sample, Self::LOWERING));
        let baseline = baseline.map_err(CanonicalSolveError::Spec)?;
        let equiv_report = require_equivalent(check_presampled_output_equivalence(
            kernel,
            &baseline,
            &spec.arrays,
            &self.options,
        ))
        .map_err(CanonicalSolveError::Check)?;

        Ok(CanonicalSolution {
            equiv_report,
            unfold_time,
        })
    }
}

/// Compare two `SymbolicOutputs` directly on `arrays` without running the full pipeline.
pub fn check_equivalence(
    reference: &SymbolicOutputs,
    optimized: &SymbolicOutputs,
    arrays: &[String],
    options: &EquivCheckOptions,
) -> Result<CanonicalCoverage, CanonicalCheckError> {
    let report = require_equivalent(check_output_equivalence(
        reference, optimized, arrays, options,
    ))?;
    Ok(report.coverage())
}

fn require_equivalent(
    result: Result<EquivCheckReport, EquivCheckError>,
) -> Result<EquivCheckReport, CanonicalCheckError> {
    let report = result.map_err(CanonicalCheckError::Equiv)?;
    if let EquivOutcome::NotEquivalent(inequivalence) = report.outcome {
        return Err(CanonicalCheckError::NotEquivalent(inequivalence));
    }
    Ok(report)
}
