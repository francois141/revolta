//! Canonical equivalence backend using `revolta_equivalence` and activation rewrites.

use std::fmt;
use std::time::{Duration, Instant};

use revolta_common::logging::info;
use revolta_common::timing::timed;
use revolta_equivalence::check::{
    EquivCheckError, EquivCheckOptions, EquivCheckReport, EquivOutcome,
    check_output_equivalence_with,
};
use revolta_equivalence::numeric::verify_verdict;
use revolta_expr::SymbolicOutputs;
use revolta_expr::lower::Lowering;
use revolta_expr::symbolic_simplified::rewrite;
use revolta_spec::SpecError;

use super::Backend;
use crate::spec::Spec;

/// An output element, identified by array name and flat index.
pub type Element = (String, u64);

#[derive(Debug, Clone, Default)]
pub struct CanonicalBackend {
    pub options: EquivCheckOptions,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CanonicalCoverage {
    Full { total: u64 },
    Sampled { checked: u64, total: u64 },
}

#[derive(Debug)]
pub struct CanonicalSolution {
    pub equiv_report: EquivCheckReport,
    pub(crate) prep_times: PrepTimes,
}

#[derive(Debug)]
pub enum CanonicalCheckError {
    Refuted {
        refuted: Vec<Element>,
        unproven: Vec<Element>,
    },
    Inconclusive {
        elements: Vec<Element>,
    },
    Equiv(EquivCheckError),
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(crate) struct PrepTimes {
    pub(crate) unfold: Duration,
    pub(crate) rewrite: Duration,
}

pub(crate) enum CanonicalSolveError {
    Spec(SpecError),
    Check(CanonicalCheckError),
}

impl CanonicalBackend {
    pub fn with_sample(mut self, sample: u64) -> Self {
        self.options.sample = sample;
        self
    }

    pub fn with_numeric_verification(mut self, enabled: bool) -> Self {
        self.options.verify_numeric = enabled;
        self
    }

    pub fn with_activation_rewrites(mut self, enabled: bool) -> Self {
        self.options.rewrite = enabled;
        self
    }
}

impl CanonicalCoverage {
    fn from_report(report: &EquivCheckReport) -> Self {
        debug_assert!(matches!(report.outcome, EquivOutcome::Equivalent));
        if report.elements_checked == report.elements_total {
            Self::Full {
                total: report.elements_total,
            }
        } else {
            Self::Sampled {
                checked: report.elements_checked,
                total: report.elements_total,
            }
        }
    }
}

impl CanonicalSolution {
    pub fn coverage(&self) -> CanonicalCoverage {
        CanonicalCoverage::from_report(&self.equiv_report)
    }
}

impl fmt::Display for CanonicalCoverage {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Full { total } => {
                write!(f, "all {total} compared elements proved equivalent")
            }
            Self::Sampled { checked, total } => write!(
                f,
                "{checked} of {total} elements compared (sampled), each proved equivalent"
            ),
        }
    }
}

impl fmt::Display for CanonicalCheckError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Refuted { refuted, unproven } => {
                write!(
                    f,
                    "{} element(s) refuted by a numeric counterexample{}",
                    refuted.len(),
                    format_first_element(refuted.first().map(|(a, i)| (a.as_str(), *i)))
                )?;

                if !unproven.is_empty() {
                    write!(
                        f,
                        "; {} additional element(s) not proved and not refuted{}",
                        unproven.len(),
                        format_first_element(unproven.first().map(|(a, i)| (a.as_str(), *i)))
                    )?;
                }

                Ok(())
            }
            Self::Inconclusive { elements } => write!(
                f,
                "{} element(s) not proved equivalent and not refuted{}",
                elements.len(),
                format_first_element(elements.first().map(|(a, i)| (a.as_str(), *i)))
            ),
            Self::Equiv(err) => write!(f, "{err}"),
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
        kernel: &mut SymbolicOutputs,
        spec: &Spec,
    ) -> Result<CanonicalSolution, CanonicalSolveError> {
        let options = &self.options;
        let arrays = &spec.arrays;

        let total_elements: u64 = kernel
            .outputs
            .iter()
            .filter(|(name, _)| arrays.contains(name))
            .map(|(_, elements)| elements.len() as u64)
            .sum();

        let (baseline, unfold) = timed(|| spec.unfold(options.sample, Self::LOWERING));
        let baseline = baseline.map_err(CanonicalSolveError::Spec)?;

        // Temporarily truncate `kernel.outputs` to match the sampled spec prefix without cloning
        // the expression arena, then restore the full output list afterward.
        let saved_outputs = (options.sample > 0).then(|| {
            let original = kernel.outputs.clone();

            for (name, elements) in &mut kernel.outputs {
                if arrays.contains(name) {
                    elements.truncate(options.sample as usize);
                }
            }

            original
        });

        let checked =
            check_symbolic_outputs(kernel, &baseline, arrays, options, Some(total_elements));

        if let Some(original) = saved_outputs {
            kernel.outputs = original;
        }

        let (equiv_report, rewrite) = checked.map_err(CanonicalSolveError::Check)?;
        let prep_times = PrepTimes { unfold, rewrite };

        Ok(CanonicalSolution {
            equiv_report,
            prep_times,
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
    let (report, _) = check_symbolic_outputs(reference, optimized, arrays, options, None)?;
    Ok(CanonicalCoverage::from_report(&report))
}

pub(crate) fn format_first_element(element: Option<(&str, u64)>) -> String {
    element.map_or(String::new(), |(array, index)| {
        format!(", first {array}[{index}]")
    })
}

fn check_symbolic_outputs(
    left_outputs: &SymbolicOutputs,
    right_outputs: &SymbolicOutputs,
    arrays: &[String],
    options: &EquivCheckOptions,
    total_elements: Option<u64>,
) -> Result<(EquivCheckReport, Duration), CanonicalCheckError> {
    info!("[equivalence] checking arrays {}", arrays.join(", "));
    let start = Instant::now();

    let (left_rewritten, right_rewritten, rewrite_time) = if options.rewrite {
        let left = rewrite::rewrite_activations(left_outputs);
        let right = rewrite::rewrite_activations(right_outputs);
        (left, right, start.elapsed())
    } else {
        (None, None, Duration::ZERO)
    };

    let left_outputs = left_rewritten.as_ref().unwrap_or(left_outputs);
    let right_outputs = right_rewritten.as_ref().unwrap_or(right_outputs);

    let result = check_output_equivalence_with(left_outputs, right_outputs, arrays, options)
        .map_err(CanonicalCheckError::Equiv)
        .and_then(|mut report| {
            if let Some(total) = total_elements {
                report.elements_total = total;
            }

            let EquivOutcome::NotEquivalent { mismatches } = &report.outcome else {
                return Ok((report, rewrite_time));
            };

            let mismatched_elements: Vec<Element> = mismatches
                .iter()
                .map(|mismatch| (mismatch.array.clone(), mismatch.index))
                .collect();

            let (refuted, unproven) =
                refute_mismatches_numerically(left_outputs, right_outputs, &mismatched_elements);
            if refuted.is_empty() {
                Err(CanonicalCheckError::Inconclusive { elements: unproven })
            } else {
                Err(CanonicalCheckError::Refuted { refuted, unproven })
            }
        });

    let elapsed = start.elapsed().as_secs_f64();
    match &result {
        Ok((report, _)) => info!(
            "[equivalence] {} in {elapsed:.3}s",
            CanonicalCoverage::from_report(report)
        ),
        Err(err) => info!("[equivalence] {err} in {elapsed:.3}s"),
    }

    result
}

fn refute_mismatches_numerically(
    left_outputs: &SymbolicOutputs,
    right_outputs: &SymbolicOutputs,
    mismatched_elements: &[Element],
) -> (Vec<Element>, Vec<Element>) {
    info!(
        "[equivalence] numeric oracle: confirming {} claimed difference(s)",
        mismatched_elements.len()
    );

    let is_refuted = |(array, index): &Element| {
        left_outputs
            .element(array, *index)
            .zip(right_outputs.element(array, *index))
            .is_some_and(|(left_expr, right_expr)| {
                verify_verdict(
                    &left_outputs.arena,
                    left_expr,
                    &right_outputs.arena,
                    right_expr,
                    false,
                )
                .is_ok()
            })
    };

    mismatched_elements.iter().cloned().partition(is_refuted)
}
