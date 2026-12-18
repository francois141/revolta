//! Canonical equivalence backend using `revolta_equivalence` and activation rewrites.

use std::time::{Duration, Instant};

use revolta_common::logging::info;
use revolta_common::timing::timed;
use revolta_equivalence::check::{
    EquivCheckOptions, EquivCheckReport, EquivOutcome, check_output_equivalence_with,
};
use revolta_equivalence::numeric::verify_verdict;
use revolta_expr::SymbolicOutputs;
use revolta_expr::lower::Lowering;
use revolta_expr::symbolic_simplified::rewrite;

use super::{Backend, Element, EquivalenceVerdict, Equivalent, NotProved};
use crate::spec::Spec;

#[derive(Debug, Clone, Default)]
pub struct CanonicalBackend {
    pub options: EquivCheckOptions,
}

#[derive(Debug)]
pub struct CanonicalSolution {
    pub equiv_report: EquivCheckReport,
    pub(crate) prep_times: PrepTimes,
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(crate) struct PrepTimes {
    pub(crate) unfold: Duration,
    pub(crate) rewrite: Duration,
}

impl CanonicalBackend {
    pub fn with_sample_limit(mut self, limit: Option<u64>) -> Self {
        self.options.sample = limit.unwrap_or(0);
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

impl Backend for CanonicalBackend {
    type Solution = CanonicalSolution;

    const LOWERING: Lowering = Lowering::Folded;

    fn solve(
        &self,
        kernel: &mut SymbolicOutputs,
        spec: &Spec,
    ) -> Result<CanonicalSolution, NotProved> {
        let options = &self.options;
        let arrays = &spec.arrays;
        let sample = (options.sample > 0).then_some(options.sample);

        let total_elements: u64 = kernel
            .outputs
            .iter()
            .filter(|(name, _)| arrays.contains(name))
            .map(|(_, elements)| elements.len() as u64)
            .sum();

        let (baseline, unfold) =
            timed(|| spec.unfold_spec_to_symbolic_outputs(sample, Self::LOWERING));
        let baseline = baseline.map_err(|err| NotProved::Failed {
            reason: format!("building spec: {err}"),
        })?;

        // Temporarily truncate `kernel.outputs` to match the sampled spec prefix without cloning
        // the expression arena, then restore the full output list afterward.
        let saved_outputs = sample.map(|limit| {
            let original = kernel.outputs.clone();

            for (name, elements) in &mut kernel.outputs {
                if arrays.contains(name) {
                    elements.truncate(limit as usize);
                }
            }

            original
        });

        let (decided, rewrite) =
            check_symbolic_outputs(kernel, &baseline, arrays, options, Some(total_elements));

        if let Some(original) = saved_outputs {
            kernel.outputs = original;
        }

        let equiv_report = decided?;
        let prep_times = PrepTimes { unfold, rewrite };

        Ok(CanonicalSolution {
            equiv_report,
            prep_times,
        })
    }
}

impl CanonicalSolution {
    pub fn is_fully_checked(&self) -> bool {
        self.equiv_report.elements_checked == self.equiv_report.elements_total
    }
}

/// Compare two `SymbolicOutputs` directly on `arrays` without running the full pipeline.
pub fn check_equivalence(
    reference: &SymbolicOutputs,
    optimized: &SymbolicOutputs,
    arrays: &[String],
    options: &EquivCheckOptions,
) -> EquivalenceVerdict {
    let (decided, _) = check_symbolic_outputs(reference, optimized, arrays, options, None);
    decided.map(|report| Equivalent::from_verified_report(&report))
}

fn check_symbolic_outputs(
    left_outputs: &SymbolicOutputs,
    right_outputs: &SymbolicOutputs,
    arrays: &[String],
    options: &EquivCheckOptions,
    total_elements: Option<u64>,
) -> (Result<EquivCheckReport, NotProved>, Duration) {
    info!("[equivalence] checking arrays {}", arrays.join(", "));
    let start = Instant::now();

    let maybe_rewrite = |outputs| {
        if options.rewrite {
            rewrite::rewrite_activations(outputs)
        } else {
            None
        }
    };

    let left_rewritten = maybe_rewrite(left_outputs);
    let right_rewritten = maybe_rewrite(right_outputs);
    let rewrite_time = start.elapsed();

    let left_outputs = left_rewritten.as_ref().unwrap_or(left_outputs);
    let right_outputs = right_rewritten.as_ref().unwrap_or(right_outputs);

    let outcome = check_output_equivalence_with(left_outputs, right_outputs, arrays, options)
        .map_err(|err| NotProved::Failed {
            reason: err.to_string(),
        })
        .and_then(|mut report| {
            let EquivOutcome::NotEquivalent { mismatches } = &report.outcome else {
                if let Some(total) = total_elements {
                    report.elements_total = total;
                }
                return Ok(report);
            };

            let mismatched_elements: Vec<Element> = mismatches
                .iter()
                .map(|mismatch| (mismatch.array.clone(), mismatch.index))
                .collect();

            // Separate numeric counterexamples from unproven mismatches.
            let (refuted, unproven) =
                refute_mismatches_numerically(left_outputs, right_outputs, &mismatched_elements);
            if refuted.is_empty() {
                Err(NotProved::Unproven { elements: unproven })
            } else {
                Err(NotProved::Refuted { elements: refuted })
            }
        });

    let elapsed = start.elapsed().as_secs_f64();
    match &outcome {
        Ok(report) => info!(
            "[equivalence] {} in {elapsed:.3}s",
            Equivalent::from_verified_report(report)
        ),
        Err(reason) => info!("[equivalence] {reason} in {elapsed:.3}s"),
    }

    (outcome, rewrite_time)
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
