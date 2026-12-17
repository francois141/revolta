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
    /// `sample = 0` checks every element; `verify_numeric` cross-checks verdicts in f64.
    pub fn new(sample: u64, verify_numeric: bool, rewrite_activations: bool) -> CanonicalBackend {
        let options = EquivCheckOptions {
            sample,
            verify_numeric,
            rewrite: rewrite_activations,
            ..EquivCheckOptions::default()
        };

        CanonicalBackend { options }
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

        let (decided, rewrite) = check_symbolic_outputs(kernel, &baseline, arrays, options);

        if let Some(original) = saved_outputs {
            kernel.outputs = original;
        }

        let mut equiv_report = decided?;
        equiv_report.elements_total = total_elements;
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
) -> EquivalenceVerdict {
    let (decided, _) = check_symbolic_outputs(reference, optimized, arrays, options);
    decided.map(|report| Equivalent::from_verified_report(&report))
}

fn check_symbolic_outputs(
    left_outputs: &SymbolicOutputs,
    right_outputs: &SymbolicOutputs,
    arrays: &[String],
    options: &EquivCheckOptions,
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
        .and_then(|report| {
            let EquivOutcome::NotEquivalent { mismatches } = &report.outcome else {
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
