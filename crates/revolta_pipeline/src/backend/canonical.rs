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
    pub prep_times: SpecCheckTimes,
}

/// Timings for spec unfolding and activation rewrites before solving.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct SpecCheckTimes {
    pub unfold: Duration,
    pub rewrite: Duration,
}

impl CanonicalBackend {
    /// Create a canonical backend. Set `sample` to 0 to check every element, `verify_numeric`
    /// to cross-check verdicts in f64, and `rewrite` to enable activation pattern rewrites.
    pub fn new(sample: u64, verify_numeric: bool, rewrite: bool) -> CanonicalBackend {
        let options = EquivCheckOptions {
            sample,
            verify_numeric,
            rewrite,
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
        let arrays = spec.arrays();

        let total_elements: u64 = kernel
            .outputs
            .iter()
            .filter(|(name, _)| arrays.contains(name))
            .map(|(_, elements)| elements.len() as u64)
            .sum();

        let (baseline, unfold) = timed(|| spec.unfold(options.sample, Self::LOWERING));
        let baseline = baseline.map_err(|err| NotProved::Failed {
            reason: format!("building spec: {err}"),
        })?;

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

        let (decided, rewrite) = decide(kernel, &baseline, arrays, options);

        if let Some(original) = saved_outputs {
            kernel.outputs = original;
        }

        let mut equiv_report = decided?;
        equiv_report.elements_total = total_elements;
        let prep_times = SpecCheckTimes { unfold, rewrite };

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
    let (decided, _) = decide(reference, optimized, arrays, options);
    decided.map(|report| Equivalent::from(&report))
}

fn decide(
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

            // Run the numeric oracle on reported mismatches to separate counterexamples from
            // unproven elements.
            let (refuted, unproven) =
                confirm_differences(left_outputs, right_outputs, &mismatched_elements);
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
            Equivalent::from(report)
        ),
        Err(reason) => info!("[equivalence] {reason} in {elapsed:.3}s"),
    }

    (outcome, rewrite_time)
}

fn confirm_differences(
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
