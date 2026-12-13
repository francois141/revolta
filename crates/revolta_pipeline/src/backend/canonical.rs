//! The canonical decision procedure: `revolta_equivalence` decides each element of the kernel
//! against the spec's, after both sides' activation rewrites. It sees symbolic outputs only,
//! never a graph.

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

/// The canonical decision procedure, deciding each element.
#[derive(Debug, Clone, Default)]
pub struct CanonicalBackend {
    pub options: EquivCheckOptions,
}

/// The canonical backend's proof that a kernel's outputs equal the spec's.
#[derive(Debug)]
pub struct CanonicalSolution {
    /// Its `elements_checked` of `elements_total` were each proved equal.
    pub report: EquivCheckReport,

    pub times: SpecCheckTimes,
}

/// The canonical backend's stages before its decision procedure; pairing and the procedure
/// itself are `EquivCheckReport`'s `pair_time` and `check_time()`.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct SpecCheckTimes {
    /// Unfolding the spec into the reference outputs, lowered.
    pub unfold: Duration,

    /// Rewriting activations on both sides.
    pub rewrite: Duration,
}

impl CanonicalBackend {
    /// Each element decided, after the activation rewrites when `rewrite`: the first `sample`
    /// of each array (0 for all), each verdict confirmed by the f64 oracle when `verify_numeric`.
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

    /// `options.sample` also caps the spec's unfolding, so `kernel` is compared on that prefix
    /// of each array, then restored.
    fn solve(
        &self,
        kernel: &mut SymbolicOutputs,
        spec: &Spec,
    ) -> Result<CanonicalSolution, NotProved> {
        let options = &self.options;
        let arrays = spec.arrays();

        let untruncated: u64 = kernel
            .outputs
            .iter()
            .filter(|(name, _)| arrays.contains(name))
            .map(|(_, elements)| elements.len() as u64)
            .sum();

        let (baseline, unfold) = timed(|| spec.unfold(options.sample, Self::LOWERING));
        let baseline = baseline.map_err(|e| NotProved::Failed {
            reason: format!("building spec: {e}"),
        })?;

        let written = (options.sample > 0).then(|| {
            let written = kernel.outputs.clone();

            for (name, elements) in &mut kernel.outputs {
                if arrays.contains(name) {
                    elements.truncate(options.sample as usize);
                }
            }

            written
        });

        let (decided, rewrite) = decide(kernel, &baseline, arrays, options);

        if let Some(written) = written {
            kernel.outputs = written;
        }

        let mut report = decided?;
        report.elements_total = untruncated;
        let times = SpecCheckTimes { unfold, rewrite };

        Ok(CanonicalSolution { report, times })
    }
}

/// `optimized` against `reference` on `arrays`, outside any kernel run: two kernels' outputs,
/// or one's against a spec's unfolding.
pub fn check_equivalence(
    reference: &SymbolicOutputs,
    optimized: &SymbolicOutputs,
    arrays: &[String],
    options: &EquivCheckOptions,
) -> EquivalenceVerdict {
    let (decided, _) = decide(reference, optimized, arrays, options);

    decided.map(|report| Equivalent::from(&report))
}

/// The decision procedure's report when it proves every compared element, after both sides'
/// activation rewrites, and the time those took.
fn decide(
    reference: &SymbolicOutputs,
    optimized: &SymbolicOutputs,
    arrays: &[String],
    options: &EquivCheckOptions,
) -> (Result<EquivCheckReport, NotProved>, Duration) {
    info!("[equivalence] checking arrays {}", arrays.join(", "));
    let start = Instant::now();

    let rewritten = |outputs| match options.rewrite {
        true => rewrite::rewrite_activations(outputs),
        false => None,
    };

    let reference_rewritten = rewritten(reference);
    let optimized_rewritten = rewritten(optimized);
    let rewrite_time = start.elapsed();

    let reference = reference_rewritten.as_ref().unwrap_or(reference);
    let optimized = optimized_rewritten.as_ref().unwrap_or(optimized);
    let decided = decide_outputs(reference, optimized, arrays, options);

    let elapsed = start.elapsed().as_secs_f64();
    match &decided {
        Ok(report) => info!(
            "[equivalence] {} in {elapsed:.3}s",
            Equivalent::from(report)
        ),
        Err(why) => info!("[equivalence] {why} in {elapsed:.3}s"),
    }

    (decided, rewrite_time)
}

fn decide_outputs(
    reference: &SymbolicOutputs,
    optimized: &SymbolicOutputs,
    arrays: &[String],
    options: &EquivCheckOptions,
) -> Result<EquivCheckReport, NotProved> {
    let report =
        check_output_equivalence_with(reference, optimized, arrays, options).map_err(|e| {
            NotProved::Failed {
                reason: e.to_string(),
            }
        })?;

    let EquivOutcome::NotEquivalent { mismatches } = &report.outcome else {
        return Ok(report);
    };

    let claimed: Vec<Element> = mismatches
        .iter()
        .map(|mismatch| (mismatch.array.clone(), mismatch.index))
        .collect();

    let (refuted, unproven) = confirm_differences(reference, optimized, &claimed);

    Err(match refuted.is_empty() {
        true => NotProved::Unproven { elements: unproven },
        false => NotProved::Refuted { elements: refuted },
    })
}

/// Split elements the decision procedure claimed different into those the numeric oracle separates
/// (refuted) and the rest (unproven).
fn confirm_differences(
    reference: &SymbolicOutputs,
    optimized: &SymbolicOutputs,
    elements: &[Element],
) -> (Vec<Element>, Vec<Element>) {
    info!(
        "[equivalence] numeric oracle: confirming {} claimed difference(s)",
        elements.len()
    );

    let separated = |(array, index): &Element| {
        let sides = reference
            .element(array, *index)
            .zip(optimized.element(array, *index));

        sides.is_some_and(|(a, b)| {
            verify_verdict(&reference.arena, a, &optimized.arena, b, false).is_ok()
        })
    };

    elements.iter().cloned().partition(separated)
}
