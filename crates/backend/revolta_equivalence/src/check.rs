//! Compare symbolic outputs with the canonicalizer and numeric oracle.

use std::fmt;
use std::num::NonZeroUsize;
use std::time::{Duration, Instant};

use revolta_common::logging::info;
use revolta_common::timing::timed;
use revolta_expr::outputs::sample_prefix;
use revolta_expr::symbolic_simplified::rewrite::rewrite_activations;
use revolta_expr::{ExprArena, ExprId, SymbolicOutputs};

use crate::equiv::{DEFAULT_RECYCLE_TERMS, EquivError, EquivSession};
use crate::numeric;
use crate::shape::representatives;

/// An output element, identified by array name and flat index.
pub type Element = (String, u64);

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EquivCoverage {
    Full { total: u64 },
    Sampled { checked: u64, total: u64 },
}

impl fmt::Display for EquivCoverage {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Full { total } => write!(f, "all {total} elements compared"),
            Self::Sampled { checked, total } => {
                write!(f, "{checked} of {total} elements compared (sampled)")
            }
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Inequivalence {
    Refuted {
        refuted: Vec<Element>,
        unproven: Vec<Element>,
    },
    Inconclusive {
        elements: Vec<Element>,
    },
}

impl fmt::Display for Inequivalence {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let first = |elements: &[Element]| {
            elements
                .first()
                .map_or(String::new(), |(array_name, index)| {
                    format!(", first {array_name}[{index}]")
                })
        };
        match self {
            Self::Refuted { refuted, unproven } => {
                write!(
                    f,
                    "{} element(s) refuted by a numeric counterexample{}",
                    refuted.len(),
                    first(refuted)
                )?;
                if !unproven.is_empty() {
                    write!(
                        f,
                        "; {} additional element(s) not proved and not refuted{}",
                        unproven.len(),
                        first(unproven)
                    )?;
                }
                Ok(())
            }
            Self::Inconclusive { elements } => write!(
                f,
                "{} element(s) not proved equivalent and not refuted{}",
                elements.len(),
                first(elements)
            ),
        }
    }
}

impl std::error::Error for Inequivalence {}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum EquivOutcome {
    Equivalent,
    NotEquivalent(Inequivalence),
}

#[derive(Debug)]
pub enum EquivCheckError {
    ShapeMismatch { message: String },
    Equiv(EquivError),
    Numeric { message: String },
    IterationDisagreement { message: String },
}

impl fmt::Display for EquivCheckError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::ShapeMismatch { message } => write!(f, "output shape mismatch: {}", message),
            Self::Equiv(e) => write!(f, "equivalence check failed: {}", e),
            Self::Numeric { message } => write!(f, "numeric oracle: {}", message),
            Self::IterationDisagreement { message } => {
                write!(f, "solve iterations disagree: {}", message)
            }
        }
    }
}

impl std::error::Error for EquivCheckError {}

impl From<EquivError> for EquivCheckError {
    fn from(e: EquivError) -> Self {
        Self::Equiv(e)
    }
}

#[derive(Debug, Clone, Copy)]
pub struct EquivCheckOptions {
    /// Maximum elements checked per array (`0` checks all).
    pub sample: u64,
    pub verify_numeric: bool,
    /// Interned-term limit before clearing canonicalizer tables (`0` disables recycling).
    pub recycle_terms: usize,
    pub iterations: NonZeroUsize,
    pub rewrite: bool,
}

impl Default for EquivCheckOptions {
    fn default() -> Self {
        Self {
            sample: 0,
            verify_numeric: false,
            recycle_terms: DEFAULT_RECYCLE_TERMS,
            iterations: NonZeroUsize::MIN,
            rewrite: false,
        }
    }
}

#[derive(Debug)]
pub struct EquivCheckReport {
    pub outcome: EquivOutcome,
    pub elements_checked: u64,
    /// Distinct element groups solved after deduplicating expressions with the same shape.
    pub elements_solved: u64,
    pub elements_total: u64,
    pub check_iters: Vec<Duration>,
    pub rewrite_time: Duration,
    pub pair_time: Duration,
    pub group_time: Duration,
    pub verify_time: Option<Duration>,
}

impl EquivCheckReport {
    pub fn check_time(&self) -> Duration {
        self.check_iters[0]
    }

    pub fn coverage(&self) -> EquivCoverage {
        if self.elements_checked == self.elements_total {
            EquivCoverage::Full {
                total: self.elements_total,
            }
        } else {
            EquivCoverage::Sampled {
                checked: self.elements_checked,
                total: self.elements_total,
            }
        }
    }
}

pub fn check_output_equivalence(
    reference: &SymbolicOutputs,
    optimized: &SymbolicOutputs,
    arrays: &[String],
    options: &EquivCheckOptions,
) -> Result<EquivCheckReport, EquivCheckError> {
    check_with_footprint(reference, optimized, arrays, options, Footprint::Full)
}

/// Compare `reference` against `sampled_baseline` when the caller already verified full footprints
/// and unfolded only the sampled prefix of `sampled_baseline`.
pub fn check_presampled_output_equivalence(
    reference: &SymbolicOutputs,
    sampled_baseline: &SymbolicOutputs,
    arrays: &[String],
    options: &EquivCheckOptions,
) -> Result<EquivCheckReport, EquivCheckError> {
    check_with_footprint(
        reference,
        sampled_baseline,
        arrays,
        options,
        Footprint::PreSampled,
    )
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Footprint {
    Full,
    PreSampled,
}

fn check_with_footprint(
    reference: &SymbolicOutputs,
    optimized: &SymbolicOutputs,
    arrays: &[String],
    options: &EquivCheckOptions,
    footprint: Footprint,
) -> Result<EquivCheckReport, EquivCheckError> {
    info!("[equivalence] checking arrays {}", arrays.join(", "));
    let (result, total_time) =
        timed(|| run_equivalence_check(reference, optimized, arrays, options, footprint));
    let elapsed = total_time.as_secs_f64();
    match &result {
        Ok(report) => match &report.outcome {
            EquivOutcome::Equivalent => {
                info!(
                    "[equivalence] {}, proved equivalent in {elapsed:.3}s",
                    report.coverage()
                );
            }
            EquivOutcome::NotEquivalent(inequivalence) => {
                info!("[equivalence] {inequivalence} in {elapsed:.3}s");
            }
        },
        Err(error) => info!("[equivalence] {error} in {elapsed:.3}s"),
    }
    result
}

fn run_equivalence_check(
    reference: &SymbolicOutputs,
    optimized: &SymbolicOutputs,
    arrays: &[String],
    options: &EquivCheckOptions,
    footprint: Footprint,
) -> Result<EquivCheckReport, EquivCheckError> {
    let (paired, pair_time) =
        timed(|| pair_elements(reference, optimized, arrays, options.sample, footprint));
    let paired = paired?;

    let (group_reps, group_time) = timed(|| {
        let pairs = paired
            .ref_exprs
            .iter()
            .copied()
            .zip(paired.opt_exprs.iter().copied());
        representatives(&reference.arena, &optimized.arena, pairs)
    });
    let rep_indices: Vec<usize> = (0..paired.elements.len())
        .filter(|&idx| group_reps[idx] == idx)
        .collect();

    let mut rewrite_time = Duration::ZERO;
    let rep_pairs = SelectedPairs::new(
        reference,
        optimized,
        &paired,
        rep_indices,
        options.rewrite.then_some(&mut rewrite_time),
    );
    let ref_arena = rep_pairs.ref_arena.as_ref().unwrap_or(&reference.arena);
    let opt_arena = rep_pairs.opt_arena.as_ref().unwrap_or(&optimized.arena);

    let mut verify_time = options.verify_numeric.then_some(Duration::ZERO);
    let mut check_iters = Vec::with_capacity(options.iterations.get());
    let mut group_equivalent = vec![false; paired.elements.len()];
    for iteration in 1..=options.iterations.get() {
        let mut session =
            EquivSession::with_recycle_terms(ref_arena, opt_arena, options.recycle_terms);
        let mut iter_time = Duration::ZERO;
        for (pair_idx, ref_expr, opt_expr) in rep_pairs.pairs(&paired) {
            let (array_idx, flat_index) = paired.elements[pair_idx];
            let array_name = &arrays[array_idx];
            let (verdict, check_elapsed) = timed(|| session.check(ref_expr, opt_expr));
            let equivalent = verdict?;
            iter_time += check_elapsed;

            if iteration > 1 {
                check_iteration_agreement(
                    group_equivalent[pair_idx],
                    equivalent,
                    array_name,
                    flat_index,
                    iteration,
                )?;
                continue;
            }
            group_equivalent[pair_idx] = equivalent;
            // False means unproved, so only true verdicts can contradict the numeric oracle.
            if equivalent && let Some(total_verify) = &mut verify_time {
                let (verified, verify_elapsed) =
                    timed(|| numeric::verify_equivalent(ref_arena, ref_expr, opt_arena, opt_expr));
                *total_verify += verify_elapsed;
                verified.map_err(|msg| numeric_error(array_name, flat_index, msg))?;
            }
        }
        check_iters.push(iter_time);
    }

    let elements_solved = rep_pairs.indices.len() as u64;
    let did_rewrite = rep_pairs.ref_arena.is_some() || rep_pairs.opt_arena.is_some();
    drop(rep_pairs);

    let mismatched: Vec<usize> = (0..paired.elements.len())
        .filter(|&idx| !group_equivalent[group_reps[idx]])
        .collect();
    let outcome = classify_outcome(
        reference,
        optimized,
        arrays,
        &paired,
        mismatched,
        did_rewrite.then_some(&mut rewrite_time),
        verify_time.as_mut(),
    )?;

    Ok(EquivCheckReport {
        outcome,
        elements_checked: paired.elements.len() as u64,
        elements_solved,
        elements_total: paired.total,
        check_iters,
        rewrite_time,
        pair_time,
        group_time,
        verify_time,
    })
}

struct PairedOutputs {
    elements: Vec<(usize, u64)>,
    ref_exprs: Vec<ExprId>,
    opt_exprs: Vec<ExprId>,
    total: u64,
}

fn pair_elements(
    reference: &SymbolicOutputs,
    optimized: &SymbolicOutputs,
    arrays: &[String],
    sample: u64,
    footprint: Footprint,
) -> Result<PairedOutputs, EquivCheckError> {
    if arrays.is_empty() {
        return Err(EquivCheckError::ShapeMismatch {
            message: "no arrays specified to check".to_string(),
        });
    }

    let mut elements = Vec::new();
    let mut ref_exprs = Vec::new();
    let mut opt_exprs = Vec::new();
    let mut total = 0u64;
    for (array_idx, name) in arrays.iter().enumerate() {
        let Some(ref_elems) = reference.array(name) else {
            return Err(EquivCheckError::ShapeMismatch {
                message: format!("reference run has no output array '{name}'"),
            });
        };
        let Some(opt_elems) = optimized.array(name) else {
            return Err(EquivCheckError::ShapeMismatch {
                message: format!("optimized run has no output array '{name}'"),
            });
        };

        total += ref_elems.len() as u64;
        let expected = match footprint {
            Footprint::Full => ref_elems,
            Footprint::PreSampled => sample_prefix(ref_elems, sample),
        };
        if expected.len() != opt_elems.len() {
            return Err(EquivCheckError::ShapeMismatch {
                message: format!(
                    "array '{name}': {} elements written vs {}",
                    expected.len(),
                    opt_elems.len()
                ),
            });
        }
        if let Some((&(ri, _), &(oi, _))) = expected
            .iter()
            .zip(opt_elems)
            .find(|&(&(ri, _), &(oi, _))| ri != oi)
        {
            return Err(EquivCheckError::ShapeMismatch {
                message: format!(
                    "array '{name}': written footprints differ (element {ri} vs {oi})"
                ),
            });
        }

        for (&(idx, r), &(_, o)) in sample_prefix(ref_elems, sample)
            .iter()
            .zip(sample_prefix(opt_elems, sample))
        {
            elements.push((array_idx, idx));
            ref_exprs.push(r);
            opt_exprs.push(o);
        }
    }

    Ok(PairedOutputs {
        elements,
        ref_exprs,
        opt_exprs,
        total,
    })
}

#[derive(Default)]
struct SelectedPairs {
    indices: Vec<usize>,
    ref_arena: Option<ExprArena>,
    opt_arena: Option<ExprArena>,
    ref_roots: Vec<ExprId>,
    opt_roots: Vec<ExprId>,
}

impl SelectedPairs {
    fn new(
        reference: &SymbolicOutputs,
        optimized: &SymbolicOutputs,
        paired: &PairedOutputs,
        indices: Vec<usize>,
        rewrite_time: Option<&mut Duration>,
    ) -> Self {
        let Some(elapsed) = rewrite_time else {
            return Self {
                indices,
                ..Self::default()
            };
        };
        let start = Instant::now();
        let (ref_arena, ref_roots) = rewrite_roots(&reference.arena, &paired.ref_exprs, &indices);
        let (opt_arena, opt_roots) = rewrite_roots(&optimized.arena, &paired.opt_exprs, &indices);
        *elapsed += start.elapsed();
        Self {
            indices,
            ref_arena,
            opt_arena,
            ref_roots,
            opt_roots,
        }
    }

    fn pairs(&self, paired: &PairedOutputs) -> impl Iterator<Item = (usize, ExprId, ExprId)> {
        self.indices
            .iter()
            .enumerate()
            .map(move |(subset_idx, &pair_idx)| {
                let ref_expr = self
                    .ref_roots
                    .get(subset_idx)
                    .copied()
                    .unwrap_or(paired.ref_exprs[pair_idx]);
                let opt_expr = self
                    .opt_roots
                    .get(subset_idx)
                    .copied()
                    .unwrap_or(paired.opt_exprs[pair_idx]);
                (pair_idx, ref_expr, opt_expr)
            })
    }
}

fn rewrite_roots(
    source_arena: &ExprArena,
    all_exprs: &[ExprId],
    indices: &[usize],
) -> (Option<ExprArena>, Vec<ExprId>) {
    let mut roots: Vec<ExprId> = indices.iter().map(|&idx| all_exprs[idx]).collect();
    match rewrite_activations(source_arena, &mut roots) {
        Some(rewritten_arena) => (Some(rewritten_arena), roots),
        None => (None, Vec::new()),
    }
}

fn check_iteration_agreement(
    first: bool,
    later: bool,
    array: &str,
    index: u64,
    iteration: usize,
) -> Result<(), EquivCheckError> {
    if first == later {
        return Ok(());
    }
    let label = |eq| if eq { "equivalent" } else { "not equivalent" };
    Err(EquivCheckError::IterationDisagreement {
        message: format!(
            "array '{array}' element {index}: iteration {iteration} returned {} \
             but iteration 1 returned {}",
            label(later),
            label(first),
        ),
    })
}

fn classify_outcome(
    reference: &SymbolicOutputs,
    optimized: &SymbolicOutputs,
    arrays: &[String],
    paired: &PairedOutputs,
    mismatched_indices: Vec<usize>,
    rewrite_time: Option<&mut Duration>,
    verify_time: Option<&mut Duration>,
) -> Result<EquivOutcome, EquivCheckError> {
    if mismatched_indices.is_empty() {
        return Ok(EquivOutcome::Equivalent);
    }

    let mismatched_pairs = SelectedPairs::new(
        reference,
        optimized,
        paired,
        mismatched_indices,
        rewrite_time,
    );
    let ref_arena = mismatched_pairs
        .ref_arena
        .as_ref()
        .unwrap_or(&reference.arena);
    let opt_arena = mismatched_pairs
        .opt_arena
        .as_ref()
        .unwrap_or(&optimized.arena);

    info!(
        "[equivalence] numeric oracle: confirming {} claimed difference(s)",
        mismatched_pairs.indices.len()
    );

    let start = Instant::now();
    let (mut refuted, mut unproven) = (Vec::new(), Vec::new());
    for (pair_idx, rewritten_ref, rewritten_opt) in mismatched_pairs.pairs(paired) {
        let (array_idx, flat_index) = paired.elements[pair_idx];
        let array_name = &arrays[array_idx];
        let confirm = |ref_expr, opt_expr| {
            numeric::confirm_difference(ref_arena, ref_expr, opt_arena, opt_expr)
                .map_err(|msg| numeric_error(array_name, flat_index, msg))
        };
        let original_ref = paired.ref_exprs[pair_idx];
        let original_opt = paired.opt_exprs[pair_idx];
        let mut is_refuted = confirm(rewritten_ref, rewritten_opt)?;
        // Refutation requires the pre-rewrite expressions to separate as well.
        if is_refuted && (rewritten_ref, rewritten_opt) != (original_ref, original_opt) {
            is_refuted = confirm(original_ref, original_opt)?;
        }
        let element = (array_name.clone(), flat_index);
        if is_refuted {
            refuted.push(element);
        } else {
            unproven.push(element);
        }
    }
    if let Some(verify_time) = verify_time {
        *verify_time += start.elapsed();
    }

    Ok(EquivOutcome::NotEquivalent(if refuted.is_empty() {
        Inequivalence::Inconclusive { elements: unproven }
    } else {
        Inequivalence::Refuted { refuted, unproven }
    }))
}

fn numeric_error(array_name: &str, flat_index: u64, message: String) -> EquivCheckError {
    EquivCheckError::Numeric {
        message: format!("array '{array_name}' element {flat_index}: {message}"),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn vexpr(body: &str) -> SymbolicOutputs {
        revolta_expr::text::read_text(&format!("revolta-expr 2\n{body}")).unwrap()
    }

    fn check(
        reference: &SymbolicOutputs,
        optimized: &SymbolicOutputs,
        arrays: &[&str],
        options: EquivCheckOptions,
    ) -> Result<EquivCheckReport, EquivCheckError> {
        let array_names: Vec<String> = arrays.iter().map(|name| (*name).to_string()).collect();
        check_output_equivalence(reference, optimized, &array_names, &options)
    }

    #[test]
    fn pairs_selected_arrays_and_presampled_prefixes() {
        let full = vexpr(
            "n0 = int 1\n\
             out \"a\" 0 n0\nout \"a\" 1 n0\nout \"a\" 2 n0\nout \"b\" 7 n0",
        );
        let presampled = vexpr("n0 = int 1\nout \"a\" 0 n0\nout \"a\" 1 n0\nout \"b\" 7 n0");
        let default = EquivCheckOptions::default();

        assert_eq!(
            check(&full, &presampled, &["b"], default).unwrap().outcome,
            EquivOutcome::Equivalent
        );
        let sampled = EquivCheckOptions {
            sample: 2,
            ..default
        };
        assert!(check(&full, &presampled, &["a", "b"], sampled).is_err());

        let array_names = ["a".to_string(), "b".to_string()];
        let report =
            check_presampled_output_equivalence(&full, &presampled, &array_names, &sampled)
                .unwrap();
        assert_eq!(
            report.coverage(),
            EquivCoverage::Sampled {
                checked: 3,
                total: 4,
            }
        );
    }

    #[test]
    fn confirms_unproved_group_elements_and_propagates_numeric_errors() {
        let default = EquivCheckOptions::default();
        let direct = vexpr("n0 = elem \"a\" 0\nn1 = elem \"a\" 1\nout \"d\" 0 n0\nout \"q\" 1 n1");
        // Both right-hand outputs read a[0], so they share one group while only q[1] differs.
        let constant_read = vexpr("n0 = int 0\nn1 = read \"a\" n0\nout \"d\" 0 n1\nout \"q\" 1 n1");
        let report = check(&direct, &constant_read, &["d", "q"], default).unwrap();
        assert_eq!(report.elements_solved, 1);
        assert_eq!(
            report.outcome,
            EquivOutcome::NotEquivalent(Inequivalence::Refuted {
                refuted: vec![("q".to_string(), 1)],
                unproven: vec![("d".to_string(), 0)],
            })
        );

        let zero_rem = vexpr(
            "n0 = elem \"x\" 0\n\
             n1 = int 0\n\
             n2 = int 3\n\
             n3 = lt n0 n1\n\
             n4 = select n3 n1 n2\n\
             n5 = rem n2 n4\n\
             out \"d\" 0 n5",
        );
        assert!(matches!(
            check(&direct, &zero_rem, &["d"], default),
            Err(EquivCheckError::Numeric { .. })
        ));
    }

    #[test]
    fn rewrites_group_representatives_and_recheck_original_values() {
        let mut arena = ExprArena::new();
        let array_x = arena.intern_string("x");
        let (input, one) = (arena.input_element(array_x, 0), arena.int(1));
        let below_one = arena.lt(input, one);
        let shifted = arena.add(input, one);
        let clamped = arena.select(below_one, shifted, input);
        let clamped_exp = arena.exp(clamped);
        let approx_inv_e = arena.float_from_f64(0.367_879_6).unwrap();
        let scaled_exp = arena.mul(approx_inv_e, clamped_exp);
        let guarded_exp = arena.select(below_one, scaled_exp, clamped_exp);
        let plain_exp = arena.exp(input);

        let pair = |root| SymbolicOutputs {
            arena: arena.clone(),
            outputs: vec![("out".to_string(), vec![(0, root), (1, root)])],
        };
        let rewrite = EquivCheckOptions {
            rewrite: true,
            ..EquivCheckOptions::default()
        };

        let proved = check(&pair(guarded_exp), &pair(plain_exp), &["out"], rewrite).unwrap();
        assert_eq!(proved.elements_solved, 1);
        assert_eq!(proved.outcome, EquivOutcome::Equivalent);
        assert!(matches!(
            check(&pair(guarded_exp), &pair(scaled_exp), &["out"], rewrite)
                .unwrap()
                .outcome,
            EquivOutcome::NotEquivalent(Inequivalence::Inconclusive { .. })
        ));
    }
}
