//! Compare symbolic outputs with the canonicalizer and numeric oracle.

use std::fmt;
use std::num::NonZeroUsize;
use std::time::{Duration, Instant};

use revolta_common::logging::info;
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

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum EquivOutcome {
    Equivalent,
    NotEquivalent(Inequivalence),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Footprint {
    Full,
    // Right-hand outputs are already sampled; caller verified the full footprint beforehand.
    PreSampled,
}

#[derive(Debug)]
pub enum EquivCheckError {
    ShapeMismatch { message: String },
    Equiv(EquivError),
    Numeric { message: String },
    IterationDisagreement { message: String },
}

impl Inequivalence {
    pub fn into_elements(self) -> Vec<Element> {
        match self {
            Self::Refuted {
                mut refuted,
                unproven,
            } => {
                refuted.extend(unproven);
                refuted
            }
            Self::Inconclusive { elements } => elements,
        }
    }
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

impl fmt::Display for Inequivalence {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let first =
            |elems: &[Element]| format_first_element(elems.first().map(|(a, i)| (a.as_str(), *i)));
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

pub fn format_first_element(element: Option<(&str, u64)>) -> String {
    element.map_or(String::new(), |(array_name, index)| {
        format!(", first {array_name}[{index}]")
    })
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

#[derive(Debug, Clone)]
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

#[derive(Debug, Clone)]
pub struct ElementCheckTime {
    pub array: String,
    pub index: u64,
    pub check: Duration,
}

#[derive(Debug)]
pub struct EquivCheckReport {
    pub outcome: EquivOutcome,
    pub elements_checked: u64,
    /// Distinct element groups solved after deduplicating expressions with the same shape.
    pub elements_solved: u64,
    pub elements_total: u64,
    pub check_iters: Vec<Duration>,
    pub element_checks: Vec<ElementCheckTime>,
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

struct PairedOutputs {
    elements: Vec<(usize, u64)>,
    ref_exprs: Vec<ExprId>,
    opt_exprs: Vec<ExprId>,
    pre_rewrite: Option<(Vec<ExprId>, Vec<ExprId>)>,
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
        pre_rewrite: None,
        total,
    })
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
    ref_arena: &ExprArena,
    opt_arena: &ExprArena,
    arrays: &[String],
    paired: &PairedOutputs,
    reps: &[usize],
    group_eq: &[bool],
    verify_time: Option<&mut Duration>,
) -> Result<EquivOutcome, EquivCheckError> {
    let mismatched: Vec<usize> = (0..paired.elements.len())
        .filter(|&slot| !group_eq[reps[slot]])
        .collect();
    if mismatched.is_empty() {
        return Ok(EquivOutcome::Equivalent);
    }

    info!(
        "[equivalence] numeric oracle: confirming {} claimed difference(s)",
        mismatched.len()
    );

    let start = Instant::now();
    let (mut refuted, mut unproven) = (Vec::new(), Vec::new());
    for slot in mismatched {
        let (array_idx, index) = paired.elements[slot];
        let array = &arrays[array_idx];
        let confirm = |ref_expr, opt_expr| {
            numeric::confirm_difference(ref_arena, ref_expr, opt_arena, opt_expr).map_err(
                |message| EquivCheckError::Numeric {
                    message: format!("array '{array}' element {index}: {message}"),
                },
            )
        };
        let paired_exprs = (paired.ref_exprs[slot], paired.opt_exprs[slot]);
        let mut is_refuted = confirm(paired_exprs.0, paired_exprs.1)?;
        // Refutation requires the pre-rewrite expressions to separate as well.
        if is_refuted
            && let Some((before_ref, before_opt)) = &paired.pre_rewrite
            && (before_ref[slot], before_opt[slot]) != paired_exprs
        {
            is_refuted = confirm(before_ref[slot], before_opt[slot])?;
        }
        let entry = (array.clone(), index);
        if is_refuted {
            refuted.push(entry);
        } else {
            unproven.push(entry);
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

fn run_equivalence_check(
    reference: &SymbolicOutputs,
    optimized: &SymbolicOutputs,
    arrays: &[String],
    options: &EquivCheckOptions,
    footprint: Footprint,
) -> Result<EquivCheckReport, EquivCheckError> {
    let pair_start = Instant::now();
    let mut paired = pair_elements(reference, optimized, arrays, options.sample, footprint)?;
    let pair_time = pair_start.elapsed();

    let (rewritten_ref, rewritten_opt, rewrite_time) = if options.rewrite {
        let before_rewrite = (paired.ref_exprs.clone(), paired.opt_exprs.clone());
        let start = Instant::now();
        let r = rewrite_activations(&reference.arena, &mut paired.ref_exprs);
        let o = rewrite_activations(&optimized.arena, &mut paired.opt_exprs);
        if r.is_some() || o.is_some() {
            paired.pre_rewrite = Some(before_rewrite);
        }
        (r, o, start.elapsed())
    } else {
        (None, None, Duration::ZERO)
    };
    let ref_arena = rewritten_ref.as_ref().unwrap_or(&reference.arena);
    let opt_arena = rewritten_opt.as_ref().unwrap_or(&optimized.arena);

    let group_start = Instant::now();
    let reps = representatives(
        ref_arena,
        opt_arena,
        paired
            .ref_exprs
            .iter()
            .copied()
            .zip(paired.opt_exprs.iter().copied()),
    );
    let group_time = group_start.elapsed();
    let rep_slots: Vec<usize> = (0..paired.elements.len())
        .filter(|&slot| reps[slot] == slot)
        .collect();

    let mut verify_time = options.verify_numeric.then_some(Duration::ZERO);
    let mut check_iters = Vec::with_capacity(options.iterations.get());
    let mut element_checks = Vec::with_capacity(rep_slots.len());
    let mut first_verdicts = Vec::with_capacity(rep_slots.len());
    for iteration in 1..=options.iterations.get() {
        let mut session =
            EquivSession::with_recycle_terms(ref_arena, opt_arena, options.recycle_terms);
        let mut iter_time = Duration::ZERO;
        for (pos, &slot) in rep_slots.iter().enumerate() {
            let (array_idx, index) = paired.elements[slot];
            let array = &arrays[array_idx];
            let (r, o) = (paired.ref_exprs[slot], paired.opt_exprs[slot]);
            let check_start = Instant::now();
            let equivalent = session.check(r, o)?;
            let check = check_start.elapsed();
            iter_time += check;
            if iteration == 1 {
                element_checks.push(ElementCheckTime {
                    array: array.clone(),
                    index,
                    check,
                });
                // False means unproved, so only true verdicts can contradict the numeric oracle.
                if equivalent && let Some(verify_time) = verify_time.as_mut() {
                    let start = Instant::now();
                    numeric::verify_equivalent(ref_arena, r, opt_arena, o).map_err(|message| {
                        EquivCheckError::Numeric {
                            message: format!("array '{array}' element {index}: {message}"),
                        }
                    })?;
                    *verify_time += start.elapsed();
                }
                first_verdicts.push(equivalent);
            } else {
                check_iteration_agreement(
                    first_verdicts[pos],
                    equivalent,
                    array,
                    index,
                    iteration,
                )?;
            }
        }
        check_iters.push(iter_time);
    }

    let mut group_eq = vec![false; paired.elements.len()];
    for (&slot, &eq) in rep_slots.iter().zip(&first_verdicts) {
        group_eq[slot] = eq;
    }
    let outcome = classify_outcome(
        ref_arena,
        opt_arena,
        arrays,
        &paired,
        &reps,
        &group_eq,
        verify_time.as_mut(),
    )?;

    Ok(EquivCheckReport {
        outcome,
        elements_checked: paired.elements.len() as u64,
        elements_solved: rep_slots.len() as u64,
        elements_total: paired.total,
        check_iters,
        element_checks,
        rewrite_time,
        pair_time,
        group_time,
        verify_time,
    })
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

fn check_with_footprint(
    reference: &SymbolicOutputs,
    optimized: &SymbolicOutputs,
    arrays: &[String],
    options: &EquivCheckOptions,
    footprint: Footprint,
) -> Result<EquivCheckReport, EquivCheckError> {
    info!("[equivalence] checking arrays {}", arrays.join(", "));
    let start = Instant::now();
    let result = run_equivalence_check(reference, optimized, arrays, options, footprint);
    let elapsed = start.elapsed().as_secs_f64();
    match &result {
        Ok(report) => match &report.outcome {
            EquivOutcome::Equivalent => {
                info!(
                    "[equivalence] {}, proved equivalent in {elapsed:.3}s",
                    report.coverage()
                );
            }
            EquivOutcome::NotEquivalent(ineq) => {
                info!("[equivalence] {ineq} in {elapsed:.3}s");
            }
        },
        Err(error) => info!("[equivalence] {error} in {elapsed:.3}s"),
    }
    result
}

#[cfg(test)]
mod tests {
    use super::*;
    use revolta_expr::ExprArena;

    fn output_with(arrays: &[(&str, &str, &[u64])]) -> SymbolicOutputs {
        let mut arena = ExprArena::new();
        let outputs = arrays
            .iter()
            .map(|(out_name, src_name, indices)| {
                let sid = arena.intern_string(*src_name);
                let elems = indices
                    .iter()
                    .map(|&i| (i, arena.input_element(sid, i)))
                    .collect();
                (out_name.to_string(), elems)
            })
            .collect();
        SymbolicOutputs { arena, outputs }
    }

    fn names(names: &[&str]) -> Vec<String> {
        names.iter().map(|n| n.to_string()).collect()
    }

    #[test]
    fn footprint_pairing_checks_selected_arrays_and_presampled_prefixes() {
        let reference = output_with(&[("out", "out", &[0, 1])]);
        let optimized = output_with(&[("out", "out", &[0, 1]), ("aux", "aux", &[0])]);
        let default = EquivCheckOptions::default();
        let check = |a, b, arr| check_output_equivalence(a, b, &names(arr), &default);

        assert_eq!(
            check(&reference, &optimized, &["out"]).unwrap().outcome,
            EquivOutcome::Equivalent
        );
        assert!(check(&reference, &optimized, &["aux"]).is_err());
        assert!(check(&reference, &optimized, &[]).is_err());

        let shifted = output_with(&[("out", "out", &[0, 2])]);
        assert!(check(&reference, &shifted, &["out"]).is_err());

        let full = output_with(&[("a", "a", &[0, 1, 2]), ("b", "b", &[7])]);
        let presampled = output_with(&[("a", "a", &[0, 1]), ("b", "b", &[7])]);
        let options = EquivCheckOptions {
            sample: 2,
            ..default
        };
        let report =
            check_presampled_output_equivalence(&full, &presampled, &names(&["a", "b"]), &options)
                .unwrap();
        assert_eq!(
            report.coverage(),
            EquivCoverage::Sampled {
                checked: 3,
                total: 4
            }
        );
        assert_eq!(report.outcome, EquivOutcome::Equivalent);
    }

    #[test]
    fn multiple_iterations_and_numeric_verification_report_separately() {
        let outputs = output_with(&[("out", "out", &[0, 1, 2])]);
        let options = EquivCheckOptions {
            iterations: NonZeroUsize::new(3).unwrap(),
            verify_numeric: true,
            ..EquivCheckOptions::default()
        };
        let report =
            check_output_equivalence(&outputs, &outputs, &names(&["out"]), &options).unwrap();
        assert_eq!(report.check_iters.len(), 3);
        assert_eq!(report.elements_checked, 3);
        assert_eq!(report.elements_solved, 1);
        assert_eq!(report.outcome, EquivOutcome::Equivalent);
        assert!(report.verify_time.is_some());

        assert!(matches!(
            check_iteration_agreement(true, false, "out", 0, 2),
            Err(EquivCheckError::IterationDisagreement { .. })
        ));
    }

    #[test]
    fn sampling_deduplicates_shapes_and_reports_refuted_elements() {
        let reference = output_with(&[("d", "a", &[0, 1, 2]), ("q", "a", &[0, 1, 2])]);
        let mismatched = output_with(&[("d", "b", &[0, 1, 2]), ("q", "b", &[0, 1, 2])]);
        let options = EquivCheckOptions {
            sample: 2,
            ..EquivCheckOptions::default()
        };
        let report =
            check_output_equivalence(&reference, &mismatched, &names(&["d", "q"]), &options)
                .unwrap();
        assert_eq!(report.elements_solved, 1);
        assert_eq!(
            report.coverage(),
            EquivCoverage::Sampled {
                checked: 4,
                total: 6
            }
        );
        assert_eq!(
            report.outcome,
            EquivOutcome::NotEquivalent(Inequivalence::Refuted {
                refuted: vec![
                    ("d".to_string(), 0),
                    ("d".to_string(), 1),
                    ("q".to_string(), 0),
                    ("q".to_string(), 1),
                ],
                unproven: vec![],
            })
        );
    }

    // Two elements can share the same atom-renamed shape when one side uses `SymbolicRead` with a
    // constant index while only one element actually differs numerically.
    #[test]
    fn structurally_grouped_elements_confirm_refutation_individually() {
        let left = output_with(&[("out", "out", &[0, 1])]);
        let right = revolta_expr::text::read_text(
            "revolta-expr 2\n\
             n0 = int 0\n\
             n1 = read \"out\" n0\n\
             out \"out\" 0 n1\n\
             out \"out\" 1 n1\n",
        )
        .unwrap();

        let report = check_output_equivalence(
            &left,
            &right,
            &names(&["out"]),
            &EquivCheckOptions {
                verify_numeric: true,
                ..EquivCheckOptions::default()
            },
        )
        .unwrap();
        assert_eq!(
            report.outcome,
            EquivOutcome::NotEquivalent(Inequivalence::Refuted {
                refuted: vec![("out".to_string(), 1)],
                unproven: vec![("out".to_string(), 0)],
            })
        );
    }

    #[test]
    fn refutation_propagates_numeric_errors_and_checks_pre_rewrite_values() {
        let mut arena = ExprArena::new();
        let x_array = arena.intern_string("x");
        let input = arena.input_element(x_array, 0);
        let (zero, one, three) = (arena.int(0), arena.int(1), arena.int(3));
        let (is_negative, below_one) = (arena.lt(input, zero), arena.lt(input, one));
        let divisor = arena.select(is_negative, zero, three);
        let zero_remainder = arena.rem(three, divisor);
        let shifted = arena.add(input, one);
        let inner_arg = arena.select(below_one, shifted, input);
        let inner_exp = arena.exp(inner_arg);
        let approx_inv_e = arena.float_from_f64(0.367_879_6).unwrap();
        let scaled_exp = arena.mul(approx_inv_e, inner_exp);
        let guarded_exp = arena.select(below_one, scaled_exp, inner_exp);
        let plain_exp = arena.exp(input);

        let check_pair = |left, right, rewrite| {
            let wrap = |root| SymbolicOutputs {
                arena: arena.clone(),
                outputs: vec![("out".to_string(), vec![(0, root)])],
            };
            let options = EquivCheckOptions {
                rewrite,
                ..EquivCheckOptions::default()
            };
            check_output_equivalence(&wrap(left), &wrap(right), &names(&["out"]), &options)
        };

        assert!(matches!(
            check_pair(input, zero_remainder, false),
            Err(EquivCheckError::Numeric { .. })
        ));
        assert_eq!(
            check_pair(guarded_exp, plain_exp, true).unwrap().outcome,
            EquivOutcome::Equivalent
        );
        assert!(matches!(
            check_pair(guarded_exp, scaled_exp, true).unwrap().outcome,
            EquivOutcome::NotEquivalent(Inequivalence::Inconclusive { .. })
        ));
    }
}
