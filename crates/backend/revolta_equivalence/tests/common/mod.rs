//! The spec-to-spec harness shared by the integration tests: load `.rvspec`
//! files, unfold both sides and check them, with and without a `.vexpr` round trip.

#![allow(dead_code)]

use std::collections::HashMap;

use revolta_equivalence::{EquivCheckOptions, EquivOutcome, check_output_equivalence};
use revolta_expr::text::{read_text, to_text};
use revolta_expr::{Lowering, SymbolicOutputs};

/// The source of `tests/specs/<name>.rvspec`.
macro_rules! spec {
    ($name:expr) => {
        include_str!(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/tests/specs/",
            $name,
            ".rvspec"
        ))
    };
}

/// Two spec sources checked under the same dim values.
pub struct SpecPair {
    pub name: &'static str,
    pub dims: &'static [(&'static str, u64)],
    pub reference: &'static str,
    pub other: &'static str,
}

pub fn unfold_spec(name: &str, src: &str, dims: &[(&str, u64)]) -> SymbolicOutputs {
    let dims: HashMap<String, u64> = dims.iter().map(|&(d, v)| (d.to_string(), v)).collect();
    revolta_spec::extract_expressions(src, &dims, &HashMap::new())
        .unwrap_or_else(|e| panic!("{name}: spec: {e}"))
        .lower(Lowering::Folded)
        .unwrap()
}

/// The verdict along the reference's output arrays, after asserting that a
/// `.vexpr` round trip of both sides yields the same verdict.
pub fn check(pair: &SpecPair) -> EquivOutcome {
    let reference = unfold_spec(pair.name, pair.reference, pair.dims);
    let other = unfold_spec(pair.name, pair.other, pair.dims);
    let arrays: Vec<String> = reference.outputs.iter().map(|(n, _)| n.clone()).collect();
    let verdict = |a: &SymbolicOutputs, b: &SymbolicOutputs| {
        check_output_equivalence(a, b, &arrays, &EquivCheckOptions::default())
            .unwrap_or_else(|e| panic!("{}: equivalence check errored: {}", pair.name, e))
            .outcome
    };
    let reread = |exprs: &SymbolicOutputs| {
        read_text(&to_text(exprs)).unwrap_or_else(|e| panic!("{}: reread .vexpr: {e}", pair.name))
    };
    let outcome = verdict(&reference, &other);
    let from_text = verdict(&reread(&reference), &reread(&other));
    assert_eq!(
        format!("{from_text:?}"),
        format!("{outcome:?}"),
        "{}: the .vexpr round trip changed the verdict",
        pair.name
    );
    outcome
}

pub fn assert_equivalent(pair: &SpecPair) {
    let outcome = check(pair);
    assert!(
        matches!(outcome, EquivOutcome::Equivalent),
        "'{}' must be Equivalent, got {outcome:?}",
        pair.name
    );
}

/// Not equivalent, with exactly `expected` as the mismatches.
pub fn assert_not_equivalent(pair: &SpecPair, expected: &[(&str, u64)]) {
    let EquivOutcome::NotEquivalent(ineq) = check(pair) else {
        panic!("SOUNDNESS BUG: '{}' was proved Equivalent", pair.name);
    };
    let elements = ineq.into_elements();
    let mut found: Vec<(&str, u64)> = elements.iter().map(|(a, i)| (a.as_str(), *i)).collect();
    let mut expected = expected.to_vec();
    found.sort_unstable();
    expected.sort_unstable();
    assert_eq!(found, expected, "'{}' mismatches", pair.name);
}
