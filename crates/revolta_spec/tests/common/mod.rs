//! Helpers shared by the spec tests.

#![allow(dead_code)]

use std::collections::HashMap;

use revolta_equivalence::{EquivCheckOptions, EquivOutcome, check_output_equivalence};
use revolta_expr::{FullOutputs, Lowering};
use revolta_spec::SpecError;

pub fn dims(values: &[(&str, u64)]) -> HashMap<String, u64> {
    values.iter().map(|&(d, v)| (d.to_string(), v)).collect()
}

pub fn indices(values: &[(&str, &[i64])]) -> HashMap<String, Vec<i64>> {
    values
        .iter()
        .map(|&(t, v)| (t.to_string(), v.to_vec()))
        .collect()
}

pub fn extract(source: &str, values: &[(&str, u64)]) -> Result<FullOutputs, SpecError> {
    revolta_spec::extract_expressions(source, &dims(values), &HashMap::new())
}

pub fn unfolded(source: &str, values: &[(&str, u64)]) -> FullOutputs {
    extract(source, values).unwrap_or_else(|e| panic!("{e} at {:?}\n{source}", e.span))
}

/// Every output element, printed, in output order.
pub fn printed(outputs: &FullOutputs) -> Vec<String> {
    let arena = &outputs.arena;
    outputs
        .outputs
        .iter()
        .flat_map(|(array, elements)| {
            elements
                .iter()
                .map(move |&(index, id)| format!("{array}[{index}] = {}", arena.display_expr(id)))
        })
        .collect()
}

/// The error of compiling `source`, which must fail.
pub fn compile_error(source: &str) -> SpecError {
    match revolta_spec::compile(source) {
        Ok(_) => panic!("expected an error compiling\n{source}"),
        Err(error) => error,
    }
}

/// The text `error` points at in `source`.
pub fn pointed_at<'a>(source: &'a str, error: &SpecError) -> &'a str {
    let span = error.span.expect("a located error");
    &source[span.start..span.end]
}

/// The equivalence checker's verdict on two specs' outputs.
pub fn outcome(a: &FullOutputs, b: &FullOutputs) -> EquivOutcome {
    let (a, b) = (
        a.lower(Lowering::Folded).unwrap(),
        b.lower(Lowering::Folded).unwrap(),
    );
    let arrays: Vec<String> = a.outputs.iter().map(|(name, _)| name.clone()).collect();
    check_output_equivalence(&a, &b, &arrays, &EquivCheckOptions::default())
        .expect("the check runs")
        .outcome
}

pub fn assert_equivalent(a: &FullOutputs, b: &FullOutputs) {
    let outcome = outcome(a, b);
    assert!(matches!(outcome, EquivOutcome::Equivalent), "{outcome:?}");
}
