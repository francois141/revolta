//! Specs that must be rejected, each with the specific error, located at its cause.

mod common;

use common::{compile_error, extract, pointed_at};
use revolta_spec::ErrorKind;

const HEADER: &str = "dims M, N\ninput a[M, N], b[N], c[M]\noutput y[M, N]\n";

fn error_in_body(body: &str) -> (String, revolta_spec::SpecError) {
    let source = format!("{HEADER}{body}");
    let error = compile_error(&source);
    (source, error)
}

#[test]
fn an_unknown_name_points_at_itself() {
    let (source, error) = error_in_body("y = a + bb + b + c[0]");
    assert!(
        matches!(&error.kind, ErrorKind::UnknownName(name) if name == "bb"),
        "{error}"
    );
    assert_eq!(pointed_at(&source, &error), "bb");
}

#[test]
fn an_input_never_read_is_an_error_at_its_declaration() {
    let (source, error) = error_in_body("y = a + b");
    assert!(
        matches!(&error.kind, ErrorKind::Unused(name) if name == "c"),
        "{error}"
    );
    assert_eq!(pointed_at(&source, &error), "c");
}

#[test]
fn an_output_never_defined_is_an_error() {
    let source = "dims N\ninput x[N]\noutput y[N], z[N]\ny = x";
    let error = compile_error(source);
    assert!(
        matches!(&error.kind, ErrorKind::MissingDefinition(t) if t.0 == "z"),
        "{error}"
    );
}

#[test]
fn an_output_is_read_only_after_its_definition() {
    let source = "dims N\ninput x[N]\noutput y[N], z[N]\nz = y + x\ny = x";
    let error = compile_error(source);
    assert!(
        matches!(&error.kind, ErrorKind::UsedBeforeDefinition(n) if n == "y"),
        "{error}"
    );

    let reordered = "dims N\ninput x[N]\noutput y[N], z[N]\ny = x\nz = y + x";
    assert!(revolta_spec::compile(reordered).is_ok());
}

#[test]
fn inputs_and_names_are_defined_once() {
    let (_, error) = error_in_body("a = b\ny = a");
    assert!(
        matches!(&error.kind, ErrorKind::NotDefinable(n) if n == "a"),
        "{error}"
    );

    let (_, error) = error_in_body("y = a + b + c[0]\ny = a");
    assert!(
        matches!(&error.kind, ErrorKind::DuplicateName(n) if n == "y"),
        "{error}"
    );

    let (_, error) = error_in_body("relu(x) = x\ny = relu(a) + b + c[0]");
    assert!(
        matches!(&error.kind, ErrorKind::DuplicateName(n) if n == "relu"),
        "{error}"
    );
}

#[test]
fn broadcasting_aligns_trailing_axes_only() {
    let (_, error) = error_in_body("y = a + c + b");
    assert!(
        matches!(&error.kind, ErrorKind::ShapeMismatch { left, right }
        if left == "[M, N]" && right == "[M]"),
        "{error}"
    );

    let source = format!("{HEADER}y[i, j] = a[i, j] + b[j] + c[i]");
    assert!(revolta_spec::compile(&source).is_ok());
}

#[test]
fn a_bare_for_needs_a_subscript_to_infer_its_range() {
    let (source, error) = error_in_body("y[i, j] = sum(a[i, k + 0] for k) + b[j] + c[i]");
    assert!(
        matches!(&error.kind, ErrorKind::UnknownRange(var) if var.0 == "k"),
        "{error}"
    );
    assert_eq!(pointed_at(&source, &error), "for k");

    let (_, error) = error_in_body("y[i, j] = sum(a[k, j] * b[k] for k) + c[i]");
    assert!(
        matches!(&error.kind, ErrorKind::ConflictingRanges { first, second, .. }
        if first == "M" && second == "N"),
        "{error}"
    );
}

#[test]
fn a_definitions_variables_match_its_axes() {
    let (_, error) = error_in_body("y[i] = a[i, 0] + b[0] + c[i]");
    assert!(
        matches!(
            &error.kind,
            ErrorKind::DefinitionArity {
                rank: 2,
                found: 1,
                ..
            }
        ),
        "{error}"
    );
}

#[test]
fn subscripts_are_integers() {
    let (source, error) = error_in_body("y[i, j] = a[i, b[j]] + c[i]");
    assert!(matches!(error.kind, ErrorKind::NotAnInteger(_)), "{error}");
    assert_eq!(pointed_at(&source, &error), "b[j]");
}

#[test]
fn comparisons_and_conditions_go_together() {
    let (_, error) = error_in_body("y = (a > 0) + b + c[0]");
    assert!(
        matches!(error.kind, ErrorKind::ComparisonOutsideWhere),
        "{error}"
    );
}

#[test]
fn an_exponent_is_a_non_negative_literal() {
    let (_, error) = error_in_body("y = a ** b + c[0]");
    assert!(matches!(error.kind, ErrorKind::InvalidExponent), "{error}");
}

#[test]
fn a_function_cannot_call_itself() {
    let (_, error) = error_in_body("f(x) = f(x) + 1\ny = f(a) + b + c[0]");
    assert!(
        matches!(&error.kind, ErrorKind::RecursiveFunction(n) if n == "f"),
        "{error}"
    );
}

#[test]
fn a_function_sees_only_its_parameters() {
    let (_, error) = error_in_body("f(x) = x + b\ny = f(a) + c[0]");
    assert!(
        matches!(&error.kind, ErrorKind::UnknownName(n) if n == "b"),
        "{error}"
    );
}

#[test]
fn an_intermediate_of_unknown_extent_is_read_element_by_element() {
    let (_, error) = error_in_body("r[k] = b[N - 1 - k]\ny = a + r + c[0]");
    assert!(
        matches!(&error.kind, ErrorKind::UnknownShape(n) if n == "r"),
        "{error}"
    );

    let source = format!("{HEADER}r[k] = b[N - 1 - k]\ny = a + r[:N] + c[0]");
    assert!(revolta_spec::compile(&source).is_ok());
}

#[test]
fn a_reshape_keeps_the_element_count_once_dims_have_values() {
    let source = "dims H, S\ninput x[H]\noutput y[H // S, S]\ny = x.reshape(H // S, S)";
    assert!(extract(source, &[("H", 6), ("S", 2)]).is_ok());

    let error = extract(source, &[("H", 5), ("S", 2)]).unwrap_err();
    assert!(
        matches!(error.kind, ErrorKind::SizeMismatch { left: 5, right: 4 }),
        "{error}"
    );
    assert_eq!(pointed_at(source, &error), "x.reshape(H // S, S)");
}

#[test]
fn every_dim_needs_a_value() {
    let error = extract("dims N\ninput x[N]\noutput y[N]\ny = x", &[]).unwrap_err();
    assert!(
        matches!(&error.kind, ErrorKind::MissingDimValue(d) if d.0 == "N"),
        "{error}"
    );
}
