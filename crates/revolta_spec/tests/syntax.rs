//! Statements, line breaks, comments and literals.

mod common;

use common::{compile_error, pointed_at, printed, unfolded};
use revolta_spec::ErrorKind;

#[test]
fn a_statement_continues_inside_brackets_and_around_operators() {
    let one_line = "dims N\ninput a[N], b[N]\noutput out[N]\nout[i] = (a[i] + b[i]) * a[i] - b[i]";
    let broken = "dims N
input a[N],
      b[N]
output out[N]

out[i] = (a[i]
          + b[i]) *
         a[i]
       - b[i]";

    let sizes = [("N", 2)];
    assert_eq!(
        printed(&unfolded(one_line, &sizes)),
        printed(&unfolded(broken, &sizes))
    );
}

#[test]
fn comments_run_to_the_end_of_the_line() {
    let source = "# a header
dims N   # the length
input x[N]
output y[N]
y = 2 * x  # doubled";
    assert_eq!(
        printed(&unfolded(source, &[("N", 1)])),
        ["y[0] = (2 * x[0])"]
    );
}

#[test]
fn numbers_may_have_fractions_and_exponents() {
    let source = "dims N\ninput x[N]\noutput y[N]\ny = x * 2.5e-1 + .5 + 1E2";
    assert_eq!(
        printed(&unfolded(source, &[("N", 1)])),
        ["y[0] = (((x[0] * 0.25) + 0.5) + 100)"]
    );
}

#[test]
fn two_expressions_on_one_line_are_an_error_at_the_second() {
    let source = "dims N\ninput x[N]\noutput y[N]\ny = x x";
    let error = compile_error(source);
    assert!(
        matches!(error.kind, ErrorKind::UnexpectedToken { .. }),
        "{error}"
    );
    assert_eq!(pointed_at(source, &error), "x");
    assert_eq!(error.span.unwrap().start, source.len() - 1);
}

#[test]
fn an_unknown_character_is_located() {
    let source = "dims N\ninput x[N]\noutput y[N]\ny = x $ 2";
    let error = compile_error(source);
    assert!(
        matches!(error.kind, ErrorKind::UnexpectedChar('$')),
        "{error}"
    );
    assert_eq!(pointed_at(source, &error), "$");
}

#[test]
fn operators_bind_as_in_python() {
    let source = "dims N\ninput x[N]\noutput y[N]\ny = -x ** 2 + 3 * x / 2";
    assert_eq!(
        printed(&unfolded(source, &[("N", 1)])),
        ["y[0] = ((-(x[0] * x[0])) + ((3 * x[0]) / 2))"]
    );
}

#[test]
fn a_number_may_end_with_a_point() {
    let source = "dims N\ninput x[N]\noutput y[N]\neps = 1.\ny = x * eps + 2.";
    assert_eq!(
        printed(&unfolded(source, &[("N", 1)])),
        ["y[0] = ((x[0] * 1) + 2)"]
    );

    let exponents = "dims N\ninput x[N]\noutput y[N]\ny = x * 1.e2 + 5.E-1";
    assert_eq!(
        printed(&unfolded(exponents, &[("N", 1)])),
        ["y[0] = ((x[0] * 100) + 0.5)"]
    );
}

#[test]
fn a_float_literal_is_finite() {
    let source = "dims N\ninput x[N]\noutput y[N]\ny = x * 1e400";
    let error = compile_error(source);
    assert!(matches!(error.kind, ErrorKind::InvalidNumber(_)), "{error}");
    assert_eq!(pointed_at(source, &error), "1e400");
}

#[test]
fn an_integer_literal_fits_in_64_bits() {
    let source = "dims N\ninput x[N]\noutput y[N]\ny = x + 18446744073709551615";
    let error = compile_error(source);
    assert!(matches!(error.kind, ErrorKind::IntegerOverflow), "{error}");
    assert_eq!(pointed_at(source, &error), "18446744073709551615");

    let largest = "dims N\ninput x[N]\noutput y[N]\ny = x + 9223372036854775807";
    assert!(revolta_spec::compile(largest).is_ok());
}

#[test]
fn nesting_is_limited_so_checking_never_exhausts_the_stack() {
    let header = "dims N\ninput x[N]\noutput y[N]\ny = ";
    let too_deep = [
        format!("{header}{}x{}", "(".repeat(200), ")".repeat(200)),
        format!("{header}{}x", "-".repeat(200)),
        format!("{header}x{}", " + x".repeat(5000)),
    ];
    for source in &too_deep {
        let error = compile_error(source);
        assert!(matches!(error.kind, ErrorKind::WrittenTooDeep), "{error}");
    }

    let deep = [
        format!("{header}{}x{}", "(".repeat(60), ")".repeat(60)),
        format!("{header}x{}", " + x".repeat(120)),
    ];
    for source in &deep {
        assert_eq!(unfolded(source, &[("N", 1)]).outputs[0].1.len(), 1);
    }
}
