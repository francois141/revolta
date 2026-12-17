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
