//! Specs that must be rejected, each with the specific error, located at its cause.

mod common;

use common::{compile_error, extract, pointed_at};
use revolta_spec::ErrorKind;
use revolta_spec::error::NameKind;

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
        matches!(&error.kind, ErrorKind::UsedBeforeDefinition(n) if n.0 == "y"),
        "{error}"
    );

    let reordered = "dims N\ninput x[N]\noutput y[N], z[N]\ny = x\nz = y + x";
    assert!(revolta_spec::compile(reordered).is_ok());
}

#[test]
fn inputs_and_names_are_defined_once() {
    let (_, error) = error_in_body("a = b\ny = a");
    assert!(
        matches!(&error.kind, ErrorKind::NotDefinable { name, kind: NameKind::Input } if name == "a"),
        "{error}"
    );

    let (_, error) = error_in_body("y = a + b + c[0]\ny = a");
    assert!(
        matches!(&error.kind, ErrorKind::DuplicateName(n) if n == "y"),
        "{error}"
    );

    let (_, error) = error_in_body("y[i, j] = a[i, j] + b[j]\ny[i, j] = a[i, j]");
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
        matches!(&error.kind, ErrorKind::UnknownRange(var) if var.name == "k"),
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
fn an_exponent_is_a_small_constant_integer() {
    for body in [
        "y = a ** b + c[0]",
        "y = a ** 65 + b + c[0]",
        "y = a ** -1 + b + c[0]",
        "y = a ** 0 + b + c[0]",
        "y = a ** (2 ** 64) + b + c[0]",
        "y = a ** (4611686018427387904 * 4 + 2) + b + c[0]",
    ] {
        let (_, error) = error_in_body(body);
        assert!(
            matches!(error.kind, ErrorKind::InvalidExponent),
            "{body}: {error}"
        );
    }

    let (source, error) = error_in_body("y = a ** zz + b + c[0]");
    assert!(
        matches!(&error.kind, ErrorKind::UnknownName(n) if n == "zz"),
        "{error}"
    );
    assert_eq!(pointed_at(&source, &error), "zz");

    let folded = "dims N\ninput x[N]\noutput y[N], z[N]\ny = x ** 2 ** 2\nz = x ** 4";
    let outputs = common::printed(&common::unfolded(folded, &[("N", 1)]));
    assert_eq!(outputs[0].replace('y', "z"), outputs[1]);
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
fn a_function_calls_only_functions_defined_before_it() {
    let (source, error) = error_in_body("f(p) = g(p) + 1\ng(p) = p * 2\ny = f(a) + b + c[0]");
    assert!(
        matches!(&error.kind, ErrorKind::CalledBeforeDefinition { caller, function }
            if caller == "f" && function == "g"),
        "{error}"
    );
    assert_eq!(pointed_at(&source, &error), "g(p)");

    let mutual = "f(p) = g(p)\ng(p) = f(p)\ny = g(a) + b + c[0]";
    let (_, error) = error_in_body(mutual);
    assert!(
        matches!(error.kind, ErrorKind::CalledBeforeDefinition { .. }),
        "{error}"
    );

    let ordered = format!("{HEADER}g(p) = p * 2\nf(p) = g(p) + relu(p)\ny = f(a) + b + c[0]");
    assert!(revolta_spec::compile(&ordered).is_ok());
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
        matches!(&error.kind, ErrorKind::UnknownShape(n) if n.0 == "r"),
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

#[test]
fn slice_bounds_and_reshaped_extents_are_not_negative() {
    let source = "dims N\ninput x[N]\noutput s\ns = sum(x[:-1])";
    let error = compile_error(source);
    assert!(matches!(error.kind, ErrorKind::NegativeSize(-1)), "{error}");

    let source = "dims N\ninput padded x[N]\noutput s\ns = sum(x[-2:])";
    let error = compile_error(source);
    assert!(matches!(error.kind, ErrorKind::NegativeSize(-2)), "{error}");
    assert_eq!(pointed_at(source, &error), "-2");

    let source = "dims N\ninput x[N]\noutput s\ns = sum(x.reshape(-2, -3))";
    let error = compile_error(source);
    assert!(matches!(error.kind, ErrorKind::NegativeSize(-2)), "{error}");

    let source = "dims N\ninput x[N]\noutput s\ns = sum(x[:N - 5])";
    let error = extract(source, &[("N", 4)]).unwrap_err();
    assert!(matches!(error.kind, ErrorKind::NegativeSize(-1)), "{error}");
    assert!(extract(source, &[("N", 6)]).is_ok());
}

#[test]
fn a_definition_binds_each_variable_once() {
    let source = "dims N\ninput x[N]\noutput y[N, N]\ny[i, i] = x[i]";
    let error = compile_error(source);
    assert!(
        matches!(&error.kind, ErrorKind::DuplicateName(n) if n == "i"),
        "{error}"
    );
}

#[test]
fn arguments_bind_as_in_python() {
    let header = "dims N\ninput x[N]\noutput y[N]\n";
    let compile = |body: &str| compile_error(&format!("{header}{body}"));

    let error = compile("y = softplus(x, x=3)");
    assert!(
        matches!(&error.kind, ErrorKind::RepeatedArgument { argument, .. } if argument == "x"),
        "{error}"
    );
    let error = compile("y = softplus(x, threshold=1, threshold=2)");
    assert!(
        matches!(error.kind, ErrorKind::RepeatedArgument { .. }),
        "{error}"
    );
    let error = compile("f(a, b) = a + b\ny = f(b=x, 1.0)");
    assert!(
        matches!(error.kind, ErrorKind::PositionalAfterKeyword),
        "{error}"
    );
    let error = compile("y = x + sum(dim=x[k] for k)");
    assert!(
        matches!(error.kind, ErrorKind::GeneratorWithArguments),
        "{error}"
    );

    let error = compile("f(a, b) = a + b\ny = f(x)");
    assert!(
        matches!(&error.kind, ErrorKind::MissingArgument { parameter, .. } if parameter == "b"),
        "{error}"
    );
}

#[test]
fn names_the_language_reserves_cannot_be_bound() {
    let header = "dims N\ninput x[N]\noutput y[N]\n";
    for body in [
        "f(unwritten) = unwritten\ny = f(x)",
        "y[sum] = x[sum]",
        "y = x + sum(x[exp] for exp)",
    ] {
        let error = compile_error(&format!("{header}{body}"));
        assert!(
            matches!(error.kind, ErrorKind::ReservedName(_)),
            "{body}: {error}"
        );
    }
}

#[test]
fn a_mean_range_cannot_depend_on_its_other_variables() {
    let header = "dims N\ninput x[N, N]\noutput s\n";
    let source = format!("{header}s = mean(x[i, j] for i in range(N) for j in range(i))");
    let error = compile_error(&source);
    assert!(
        matches!(error.kind, ErrorKind::DependentMeanRange),
        "{error}"
    );
    assert_eq!(pointed_at(&source, &error), "for j in range(i)");

    let summed = format!("{header}s = sum(x[i, j] for i in range(N) for j in range(i))");
    assert!(revolta_spec::compile(&summed).is_ok());
}

#[test]
fn slice_bounds_are_built_from_dims_and_literals() {
    let (source, error) = error_in_body("y[i, j] = sum(a[i, :j]) + b[j] + c[i]");
    assert!(matches!(error.kind, ErrorKind::NotAnExtent(_)), "{error}");
    assert_eq!(pointed_at(&source, &error), "j");
}

#[test]
fn a_spec_declares_an_output() {
    for source in ["", "# only a comment\n", "dims N\ninput x[N]\nf(v) = v"] {
        let error = compile_error(source);
        assert!(
            matches!(error.kind, ErrorKind::NoOutputs),
            "{source:?}: {error}"
        );
    }
}

#[test]
fn a_gather_never_moves_its_axes() {
    let header = "dims A, B, C, K\ninput x[A, B, C]\nindex off[K]\n";
    let reordered = format!("{header}output y[B, K]\ny = x[0, :, off]");
    let error = compile_error(&reordered);
    assert!(matches!(error.kind, ErrorKind::ReorderedGather), "{error}");

    let in_place = format!("{header}output y[A, K]\ny = x[:, 0, off]");
    assert!(revolta_spec::compile(&in_place).is_ok());
}

#[test]
fn a_definition_too_large_to_check_is_an_error() {
    let nested = format!(
        "f(a) = a * a * a * a * a * a * a * a\ny = {}x{}",
        "f(".repeat(6),
        ")".repeat(6)
    );
    let source = format!("dims N\ninput x[N]\noutput y[N]\n{nested}");
    let error = compile_error(&source);
    assert!(matches!(error.kind, ErrorKind::TooLarge), "{error}");
}

#[test]
fn only_a_named_tensor_is_read_element_by_element() {
    let header = "input x[4]\noutput y[1]\n";
    for body in [
        "y[i] = x.reshape(2, 2)[i + 2, 0]",
        "y[i] = x[1:3][i + 2]",
        "y = sum(x.reshape(2, 2)[0, k] for k in range(2))",
    ] {
        let error = compile_error(&format!("{header}{body}"));
        assert!(
            matches!(error.kind, ErrorKind::SubscriptedExpression),
            "{body}: {error}"
        );
    }

    let named = format!("{header}r = x.reshape(2, 2)\ny[i] = r[i + 2, 0]");
    let error = extract(&named, &[]).unwrap_err();
    assert!(
        matches!(error.kind, ErrorKind::IndexOutOfBounds { .. }),
        "{error}"
    );

    let sliced = "input x[4]\noutput y[1]\ny = x[1:3][0:1]";
    assert!(revolta_spec::compile(sliced).is_ok());
}

#[test]
fn a_slice_ends_within_its_axis() {
    let constant = "input x[4]\noutput y[3]\ny = x[1:5]";
    let error = compile_error(constant);
    assert!(
        matches!(error.kind, ErrorKind::SliceBeyondAxis { end: 5, extent: 4 }),
        "{error}"
    );
    assert_eq!(pointed_at(constant, &error), "5");

    let sized = "dims M, N\ninput x[N]\noutput y[M - 1]\ny = x[1:M]";
    let error = extract(sized, &[("M", 6), ("N", 4)]).unwrap_err();
    assert!(
        matches!(error.kind, ErrorKind::SliceBeyondAxis { .. }),
        "{error}"
    );
    assert!(extract(sized, &[("M", 4), ("N", 4)]).is_ok());
}

#[test]
fn a_reduction_lists_each_axis_once() {
    let (source, error) = error_in_body("y = a + sum(a, dim=(1, -1)) + b + c[0]");
    assert!(matches!(error.kind, ErrorKind::RepeatedAxis(1)), "{error}");
    assert_eq!(pointed_at(&source, &error), "-1");
}

/// `n` intermediates and `n` functions, each built on the one before.
fn chains(n: usize) -> [String; 2] {
    let header = "dims N\ninput x[N]\noutput y[N]\n";
    let intermediates: String = (1..=n)
        .map(|k| format!("t{k} = t{} + 1\n", k - 1))
        .collect();
    let functions: String = (1..=n)
        .map(|k| format!("f{k}(a) = f{}(a) + 1\n", k - 1))
        .collect();
    [
        format!("{header}t0 = x\n{intermediates}y = t{n}"),
        format!("{header}f0(a) = a\n{functions}y = f{n}(x)"),
    ]
}

#[test]
fn definitions_and_functions_build_on_each_other_a_bounded_number_of_times() {
    let [definitions, functions] = chains(300);
    let error = extract(&definitions, &[("N", 1)]).unwrap_err();
    assert!(
        matches!(error.kind, ErrorKind::DefinitionsTooDeep),
        "{error}"
    );
    let error = extract(&functions, &[("N", 1)]).unwrap_err();
    assert!(matches!(error.kind, ErrorKind::InlinedTooDeep), "{error}");
    for shallow in chains(30) {
        assert!(extract(&shallow, &[("N", 1)]).is_ok(), "{shallow}");
    }
}

#[test]
fn a_spec_too_long_to_check_is_an_error_not_a_crash() {
    let header = "dims N\ninput x[N]\noutput y\n";
    let generators: String = (0..2000)
        .map(|g| format!(" for g{g} in range(1)"))
        .collect();
    let sum_terms = vec!["x[0]"; 300_000].join(" + ");
    let error = compile_error(&format!("{header}y = sum(x[0]{generators})"));
    assert!(
        matches!(error.kind, ErrorKind::TooManyForClauses),
        "{error}"
    );

    let deep = [
        format!("{header}y = {sum_terms}"),
        format!("{header}y = sum(x{})", ".T".repeat(300_000)),
    ];
    for source in deep {
        let error = compile_error(&source);
        assert!(matches!(error.kind, ErrorKind::WrittenTooDeep), "{error}");
    }

    let parts = vec!["x"; 65].join(", ");
    let error = compile_error(&format!("{header}y = sum(cat({parts}))"));
    assert!(
        matches!(error.kind, ErrorKind::ArgumentCount { found: 65, .. }),
        "{error}"
    );

    let doubling: String = (1..32)
        .map(|k| format!("f{k}(a) = f{}(a) - f{}(a)\n", k - 1, k - 1))
        .collect();
    let source = format!("dims N\ninput x[N]\noutput y[N]\nf0(a) = a\n{doubling}y = f31(x)");
    let error = compile_error(&source);
    assert!(matches!(error.kind, ErrorKind::TooMuchChecking), "{error}");
}

#[test]
fn extents_with_many_factors_compile_quickly() {
    let dims: Vec<String> = (0..16).map(|k| format!("A{k}, B{k}")).collect();
    let factors: Vec<String> = (0..16).map(|k| format!("(A{k} + B{k})")).collect();
    let product = factors.join(" * ");
    let source = format!(
        "dims {}\ninput x[{product}]\noutput y[{product}]\ny = x + 1",
        dims.join(", ")
    );
    assert!(revolta_spec::compile(&source).is_ok());
}

#[test]
fn a_name_that_is_not_a_value_says_what_it_is() {
    let (source, error) = error_in_body("y = a * relu + b + c[0]");
    assert!(
        matches!(&error.kind, ErrorKind::FunctionAsValue(n) if n == "relu"),
        "{error}"
    );
    assert_eq!(pointed_at(&source, &error), "relu");

    let (_, error) = error_in_body("y = a * sum + b + c[0]");
    assert!(
        matches!(&error.kind, ErrorKind::FunctionAsValue(n) if n == "sum"),
        "{error}"
    );

    let (_, error) = error_in_body("y = a + range(3) + b + c[0]");
    assert!(matches!(error.kind, ErrorKind::MisplacedRange), "{error}");
}

#[test]
fn a_tensor_has_only_its_own_methods() {
    for body in ["y = a.foo + b + c[0]", "y = a.foo(1) + b + c[0]"] {
        let (source, error) = error_in_body(body);
        assert!(
            matches!(&error.kind, ErrorKind::UnknownMethod(n) if n == "foo"),
            "{body}: {error}"
        );
        assert_eq!(pointed_at(&source, &error), "foo");
    }
}

#[test]
fn an_argument_count_error_names_the_count() {
    let (_, error) = error_in_body("y = a + exp(b, b) + c[0]");
    let message = error.to_string();
    assert!(
        message.contains("'exp' takes 1 argument, but 2 were given"),
        "{message}"
    );

    let (_, error) = error_in_body("y = a + gather(b, b) + c[0]");
    assert!(
        matches!(&error.kind, ErrorKind::MissingArgument { function, parameter }
            if function == "gather" && parameter == "dim"),
        "{error}"
    );

    let (_, error) = error_in_body("f(p) = p\ny = f(a, a, dim=0) + b + c[0]");
    assert!(
        matches!(&error.kind, ErrorKind::UnknownKeyword { keyword, .. } if keyword == "dim"),
        "{error}"
    );
    let (_, error) = error_in_body("f(p, q=p) = p + q\ny = f(a) + b + c[0]");
    assert!(
        matches!(&error.kind, ErrorKind::UnknownName(n) if n == "p"),
        "{error}"
    );
    let (_, error) = error_in_body("f(p) = p\ny = f(a, a) + b + c[0]");
    assert!(
        matches!(error.kind, ErrorKind::ArgumentCount { found: 2, .. }),
        "{error}"
    );
}

#[test]
fn a_name_that_is_not_a_tensor_cannot_be_defined() {
    let cases = [
        ("M = a\ny = a + b + c[0]", NameKind::Dim),
        ("y = a + b + c[0]\nrelu = a", NameKind::Function),
    ];
    for (body, expected) in cases {
        let (_, error) = error_in_body(body);
        assert!(
            matches!(error.kind, ErrorKind::NotDefinable { kind, .. } if kind == expected),
            "{body}: {error}"
        );
    }
}

#[test]
fn errors_about_the_whole_spec_come_in_source_order() {
    let outputs: String = (0..20).map(|k| format!(", z{k}[N]")).collect();
    let source = format!("dims N\ninput x[N]\noutput y[N]{outputs}\ny = x");
    for _ in 0..8 {
        let error = compile_error(&source);
        assert!(
            matches!(&error.kind, ErrorKind::MissingDefinition(t) if t.0 == "z0"),
            "{error}"
        );
    }

    let inputs: String = (0..20).map(|k| format!(", w{k}[N]")).collect();
    let source = format!("dims N\ninput x[N]{inputs}\noutput y[N]\ny = x");
    for _ in 0..8 {
        let error = compile_error(&source);
        assert!(
            matches!(&error.kind, ErrorKind::Unused(n) if n == "w0"),
            "{error}"
        );
    }
}
