//! Unfolding at concrete sizes: index tensors, conditions on indices, `unwritten`,
//! intermediates, padding and bounds.

mod common;

use std::collections::HashMap;

use common::{dims, extract, indices, printed, unfolded};
use revolta_expr::symbolic_full::ExprNode;
use revolta_spec::{ErrorKind, Sample, SpecError};

const GATHER: &str = "dims P, F, K
input data[P, F]
index offsets[K]
output out[P, K]
out[p, i] = data[p, offsets[i]]";

fn gather(
    source: &str,
    sizes: &[(&str, u64)],
    given: &[(&str, &[i64])],
) -> Result<Vec<String>, SpecError> {
    let outputs = revolta_spec::extract_expressions(source, &dims(sizes), &indices(given))?;
    Ok(printed(&outputs))
}

#[test]
fn a_subscript_reads_an_index_tensors_integers() {
    let outputs = gather(
        GATHER,
        &[("P", 2), ("F", 3), ("K", 2)],
        &[("offsets", &[2, 0])],
    )
    .unwrap();
    assert_eq!(
        outputs,
        [
            "out[0] = data[2]",
            "out[1] = data[0]",
            "out[2] = data[5]",
            "out[3] = data[3]"
        ]
    );
}

#[test]
fn a_range_may_end_at_an_index_tensors_integer() {
    let source = "dims N, K\ninput a[N]\nindex ends[K]\noutput out[K]
out[i] = sum(a[k] for k in range(ends[i]))";
    let outputs = gather(source, &[("N", 3), ("K", 2)], &[("ends", &[1, 3])]).unwrap();
    assert_eq!(
        outputs,
        [
            "out[0] = (0 + a[0])",
            "out[1] = (((0 + a[0]) + a[1]) + a[2])"
        ]
    );
}

#[test]
fn reads_outside_either_tensor_are_errors() {
    let sizes = [("P", 1), ("F", 3), ("K", 2)];
    let error = gather(GATHER, &sizes, &[("offsets", &[0, 3])]).unwrap_err();
    assert!(
        matches!(&error.kind, ErrorKind::IndexOutOfBounds { tensor, index, .. }
        if tensor.0 == "data" && index[..] == [0, 3]),
        "{error}"
    );

    let shifted = GATHER.replace("offsets[i]", "offsets[i + 1]");
    let error = gather(&shifted, &sizes, &[("offsets", &[0, 1])]).unwrap_err();
    assert!(
        matches!(&error.kind, ErrorKind::IndexOutOfBounds { tensor, .. }
        if tensor.0 == "offsets"),
        "{error}"
    );
}

#[test]
fn an_index_tensors_integers_are_given_one_per_element() {
    let sizes = [("P", 1), ("F", 3), ("K", 2)];
    let error = gather(GATHER, &sizes, &[]).unwrap_err();
    assert!(
        matches!(&error.kind, ErrorKind::MissingIndices(t) if t.0 == "offsets"),
        "{error}"
    );

    let error = gather(GATHER, &sizes, &[("offsets", &[0])]).unwrap_err();
    assert!(
        matches!(
            error.kind,
            ErrorKind::IndicesLength {
                expected: 2,
                found: 1,
                ..
            }
        ),
        "{error}"
    );

    let error = gather(
        GATHER,
        &sizes,
        &[("offsets", &[0, 1]), ("data", &[0, 0, 0])],
    )
    .unwrap_err();
    assert!(
        matches!(&error.kind, ErrorKind::NotAnIndexTensor(t) if t == "data"),
        "{error}"
    );
}

#[test]
fn an_index_tensor_read_as_a_value_is_its_integer() {
    let source = "dims K\nindex offsets[K]\noutput out[K]\nout = offsets";
    let outputs = gather(source, &[("K", 2)], &[("offsets", &[7, 9])]).unwrap();
    assert_eq!(outputs, ["out[0] = 7", "out[1] = 9"]);
}

#[test]
fn an_index_condition_builds_only_its_taken_branch() {
    let source = "dims N\ninput x[N]\noutput out[N]\nout[i] = where(i < 2, x[i + 2], x[i])";
    let outputs = unfolded(source, &[("N", 4)]);
    assert_eq!(
        printed(&outputs),
        [
            "out[0] = x[2]",
            "out[1] = x[3]",
            "out[2] = x[2]",
            "out[3] = x[3]"
        ]
    );
}

#[test]
fn a_condition_on_values_builds_both_branches() {
    let source = "dims N\ninput x[N]\noutput out[N]\nout[i] = where(1.0 > 2.0, x[i + 2], x[i])";
    let error = extract(source, &[("N", 4)]).unwrap_err();
    assert!(
        matches!(&error.kind, ErrorKind::IndexOutOfBounds { tensor, .. } if tensor.0 == "x"),
        "{error}"
    );
}

#[test]
fn unwritten_elements_leave_the_footprint() {
    let source = "dims N\ninput x[N]\noutput out[N]\nout[i] = where(i < 2, x[i], unwritten)";
    let spec = revolta_spec::compile(source).unwrap();
    let instance = revolta_spec::instantiate(&spec, &dims(&[("N", 4)]), &HashMap::new()).unwrap();

    let footprint = revolta_spec::footprint(&instance).unwrap();
    assert_eq!(footprint[0].1, [0, 1]);
    let outputs = revolta_spec::unfold(&instance, Sample::All).unwrap();
    let written: Vec<u64> = outputs.outputs[0].1.iter().map(|&(i, _)| i).collect();
    assert_eq!(written, [0, 1]);
}

#[test]
fn unwritten_is_only_an_output_elements_whole_value() {
    let misplaced = [
        "out[i] = x[i] + unwritten",
        "t[i] = where(i < 1, x[i], unwritten)\nout[i] = t[i]",
        "out[i] = where(x[i] > 0, x[i], unwritten)",
        "out[i] = where(i < 1.5, x[i], unwritten)",
    ];
    for body in misplaced {
        let source = format!("dims N\ninput x[N]\noutput out[N]\n{body}");
        let error = revolta_spec::compile(&source).unwrap_err();
        assert!(
            matches!(error.kind, ErrorKind::MisplacedUnwritten),
            "{body}: {error}"
        );
        assert_eq!(common::pointed_at(&source, &error), "unwritten");
    }
}

#[test]
fn an_intermediate_element_is_built_once_however_often_it_is_read() {
    let source = "dims N\ninput x[N]\noutput out[N]\nt = x + 1\nout = t * t";
    let outputs = unfolded(source, &[("N", 2)]);
    for &(_, root) in &outputs.outputs[0].1 {
        let ExprNode::Mul(a, b) = *outputs.arena.node(root) else {
            panic!("out is t * t");
        };
        assert_eq!(a, b);
        assert!(matches!(outputs.arena.node(a), ExprNode::Add(..)));
    }
}

#[test]
fn a_padded_input_reads_zero_outside_its_shape() {
    let source = "dims N\ninput padded x[N]\noutput out[N]\nout[i] = x[i - 1] + x[i + 1]";
    let outputs = unfolded(source, &[("N", 2)]);
    assert_eq!(
        printed(&outputs),
        ["out[0] = (0 + x[1])", "out[1] = (x[0] + 0)"]
    );

    let unpadded = source.replace("input padded", "input");
    let error = extract(&unpadded, &[("N", 2)]).unwrap_err();
    assert!(
        matches!(error.kind, ErrorKind::IndexOutOfBounds { .. }),
        "{error}"
    );
}

#[test]
fn a_spec_compiles_once_and_instantiates_at_many_sizes() {
    let spec = revolta_spec::compile("dims M, N\ninput a[M, N]\noutput y[N, M]\ny = a.T").unwrap();
    for (m, n) in [(2, 3), (4, 1)] {
        let instance =
            revolta_spec::instantiate(&spec, &dims(&[("M", m), ("N", n)]), &HashMap::new());
        let outputs = revolta_spec::unfold(&instance.unwrap(), Sample::All).unwrap();
        assert_eq!(outputs.outputs[0].1.len() as u64, m * n);
    }
}

#[test]
fn a_sample_keeps_the_first_elements_of_each_output() {
    let spec = revolta_spec::compile("dims N\ninput a[N]\noutput y[N]\ny = exp(a)").unwrap();
    let instance = revolta_spec::instantiate(&spec, &dims(&[("N", 8)]), &HashMap::new()).unwrap();
    let outputs = revolta_spec::unfold(&instance, Sample::First(3)).unwrap();
    assert_eq!(outputs.outputs[0].1.len(), 3);
}

#[test]
fn a_sample_skips_unwritten_elements() {
    let source = "dims N\ninput a[N]\noutput y[N]\ny[i] = where(i % 2 == 0, unwritten, a[i])";
    let spec = revolta_spec::compile(source).unwrap();
    let instance = revolta_spec::instantiate(&spec, &dims(&[("N", 8)]), &HashMap::new()).unwrap();
    let outputs = revolta_spec::unfold(&instance, Sample::First(3)).unwrap();
    let written: Vec<u64> = outputs.outputs[0]
        .1
        .iter()
        .map(|&(index, _)| index)
        .collect();
    assert_eq!(written, [1, 3, 5]);
}

#[test]
fn a_row_reduction_is_built_once_per_row() {
    let source = "dims M, N\ninput x[M, N]\noutput y[M, N]\ny = softmax(x)";
    let outputs = unfolded(source, &[("M", 2), ("N", 3)]);
    let row_max = |element: usize| {
        let root = outputs.outputs[0].1[element].1;
        let ExprNode::Div(numerator, _) = *outputs.arena.node(root) else {
            panic!("a quotient")
        };
        let ExprNode::Exp(shifted) = *outputs.arena.node(numerator) else {
            panic!("an exp")
        };
        let ExprNode::Sub(_, max) = *outputs.arena.node(shifted) else {
            panic!("x - max")
        };
        max
    };
    assert_eq!(row_max(0), row_max(2));
    assert_ne!(row_max(0), row_max(3));
}

#[test]
fn integer_division_rounds_toward_negative_infinity_as_in_python() {
    let source = "dims N\ninput x[N]\noutput q[N], r[N]
q[i] = x[(7 - i) // (0 - 2) + 4]
r[i] = x[(i - 7) % 3 + 7 % (0 - 2) + 1]";
    let outputs = unfolded(source, &[("N", 4)]);
    assert_eq!(
        printed(&outputs),
        [
            "q[0] = x[0]",
            "q[1] = x[1]",
            "q[2] = x[1]",
            "q[3] = x[2]",
            "r[0] = x[2]",
            "r[1] = x[0]",
            "r[2] = x[1]",
            "r[3] = x[2]",
        ]
    );
}

#[test]
fn integers_past_64_bits_are_errors() {
    let overflowing = [
        "input padded x[N]\noutput y[N]\ny[i] = x[(i + 4611686018427387904) * 4]",
        "input x[N]\noutput y[N]\ny = x * 2 ** 64",
        "input x[4611686018427387904 * 4]\noutput y\ny = sum(x)",
    ];
    for body in overflowing {
        let error = extract(&format!("dims N\n{body}"), &[("N", 2)]).unwrap_err();
        assert!(
            matches!(error.kind, ErrorKind::IntegerOverflow),
            "{body}: {error}"
        );
    }
}

#[test]
fn reads_past_a_defined_tensors_shape_are_errors() {
    let past_the_end = [
        (
            "dims N, M\ninput x[N, M]\noutput y[M]\nt = x.reshape(N * M)\ny[i] = t[i + 5]",
            "t",
        ),
        (
            "dims N\ninput x[N]\noutput y[N]\nt = x[:2]\ny[i] = t[i]",
            "t",
        ),
        (
            "dims N\ninput padded x[N]\noutput y[N]\nt[i] = x[i] * 2\ny[i] = t[i - 1]",
            "t",
        ),
    ];
    for (source, tensor) in past_the_end {
        let error = extract(source, &[("N", 3), ("M", 2)]).unwrap_err();
        assert!(
            matches!(&error.kind, ErrorKind::IndexOutOfBounds { tensor: t, .. } if t.0 == tensor),
            "{source}: {error}"
        );
    }

    let shifted =
        "dims N\ninput x[N]\nindex idx[N]\noutput y[N]\nk[j] = idx[j] + 1\ny[i] = x[k[i + 1]]";
    let error = gather(shifted, &[("N", 3)], &[("idx", &[0, 1, 0])]).unwrap_err();
    assert!(
        matches!(&error.kind, ErrorKind::IndexOutOfBounds { tensor, .. } if tensor.0 == "k"),
        "{error}"
    );

    let unbounded = "dims N\ninput x[N]\noutput y[N]\nr[k] = x[N - 1 - k]\ny[i] = r[i]";
    assert_eq!(
        printed(&unfolded(unbounded, &[("N", 2)])),
        ["y[0] = x[1]", "y[1] = x[0]"]
    );
}

#[test]
fn a_mean_of_nothing_is_a_division_by_zero() {
    let empty = [
        (
            "dims N\ninput x[N]\noutput y\ny = mean(x[k] for k in range(0))",
            2,
        ),
        ("dims N\ninput x[N]\noutput y\ny = mean(x)", 0),
        (
            "dims N\ninput x[N]\noutput y[N]\ny[t] = mean(x[r] for r in range(1, t + 1))",
            2,
        ),
    ];
    for (source, n) in empty {
        let error = extract(source, &[("N", n)]).unwrap_err();
        assert!(
            matches!(error.kind, ErrorKind::DivisionByZero),
            "{source}: {error}"
        );
    }
}

#[test]
fn a_range_below_zero_is_reported_by_its_written_name() {
    let source = "dims N\ninput x[N]\noutput y\ny = sum(x[k] for k in range(-1, 2))";
    let error = extract(source, &[("N", 2)]).unwrap_err();
    assert!(
        matches!(&error.kind, ErrorKind::NegativeRangeStart { var, start: -1 } if var.name == "k"),
        "{error}"
    );
}

#[test]
fn a_mean_of_a_reversed_range_is_a_division_by_zero() {
    for source in [
        "dims N\ninput x[N]\noutput y\ny = mean(x[k] for k in range(N, 1))",
        "dims N\ninput x[N]\noutput y\ny = mean(x[a + b] for a in range(2, 0) for b in range(2, 0))",
    ] {
        let error = extract(source, &[("N", 3)]).unwrap_err();
        assert!(
            matches!(error.kind, ErrorKind::DivisionByZero),
            "{source}: {error}"
        );
    }
}

#[test]
fn a_division_by_a_value_that_is_zero_is_an_error() {
    let header = "dims N\ninput x[N]\noutput y[N]\n";
    for body in [
        "y[i] = x[i] / where(i > 10, 1, 0)",
        "y[i] = x[i] / min(i, 0)",
    ] {
        let error = extract(&format!("{header}{body}"), &[("N", 2)]).unwrap_err();
        assert!(
            matches!(error.kind, ErrorKind::DivisionByZero),
            "{body}: {error}"
        );
        assert_eq!(error.to_string(), "y[0]: a division by 0");
    }

    let nonzero = format!("{header}y[i] = x[i] / where(i > 10, 0, 1)");
    assert_eq!(
        printed(&unfolded(&nonzero, &[("N", 1)])),
        ["y[0] = (x[0] / 1)"]
    );
}

#[test]
fn tensors_too_large_to_address_are_errors() {
    let source = "dims N\ninput x[N, N]\noutput y[N, N]\ny = x";
    let error = extract(source, &[("N", 1 << 32)]).unwrap_err();
    assert!(matches!(error.kind, ErrorKind::IntegerOverflow), "{error}");
    assert!(
        error.to_string().starts_with("the shape of 'x': "),
        "{error}"
    );

    let reshaped = "input x[4]\noutput y[4]\ny = x.reshape(4611686018427387904 * 4 + 4)";
    let error = extract(reshaped, &[]).unwrap_err();
    assert!(
        matches!(error.kind, ErrorKind::ShapeMismatch { .. }),
        "{error}"
    );

    let error = extract("dims N\ninput x[N]\noutput y[N]\ny = x", &[("N", u64::MAX)]).unwrap_err();
    assert!(error.to_string().starts_with("dim 'N': "), "{error}");

    let error = extract(
        "dims N\ninput x[4]\noutput y[4 // (N - N)]\ny[i] = x[0]",
        &[("N", 1)],
    )
    .unwrap_err();
    assert_eq!(error.to_string(), "the shape of 'y': a division by 0");
}

#[test]
fn an_integer_intermediate_read_many_times_is_computed_once() {
    let doubled: String = (1..=30)
        .map(|k| format!("t{k}[j] = t{}[j] + t{}[j]\n", k - 1, k - 1))
        .collect();
    let source = format!(
        "dims N\ninput x[N]\nindex idx[N]\nt0[i] = idx[i]\n{doubled}output y[N]\ny[i] = x[t30[i] // 1073741824]"
    );
    let index = indices(&[("idx", &[1, 0])]);
    let outputs = revolta_spec::extract_expressions(&source, &dims(&[("N", 2)]), &index).unwrap();
    assert_eq!(printed(&outputs), ["y[0] = x[1]", "y[1] = x[0]"]);
}
