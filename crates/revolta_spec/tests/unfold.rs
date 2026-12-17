//! Unfolding at concrete sizes: index tensors, conditions on indices, `unwritten`,
//! intermediates, padding and bounds.

mod common;

use std::collections::HashMap;

use common::{dims, extract, indices, printed, unfolded};
use revolta_expr::symbolic_full::ExprNode;
use revolta_spec::{ErrorKind, SpecError};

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
fn unwritten_elements_leave_the_footprint() {
    let source = "dims N\ninput x[N]\noutput out[N]\nout[i] = where(i < 2, x[i], unwritten)";
    let spec = revolta_spec::compile(source).unwrap();
    let instance = revolta_spec::instantiate(&spec, &dims(&[("N", 4)]), &HashMap::new()).unwrap();

    let footprint = revolta_spec::footprint(&instance).unwrap();
    assert_eq!(footprint[0].1, [0, 1]);
    let outputs = revolta_spec::unfold(&instance, 0).unwrap();
    let written: Vec<u64> = outputs.outputs[0].1.iter().map(|&(i, _)| i).collect();
    assert_eq!(written, [0, 1]);
}

#[test]
fn unwritten_inside_an_expression_is_an_error() {
    let source = "dims N\ninput x[N]\noutput out[N]\nout[i] = x[i] + unwritten";
    let error = extract(source, &[("N", 2)]).unwrap_err();
    assert!(
        matches!(
            error.kind,
            ErrorKind::UnwrittenInExpression { index: 0, .. }
        ),
        "{error}"
    );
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
        let outputs = revolta_spec::unfold(&instance.unwrap(), 0).unwrap();
        assert_eq!(outputs.outputs[0].1.len() as u64, m * n);
    }
}

#[test]
fn a_sample_keeps_the_first_elements_of_each_output() {
    let spec = revolta_spec::compile("dims N\ninput a[N]\noutput y[N]\ny = exp(a)").unwrap();
    let instance = revolta_spec::instantiate(&spec, &dims(&[("N", 8)]), &HashMap::new()).unwrap();
    let outputs = revolta_spec::unfold(&instance, 3).unwrap();
    assert_eq!(outputs.outputs[0].1.len(), 3);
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
