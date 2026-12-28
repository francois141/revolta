//! NKI kernels expected to complete: each fixture kernel's parsed and lowered forms and
//! symbolic outputs for one call's parameter shapes, compared with `<name>.ast`, `<name>.ir`
//! and `<name>.out` beside `trainium/success/<name>.py`.

use std::fmt::Write;

use crate::common;

use revolta_trainium_analysis::frontend::parse::{Constant, KernelCall};
use revolta_trainium_analysis::{EvalError, LoweredInstr, evaluate, evaluate_sharing_aliases};

// Test comparisons as elementwise ops, symbolic and concrete, whose results nki 0.8.1's
// `nki.simulate` gives as 1 and 0, and DMAs between regions of different shapes.
#[test]
fn elementwise_comparisons_give_one_or_zero() {
    let path = common::trainium::fixtures_dir().join("success/elementwise_compare.py");
    let call = KernelCall::new(&[("x", &[2, 2]), ("y", &[2, 2])]);
    let kernel = common::trainium::tracer()
        .trace(&path, &[], "kernel", &call)
        .unwrap();
    let lowered = revolta_trainium_analysis::lower_kernel(&kernel).unwrap();
    let outputs = evaluate(&lowered)
        .unwrap()
        .lower(revolta_expr::Lowering::Folded)
        .unwrap();

    let actual: Vec<Vec<_>> = outputs
        .outputs
        .iter()
        .filter(|(_, elements)| !elements.is_empty())
        .map(|(_, elements)| {
            elements
                .iter()
                .map(|&(_, value)| outputs.arena.display_expr(value).to_string())
                .collect()
        })
        .collect();
    assert_eq!(
        actual,
        [
            [
                "((x[0] < y[0]) ? 1 : 0)",
                "((x[1] < y[1]) ? 1 : 0)",
                "((x[2] < y[2]) ? 1 : 0)",
                "((x[3] < y[3]) ? 1 : 0)",
            ],
            ["0", "0", "3", "0"],
        ]
    );
}

// Test DMAs addressed by run-time indices, per partition and shared, and a kernel returning
// several tensors, against the rows nki 0.8.1's `nki.simulate` moves.
#[test]
fn dynamic_dmas_move_the_rows_their_indices_name() {
    let path = common::trainium::fixtures_dir().join("success/dynamic_dma.py");
    let call = KernelCall {
        contents: &[("rows", &[5, 7, 2]), ("start", &[3]), ("places", &[0, 2])],
        ..KernelCall::new(&[
            ("x", &[6, 2]),
            ("rows", &[3, 1]),
            ("start", &[1, 1]),
            ("places", &[2, 1]),
        ])
    };
    let kernel = common::trainium::tracer()
        .trace(&path, &[], "kernel", &call)
        .unwrap();
    let lowered = revolta_trainium_analysis::lower_kernel(&kernel).unwrap();
    let outputs = evaluate(&lowered)
        .unwrap()
        .lower(revolta_expr::Lowering::Folded)
        .unwrap();

    let actual: Vec<_> = outputs
        .outputs
        .iter()
        .filter(|(_, elements)| !elements.is_empty())
        .map(|(name, elements)| {
            let elements = elements
                .iter()
                .map(|&(index, value)| format!("{index}: {}", outputs.arena.display_expr(value)));
            (name.as_str(), elements.collect::<Vec<_>>().join(", "))
        })
        .collect();
    assert_eq!(
        actual,
        [
            (
                "gathered",
                "0: x[10], 1: x[11], 2: x[4], 3: x[5]".to_string()
            ),
            ("window", "0: x[6], 1: x[7], 2: x[8], 3: x[9]".to_string()),
            (
                "scattered",
                "0: x[0], 1: x[1], 2: x[8], 3: x[9], 4: x[2], 5: x[3]".to_string()
            ),
        ]
    );
}

// An instruction `nisa` returns takes `depends_on`, which orders nothing more.
#[test]
fn instructions_returned_by_nisa_take_dependencies() {
    let path = common::trainium::fixtures_dir().join("success/instruction_dependencies.py");
    let call = KernelCall::new(&[("x", &[2, 2])]);
    let kernel = common::trainium::tracer()
        .trace(&path, &[], "kernel", &call)
        .unwrap();
    let outputs = evaluate(&revolta_trainium_analysis::lower_kernel(&kernel).unwrap())
        .unwrap()
        .lower(revolta_expr::Lowering::Folded)
        .unwrap();
    let actual: Vec<_> = outputs.outputs[0]
        .1
        .iter()
        .map(|&(_, value)| outputs.arena.display_expr(value).to_string())
        .collect();
    assert_eq!(
        actual,
        ["(x[0] * 2)", "(x[1] * 2)", "(x[2] * 2)", "(x[3] * 2)"]
    );
}

// Test that a DMA at a run-time row under oob_mode.skip skips the elements past the tensor's
// end, though its index is in bounds.
#[test]
fn a_skipping_dma_drops_the_rows_past_the_end() {
    let path = common::trainium::fixtures_dir().join("success/dynamic_dma_tail.py");
    let call = KernelCall {
        contents: &[("start", &[3])],
        ..KernelCall::new(&[("x", &[4, 2]), ("start", &[1, 1])])
    };
    let kernel = common::trainium::tracer()
        .trace(&path, &[], "kernel", &call)
        .unwrap();
    let lowered = revolta_trainium_analysis::lower_kernel(&kernel).unwrap();
    let outputs = evaluate(&lowered)
        .unwrap()
        .lower(revolta_expr::Lowering::Folded)
        .unwrap();

    let actual: Vec<_> = outputs
        .outputs
        .iter()
        .flat_map(|(_, elements)| elements)
        .map(|&(_, value)| outputs.arena.display_expr(value).to_string())
        .collect();
    assert_eq!(actual, ["x[6]", "x[7]", "0", "0"]);
}

// Test registers loaded from tiles the kernel computes, as a DMA's row count and start row,
// and that lowering checks each register holds the integer the trace took.
#[test]
fn registers_bound_the_rows_a_dma_moves() {
    let path = common::trainium::fixtures_dir().join("success/register_rows.py");
    let call = KernelCall {
        contents: &[("count", &[3])],
        ..KernelCall::new(&[("x", &[6, 2]), ("count", &[1, 1])])
    };
    let kernel = common::trainium::tracer()
        .trace(&path, &[], "kernel", &call)
        .unwrap();
    let lowered = revolta_trainium_analysis::lower_kernel(&kernel).unwrap();
    let outputs = evaluate(&lowered)
        .unwrap()
        .lower(revolta_expr::Lowering::Folded)
        .unwrap();

    let actual: Vec<_> = outputs
        .outputs
        .iter()
        .flat_map(|(_, elements)| elements)
        .map(|&(_, value)| outputs.arena.display_expr(value).to_string())
        .collect();
    assert_eq!(
        actual,
        ["x[2]", "x[3]", "x[4]", "x[5]", "x[6]", "x[7]", "0", "0"]
    );

    let mut diverged = lowered.clone();
    let register = diverged
        .instructions
        .values_mut()
        .find_map(|instruction| match instruction {
            LoweredInstr::RegisterLoad { value, .. } => Some(value),
            _ => None,
        })
        .unwrap();
    *register = 4;
    assert!(matches!(
        evaluate(&diverged),
        Err(EvalError::RegisterValue {
            traced: 4,
            held: Some(3),
            ..
        })
    ));
}

// Test that `nl.fori_loop` traces its body once, as NKI does, and runs it at each iteration
// value, which moves a `scalar_offset`.
#[test]
fn fori_loop_runs_its_body_at_each_iteration_value() {
    let path = common::trainium::fixtures_dir().join("success/fori_loop.py");
    let call = KernelCall::new(&[("x", &[8, 2])]);
    let kernel = common::trainium::tracer()
        .trace(&path, &[], "kernel", &call)
        .unwrap();
    let lowered = revolta_trainium_analysis::lower_kernel(&kernel).unwrap();
    let outputs = evaluate(&lowered)
        .unwrap()
        .lower(revolta_expr::Lowering::Folded)
        .unwrap();

    let tiles = lowered
        .tensors
        .iter()
        .filter(|(_, tensor)| tensor.name.contains("tile"));
    assert_eq!(tiles.count(), 1);
    let (_, elements) = &outputs.outputs[0];
    let actual: Vec<_> = elements
        .iter()
        .map(|&(_, value)| outputs.arena.display_expr(value).to_string())
        .collect();
    assert_eq!(
        actual,
        [
            "x[2]", "x[3]", "x[6]", "x[7]", "x[10]", "x[11]", "x[14]", "x[15]"
        ]
    );
}

// Test a `nl.fori_loop` whose trip count is a register and whose rows are an integer
// function of the iteration value and a register.
#[test]
fn fori_loop_runs_to_a_register_count_at_rows_of_its_iteration_value() {
    let path = common::trainium::fixtures_dir().join("success/fori_loop_registers.py");
    let call = KernelCall {
        contents: &[("count", &[3])],
        ..KernelCall::new(&[("x", &[8, 2]), ("count", &[1, 1])])
    };
    let kernel = common::trainium::tracer()
        .trace(&path, &[], "kernel", &call)
        .unwrap();
    let lowered = revolta_trainium_analysis::lower_kernel(&kernel).unwrap();
    let outputs = evaluate(&lowered)
        .unwrap()
        .lower(revolta_expr::Lowering::Folded)
        .unwrap();

    let (_, elements) = &outputs.outputs[0];
    let actual: Vec<_> = elements
        .iter()
        .map(|&(_, value)| outputs.arena.display_expr(value).to_string())
        .collect();
    assert_eq!(actual, ["x[2]", "x[3]", "x[6]", "x[7]", "x[8]", "x[9]"]);
}

// Test registers an `nl.fori_loop` body loads from rows its iteration value selects: they
// differ by iteration and give an inner loop its trip count and rows.
#[test]
fn fori_loop_bodies_load_registers_from_rows_of_their_iteration() {
    let path = common::trainium::fixtures_dir().join("success/fori_loop_loaded_registers.py");
    let call = KernelCall {
        contents: &[("table", &[5, 1, 0, 1, 2, 1])],
        ..KernelCall::new(&[("x", &[8, 1]), ("table", &[2, 3])])
    };
    let kernel = common::trainium::tracer()
        .trace(&path, &[], "kernel", &call)
        .unwrap();
    let lowered = revolta_trainium_analysis::lower_kernel(&kernel).unwrap();
    let outputs = evaluate(&lowered)
        .unwrap()
        .lower(revolta_expr::Lowering::Folded)
        .unwrap();

    let (_, elements) = &outputs.outputs[0];
    let actual: Vec<_> = elements
        .iter()
        .map(|&(_, value)| outputs.arena.display_expr(value).to_string())
        .collect();
    assert_eq!(actual, ["x[5]", "x[1]", "x[2]"]);
}

// Test a range_select that leaves out reduce_cmd: it resets its accumulator by default.
#[test]
fn range_select_without_reduce_cmd_resets_its_accumulator() {
    let path = common::trainium::fixtures_dir().join("success/range_select_default_reduce_cmd.py");
    let call = KernelCall::new(&[("x", &[2, 3])]);
    let kernel = common::trainium::tracer()
        .trace(&path, &[], "kernel", &call)
        .unwrap();
    let lowered = revolta_trainium_analysis::lower_kernel(&kernel).unwrap();
    let outputs = evaluate(&lowered)
        .unwrap()
        .lower(revolta_expr::Lowering::Folded)
        .unwrap();

    let (_, elements) = &outputs.outputs[0];
    let actual: Vec<_> = elements
        .iter()
        .map(|&(_, value)| outputs.arena.display_expr(value).to_string())
        .collect();
    let fill = "-340282346638528860000000000000000000000";
    assert_eq!(
        actual,
        [
            format!("max(max(x[0], x[1]), {fill})"),
            format!("max(max(x[3], x[4]), {fill})"),
        ]
    );
}

// Test a tensor_scalar_reduce whose dst comes by position, as NKI's signature allows.
#[test]
fn tensor_scalar_reduce_takes_its_operands_by_position() {
    let path = common::trainium::fixtures_dir().join("success/tensor_scalar_reduce_positional.py");
    let call = KernelCall::new(&[("x", &[2, 2])]);
    let kernel = common::trainium::tracer()
        .trace(&path, &[], "kernel", &call)
        .unwrap();
    let lowered = revolta_trainium_analysis::lower_kernel(&kernel).unwrap();
    let outputs = evaluate(&lowered)
        .unwrap()
        .lower(revolta_expr::Lowering::Folded)
        .unwrap();

    let (_, elements) = &outputs.outputs[0];
    let actual: Vec<_> = elements
        .iter()
        .map(|&(_, value)| outputs.arena.display_expr(value).to_string())
        .collect();
    assert_eq!(
        actual,
        ["max((x[0] * 2), (x[1] * 2))", "max((x[2] * 2), (x[3] * 2))"]
    );
}

// Test the `log`, `sign` and `silu_dx` activations, `silu_dx` the derivative of `silu`.
#[test]
fn log_sign_and_silu_dx_activations_apply_their_functions() {
    let path = common::trainium::fixtures_dir().join("success/log_sign_silu_dx.py");
    let call = KernelCall::new(&[("x", &[1, 1])]);
    let kernel = common::trainium::tracer()
        .trace(&path, &[], "kernel", &call)
        .unwrap();
    let lowered = revolta_trainium_analysis::lower_kernel(&kernel).unwrap();
    let outputs = evaluate(&lowered)
        .unwrap()
        .lower(revolta_expr::Lowering::Folded)
        .unwrap();

    let actual: Vec<_> = outputs
        .outputs
        .iter()
        .flat_map(|(_, elements)| elements)
        .map(|&(_, value)| outputs.arena.display_expr(value).to_string())
        .collect();
    assert_eq!(
        actual,
        [
            "log(x[0])",
            "sign(x[0])",
            "((1 / (1 + exp((-x[0])))) * (1 + (x[0] * (1 - (1 / (1 + exp((-x[0]))))))))",
        ]
    );
}

// Test a DMA gather whose index tile has several columns: its pattern rows take the
// tile's columns one after another, as nki 0.8.1's `nki.simulate` reads them.
#[test]
fn a_gather_reads_an_index_tile_a_column_at_a_time() {
    let path = common::trainium::fixtures_dir().join("success/index_columns.py");
    let rows: Vec<i64> = (0..256).map(|k| (k * 7) % 300).collect();
    let call = KernelCall {
        contents: &[("rows", &rows)],
        ..KernelCall::new(&[("x", &[300, 1]), ("rows", &[128, 2])])
    };
    let kernel = common::trainium::tracer()
        .trace(&path, &[], "kernel", &call)
        .unwrap();
    let lowered = revolta_trainium_analysis::lower_kernel(&kernel).unwrap();
    let outputs = evaluate(&lowered)
        .unwrap()
        .lower(revolta_expr::Lowering::Folded)
        .unwrap();

    let (_, elements) = &outputs.outputs[0];
    let actual: Vec<_> = elements
        .iter()
        .map(|&(_, value)| outputs.arena.display_expr(value).to_string())
        .collect();
    let expected: Vec<_> = (0..256)
        .map(|k| format!("x[{}]", rows[(k % 128) * 2 + k / 128]))
        .collect();
    assert_eq!(actual, expected);
}

// Test that `nl` dtypes compare and hash as their names, as NKI's dtype strings do.
#[test]
fn nl_dtypes_key_tables_as_their_names() {
    let path = common::trainium::fixtures_dir().join("success/dtype_keys.py");
    let call = KernelCall {
        dtypes: &[("x", "float32")],
        ..KernelCall::new(&[("x", &[1, 6])])
    };
    let kernel = common::trainium::tracer()
        .trace(&path, &[], "kernel", &call)
        .unwrap();
    let lowered = revolta_trainium_analysis::lower_kernel(&kernel).unwrap();
    let outputs = evaluate(&lowered)
        .unwrap()
        .lower(revolta_expr::Lowering::Folded)
        .unwrap();

    let actual: Vec<_> = outputs
        .outputs
        .iter()
        .flat_map(|(_, elements)| elements)
        .map(|&(_, value)| outputs.arena.display_expr(value).to_string())
        .collect();
    assert_eq!(actual, ["x[0]", "x[1]", "x[2]", "x[3]", "0", "0"]);
}

// Test that `nonzero_with_count` lists the nonzero positions of partitions 0 and 16 plus the
// offset, pads them and counts them, as nki 0.8.1's docs give it, and needs concrete values.
#[test]
fn nonzero_with_count_lists_and_counts_the_nonzero_positions() {
    let path = common::trainium::fixtures_dir().join("success/nonzero_with_count.py");
    let mut x = [0; 68];
    x[1..3].copy_from_slice(&[5, 7]);
    x[64..68].copy_from_slice(&[0, 0, 0, 3]);
    let shapes: [(&str, &[u64]); 1] = [("x", &[17, 4])];
    let run = |contents| {
        let call = KernelCall {
            contents,
            ..KernelCall::new(&shapes)
        };
        let kernel = common::trainium::tracer()
            .trace(&path, &[], "kernel", &call)
            .unwrap();
        evaluate(&revolta_trainium_analysis::lower_kernel(&kernel).unwrap())
    };
    let given: [(&str, &[i64]); 1] = [("x", &x)];
    let outputs = run(&given)
        .unwrap()
        .lower(revolta_expr::Lowering::Folded)
        .unwrap();
    let out = &outputs.outputs.last().unwrap().1;
    let values: Vec<_> = out
        .iter()
        .map(|&(_, value)| outputs.arena.display_expr(value).to_string())
        .collect();
    assert_eq!(
        values,
        ["3", "4", "-1", "-1", "2", "5", "-1", "-1", "-1", "1"]
    );
    assert!(matches!(
        run(&[]).unwrap_err(),
        EvalError::NotConcrete { tensor, .. } if tensor == "tile"
    ));
}

// Test that `select_reduce` keeps `on_true` where its predicate is nonzero and reduces each row
// to its maximum, and that an iota takes a negative channel multiplier.
#[test]
fn select_reduce_keeps_predicated_elements_and_their_row_maximum() {
    let path = common::trainium::fixtures_dir().join("success/select_reduce.py");
    let call = KernelCall {
        contents: &[("keep", &[1, 0, 1, 0, 0, 1])],
        ..KernelCall::new(&[("x", &[2, 3]), ("keep", &[2, 3])])
    };
    let kernel = common::trainium::tracer()
        .trace(&path, &[], "kernel", &call)
        .unwrap();
    let lowered = revolta_trainium_analysis::lower_kernel(&kernel).unwrap();
    let outputs = evaluate(&lowered)
        .unwrap()
        .lower(revolta_expr::Lowering::Folded)
        .unwrap();

    let actual: Vec<_> = outputs
        .outputs
        .iter()
        .map(|(name, elements)| {
            let elements = elements
                .iter()
                .map(|&(_, value)| outputs.arena.display_expr(value).to_string());
            (name.as_str(), elements.collect::<Vec<_>>().join(", "))
        })
        .collect();
    assert_eq!(
        actual,
        [
            ("picked", "x[0], -5, x[2], -5, -5, x[5]".to_string()),
            ("top", "max(max(x[0], -5), x[2]), max(-5, x[5])".to_string()),
            ("offsets", "0, 1, 2, -1, 0, 1".to_string()),
        ]
    );
}

// Test register_store of a loop's iteration value: each iteration stores its own value.
#[test]
fn a_register_store_of_a_loop_value_stores_each_iteration_value() {
    let path = common::trainium::fixtures_dir().join("success/register_store.py");
    let call = KernelCall {
        contents: &[("count", &[5])],
        ..KernelCall::new(&[("x", &[5, 2]), ("count", &[1, 1])])
    };
    let kernel = common::trainium::tracer()
        .trace(&path, &[], "kernel", &call)
        .unwrap();
    let lowered = revolta_trainium_analysis::lower_kernel(&kernel).unwrap();
    let outputs = evaluate(&lowered)
        .unwrap()
        .lower(revolta_expr::Lowering::Folded)
        .unwrap();

    let actual: Vec<_> = outputs
        .outputs
        .iter()
        .flat_map(|(_, elements)| elements)
        .map(|&(_, value)| outputs.arena.display_expr(value).to_string())
        .collect();
    let rows = (0..10).map(|i| format!("x[{i}]"));
    let expected: Vec<String> = rows.chain(["1".into(), "3".into()]).collect();
    assert_eq!(actual, expected);
}

// Test the logical ops, each operand true where nonzero and the result 1 or 0.
#[test]
fn logical_ops_give_one_or_zero_of_their_operands_truth() {
    let path = common::trainium::fixtures_dir().join("success/logical_ops.py");
    let call = KernelCall::new(&[("x", &[1, 1]), ("y", &[1, 1])]);
    let kernel = common::trainium::tracer()
        .trace(&path, &[], "kernel", &call)
        .unwrap();
    let lowered = revolta_trainium_analysis::lower_kernel(&kernel).unwrap();
    let outputs = evaluate(&lowered)
        .unwrap()
        .lower(revolta_expr::Lowering::Folded)
        .unwrap();

    let actual: Vec<_> = outputs
        .outputs
        .iter()
        .flat_map(|(_, elements)| elements)
        .map(|&(_, value)| outputs.arena.display_expr(value).to_string())
        .collect();
    assert_eq!(
        actual,
        [
            "((x[0] != 0) ? ((y[0] != 0) ? 1 : 0) : 0)",
            "((x[0] != 0) ? 1 : ((y[0] != 0) ? 1 : 0))",
            "((x[0] != 0) ? ((y[0] != 0) ? 0 : 1) : ((y[0] != 0) ? 1 : 0))",
        ]
    );
}

// Test that a call's contents may hold negative integers, as a lookup table's do.
#[test]
fn signed_contents_give_their_values() {
    let path = common::trainium::fixtures_dir().join("success/signed_contents.py");
    let call = KernelCall {
        contents: &[("x", &[-3, 4])],
        ..KernelCall::new(&[("x", &[1, 2])])
    };
    let kernel = common::trainium::tracer()
        .trace(&path, &[], "kernel", &call)
        .unwrap();
    let outputs = evaluate(&revolta_trainium_analysis::lower_kernel(&kernel).unwrap())
        .unwrap()
        .lower(revolta_expr::Lowering::Folded)
        .unwrap();

    let (_, elements) = &outputs.outputs[0];
    let actual: Vec<_> = elements
        .iter()
        .map(|&(_, value)| outputs.arena.display_expr(value).to_string())
        .collect();
    assert_eq!(actual, ["-3", "4"]);
}

// Test that `nl.shared_constant` gives an HBM tensor its elements.
#[test]
fn shared_constants_hold_their_elements() {
    let path = common::trainium::fixtures_dir().join("success/shared_constant.py");
    let call = KernelCall::new(&[("x", &[1, 2])]);
    let kernel = common::trainium::tracer()
        .trace(&path, &[], "kernel", &call)
        .unwrap();
    let outputs = evaluate(&revolta_trainium_analysis::lower_kernel(&kernel).unwrap())
        .unwrap()
        .lower(revolta_expr::Lowering::Folded)
        .unwrap();

    let (_, elements) = &outputs.outputs[0];
    let actual: Vec<_> = elements
        .iter()
        .map(|&(_, value)| outputs.arena.display_expr(value).to_string())
        .collect();
    assert_eq!(actual, ["(x[0] + 1.5)", "(x[1] + -2)"]);
}

// Test that a `double_row` matmul adds the products of its partitions and of both its rows, and
// that `dma_compute` adds its two sources.
#[test]
fn split_sums_add_every_part() {
    let path = common::trainium::fixtures_dir().join("success/split_sums.py");
    let call = KernelCall::new(&[("a", &[2, 2, 1]), ("b", &[2, 2, 1])]);
    let kernel = common::trainium::tracer()
        .trace(&path, &[], "kernel", &call)
        .unwrap();
    let lowered = revolta_trainium_analysis::lower_kernel(&kernel).unwrap();
    let outputs = evaluate(&lowered)
        .unwrap()
        .lower(revolta_expr::Lowering::Folded)
        .unwrap();

    let actual: Vec<_> = outputs
        .outputs
        .iter()
        .flat_map(|(_, elements)| elements)
        .map(|&(_, value)| outputs.arena.display_expr(value).to_string())
        .collect();
    assert_eq!(
        actual,
        [
            "((a[3] * b[3]) + ((a[1] * b[1]) + ((a[2] * b[2]) + (a[0] * b[0]))))",
            "(a[0] + b[0])",
            "(a[1] + b[1])",
            "(a[2] + b[2])",
            "(a[3] + b[3])",
        ]
    );
}

#[test]
fn tensor_annotations_and_type_checks_accept_tensors_and_views() {
    let path = common::trainium::fixtures_dir().join("success/tensor_annotations.py");
    let kernel = common::trainium::tracer()
        .trace(&path, &[], "kernel", &KernelCall::new(&[("x", &[2, 3])]))
        .unwrap();

    let lowered = revolta_trainium_analysis::lower_kernel(&kernel).unwrap();
    let result = evaluate(&lowered);
    let graph = revolta_trainium_analysis::record_graph(
        &lowered,
        revolta_trainium_analysis::OrderingPolicy::BASELINE,
        &revolta_trainium_analysis::Execution::of(&result),
    );
    assert_eq!(
        revolta_graph::check_graph(&graph).conclusion(),
        revolta_graph::GraphConclusion::Verified
    );

    let outputs = result
        .unwrap()
        .lower(revolta_expr::Lowering::Folded)
        .unwrap();
    let [(name, elements)] = outputs.outputs.as_slice() else {
        panic!("expected one output");
    };
    assert_eq!(name, "out");

    let actual: Vec<_> = elements
        .iter()
        .map(|&(index, value)| (index, outputs.arena.display_expr(value).to_string()))
        .collect();
    let expected: Vec<_> = [1, 2, 4, 5]
        .into_iter()
        .enumerate()
        .map(|(index, source)| (index as u64, format!("x[{source}]")))
        .collect();
    assert_eq!(actual, expected);
}

#[test]
fn the_add_kernel_parses_lowers_and_runs_as_expected() {
    common::trainium::fixture_check(
        "success/add",
        &[],
        &KernelCall::new(&[("a", &[16, 16]), ("b", &[16, 16]), ("out", &[16, 16])]),
    );
}

#[test]
fn the_sigmoid_kernel_parses_lowers_and_runs_as_expected() {
    common::trainium::fixture_check(
        "success/sigmoid",
        &[],
        &KernelCall::new(&[("a", &[2, 4]), ("out", &[2, 4])]),
    );
}

#[test]
fn the_transpose_kernel_parses_lowers_and_runs_as_expected() {
    common::trainium::fixture_check(
        "success/transpose",
        &[],
        &KernelCall::new(&[("a", &[2, 3]), ("out", &[3, 2])]),
    );
}

#[test]
fn the_matmul_kernel_parses_lowers_and_runs_as_expected() {
    common::trainium::fixture_check(
        "success/matmul",
        &[],
        &KernelCall::new(&[("a_t", &[4, 2]), ("b", &[4, 3]), ("out", &[2, 3])]),
    );
}

#[test]
fn the_gemm_relu_kernel_parses_lowers_and_runs_as_expected() {
    common::trainium::fixture_check(
        "success/gemm_relu",
        &[],
        &KernelCall::new(&[("a_t", &[8, 4]), ("b", &[8, 4]), ("out", &[4, 4])]),
    );
}

// Each instruction's origin: its loops of every kind, outermost first and across a helper
// call, a new loop id each time an inner loop is entered, and an enclosing no_reorder block.
#[test]
fn the_loop_origins_kernel_parses_lowers_and_runs_as_expected() {
    common::trainium::fixture_check(
        "success/loop_origins",
        &[],
        &KernelCall::new(&[("a", &[2, 4]), ("out", &[2, 4])]),
    );
}

// scalar_tensor_tensor with a reduction and a reversed op, tensor_scalar_cumulative, and
// dma_transposes from HBM with default axes, one 3-D with a middle extent of 1.
#[test]
fn the_fused_scan_ops_kernel_parses_lowers_and_runs_as_expected() {
    common::trainium::fixture_check(
        "success/fused_scan_ops",
        &[],
        &KernelCall::new(&[
            ("a", &[2, 4]),
            ("b", &[2, 4]),
            ("out", &[2, 4]),
            ("sums", &[2, 1]),
            ("a_t", &[4, 2]),
            ("a_t3", &[4, 1, 2]),
            ("carried", &[2, 4]),
            ("flipped", &[2, 4]),
        ]),
    );
}

// The activations abs and sqrt, tensor_reduce with keepdims under nl.max, and
// tensor_partition_reduce.
#[test]
fn the_norm_ops_kernel_parses_lowers_and_runs_as_expected() {
    common::trainium::fixture_check(
        "success/norm_ops",
        &[],
        &KernelCall::new(&[("a", &[2, 4]), ("out", &[1, 1]), ("inv", &[1, 1])]),
    );
}

// nl.minimum in a tensor_scalar clip and a tensor_tensor whose operands differ by an extent-1
// free dimension.
#[test]
fn the_clip_ops_kernel_parses_lowers_and_runs_as_expected() {
    common::trainium::fixture_check(
        "success/clip_ops",
        &[],
        &KernelCall::new(&[("a", &[2, 4]), ("out", &[2, 4])]),
    );
}

// A 3-D dma_transpose around a middle dimension, nl.silu, and an nc_transpose into a tile
// with an extent-1 free dimension, as nkilib's mlp issues them.
#[test]
fn the_mlp_ops_kernel_parses_lowers_and_runs_as_expected() {
    common::trainium::fixture_check(
        "success/mlp_ops",
        &[],
        &KernelCall::new(&[("a", &[3, 8]), ("out", &[4, 2, 3]), ("a_t", &[4, 1, 3])]),
    );
}

// tensor_copy_predicated under a symbolic mask over a tile set to -inf, its row maxima, and
// a reverse_pred copy.
#[test]
fn the_predicated_copy_kernel_parses_lowers_and_runs_as_expected() {
    common::trainium::fixture_check(
        "success/predicated_copy",
        &[],
        &KernelCall::new(&[
            ("a", &[2, 4]),
            ("mask", &[2, 4]),
            ("out", &[2, 4]),
            ("row_max", &[2, 1]),
            ("kept", &[2, 4]),
        ]),
    );
}

// Test a tensor_copy_predicated of a number, under reverse_pred.
#[test]
fn a_predicated_copy_of_a_number_sets_the_elements_its_mask_selects() {
    let path = common::trainium::fixtures_dir().join("success/predicated_scalar.py");
    let call = KernelCall::new(&[("a", &[2, 2]), ("mask", &[2, 2])]);
    let kernel = common::trainium::tracer()
        .trace(&path, &[], "kernel", &call)
        .unwrap();
    let lowered = revolta_trainium_analysis::lower_kernel(&kernel).unwrap();
    let outputs = evaluate(&lowered)
        .unwrap()
        .lower(revolta_expr::Lowering::Folded)
        .unwrap();

    let actual: Vec<_> = outputs
        .outputs
        .iter()
        .flat_map(|(_, elements)| elements)
        .map(|&(_, value)| outputs.arena.display_expr(value).to_string())
        .collect();
    let expected: Vec<String> = (0..4)
        .map(|i| format!("((mask[{i}] != 0) ? a[{i}] : 0)"))
        .collect();
    assert_eq!(actual, expected);
}

// iota over one and two free dimensions, and range_select under concrete bounds with its row
// maxima and under a symbolic bound.
#[test]
fn the_causal_mask_kernel_parses_lowers_and_runs_as_expected() {
    common::trainium::fixture_check(
        "success/causal_mask",
        &[],
        &KernelCall::new(&[
            ("a", &[4, 4]),
            ("bound", &[4, 1]),
            ("out", &[4, 4]),
            ("row_max", &[4, 1]),
            ("idx", &[4, 6]),
            ("banded", &[4, 4]),
        ]),
    );
}

// Two tiles placed over the same bytes with the same element size: by default a read through
// one of what the other wrote is a ClobberedRead, the overlap reported; sharing aliases, it
// sees the value written, as the hardware's memory does.
#[test]
fn the_aliased_tiles_kernel_is_rejected_unless_aliases_are_shared() {
    let lowered = common::trainium::lowering_check(
        "success/aliased_tiles",
        "kernel",
        &[],
        &KernelCall::new(&[("a", &[2, 4]), ("out", &[2, 4])]),
    );
    assert!(matches!(
        evaluate(&lowered),
        Err(EvalError::ClobberedRead { .. })
    ));
    let outputs = evaluate_sharing_aliases(&lowered)
        .unwrap()
        .lower(revolta_expr::Lowering::Folded)
        .unwrap();
    let mut rendered = String::new();
    for (array, elements) in &outputs.outputs {
        for &(index, value) in elements {
            let expr = outputs.arena.display_expr(value);
            writeln!(rendered, "{array}[{index}] = {expr}").unwrap();
        }
    }
    let path = common::trainium::fixtures_dir().join("success/aliased_tiles.expected");
    let expected = std::fs::read_to_string(path).unwrap();
    assert_eq!(rendered, expected);
}

// matmul.py's product through hwdge and swdge DMAs on the sync engine and a placed matmul.
#[test]
fn the_dma_modes_kernel_parses_lowers_and_runs_as_expected() {
    common::trainium::fixture_check(
        "success/dma_modes",
        &[],
        &KernelCall::new(&[("a_t", &[4, 2]), ("b", &[4, 3]), ("out", &[2, 3])]),
    );
}

// nc_stream_shuffle broadcasting a row, then permuting rows with skipped partitions.
#[test]
fn the_stream_shuffle_kernel_parses_lowers_and_runs_as_expected() {
    common::trainium::fixture_check(
        "success/stream_shuffle",
        &[],
        &KernelCall::new(&[("a", &[3, 2]), ("out", &[4, 2])]),
    );
}

// A transpose by a matmul against the identity `nl.shared_identity_matrix` writes.
#[test]
fn the_identity_transpose_kernel_parses_lowers_and_runs_as_expected() {
    common::trainium::fixture_check(
        "success/identity_transpose",
        &[],
        &KernelCall::new(&[("a", &[2, 3]), ("out", &[3, 2])]),
    );
}

// A tile evicted whole, gap included, then the gap refilled: the unwritten elements read
// `Undefined`, which no output reaches.
#[test]
fn the_refilled_gap_kernel_parses_lowers_and_runs_as_expected() {
    common::trainium::fixture_check(
        "success/refilled_gap",
        &[],
        &KernelCall::new(&[("a_t", &[4, 2]), ("b", &[4, 2]), ("out", &[2, 4])]),
    );
}

// The race fixtures in `check_failure/` run in program order; `graph_tests.rs` checks their
// event graphs' races.
#[test]
fn the_race_fixtures_parse_lower_and_run_in_program_order() {
    let rows = |count: u64| [("a", [count, 4]), ("out", [count - 1, 4])];
    for (name, [a, out]) in [
        ("back_to_back_dmas", rows(2)),
        ("affine_overwrite", rows(2)),
        ("sequential_overwrite", rows(2)),
        ("affine_carried", rows(3)),
        ("no_reorder_back_to_back_dmas", rows(2)),
        ("no_reorder_boundary", rows(2)),
    ] {
        common::trainium::fixture_check(
            &format!("check_failure/{name}"),
            &[],
            &KernelCall::new(&[(a.0, &a.1), (out.0, &out.1)]),
        );
    }
    common::trainium::fixture_check(
        "check_failure/affine_matmul_partial_read",
        &[],
        &KernelCall::new(&[("a_t", &[4, 2]), ("b", &[4, 3]), ("out", &[4, 3])]),
    );
    common::trainium::fixture_check(
        "check_failure/no_reorder_affine",
        &[],
        &KernelCall::new(&[("a", &[2, 4]), ("out", &[2, 4])]),
    );
    common::trainium::fixture_check(
        "check_failure/out_of_band_dma_reload",
        &[],
        &KernelCall::new(&[("a", &[1, 4]), ("out", &[2, 4])]),
    );
    common::trainium::fixture_check(
        "check_failure/out_of_band_dma_buffer_reuse",
        &[],
        &KernelCall::new(&[("a", &[2, 4]), ("out", &[2, 4])]),
    );
}

// An affine_range's tensor_tensor adds accumulating into one SBUF tile, as mamba does.
#[test]
fn the_affine_vector_sum_kernel_parses_lowers_and_runs_as_expected() {
    common::trainium::fixture_check(
        "success/affine_vector_sum",
        &[],
        &KernelCall::new(&[("a", &[2, 4]), ("out", &[1, 4])]),
    );
}

// An affine_range's nc_matmuls accumulating into one PSUM tile, the reduction the docs allow.
#[test]
fn the_affine_matmul_accumulate_kernel_parses_lowers_and_runs_as_expected() {
    common::trainium::fixture_check(
        "success/affine_matmul_accumulate",
        &[],
        &KernelCall::new(&[("a_t", &[4, 2]), ("b", &[4, 3]), ("out", &[2, 3])]),
    );
}

// The twin of `check_failure/affine_carried` whose iterations are in order.
#[test]
fn the_sequential_carried_kernel_parses_lowers_and_runs_as_expected() {
    common::trainium::fixture_check(
        "success/sequential_carried",
        &[],
        &KernelCall::new(&[("a", &[3, 4]), ("out", &[2, 4])]),
    );
}

#[test]
fn the_tiled_copy_kernel_parses_lowers_and_runs_as_expected() {
    common::trainium::fixture_check(
        "success/tiled_copy",
        &[],
        &KernelCall::new(&[("a", &[8, 4]), ("out", &[8, 4])]),
    );
}

#[test]
fn the_rms_norm_kernel_parses_lowers_and_runs_as_expected() {
    common::trainium::fixture_check(
        "success/rms_norm",
        &[],
        &KernelCall::new(&[("a", &[4, 8]), ("out", &[4, 8])]),
    );
}

#[test]
fn the_returned_output_kernel_parses_lowers_and_runs_as_expected() {
    common::trainium::fixture_check(
        "success/returned_output",
        &[],
        &KernelCall::new(&[("a", &[2, 4]), ("b", &[2, 4])]),
    );
}

#[test]
fn the_call_shapes_kernel_parses_lowers_and_runs_as_expected() {
    common::trainium::fixture_check(
        "success/call_shapes",
        &[],
        &KernelCall::new(&[("a", &[2, 4]), ("b", &[2, 4])]),
    );
}

#[test]
fn the_softmax_kernel_parses_lowers_and_runs_as_expected() {
    common::trainium::fixture_check("success/softmax", &[], &KernelCall::new(&[("x", &[2, 3])]));
}

#[test]
fn the_helper_call_kernel_parses_lowers_and_runs_as_expected() {
    common::trainium::fixture_check(
        "success/helper_call",
        &["helpers"],
        &KernelCall::new(&[("a", &[2, 3]), ("b", &[2, 3])]),
    );
}

/// The NKI samples' `attn_fwd_v2` from their unmodified file, inlining `softmax_isa` from
/// `attention_kernel_utils.py`, at the 128 x 128 size it asserts. Its outputs are checked
/// against `attention.spec` in `revolta_pipeline`, not as text.
#[test]
fn the_attention_v2_kernel_parses_and_lowers_as_expected() {
    let size: &[u64] = &[128, 128];
    common::trainium::lowering_check(
        "success/nki_samples/attention_kernels",
        "attn_fwd_v2",
        &["attention_kernel_utils"],
        &KernelCall::new(&[("q", size), ("k", size), ("v", size)]),
    );
}

#[test]
fn the_language_api_kernel_parses_lowers_and_runs_as_expected() {
    let tile: &[u64] = &[2, 2];
    common::trainium::fixture_check(
        "success/language_api",
        &[],
        &KernelCall::new(&[
            ("a", tile),
            ("b", tile),
            ("mx", &[2, 1]),
            ("rs", &[2, 1]),
            ("tr", tile),
        ]),
    );
}

/// The NKI samples' `attn_fwd_v1`, written with the `nki.language` functions that return a
/// tile, from its unmodified file at the 128 x 128 size it asserts.
#[test]
fn the_attention_v1_kernel_parses_and_lowers_as_expected() {
    let size: &[u64] = &[128, 128];
    common::trainium::lowering_check(
        "success/nki_samples/attention_kernels",
        "attn_fwd_v1",
        &["attention_kernel_utils"],
        &KernelCall::new(&[("q", size), ("k", size), ("v", size)]),
    );
}

#[test]
fn the_accumulate_kernel_parses_lowers_and_runs_as_expected() {
    common::trainium::fixture_check(
        "success/accumulate",
        &[],
        &KernelCall::new(&[("a_t", &[4, 2]), ("b", &[4, 3]), ("out", &[2, 3])]),
    );
}

// softmax.py's math with every operand a region of a wider tile: its outputs are
// softmax.expected's.
#[test]
fn the_regions_softmax_kernel_parses_lowers_and_runs_as_expected() {
    common::trainium::fixture_check(
        "success/regions_softmax",
        &[],
        &KernelCall::new(&[("x", &[2, 3])]),
    );
}

// matmul.py's math with every operand a region of a wider tile: its outputs are
// matmul.expected's.
#[test]
fn the_regions_matmul_kernel_parses_lowers_and_runs_as_expected() {
    common::trainium::fixture_check(
        "success/regions_matmul",
        &[],
        &KernelCall::new(&[("a_t", &[4, 2]), ("b", &[4, 3]), ("out", &[2, 3])]),
    );
}

// softmax.py's math through integer and partial subscripts and a 3-D tile: its outputs
// are softmax.expected's.
#[test]
fn the_subscripts_softmax_kernel_parses_lowers_and_runs_as_expected() {
    common::trainium::fixture_check(
        "success/subscripts_softmax",
        &[],
        &KernelCall::new(&[("x", &[2, 3])]),
    );
}

// matmul.py's math staged through indexed HBM tensors and a 3-D tile: its outputs are
// matmul.expected's.
#[test]
fn the_subscripts_matmul_kernel_parses_lowers_and_runs_as_expected() {
    common::trainium::fixture_check(
        "success/subscripts_matmul",
        &[],
        &KernelCall::new(&[("a_t", &[4, 2]), ("b", &[4, 3]), ("out", &[2, 3])]),
    );
}

// Softmax as attn_fwd_v8 computes it: tensor_scalar_reduce, tensor_reduce with negate,
// and activation with a bias and a reset_reduce reduction, over two chunks of columns.
#[test]
fn the_fused_softmax_kernel_parses_lowers_and_runs_as_expected() {
    common::trainium::fixture_check(
        "success/fused_softmax",
        &[],
        &KernelCall::new(&[("x", &[2, 4])]),
    );
}

// attn_fwd_v10's Python on a small kernel: an allocator class whose sizes depend on the
// call's dtype, a buffers object, and pipelined stages that skip out-of-range tiles.
#[test]
fn the_pipelined_scale_kernel_parses_lowers_and_runs_as_expected() {
    let call = KernelCall {
        dtypes: &[("a", "bfloat16")],
        ..KernelCall::new(&[("a", &[6, 4])])
    };
    common::trainium::fixture_check("success/pipelined_scale", &[], &call);
}

// The `address=` placements, `accumulate=`, `dma_transpose` and `engine=` of
// attn_fwd_v10, on `matmul.py`'s product transposed.
#[test]
fn the_placed_tiles_kernel_parses_lowers_and_runs_as_expected() {
    common::trainium::fixture_check(
        "success/placed_tiles",
        &[],
        &KernelCall::new(&[("a_t", &[4, 2]), ("b", &[4, 3]), ("again", &[2, 3])]),
    );
}

#[test]
fn the_access_patterns_kernel_parses_lowers_and_runs_as_expected() {
    common::trainium::fixture_check(
        "success/access_patterns",
        &[],
        &KernelCall::new(&[("a", &[2, 6]), ("prod", &[2, 3, 2])]),
    );
}

#[test]
fn the_reversed_pattern_kernel_parses_lowers_and_runs_as_expected() {
    common::trainium::fixture_check(
        "success/reversed_pattern",
        &[],
        &KernelCall::new(&[("a", &[2, 3]), ("rows", &[2, 3])]),
    );
}

// Its `scale` memset, overwritten unread, races under the baseline; it runs in program order.
#[test]
fn the_scan_kernel_parses_lowers_and_runs_as_expected() {
    common::trainium::fixture_check(
        "check_failure/scan",
        &[],
        &KernelCall::new(&[("a", &[2, 3]), ("b", &[1, 3]), ("c", &[2, 1])]),
    );
}

/// The first 16 offsets of `indirect.py`'s index, the gather reading its first three.
const OFFSETS: [i64; 16] = [3, 0, 3, 1, 2, 0, 1, 2, 3, 0, 1, 2, 3, 0, 1, 2];

#[test]
fn the_indirect_kernel_parses_lowers_and_runs_as_expected() {
    let call = KernelCall {
        contents: &[("idx", &OFFSETS)],
        ..KernelCall::new(&[("a", &[32, 4]), ("idx", &[16, 1])])
    };
    common::trainium::fixture_check("success/indirect", &[], &call);
}

// Test that a matmul whose stationary operand is promised to hold only 0s and 1s checks the
// promise, and otherwise gives the values nki 0.8.1's `nki.simulate` gives.
#[test]
fn a_zero_one_matmul_checks_its_promise() {
    let path = common::trainium::fixtures_dir().join("success/onezero_matmul.py");
    let run = |s: &[i64]| {
        let call = KernelCall {
            contents: &[("mask", &[1, 0, 0, 0, 0, 1]), ("s", s)],
            ..KernelCall::new(&[("x", &[2, 3]), ("mask", &[2, 3]), ("s", &[2, 2])])
        };
        let kernel = common::trainium::tracer()
            .trace(&path, &[], "kernel", &call)
            .unwrap();
        evaluate(&revolta_trainium_analysis::lower_kernel(&kernel).unwrap())
    };

    let outputs = run(&[1, 0, 1, 1])
        .unwrap()
        .lower(revolta_expr::Lowering::Folded)
        .unwrap();
    let (_, elements) = &outputs.outputs[0];
    let actual: Vec<_> = elements
        .iter()
        .map(|&(_, value)| outputs.arena.display_expr(value).to_string())
        .collect();
    assert_eq!(
        actual,
        [
            "(x[3] + 7.5)",
            "(x[4] + x[1])",
            "(7.5 + x[2])",
            "x[3]",
            "x[4]",
            "7.5",
        ]
    );

    assert!(matches!(
        run(&[2, 0, 1, 1]),
        Err(EvalError::NotZeroOne { tensor, .. }) if tensor.contains("stationary")
    ));
}

// Test that a tile an `nl.fori_loop`'s body declares is a new one at each iteration, so its
// first matmul starts a group and later ones add to it, while one declared before the loop
// accumulates, all as nki 0.8.1's `nki.simulate` runs them.
#[test]
fn a_fori_loop_body_tile_is_unwritten_at_each_iteration() {
    let path = common::trainium::fixtures_dir().join("success/fori_loop_fresh_tile.py");
    let run = |name, squares| {
        let constants = [("squares", Constant::Int(squares))];
        let call = KernelCall {
            contents: &[("x", &[0, 1, 2, 3, 4, 5, 6, 7]), ("n", &[2])],
            constants: if name == "in_body" { &constants } else { &[] },
            ..KernelCall::new(&[("x", &[4, 2]), ("n", &[1, 1])])
        };
        let kernel = common::trainium::tracer()
            .trace(&path, &[], name, &call)
            .unwrap();
        let outputs = evaluate(&revolta_trainium_analysis::lower_kernel(&kernel).unwrap()).unwrap();
        let (_, elements) = &outputs.outputs[0];
        let values: Vec<f64> = elements
            .iter()
            .map(|&(_, value)| outputs.arena.as_f64(value).unwrap())
            .collect();
        values
    };

    let once = [4.0, 6.0, 6.0, 10.0, 52.0, 62.0, 62.0, 74.0];
    assert_eq!(run("in_body", 1), once);
    assert_eq!(run("in_body", 2), once.map(|value| 2.0 * value));
    assert_eq!(run("before_loop", 0), [56.0, 68.0, 68.0, 84.0]);
}
