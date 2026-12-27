//! Functional equivalence of NKI kernels against mathematical specifications.

use std::collections::HashMap;

use crate::common::trainium::{
    eval_kernel, fixture_input, fixture_source, fixtures_dir, lower_attention, lower_mamba,
    lower_sample, nki_sample_source, reduced_tiles, tileable_attention_kernels,
    tileable_mamba_kernels,
};
use revolta_equivalence::check::EquivCheckOptions;
use revolta_expr::SymbolicOutputs;
use revolta_graph::GraphConclusion;
use revolta_pipeline::{
    CanonicalBackend, CanonicalCheckError, CanonicalCoverage, EquivalenceFailure, Inequivalence,
    KernelInput, LaunchSource, PipelineError, SpecInput, SpecSource, check_equivalence,
    verify_kernel_canonical, verify_race,
};
use revolta_trainium_analysis::frontend::parse::{Constant, KernelCall, TileSizes};

#[test]
fn nki_kernel_equal_to_its_spec_and_race_free_is_accepted() {
    let spec_path = fixtures_dir().join("success/matmul.spec");
    let verified = verify_kernel_canonical(
        &fixture_input("success/matmul.py"),
        &matmul_spec(&spec_path.display().to_string()),
        &CanonicalBackend::default(),
    )
    .unwrap();
    assert_eq!(
        verified.solution.equiv_report.coverage(),
        CanonicalCoverage::Full { total: 6 }
    );
}

#[test]
fn nki_sampled_verification_reports_sampled_coverage_while_full_refutes_tail() {
    // Match the 2x3 matmul on row 0 (elements 0..3) and write 0 on row 1 (elements 3..6).
    let first_row_only = "\
        dim M; dim N; dim K;\
        array a_t[K, M]; array b[K, N]; array out[M, N];\
        out[i, j] = where(i == 0, sum(k in 0..K, a_t[k, i] * b[k, j]), 0);";
    let kernel = fixture_input("success/matmul.py");
    let spec = matmul_spec(first_row_only);

    let sampled_backend = CanonicalBackend {
        options: EquivCheckOptions {
            sample: 3,
            ..EquivCheckOptions::default()
        },
    };
    let sampled = verify_kernel_canonical(&kernel, &spec, &sampled_backend).unwrap();
    assert_eq!(
        sampled.solution.equiv_report.coverage(),
        CanonicalCoverage::Sampled {
            checked: 3,
            total: 6,
        }
    );

    let err = verify_kernel_canonical(&kernel, &spec, &CanonicalBackend::default()).unwrap_err();
    let PipelineError::EquivalenceFailed {
        cause: EquivalenceFailure::Canonical(CanonicalCheckError::NotEquivalent(ineq)),
        ..
    } = err
    else {
        panic!("expected canonical refutation on unchecked second row, got {err}");
    };
    assert_eq!(
        ineq,
        Inequivalence::Refuted {
            refuted: [3, 4, 5].map(|i| ("out".to_string(), i)).to_vec(),
            unproven: vec![],
        }
    );
}

// Test that a launch's `indices` give the spec's index arrays their integers: the rows the
// kernel's `contents` make its DMAs move verify, and a changed row is refuted.
#[test]
fn launch_indices_fill_the_spec_index_arrays() {
    let launch = |picked: &str| {
        let spec = fixtures_dir().join("success/dynamic_dma.spec");
        LaunchSource::InlineJson(format!(
            r#"{{"kernel": "kernel", "spec": {spec:?}, "dims": {{"N": 6, "W": 2, "ROWS": 2, "ONE": 1, "N3": 3}},
                "indices": {{"picked": {picked}, "start": [3]}},
                "shapes": {{"x": [6, 2], "rows": [3, 1], "start": [1, 1], "places": [2, 1]}},
                "contents": {{"rows": [5, 7, 2], "start": [3], "places": [0, 2]}},
                "write_after_write": "ordered", "trace": {{}}}}"#
        ))
    };
    let verify = |picked: &str| {
        let kernel = KernelInput {
            launch_source: launch(picked),
            ..fixture_input("success/dynamic_dma.py")
        };
        let spec = SpecInput {
            source: SpecSource::FromLaunchFile,
            dims: HashMap::new(),
        };
        verify_kernel_canonical(&kernel, &spec, &CanonicalBackend::default())
    };

    let verified = verify("[5, 2]").unwrap();
    assert_eq!(
        verified.solution.equiv_report.coverage(),
        CanonicalCoverage::Full { total: 14 }
    );

    let err = verify("[5, 3]").unwrap_err();
    let PipelineError::EquivalenceFailed {
        cause: EquivalenceFailure::Canonical(CanonicalCheckError::NotEquivalent(ineq)),
        ..
    } = err
    else {
        panic!("expected a refuted gathered row, got {err}");
    };
    assert_eq!(
        ineq,
        Inequivalence::Refuted {
            refuted: [2, 3].map(|i| ("gathered".to_string(), i)).to_vec(),
            unproven: vec![],
        }
    );
}

#[test]
fn nki_kernel_with_a_race_is_rejected() {
    let error = verify_race(&fixture_input("check_failure/back_to_back_dmas.py")).unwrap_err();
    let PipelineError::GraphCheckFailed(kernel) = error else {
        panic!("expected a graph check failure, got {error}");
    };
    // Graph failures still preserve the evaluated symbolic outputs on the error.
    assert!(kernel.outputs.is_ok());
    assert_eq!(kernel.graph_report.conclusion(), GraphConclusion::Rejected);
}

#[test]
fn nki_gemm_relu_matches_specification_and_refutes_unclamped_product() {
    let shapes: [(&str, &[u64]); 3] = [("a_t", &[8, 4]), ("b", &[8, 4]), ("out", &[4, 4])];
    let dims = [("M", 4), ("N", 4), ("K", 8)];
    let actual = eval_kernel(&lower_sample(
        &fixture_source("success/gemm_relu"),
        &[],
        "kernel",
        &KernelCall::new(&shapes),
    ));
    let clamped = spec_outputs("gemm_relu", &dims);
    let unclamped = spec_outputs("matmul", &dims);
    assert_equivalent(&clamped, &actual, "out", 16);
    assert_refuted(check_full(&unclamped, &actual, "out"));
}

#[test]
fn nki_softmax_and_fused_softmax_match_specification() {
    let plain = eval_kernel(&lower_sample(
        &fixture_source("success/softmax"),
        &[],
        "kernel",
        &KernelCall::new(&[("x", &[2, 3])]),
    ));
    let plain_spec = spec_outputs("softmax", &[("P", 2), ("F", 3)]);
    assert_equivalent(&plain_spec, &plain, "kernel_out", 6);

    let fused = eval_kernel(&lower_sample(
        &fixture_source("success/fused_softmax"),
        &[],
        "kernel",
        &KernelCall::new(&[("x", &[2, 4])]),
    ));
    let fused_spec = spec_outputs("softmax", &[("P", 2), ("F", 4)]);
    assert_equivalent(&fused_spec, &fused, "kernel_out", 8);
}

#[test]
fn nki_attention_v1_and_v2_match_on_first_row() {
    let kernels = nki_sample_source("attention_kernels");
    let hw = TileSizes::HARDWARE;
    let shape = [128, 128];
    let v1 = eval_kernel(&lower_attention(&kernels, "attn_fwd_v1", hw, &shape));
    let v2 = eval_kernel(&lower_attention(&kernels, "attn_fwd_v2", hw, &shape));
    let reference = spec_outputs("attention", &[("D", 128), ("N", 128)]);
    // v1 and v2 require 128x128 inputs; check only the first 128-element row for speed.
    let first_row = EquivCheckOptions {
        sample: 128,
        ..EquivCheckOptions::default()
    };
    let expected = CanonicalCoverage::Sampled {
        checked: 128,
        total: 16384,
    };
    let arrays = ["kernel_out".to_string()];
    assert_eq!(
        check_equivalence(&reference, &v2, &arrays, &first_row).unwrap(),
        expected
    );
    assert_eq!(
        check_equivalence(&v1, &v2, &arrays, &first_row).unwrap(),
        expected
    );
}

#[test]
fn nki_tiled_attention_versions_match_specification() {
    let tileable = tileable_attention_kernels();
    let tiles = reduced_tiles(4, 8);
    // Use three 8-column key tiles so modulo-2 buffer indexing bugs fail on the third tile.
    let shape = [4, 24];
    let reference = spec_outputs("attention", &[("D", 4), ("N", 24)]);
    let versions = [
        "attn_fwd_v3",
        "attn_fwd_v4",
        "attn_fwd_v5",
        "attn_fwd_v6",
        "attn_fwd_v7",
        "attn_fwd_v8",
        "attn_fwd_v8a",
        "attn_fwd_v10",
    ];
    assert_versions_match_spec(&versions, &reference, "kernel_out", 96, |kernel| {
        eval_kernel(&lower_attention(&tileable, kernel, tiles, &shape))
    });

    // With 4-column key tiles at seqlen 32, eight key tiles wrap across v10's seven PSUM banks.
    let wrapped = eval_kernel(&lower_attention(
        &tileable,
        "attn_fwd_v10",
        reduced_tiles(4, 4),
        &[4, 32],
    ));
    let wrapped_spec = spec_outputs("attention", &[("D", 4), ("N", 32)]);
    assert_equivalent(&wrapped_spec, &wrapped, "kernel_out", 128);
}

#[test]
fn nki_tensor_addition_matches_its_specification() {
    let shape: &[u64] = &[256, 1024];
    let shapes = [("a_input", shape), ("b_input", shape)];
    let dtypes = [("a_input", "float32"), ("b_input", "float32")];
    let call = KernelCall {
        dtypes: &dtypes,
        ..KernelCall::new(&shapes)
    };
    let kernels = nki_sample_source("tensor_addition_nki_kernels");
    let actual = eval_kernel(&lower_sample(&kernels, &[], "nki_tensor_add", &call));
    let reference = spec_outputs("tensor_addition", &[("M", 256), ("N", 1024)]);
    assert_equivalent(&reference, &actual, "c_output", 256 * 1024);
}

#[test]
fn nki_matmul_basic_matches_its_specification() {
    // nki_matmul_basic_ requires fixed 64x512x128 dimensions.
    let hw = TileSizes::HARDWARE;
    let actual = eval_matmul("nki_matmul_basic_", hw, [64, 512, 128], &[]);
    let dims = [("M", 64), ("N", 512), ("K", 128)];
    let reference = spec_outputs("matrix_multiplication", &dims);
    assert_equivalent(&reference, &actual, "result", 64 * 512);
}

#[test]
fn nki_tiled_matmuls_match_specification() {
    let tiles = reduced_tiles(2, 4);
    let dims = [64, 16, 32];
    let spec_dims = [("M", 64), ("N", 16), ("K", 32)];
    let reference = spec_outputs("matrix_multiplication", &spec_dims);
    let versions = [
        "nki_matmul_tiled_",
        "nki_matmul_hoist_load_",
        "nki_matmul_block_free_dimension_",
        "nki_matmul_fully_optimized_",
    ];
    assert_versions_match_spec(&versions, &reference, "result", 64 * 16, |kernel| {
        eval_matmul(kernel, tiles, dims, &[])
    });

    // Override the default block sizes with caller-supplied constants.
    let blocks = [
        ("TILES_IN_BLOCK_M", Constant::Int(2)),
        ("TILES_IN_BLOCK_N", Constant::Int(2)),
        ("TILES_IN_BLOCK_K", Constant::Int(2)),
    ];
    let custom = eval_matmul(
        "nki_matmul_fully_optimized_",
        reduced_tiles(4, 8),
        [16, 32, 16],
        &blocks,
    );
    let custom_dims = [("M", 16), ("N", 32), ("K", 16)];
    let custom_spec = spec_outputs("matrix_multiplication", &custom_dims);
    assert_equivalent(&custom_spec, &custom, "result", 16 * 32);
}

#[test]
fn nki_transpose2d_matches_its_specification() {
    let shape_2d = [3, 4];
    let constants = [("shape2D", Constant::Ints(&shape_2d))];
    let call = KernelCall {
        dtypes: &[("in_tensor", "float32")],
        constants: &constants,
        ..KernelCall::new(&[("in_tensor", &[5, 12])])
    };
    let kernels = nki_sample_source("transpose2d_nki_kernels");
    let actual = eval_kernel(&lower_sample(
        &kernels,
        &[],
        "tensor_transpose2D_kernel_",
        &call,
    ));
    let reference = spec_outputs("transpose2d", &[("P", 5), ("X", 3), ("Y", 4)]);
    assert_equivalent(&reference, &actual, "out_tensor", 60);
}

#[test]
fn nki_average_pool2d_matches_its_specification() {
    let kernels = nki_sample_source("average_pool2d_nki_kernels");
    for [c, h, w, s] in [[2, 6, 6, 2], [3, 8, 12, 4]] {
        let shape: &[u64] = &[c, h, w];
        let shapes = [("in_tensor", shape)];
        let constants = [("pool_size", Constant::Int(s as i64))];
        let call = KernelCall {
            dtypes: &[("in_tensor", "float32")],
            constants: &constants,
            ..KernelCall::new(&shapes)
        };
        let actual = eval_kernel(&lower_sample(&kernels, &[], "tensor_avgpool_kernel", &call));
        let dims = [
            ("C", c),
            ("H", h),
            ("W", w),
            ("S", s),
            ("HOUT", h / s),
            ("WOUT", w / s),
        ];
        let reference = spec_outputs("average_pool2d", &dims);
        assert_equivalent(&reference, &actual, "out_tensor", c * (h / s) * (w / s));
    }
}

#[test]
fn nki_mambas_match_specification_and_refute_dropped_carry() {
    let tileable = tileable_mamba_kernels();
    let tiles = reduced_tiles(64, 4);
    let dims = [2, 128, 8, 2];
    let spec_dims = [("BATCH", 2), ("CH", 128), ("L", 8), ("N", 2)];
    let reference = spec_outputs("mamba", &spec_dims);
    let versions = ["mamba_v1", "mamba_v2", "mamba_v3"];
    assert_versions_match_spec(&versions, &reference, "output", 2 * 128 * 8, |kernel| {
        eval_kernel(&lower_mamba(&tileable, kernel, tiles, dims))
    });

    // Resetting each sequence tile's initial scan state to zero breaks cross-tile carry.
    let dropped_carry = tileable.replace("initial=scan_init,", "initial=0.0,");
    assert_ne!(dropped_carry, tileable);
    let broken = eval_kernel(&lower_mamba(&dropped_carry, "mamba_v3", tiles, dims));
    assert_refuted(check_full(&reference, &broken, "output"));
}

#[test]
fn nki_tensor_indirection_matches_specification_and_refutes_changed_offset() {
    // 32 rows and 32 offsets exercise two 16-partition groups and two 16-offset index columns.
    let offsets: Vec<u64> = (0..32).map(|i| (i * 7) % 20).collect();
    let shapes: [(&str, &[u64]); 2] = [("index_tensor", &[1, 32]), ("data_tensor", &[32, 20])];
    let call = KernelCall {
        contents: &[("index_tensor", &offsets)],
        ..KernelCall::new(&shapes)
    };
    let kernels = nki_sample_source("tensor_indirection_nki_kernels");
    let actual = eval_kernel(&lower_sample(
        &kernels,
        &[],
        "tensor_indirection_kernel",
        &call,
    ));
    let spec_path = fixtures_dir().join("success/tensor_indirection.spec");
    let spec = std::fs::read_to_string(spec_path).unwrap();

    let indirection_spec = |offsets: &[u64]| {
        let dims = HashMap::from([
            ("DATA_P".to_string(), 32),
            ("DATA_F".to_string(), 20),
            ("INDEX_F".to_string(), 32),
            ("ONE".to_string(), 1),
        ]);
        let values = offsets.iter().map(|&offset| offset as i64).collect();
        let indices = HashMap::from([("index_tensor".to_string(), values)]);
        revolta_spec::extract_expressions_from_spec_with_indices(&spec, &dims, &indices)
            .unwrap()
            .lower(revolta_expr::Lowering::Folded)
            .unwrap()
    };

    let reference = indirection_spec(&offsets);
    assert_equivalent(&reference, &actual, "out_tensor", 32 * 32);

    let mut moved = offsets;
    moved[17] = (moved[17] + 1) % 20;
    let wrong = indirection_spec(&moved);
    assert_refuted(check_full(&wrong, &actual, "out_tensor"));
}

fn matmul_spec(spec: &str) -> SpecInput {
    SpecInput {
        source: SpecSource::SpecTextOrFilePath(spec.to_string()),
        dims: HashMap::from([
            ("M".to_string(), 2),
            ("N".to_string(), 3),
            ("K".to_string(), 4),
        ]),
    }
}

fn eval_matmul(
    kernel: &str,
    tile_sizes: TileSizes,
    [m, n, k]: [u64; 3],
    constants: &[(&str, Constant)],
) -> SymbolicOutputs {
    let (lhs_t, rhs): (&[u64], &[u64]) = (&[k, m], &[k, n]);
    let shapes = [("lhsT", lhs_t), ("rhs", rhs)];
    let call = KernelCall {
        tile_sizes,
        constants,
        ..KernelCall::new(&shapes)
    };
    let kernels = nki_sample_source("matrix_multiplication_nki_kernels");
    eval_kernel(&lower_sample(&kernels, &[], kernel, &call))
}

fn spec_outputs(name: &str, dims: &[(&str, u64)]) -> SymbolicOutputs {
    let path = fixtures_dir().join(format!("success/{name}.spec"));
    let spec = std::fs::read_to_string(path).unwrap();
    let dims = dims
        .iter()
        .map(|&(dim, value)| (dim.to_string(), value))
        .collect::<HashMap<_, _>>();
    revolta_spec::extract_expressions_from_spec(&spec, &dims)
        .unwrap()
        .lower(revolta_expr::Lowering::Folded)
        .unwrap()
}

fn check_full(
    reference: &SymbolicOutputs,
    actual: &SymbolicOutputs,
    array: &str,
) -> Result<CanonicalCoverage, CanonicalCheckError> {
    check_equivalence(
        reference,
        actual,
        &[array.to_string()],
        &EquivCheckOptions::default(),
    )
}

#[track_caller]
fn assert_equivalent(
    reference: &SymbolicOutputs,
    actual: &SymbolicOutputs,
    array: &str,
    total: u64,
) {
    assert_eq!(
        check_full(reference, actual, array).unwrap(),
        CanonicalCoverage::Full { total }
    );
}

#[track_caller]
fn assert_versions_match_spec(
    kernels: &[&str],
    reference: &SymbolicOutputs,
    array: &str,
    total: u64,
    mut eval: impl FnMut(&str) -> SymbolicOutputs,
) {
    let expected = CanonicalCoverage::Full { total };
    for &kernel in kernels {
        let actual = eval(kernel);
        let coverage = check_full(reference, &actual, array)
            .unwrap_or_else(|e| panic!("{kernel} against spec: {e}"));
        assert_eq!(coverage, expected, "{kernel} against spec");
    }
}

#[track_caller]
fn assert_refuted(verdict: Result<CanonicalCoverage, CanonicalCheckError>) {
    assert!(
        matches!(
            &verdict,
            Err(CanonicalCheckError::NotEquivalent(
                Inequivalence::Refuted { refuted, .. },
            )) if !refuted.is_empty()
        ),
        "expected a confirmed difference, got {verdict:?}"
    );
}
