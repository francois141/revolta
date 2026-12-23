//! Functional equivalence of compiled AMD kernels against mathematical specifications.

use std::collections::HashMap;
use std::path::Path;

use revolta_amd_analysis::OutputType::F32;
use revolta_amd_analysis::{ArrayDef, ArrayKind, Element};
use revolta_equivalence::check::EquivCheckOptions;
use revolta_pipeline::{CanonicalCheckError, CanonicalCoverage, Inequivalence, check_equivalence};

use crate::common;
use common::amd::{
    GEMM_A_BASE as A_BASE, GEMM_B_BASE as B_BASE, GEMM_C_BASE as C_BASE, check_amd, gemm_arrays,
};

#[test]
fn amd_matmul_matches_specification_and_refutes_swapped_inputs() {
    let arrays = gemm_arrays([8, 8, 8]);
    let dims = [("M", 8), ("N", 8), ("K", 8)];
    assert_eq!(
        check_kernel_spec("matmul", 64, &arrays, None, "matmul", &dims).unwrap(),
        CanonicalCoverage::Full { total: 64 }
    );
    // Keep array names fixed and swap the kernel argument pointers so the kernel computes B @ A.
    assert_refuted(check_kernel_spec(
        "matmul",
        64,
        &arrays,
        Some(&[B_BASE, A_BASE, C_BASE]),
        "matmul",
        &dims,
    ));
}

#[test]
fn amd_mfma_matmul_matches_its_specification() {
    let arrays = gemm_arrays([32, 32, 8]);
    let verdict = check_kernel_spec(
        "mfma_matmul",
        256,
        &arrays,
        None,
        "matmul",
        &[("M", 32), ("N", 32), ("K", 8)],
    );
    assert_eq!(verdict.unwrap(), CanonicalCoverage::Full { total: 1024 });
}

#[test]
fn amd_bf16_mfma_matmul_matches_its_specification() {
    let [m, n, k] = [16, 16, 32];
    let arrays = [
        ("A", A_BASE, m * k, ArrayKind::Input, Element::Bf16),
        ("B", B_BASE, n * k, ArrayKind::Input, Element::Bf16),
        ("C", C_BASE, m * n, ArrayKind::Output(F32), Element::Word),
    ]
    .map(|(name, base, len, kind, element)| ArrayDef {
        name: name.into(),
        base,
        len,
        kind,
        element,
    });
    let verdict = check_kernel_spec(
        "mfma_bf16_matmul",
        64,
        &arrays,
        None,
        "matmul_transposed",
        &[("M", m), ("N", n), ("K", k)],
    );
    assert_eq!(verdict.unwrap(), CanonicalCoverage::Full { total: 256 });
}

#[test]
fn amd_softmax_matches_specification_and_refutes_wrong_row_width() {
    let arrays = [
        ("input", A_BASE, ArrayKind::Input),
        ("output", B_BASE, ArrayKind::Output(F32)),
    ]
    .map(|(name, base, kind)| ArrayDef {
        name: name.into(),
        base,
        len: 128,
        kind,
        element: Element::Word,
    });
    assert_eq!(
        check_kernel_spec(
            "softmax",
            128,
            &arrays,
            None,
            "row_softmax",
            &[("R", 8), ("C", 16)],
        )
        .unwrap(),
        CanonicalCoverage::Full { total: 128 }
    );
    assert_refuted(check_kernel_spec(
        "softmax",
        128,
        &arrays,
        None,
        "row_softmax",
        &[("R", 16), ("C", 8)],
    ));
}

fn check_kernel_spec(
    kernel: &str,
    workitems: u32,
    arrays: &[ArrayDef],
    kernarg_bases: Option<&[u64]>,
    spec_name: &str,
    dims: &[(&str, u64)],
) -> Result<CanonicalCoverage, CanonicalCheckError> {
    let manifest = Path::new(env!("CARGO_MANIFEST_DIR"));
    let file = format!("success/{kernel}.s");
    let source = std::fs::read_to_string(manifest.join("tests/amd").join(&file)).unwrap();
    let kernarg: Vec<u8> = match kernarg_bases {
        Some(bases) => bases.iter().flat_map(|b| b.to_le_bytes()).collect(),
        None => arrays.iter().flat_map(|a| a.base.to_le_bytes()).collect(),
    };
    let actual = check_amd(&file, &source, kernel, workitems, &kernarg, arrays).verified_outputs();

    let spec_path = manifest
        .join("../backend/revolta_equivalence/tests/specs")
        .join(format!("{spec_name}.spec"));
    let spec = std::fs::read_to_string(spec_path).unwrap();
    let dims: HashMap<String, u64> = dims.iter().map(|&(k, v)| (k.into(), v)).collect();
    let reference = revolta_spec::extract_expressions_from_spec(&spec, &dims)
        .unwrap()
        .lower(revolta_expr::Lowering::Folded)
        .unwrap();

    let outputs: Vec<String> = arrays
        .iter()
        .filter(|a| matches!(a.kind, ArrayKind::Output(_)))
        .map(|a| a.name.clone())
        .collect();

    check_equivalence(&reference, &actual, &outputs, &EquivCheckOptions::default())
}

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

#[test]
fn global_write_race_rejects_either_spec_before_comparing_outputs() {
    use revolta_graph::{ConflictKind, GraphConclusion, Space};
    use revolta_pipeline::{
        CanonicalBackend, KernelInput, LaunchSource, PipelineError, SpecInput, SpecSource,
        verify_kernel_canonical,
    };

    let launch = serde_json::json!({
        "block": 128,
        "arrays": [
            {"name": "a", "kind": "in", "dtype": "f32", "shape": [128]},
            {"name": "out", "kind": "out", "dtype": "f32", "shape": [64]}
        ],
        "params": [{"ptr": "a"}, {"ptr": "out"}]
    });
    let kernel = KernelInput {
        kernel_path: std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("tests/amd/check_failure/ww_race.s"),
        kernel_name: None,
        launch_source: LaunchSource::InlineJson(launch.to_string()),
    };

    for expression in ["a[i + N]", "a[i]"] {
        let spec = SpecInput {
            source: SpecSource::SpecTextOrFilePath(format!(
                "dim N; dim M; array a[M]; array out[N]; out[i] = {expression};"
            )),
            dims: HashMap::from([("N".into(), 64), ("M".into(), 128)]),
        };

        let error =
            verify_kernel_canonical(&kernel, &spec, &CanonicalBackend::default()).unwrap_err();
        let PipelineError::GraphCheckFailed(run) = error else {
            panic!("{expression}: expected a graph check failure, got {error}");
        };

        assert_eq!(run.graph_report.conclusion(), GraphConclusion::Rejected);
        assert!(
            run.graph_report.conflicts.violations().iter().any(|race| {
                race.kind == ConflictKind::WriteWrite && race.location.space() == Space::Global
            }),
            "{expression}: {:?}",
            run.graph_report.conflicts
        );
    }
}
