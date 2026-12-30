//! Shared Trainium fixture loading, tracing, lowering, evaluation and snapshot comparisons.

use std::fmt::Write;
use std::path::{Path, PathBuf};

use revolta_expr::SymbolicOutputs;
use revolta_graph::{GraphConclusion, check_graph};
use revolta_pipeline::{KernelInput, LaunchSource};
use revolta_trainium_analysis::frontend::ast::Kernel;
use revolta_trainium_analysis::frontend::trace::{TraceError, Tracer};
use revolta_trainium_analysis::{
    Access, Execution, KernelCall, Location, LoweredKernel, Mode, OrderingPolicy, PARTITION_STRIDE,
    Reducer, TileSizes, evaluate, footprints, lower_kernel, record_graph,
};

const FOOTPRINTS: &[&str] = &[
    "success/affine_vector_sum",
    "success/sequential_carried",
    "success/affine_matmul_accumulate",
    "success/placed_tiles",
    "success/access_patterns",
    "success/indirect",
    "success/loop_origins",
];

pub fn fixture_check(name: &str, call: &KernelCall) {
    let fixture = fixtures_dir().join(name);
    let lowered = lowering_check(name, "kernel", call);
    if name.starts_with("check_failure/") || FOOTPRINTS.contains(&name) {
        compare_snapshot(
            fixture.with_extension("footprints"),
            render_footprints(&lowered),
        );
    }

    let run = evaluate(&lowered);
    let graph = record_graph(&lowered, OrderingPolicy::BASELINE, &Execution::of(&run));
    let report = check_graph(&graph);
    let expected = match name.split('/').next() {
        Some("success") => GraphConclusion::Verified,
        Some("check_failure") => GraphConclusion::Rejected,
        _ => panic!("{name}: checked fixtures live in success/ or check_failure/"),
    };
    assert_eq!(
        report.conclusion(),
        expected,
        "{name}: unexpected graph conclusion: {report:#?}"
    );

    let outputs = run
        .unwrap_or_else(|e| panic!("{name}: {e}"))
        .lower(revolta_expr::Lowering::Folded)
        .unwrap();
    let mut rendered = String::new();
    for (array, elements) in &outputs.outputs {
        for &(index, value) in elements {
            writeln!(
                rendered,
                "{array}[{index}] = {}",
                outputs.arena.display_expr(value)
            )
            .unwrap();
        }
    }
    compare_snapshot(fixture.with_extension("out"), rendered.clone());
    compare_file(&fixture.with_extension("expected"), &rendered, false);
}

pub fn trace_fixture(name: &str, kernel: &str, call: &KernelCall) -> Result<Kernel, TraceError> {
    let file = fixtures_dir().join(name).with_extension("py");
    Tracer::from_env().trace(&file, &[], kernel, call)
}

pub fn lowering_check(name: &str, kernel: &str, call: &KernelCall) -> LoweredKernel {
    let fixture = fixtures_dir().join(name);
    let traced = trace_fixture(name, kernel, call).unwrap_or_else(|e| panic!("{name}: {e}"));
    let lowered = lower_kernel(&traced).unwrap_or_else(|e| panic!("{name}: {e}"));
    let base = fixture.with_file_name(match kernel {
        "kernel" => name.rsplit('/').next().unwrap(),
        kernel => kernel,
    });
    compare_snapshot(base.with_extension("ast"), traced.to_string());
    compare_snapshot(base.with_extension("ir"), lowered.to_string());
    lowered
}

pub fn compare_snapshot(expected_path: PathBuf, actual: String) {
    print!("{actual}");
    compare_file(&expected_path, &actual, true);
}

pub fn fixtures_dir() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/trainium")
}

pub fn fixture_input(path: &str) -> KernelInput {
    KernelInput {
        kernel_path: fixtures_dir().join(path),
        kernel_name: None,
        launch_source: LaunchSource::None,
    }
}

pub fn nki_sample_source(name: &str) -> String {
    let path = fixtures_dir().join(format!("success/nki_samples/{name}.py"));
    std::fs::read_to_string(&path).unwrap_or_else(|e| panic!("read {}: {e}", path.display()))
}

pub const fn reduced_tiles(pmax: u64, gemm_moving_fmax: u64) -> TileSizes {
    TileSizes {
        pmax,
        gemm_stationary_fmax: pmax,
        gemm_moving_fmax,
        sbuf_fmax_bytes: TileSizes::HARDWARE.sbuf_fmax_bytes,
    }
}

// Replace hardcoded 512 sequence-length assertions so tiled attention runs with smaller tiles.
pub fn tileable_attention_kernels() -> String {
    nki_sample_source("attention_kernels")
        .replace("assert seqlen_q >= 512", "assert seqlen_q >= FMAX_MOVING")
}

// Replace v3's hardcoded 512 sequence tile size so it splits across smaller tiles.
pub fn tileable_mamba_kernels() -> String {
    nki_sample_source("mamba_nki_kernels").replace(
        "seq_len_fsize = 512\n",
        "seq_len_fsize = nl.tile_size.gemm_moving_fmax\n",
    )
}

pub fn lower_fixture(name: &str, kernel: &str, call: &KernelCall) -> LoweredKernel {
    let traced = trace_fixture(name, kernel, call).unwrap_or_else(|e| panic!("{name}: {e}"));
    lower_kernel(&traced).unwrap_or_else(|e| panic!("{kernel}: {e}"))
}

pub fn lower_sample(name: &str, kernel: &str, call: &KernelCall) -> LoweredKernel {
    lower_fixture(
        &format!("success/nki_samples/{name}_nki_kernels"),
        kernel,
        call,
    )
}

fn lower_sample_source(name: &str, source: &str, kernel: &str, call: &KernelCall) -> LoweredKernel {
    let file = fixtures_dir().join(format!("success/nki_samples/{name}.py"));
    let traced = Tracer::from_env()
        .trace_source(&file, source, Some(kernel), call)
        .unwrap_or_else(|e| panic!("{kernel}: {e}"));
    lower_kernel(&traced).unwrap_or_else(|e| panic!("{kernel}: {e}"))
}

pub fn lower_attention(
    source: &str,
    kernel: &str,
    tile_sizes: TileSizes,
    shape: &[u64],
) -> LoweredKernel {
    // v10 sizes its manual SBUF allocations for bfloat16 inputs.
    let dtype = if kernel == "attn_fwd_v10" {
        "bfloat16"
    } else {
        "float32"
    };
    let shapes = [("q", shape), ("k", shape), ("v", shape)];
    let dtypes = [("q", dtype), ("k", dtype), ("v", dtype)];
    let call = KernelCall {
        dtypes: &dtypes,
        tile_sizes,
        ..KernelCall::new(&shapes)
    };
    lower_sample_source("attention_kernels", source, kernel, &call)
}

pub fn lower_mamba(
    source: &str,
    kernel: &str,
    tile_sizes: TileSizes,
    [batch, channels, seq_len, state]: [u64; 4],
) -> LoweredKernel {
    let (sequence, a, by_state): (&[u64], &[u64], &[u64]) = (
        &[batch, channels, seq_len],
        &[channels, state],
        &[batch, state, seq_len],
    );
    let shapes = [
        ("delta", sequence),
        ("u", sequence),
        ("A", a),
        ("B", by_state),
        ("C", by_state),
    ];
    let dtypes = ["delta", "u", "A", "B", "C"].map(|param| (param, "float32"));
    let call = KernelCall {
        dtypes: &dtypes,
        tile_sizes,
        ..KernelCall::new(&shapes)
    };
    lower_sample_source("mamba_nki_kernels", source, kernel, &call)
}

pub fn eval_kernel(lowered: &LoweredKernel) -> SymbolicOutputs {
    evaluate(lowered)
        .unwrap()
        .lower(revolta_expr::Lowering::Folded)
        .unwrap()
}

fn compare_file(path: &Path, actual: &str, allow_bless: bool) {
    if allow_bless && std::env::var_os("REVOLTA_BLESS").is_some_and(|v| v == "1") {
        std::fs::write(path, actual).unwrap_or_else(|e| panic!("write {}: {e}", path.display()));
        return;
    }

    let hint = if allow_bless {
        " (rerun with REVOLTA_BLESS=1 to accept)"
    } else {
        " (REVOLTA_BLESS does not rewrite .expected)"
    };
    let expected = std::fs::read_to_string(path)
        .unwrap_or_else(|e| panic!("read {}: {e}{hint}", path.display()));
    assert!(
        actual == expected,
        "output differs from {}{hint}\n--- expected\n{expected}--- actual\n{actual}",
        path.display()
    );
}

fn render_footprints(kernel: &LoweredKernel) -> String {
    let mut out = String::new();
    for (instr, accesses) in footprints(kernel).iter() {
        let rendered: Vec<String> = accesses
            .iter()
            .map(|access: &Access| {
                let mode = match access.mode {
                    Mode::Read => "read".to_string(),
                    Mode::Write => "write".to_string(),
                    Mode::Accumulate(Reducer::Matmul) => "accumulate(matmul)".to_string(),
                    Mode::Accumulate(Reducer::Elementwise(op)) => {
                        format!("accumulate({})", op.name())
                    }
                };
                let runs: Vec<String> = access
                    .runs
                    .iter()
                    .map(|run| match access.location {
                        Location::Placed(_) => format!(
                            "p{}:{}..{}",
                            run.start / PARTITION_STRIDE,
                            run.start % PARTITION_STRIDE,
                            run.end - run.start / PARTITION_STRIDE * PARTITION_STRIDE
                        ),
                        Location::Elements(_) => format!("{}..{}", run.start, run.end),
                    })
                    .collect();
                let name = &kernel.tensors[access.tensor].name;
                format!("{mode} {name}[{}]", runs.join(", "))
            })
            .collect();
        writeln!(out, "{}: {}", instr.0, rendered.join("; ")).unwrap();
    }
    out
}
