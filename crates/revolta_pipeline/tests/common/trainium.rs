//! Shared Trainium/NKI test helpers: fixture loading, CPython-trace parity checks,
//! lowering/evaluation helpers, and snapshot comparisons (`REVOLTA_BLESS=1` rewrites `.ast`,
//! `.ir`, `.out`, and `.footprints`, never `.expected`).

use std::collections::BTreeMap;
use std::fmt::Write;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicUsize, Ordering};

use revolta_expr::SymbolicOutputs;
use revolta_graph::{GraphConclusion, check_graph};
use revolta_pipeline::{KernelInput, LaunchSource};
use revolta_trainium_analysis::frontend::ast::{
    Barrier, Dtype, HbmDecl, Instruction, Kernel, LoopId, LoopIteration, LoopKind, NoReorderId,
    Operand, Origin, Reordering, Statement, TensorName, TileDecl,
};
use revolta_trainium_analysis::frontend::error::ParseError;
use revolta_trainium_analysis::frontend::parse::{self, KernelCall, TileSizes};
use revolta_trainium_analysis::frontend::trace::Tracer;
use revolta_trainium_analysis::{
    Access, Execution, Location, LoweredKernel, Mode, OrderingPolicy, PARTITION_STRIDE, Reducer,
    evaluate, footprints, lower_kernel, record_graph,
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

pub fn fixture_check(name: &str, modules: &[&str], call: &KernelCall) {
    let fixture = fixtures_dir().join(name);
    let lowered = lowering_check(name, "kernel", modules, call);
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

pub fn lowering_check(
    name: &str,
    kernel: &str,
    modules: &[&str],
    call: &KernelCall,
) -> LoweredKernel {
    let fixture = fixtures_dir().join(name);
    let source = std::fs::read_to_string(fixture.with_extension("py")).unwrap();
    let owned_modules: Vec<(String, String)> = modules
        .iter()
        .map(|module| {
            let path = fixture.with_file_name(format!("{module}.py"));
            let text = std::fs::read_to_string(&path)
                .unwrap_or_else(|e| panic!("read {}: {e}", path.display()));
            let stem = path.file_stem().unwrap().to_str().unwrap().to_string();
            (stem, text)
        })
        .collect();
    let module_refs: Vec<(&str, &str)> = owned_modules
        .iter()
        .map(|(n, s)| (n.as_str(), s.as_str()))
        .collect();

    let parsed = parse::parse_kernel_for_call(&source, &module_refs, kernel, call)
        .unwrap_or_else(|e| panic!("{name}: {e}"));
    assert_traced_matches(&fixture.with_extension("py"), kernel, call, &parsed);
    let lowered = lower_kernel(&parsed).unwrap_or_else(|e| panic!("{name}: {e}"));
    let base = fixture.with_file_name(match kernel {
        "kernel" => name.rsplit('/').next().unwrap(),
        kernel => kernel,
    });
    compare_snapshot(base.with_extension("ast"), parsed.to_string());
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

pub fn fixture_source(name: &str) -> String {
    let path = fixtures_dir().join(name).with_extension("py");
    std::fs::read_to_string(&path).unwrap_or_else(|e| panic!("read {}: {e}", path.display()))
}

pub fn nki_sample_source(name: &str) -> String {
    fixture_source(&format!("success/nki_samples/{name}"))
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

pub fn lower_sample(
    source: &str,
    modules: &[(&str, &str)],
    kernel: &str,
    call: &KernelCall,
) -> LoweredKernel {
    let parsed = parse_and_trace_kernel(source, modules, kernel, call)
        .unwrap_or_else(|e| panic!("{kernel}: {e}"));
    lower_kernel(&parsed).unwrap_or_else(|e| panic!("{kernel}: {e}"))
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
    let utils = nki_sample_source("attention_kernel_utils");
    lower_sample(
        source,
        &[("attention_kernel_utils", utils.as_str())],
        kernel,
        &call,
    )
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
    lower_sample(source, &[], kernel, &call)
}

pub fn eval_kernel(lowered: &LoweredKernel) -> SymbolicOutputs {
    evaluate(lowered)
        .unwrap()
        .lower(revolta_expr::Lowering::Folded)
        .unwrap()
}

fn parse_and_trace_kernel(
    source: &str,
    modules: &[(&str, &str)],
    name: &str,
    call: &KernelCall,
) -> Result<Kernel, ParseError> {
    static TRACES: AtomicUsize = AtomicUsize::new(0);
    let parsed = parse::parse_kernel_for_call(source, modules, name, call)?;
    let dir = std::env::temp_dir().join(format!(
        "revolta-trace-{}-{}",
        std::process::id(),
        TRACES.fetch_add(1, Ordering::Relaxed)
    ));
    std::fs::create_dir_all(&dir).unwrap();
    let file = dir.join("traced_kernel.py");
    std::fs::write(&file, source).unwrap();
    for (module, source) in modules {
        std::fs::write(dir.join(format!("{module}.py")), source).unwrap();
    }
    assert_traced_matches(&file, name, call, &parsed);
    std::fs::remove_dir_all(&dir).unwrap();
    Ok(parsed)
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
                    Mode::Synchronize => "synchronize".to_string(),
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

pub fn tracer() -> Tracer {
    static PYTHON: OnceLock<PathBuf> = OnceLock::new();
    Tracer::new(PYTHON.get_or_init(|| {
        let venv =
            Path::new(env!("CARGO_MANIFEST_DIR")).join("../../target/revolta-python/bin/python");
        let python = std::env::var_os("REVOLTA_PYTHON")
            .map(PathBuf::from)
            .or_else(|| venv.exists().then_some(venv))
            .unwrap_or_else(|| PathBuf::from("python3"));
        let numpy = Command::new(&python)
            .args(["-I", "-c", "import numpy"])
            .output();
        assert!(
            numpy.is_ok_and(|output| output.status.success()),
            "NKI kernels are traced under CPython with numpy, but `{}` cannot import numpy. \
             Run `./scripts/python-env.sh` from the repository root or set REVOLTA_PYTHON \
             to a Python interpreter with NumPy.",
            python.display()
        );
        python
    }))
}

// Traced AST must match parsed AST up to declared tensor names and Python loops.
fn assert_traced_matches(file: &Path, kernel: &str, call: &KernelCall, parsed: &Kernel) {
    let traced = tracer()
        .trace(file, &[], kernel, call)
        .unwrap_or_else(|e| panic!("{}: tracing `{kernel}`: {e}", file.display()));
    let [parsed, traced] = [parsed, &traced].map(|kernel| canonical(kernel).to_string());
    assert!(
        parsed == traced,
        "{}: `{kernel}` traced differs from parsed\n--- parsed\n{parsed}--- traced\n{traced}",
        file.display()
    );
}

fn canonical(kernel: &Kernel) -> Kernel {
    let mut names = BTreeMap::new();
    for statement in &kernel.body {
        let declared = match statement {
            Statement::Declare(tile) => &tile.name,
            Statement::DeclareHbm(tensor) => &tensor.name,
            Statement::Instruction(_) | Statement::Barrier(_) => continue,
        };
        if !kernel.returned.contains(declared) {
            let renamed = TensorName(format!("t{}", names.len()));
            names.insert(declared.clone(), renamed);
        }
    }
    let rename = |name: &TensorName| names.get(name).cloned().unwrap_or_else(|| name.clone());
    let mut loop_ids = BTreeMap::new();
    let mut blocks = BTreeMap::new();

    let body = kernel
        .body
        .iter()
        .map(|statement| match statement {
            Statement::Declare(tile) => Statement::Declare(TileDecl {
                name: rename(&tile.name),
                dtype: rename_dtype(&tile.dtype, &rename),
                ..tile.clone()
            }),
            Statement::DeclareHbm(tensor) => Statement::DeclareHbm(HbmDecl {
                name: rename(&tensor.name),
                dtype: rename_dtype(&tensor.dtype, &rename),
                ..tensor.clone()
            }),
            Statement::Barrier(barrier) => Statement::Barrier(Barrier {
                data: rename_operand(&barrier.data, &rename),
                ..barrier.clone()
            }),
            Statement::Instruction(instruction) => {
                let loops = instruction
                    .origin
                    .loops
                    .iter()
                    .filter(|iteration| iteration.kind != LoopKind::Python)
                    .map(|iteration| {
                        let next = LoopId(loop_ids.len() as u32);
                        LoopIteration {
                            loop_id: *loop_ids.entry(iteration.loop_id).or_insert(next),
                            ..*iteration
                        }
                    })
                    .collect();
                let reordering = match instruction.origin.reordering {
                    Reordering::Allowed => Reordering::Allowed,
                    Reordering::Forbidden { block } => {
                        let next = NoReorderId(blocks.len() as u32);
                        Reordering::Forbidden {
                            block: *blocks.entry(block).or_insert(next),
                        }
                    }
                };
                let operands = instruction
                    .operands
                    .iter()
                    .map(|(keyword, operand)| (keyword.clone(), rename_operand(operand, &rename)))
                    .collect();
                Statement::Instruction(Instruction {
                    opcode: instruction.opcode.clone(),
                    operands,
                    origin: Origin {
                        core: instruction.origin.core,
                        loops,
                        reordering,
                    },
                })
            }
        })
        .collect();
    Kernel {
        body,
        ..kernel.clone()
    }
}

fn rename_dtype(dtype: &Dtype, rename: &impl Fn(&TensorName) -> TensorName) -> Dtype {
    match dtype {
        Dtype::Of(tensor) => Dtype::Of(rename(tensor)),
        Dtype::Named(name) => Dtype::Named(name.clone()),
    }
}

fn rename_operand(operand: &Operand, rename: &impl Fn(&TensorName) -> TensorName) -> Operand {
    match operand.clone() {
        Operand::Tensor(tensor) => Operand::Tensor(rename(&tensor)),
        Operand::Region { tensor, dims } => Operand::Region {
            tensor: rename(&tensor),
            dims,
        },
        Operand::Pattern {
            tensor,
            pattern,
            offset,
        } => Operand::Pattern {
            tensor: rename(&tensor),
            pattern,
            offset,
        },
        Operand::Broadcast { tensor, shape } => Operand::Broadcast {
            tensor: rename(&tensor),
            shape,
        },
        Operand::Indirect {
            tensor,
            index,
            count,
        } => Operand::Indirect {
            tensor: rename(&tensor),
            index: rename(&index),
            count,
        },
        other => other,
    }
}
