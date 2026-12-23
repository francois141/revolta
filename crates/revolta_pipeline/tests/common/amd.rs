//! Shared AMD test helpers for running kernels, checking graphs, and comparing `.out` snapshots
//! (rewritten when `REVOLTA_BLESS=1`).

use std::fmt::Write as _;
use std::io::{IsTerminal, Write};
use std::path::{Path, PathBuf};

use revolta_amd_analysis::frontend::parse::parse_kernel;
use revolta_amd_analysis::{
    AnalysisError, AnalysisResult, ArrayDef, ArrayKind, Element, OutputType, Terminal,
    WorkgroupLaunch, analyze,
};
use revolta_expr::SymbolicOutputs;
use revolta_graph::{GraphConclusion, GraphReport, check_graph};

const KERNARG_ADDRESS: u64 = 0x1000;
pub const WORKITEMS: u32 = 64;
pub const GEMM_A_BASE: u64 = 0x10000;
pub const GEMM_B_BASE: u64 = 0x20000;
pub const GEMM_C_BASE: u64 = 0x30000;

#[allow(unused_macros)]
macro_rules! amd_fixture {
    ($name:literal) => {
        include_str!(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/tests/amd/",
            $name,
            ".s"
        ))
    };
}
#[allow(unused_imports)]
pub(crate) use amd_fixture;

pub fn fixture(name: &str) -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests/amd")
        .join(name)
}

pub fn array(name: &str, base: u64, kind: ArrayKind) -> ArrayDef {
    array_of(name, base, u64::from(WORKITEMS), kind)
}

pub fn array_of(name: &str, base: u64, len: u64, kind: ArrayKind) -> ArrayDef {
    ArrayDef {
        name: name.into(),
        base,
        len,
        kind,
        element: Element::Word,
    }
}

pub fn gemm_arrays([m, n, k]: [u64; 3]) -> [ArrayDef; 3] {
    [
        array_of("A", GEMM_A_BASE, m * k, ArrayKind::Input),
        array_of("B", GEMM_B_BASE, k * n, ArrayKind::Input),
        array_of("C", GEMM_C_BASE, m * n, ArrayKind::Output(OutputType::F32)),
    ]
}

pub struct AmdChecked {
    pub analysis: AnalysisResult,
    pub report: GraphReport,
}

impl AmdChecked {
    pub fn verified_outputs(self) -> SymbolicOutputs {
        assert_eq!(
            self.report.conclusion(),
            GraphConclusion::Verified,
            "the graph check did not verify the kernel"
        );
        self.analysis
            .symbolic_outputs
            .expect("a verified run completed, so its outputs read back")
            .lower(revolta_expr::Lowering::Folded)
            .unwrap()
    }
}

pub fn check_amd(
    file: &str,
    source: &str,
    kernel: &str,
    workitems: u32,
    kernarg: &[u8],
    arrays: &[ArrayDef],
) -> AmdChecked {
    check_amd_launch(
        file,
        source,
        kernel,
        &default_launch(workitems),
        kernarg,
        arrays,
    )
}

pub fn check_amd_launch(
    file: &str,
    source: &str,
    kernel: &str,
    launch: &WorkgroupLaunch,
    kernarg: &[u8],
    arrays: &[ArrayDef],
) -> AmdChecked {
    let parsed = parse_kernel(source, kernel).unwrap_or_else(|e| panic!("{file}: {e}"));
    let analysis = analyze(&parsed, launch, kernarg, arrays)
        .unwrap_or_else(|e| panic!("{file}: analysis cannot start: {e}"));
    let report = check_graph(&analysis.graph);
    AmdChecked { analysis, report }
}

pub fn outputs(name: &str, arrays: &[ArrayDef]) -> Result<SymbolicOutputs, String> {
    run_outputs(name, kernel_of(name), WORKITEMS, &kernarg(arrays), arrays)
}

pub fn check_run(name: &str, arrays: &[ArrayDef]) {
    check_run_on(name, WORKITEMS, arrays);
}

pub fn check_run_on(name: &str, workitems: u32, arrays: &[ArrayDef]) {
    check_run_kernel(name, kernel_of(name), workitems, &kernarg(arrays), arrays);
}

pub fn check_run_kernel(
    fixture_name: &str,
    kernel: &str,
    workitems: u32,
    kernarg: &[u8],
    arrays: &[ArrayDef],
) {
    let result =
        run_outputs(fixture_name, kernel, workitems, kernarg, arrays).and_then(|outputs| {
            let mut actual = String::new();
            for (array, elements) in &outputs.outputs {
                for &(index, value) in elements {
                    writeln!(
                        actual,
                        "{array}[{index}] = {}",
                        outputs.arena.display_expr(value)
                    )
                    .unwrap();
                }
            }
            expect_file(&fixture(fixture_name).with_extension("out"), &actual)
        });
    report(fixture_name, result.is_ok());
    if let Err(error) = result {
        panic!("{fixture_name}: {error}");
    }
}

pub fn check_rejected_kernel(
    fixture_name: &str,
    kernel: &str,
    arrays: &[ArrayDef],
    expected: impl FnOnce(&Result<AnalysisResult, AnalysisError>) -> bool,
) {
    let source = std::fs::read_to_string(fixture(fixture_name).with_extension("s")).unwrap();
    let parsed = parse_kernel(&source, kernel).unwrap();
    let result = analyze(
        &parsed,
        &default_launch(WORKITEMS),
        &kernarg(arrays),
        arrays,
    );
    let passed = expected(&result);
    report(&format!("{kernel} (rejected)"), passed);
    assert!(passed, "{kernel}: unexpected outcome: {result:?}");
}

fn default_launch(workitems: u32) -> WorkgroupLaunch {
    WorkgroupLaunch {
        kernarg_address: KERNARG_ADDRESS,
        workgroup_size: (workitems, 1, 1),
        workgroup_id: (0, 0, 0),
        grid_size: (1, 1, 1),
        dynamic_lds_bytes: 0,
    }
}

fn kernel_of(fixture: &str) -> &str {
    fixture.rsplit('/').next().unwrap_or(fixture)
}

fn kernarg(arrays: &[ArrayDef]) -> Vec<u8> {
    arrays.iter().flat_map(|a| a.base.to_le_bytes()).collect()
}

fn run_outputs(
    name: &str,
    kernel: &str,
    workitems: u32,
    kernarg: &[u8],
    arrays: &[ArrayDef],
) -> Result<SymbolicOutputs, String> {
    let source =
        std::fs::read_to_string(fixture(name).with_extension("s")).map_err(|e| e.to_string())?;
    let parsed = parse_kernel(&source, kernel).map_err(|e| e.to_string())?;
    let result =
        analyze(&parsed, &default_launch(workitems), kernarg, arrays).map_err(|e| e.to_string())?;

    if let Terminal::Aborted { wave, pc, error } = &result.terminal {
        return Err(format!(
            "wave {} aborted at instruction {} ({}): {error}",
            wave.0, pc.0, parsed.instructions[pc.0 as usize].opcode
        ));
    }
    let conclusion = check_graph(&result.graph).conclusion();
    if conclusion != GraphConclusion::Verified {
        return Err(format!(
            "the graph check did not verify the kernel: {conclusion:?}"
        ));
    }
    result
        .symbolic_outputs
        .map(|outputs| outputs.lower(revolta_expr::Lowering::Folded).unwrap())
        .ok_or("no symbolic outputs".into())
}

fn expect_file(path: &Path, actual: &str) -> Result<(), String> {
    if std::env::var_os("REVOLTA_BLESS").is_some_and(|v| v == "1") {
        return std::fs::write(path, actual).map_err(|e| format!("write {}: {e}", path.display()));
    }
    let expected = std::fs::read_to_string(path).map_err(|e| {
        format!(
            "read {}: {e} (rerun with REVOLTA_BLESS=1 to create it)",
            path.display()
        )
    })?;
    if actual != expected {
        return Err(format!(
            "outputs differ from {} (rerun with REVOLTA_BLESS=1 to accept)",
            path.display()
        ));
    }
    Ok(())
}

fn report(name: &str, passed: bool) {
    let (verdict, color) = if passed {
        ("PASS", "32")
    } else {
        ("FAIL", "31")
    };
    let mut stderr = std::io::stderr();
    let line = if stderr.is_terminal() {
        format!("\x1b[{color}m{verdict}\x1b[0m {name}\n")
    } else {
        format!("{verdict} {name}\n")
    };
    stderr.write_all(line.as_bytes()).unwrap();
}
