//! `verify-race` and `verify-kernel`: the pipeline's two entry points, and their reports.

use std::num::NonZeroUsize;
use std::path::{Path, PathBuf};
use std::process::ExitCode;

use clap::Args;
use revolta_common::run_log;
use revolta_equivalence::EquivCheckOptions;
use revolta_equivalence::equiv::DEFAULT_RECYCLE_TERMS;
use revolta_pipeline::{
    AnalyzedKernel, CanonicalBackend, DEFAULT_OUTPUTS_SHOWN, KernelInput, LeanBackend,
    ListedChecks, OutputsRendering, PipelineError, SpecInput, SpecSource, StageTimes,
    verify_kernel, verify_race,
};

use crate::config::{LaunchArgs, launch_source};
use crate::output::write_exprs;
use crate::spec::dim_values;

#[derive(Args)]
struct KernelArgs {
    /// Kernel file: `.ptx`, `.s` (AMD gfx950 assembly) or `.py` (Trainium NKI)
    file: PathBuf,

    /// Kernel name (defaults to the file's first PTX entry, or its only AMD or NKI kernel)
    #[arg(short, long)]
    kernel: Option<String>,

    #[command(flatten)]
    launch: LaunchArgs,

    /// Print up to N elements of each output array
    #[arg(long, default_value_t = DEFAULT_OUTPUTS_SHOWN)]
    print_outputs: u64,

    /// Write the output expressions to this file in the `.vexpr` text format
    #[arg(long, value_name = "FILE")]
    emit_exprs: Option<PathBuf>,
}

#[derive(Args)]
pub(crate) struct VerifyRaceArgs {
    #[command(flatten)]
    input: KernelArgs,
}

#[derive(Args)]
pub(crate) struct VerifyKernelArgs {
    #[command(flatten)]
    input: KernelArgs,

    /// Spec to check the outputs against: a .spec path, or inline spec source if no such file
    /// exists. Required unless the launch file names a "spec".
    #[arg(long)]
    spec: Option<String>,

    /// Concrete value for a spec `dim`: "NAME=VALUE", over the launch file's. Repeatable.
    #[arg(long = "dim", value_name = "NAME=VALUE")]
    dims: Vec<String>,

    /// Check at most this many elements per output array (0 = all)
    #[arg(long, default_value_t = 0, conflicts_with = "lean")]
    sample: u64,

    /// Confirm every verdict with the f64 numeric oracle
    #[arg(long, conflicts_with = "lean")]
    verify_numeric: bool,

    /// Recycle the VC intern tables past this many interned terms (0 = never)
    #[arg(long, default_value_t = DEFAULT_RECYCLE_TERMS, conflicts_with = "lean")]
    recycle_terms: usize,

    /// Run the solve phase N times (fresh session each; later iterations must agree)
    #[arg(long, default_value_t = NonZeroUsize::MIN, conflicts_with = "lean")]
    iterations: NonZeroUsize,

    /// Compare the outputs as extracted, without the activation rewrites
    #[arg(long, conflicts_with = "lean")]
    no_rewrites: bool,

    /// State the outputs as Lean 4 proof obligations instead of deciding them
    #[arg(long)]
    lean: bool,

    /// Claim each element within this absolute tolerance, a rational such as 1/1000
    /// (default: claim equality)
    #[arg(long, value_name = "Q", requires = "lean")]
    tolerance: Option<String>,

    /// Claim only the inputs within this bound in absolute value, a rational such as 88
    /// (default: every real input)
    #[arg(long, value_name = "Q", requires = "lean")]
    input_bound: Option<String>,

    /// Lean module to write (default: FILE's stem, `.lean`, in the current directory)
    #[arg(short, long, value_name = "FILE", requires = "lean")]
    output: Option<PathBuf>,
}

pub(crate) fn cmd_verify_race(args: VerifyRaceArgs, log: &mut run_log::RunLog) -> ExitCode {
    let args = args.input;
    let command = "verify-race";

    let kernel = match verify_race(&kernel_input(&args)) {
        Ok(kernel) => kernel,
        Err(e) => return rejected(command, &args, e, log),
    };

    if let Err(code) = report_kernel(&args, &kernel) {
        return code;
    }

    println!("GRAPH VERIFICATION: VERIFIED");
    log.record(&format!("{command} {}: VERIFIED", args.file.display()));
    ExitCode::SUCCESS
}

pub(crate) fn cmd_verify_kernel(args: VerifyKernelArgs, log: &mut run_log::RunLog) -> ExitCode {
    let dims = match dim_values(&args.dims) {
        Ok(dims) => dims,
        Err(code) => return code,
    };
    let source = match &args.spec {
        Some(argument) => SpecSource::PathOrText(argument.clone()),
        None => SpecSource::Launch,
    };
    let spec = SpecInput { source, dims };
    let input = kernel_input(&args.input);

    if args.lean {
        lean(&args, &input, &spec, log)
    } else {
        canonical(args, &input, &spec, log)
    }
}

fn canonical(
    args: VerifyKernelArgs,
    input: &KernelInput,
    spec: &SpecInput,
    log: &mut run_log::RunLog,
) -> ExitCode {
    let command = "verify-kernel";
    let file = &args.input.file;

    let options = EquivCheckOptions {
        sample: args.sample,
        verify_numeric: args.verify_numeric,
        recycle_terms: args.recycle_terms,
        iterations: args.iterations,
        rewrite: !args.no_rewrites,
    };

    let backend = CanonicalBackend { options };
    let verified = match verify_kernel(input, spec, &backend) {
        Ok(verified) => verified,
        Err(e) => return rejected(command, &args.input, e, log),
    };

    if let Err(code) = report_kernel(&args.input, &verified.kernel) {
        return code;
    }

    println!("{}", verified.report());
    println!("VERIFIED: every graph check passed and the outputs equal the spec");
    log.record(&format!("{command} {}: VERIFIED", file.display()));
    ExitCode::SUCCESS
}

/// Writes the Lean module only once the graph checks let the backend state it: a rejected
/// kernel creates or overwrites no file.
fn lean(
    args: &VerifyKernelArgs,
    input: &KernelInput,
    spec: &SpecInput,
    log: &mut run_log::RunLog,
) -> ExitCode {
    let command = "verify-kernel --lean";
    let file = &args.input.file;

    let backend = LeanBackend::new(args.tolerance.as_deref(), args.input_bound.as_deref(), None);
    let backend = match backend {
        Ok(backend) => backend,
        Err(e) => return failed(command, file, &e, log),
    };

    let verified = match verify_kernel(input, spec, &backend) {
        Ok(verified) => verified,
        Err(e) => return rejected(command, &args.input, e, log),
    };

    if let Err(code) = report_kernel(&args.input, &verified.kernel) {
        return code;
    }

    let challenge = verified.solution.challenge;

    let path = args.output.clone().unwrap_or_else(|| {
        PathBuf::from(file.file_stem().unwrap_or_default()).with_extension("lean")
    });
    if let Err(e) = std::fs::write(&path, &challenge.module) {
        eprintln!("error: failed to write {}: {}", path.display(), e);
        return ExitCode::FAILURE;
    }

    println!(
        "Wrote {} Lean proof obligation(s) to {} (proofs still required)",
        challenge.statements,
        path.display()
    );
    log.record(&format!(
        "{command} {}: wrote {}",
        file.display(),
        path.display()
    ));
    ExitCode::SUCCESS
}

fn kernel_input(args: &KernelArgs) -> KernelInput {
    KernelInput {
        path: args.file.clone(),
        kernel: args.kernel.clone(),
        launch: launch_source(&args.launch),
    }
}

/// `error`, after the report of the kernel it is about when the kernel ran.
fn rejected(
    command: &str,
    args: &KernelArgs,
    error: PipelineError,
    log: &mut run_log::RunLog,
) -> ExitCode {
    let Some(kernel) = error.kernel() else {
        return failed(command, &args.file, &error, log);
    };

    if let Err(code) = report_kernel(args, kernel) {
        return code;
    }

    // The report above already shows the graph checks' witnesses: only the verdict remains.
    let text = error.to_string();
    let verdict = text.lines().next().unwrap_or_default();
    failed(command, &args.file, &verdict, log)
}

fn failed(
    command: &str,
    file: &Path,
    error: &impl std::fmt::Display,
    log: &mut run_log::RunLog,
) -> ExitCode {
    eprintln!("error: {error}");
    log.record(&format!("{command} {}: FAILED: {error}", file.display()));
    ExitCode::FAILURE
}

/// The run's time, outputs and graph checks, and its outputs as `.vexpr` text if asked for.
fn report_kernel(args: &KernelArgs, kernel: &AnalyzedKernel) -> Result<(), ExitCode> {
    let run = &kernel.run;

    println!("{}: {} kernel", args.file.display(), kernel.isa);
    println!("  time: {:.3}s", frontend_seconds(&run.times));
    let outputs = OutputsRendering::new(&run.outputs, args.print_outputs);
    println!("{outputs}");
    println!("{}", kernel.graph(ListedChecks::Every));

    if let (Some(path), Ok(exprs)) = (&args.emit_exprs, &run.outputs) {
        if let Err(e) = write_exprs(path, exprs) {
            eprintln!("error: failed to write {}: {}", path.display(), e);
            return Err(ExitCode::FAILURE);
        }
        println!("Wrote output expressions to {}", path.display());
    }

    Ok(())
}

fn frontend_seconds(times: &StageTimes) -> f64 {
    (times.parse + times.execute + times.graph + times.lift).as_secs_f64()
}
