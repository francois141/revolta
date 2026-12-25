//! Command-line flag and subcommand declarations.

use std::path::PathBuf;

use clap::{Args, Parser, Subcommand};
use revolta_pipeline::DEFAULT_OUTPUTS_SHOWN;

#[derive(Parser)]
#[command(name = "revolta")]
#[command(about = "The Revolta kernel analysis engine.")]
#[command(version)]
pub(crate) struct Cli {
    #[command(subcommand)]
    pub(crate) command: Commands,

    /// Log level (off, error, warn, info, debug, trace)
    #[cfg(feature = "logging")]
    #[arg(long, default_value = "warn", global = true)]
    pub(crate) log_level: log::LevelFilter,

    /// Directory for per-run log files
    #[arg(long, global = true, default_value = "revolta-logs")]
    pub(crate) log_dir: PathBuf,

    /// Don't write a per-run log file
    #[arg(long, global = true)]
    pub(crate) no_log_file: bool,
}

#[derive(Subcommand)]
pub(crate) enum Commands {
    /// Check a kernel for data races and deadlocks
    VerifyRace(KernelArgs),

    /// Check a kernel for race freedom and spec equivalence
    VerifyKernel(VerifyKernelArgs),

    /// Check a kernel for race freedom and equivalence with a reference kernel
    VerifyPair(VerifyPairArgs),
}

#[derive(Args)]
pub(crate) struct VerifyPairArgs {
    #[command(flatten)]
    pub(crate) kernel_args: KernelArgs,

    /// Reference kernel file (defaults to the kernel's file)
    #[arg(long, value_name = "FILE")]
    pub(crate) reference: Option<PathBuf>,

    /// Reference kernel name (defaults to the first entry in its file)
    #[arg(long, value_name = "KERNEL")]
    pub(crate) reference_kernel: Option<String>,

    /// JSON launch configuration file of the reference kernel
    #[arg(long, value_name = "FILE")]
    pub(crate) reference_config: Option<PathBuf>,

    #[command(flatten)]
    pub(crate) sample_args: SampleArgs,
}

#[derive(Args)]
pub(crate) struct KernelArgs {
    /// Kernel file (`.ptx` for NVIDIA, `.s` for AMD, or `.py` for Trainium)
    pub(crate) file: PathBuf,

    /// Kernel name to run (defaults to the first entry in the file)
    #[arg(short, long = "kernel", value_name = "KERNEL")]
    pub(crate) kernel_name: Option<String>,

    /// JSON launch configuration file (optional for NKI kernels with shape asserts)
    #[arg(long = "config", value_name = "FILE")]
    pub(crate) config_path: Option<PathBuf>,

    /// Max elements to print per output array
    #[arg(long, default_value_t = DEFAULT_OUTPUTS_SHOWN)]
    pub(crate) print_outputs: u64,

    /// Write output expressions to a `.vexpr` file
    #[arg(long = "emit-exprs", value_name = "FILE")]
    pub(crate) emit_exprs_path: Option<PathBuf>,
}

#[derive(Args)]
pub(crate) struct VerifyKernelArgs {
    #[command(flatten)]
    pub(crate) kernel_args: KernelArgs,

    /// Path to a .spec file, or inline spec text (defaults to the launch file's "spec")
    #[arg(long)]
    pub(crate) spec: Option<String>,

    /// Set a spec dimension as NAME=VALUE, overriding the launch file (repeatable)
    #[arg(long = "dim", value_name = "NAME=VALUE")]
    pub(crate) dims: Vec<String>,

    #[command(flatten)]
    pub(crate) canonical_backend_args: CanonicalBackendArgs,

    /// Emit Lean 4 proof obligations instead of running the canonical solver
    #[arg(id = "lean", long = "lean")]
    pub(crate) use_lean: bool,

    #[command(flatten)]
    pub(crate) lean_backend_args: LeanBackendArgs,
}

#[derive(Args)]
pub(crate) struct SampleArgs {
    /// Max elements to check per output array (0 = all)
    #[arg(long, default_value_t = 0)]
    pub(crate) sample: u64,
}

#[derive(Args)]
pub(crate) struct CanonicalBackendArgs {
    /// Max elements to check per output array (0 = all)
    #[arg(long, default_value_t = 0, conflicts_with = "lean")]
    pub(crate) sample: u64,

    /// Cross-check verdicts with the f64 numeric oracle
    #[arg(long, conflicts_with = "lean")]
    pub(crate) verify_numeric: bool,

    /// Apply activation rewrites before checking equivalence
    #[arg(long, conflicts_with = "lean")]
    pub(crate) rewrites: bool,
}

#[derive(Args)]
pub(crate) struct LeanBackendArgs {
    /// Absolute error tolerance as a rational, e.g. 1/1000 (default: exact equality)
    #[arg(long, value_name = "Q", requires = "lean")]
    pub(crate) tolerance: Option<String>,

    /// Bound on input magnitudes as a rational, e.g. 88 (default: unbounded)
    #[arg(long, value_name = "Q", requires = "lean")]
    pub(crate) input_bound: Option<String>,

    /// Output path for the `.lean` file (default: `<stem>.lean` in cwd)
    #[arg(short, long = "output", value_name = "FILE", requires = "lean")]
    pub(crate) output_path: Option<PathBuf>,
}
