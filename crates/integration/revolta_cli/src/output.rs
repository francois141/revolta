//! Emit verified kernel reports and write `.vexpr`/`.lean` files.

use std::fs::File;
use std::io::{self, BufWriter, Write};
use std::path::{Path, PathBuf};

use revolta_pipeline::{
    AnalyzedKernel, CanonicalCoverage, CanonicalSolution, KernelVerification, LeanSolution,
};

use crate::cli::KernelArgs;

pub(crate) enum OutputError {
    Stdout(io::Error),
    Export { path: PathBuf, error: io::Error },
}

pub(crate) fn report_race_verified(
    out: &mut dyn Write,
    args: &KernelArgs,
    kernel: &AnalyzedKernel,
) -> Result<(), OutputError> {
    let report = kernel.format_report(args.print_outputs);
    write_report_and_exprs(out, args, kernel, &report)
}

pub(crate) fn report_canonical_verified(
    out: &mut dyn Write,
    args: &KernelArgs,
    verified: &KernelVerification<CanonicalSolution>,
) -> Result<(), OutputError> {
    let report = verified.format_report(args.print_outputs);
    write_report_and_exprs(out, args, &verified.kernel, &report)
}

pub(crate) fn report_pair_verified(
    out: &mut dyn Write,
    args: &KernelArgs,
    verified: &KernelVerification<CanonicalCoverage>,
) -> Result<(), OutputError> {
    let report = verified.format_report(args.print_outputs);
    write_report_and_exprs(out, args, &verified.kernel, &report)
}

pub(crate) fn report_lean_verified(
    out: &mut dyn Write,
    args: &KernelArgs,
    output_override: Option<&Path>,
    verified: &KernelVerification<LeanSolution>,
) -> Result<(), OutputError> {
    let report = verified.format_report(args.print_outputs);
    write_report_and_exprs(out, args, &verified.kernel, &report)?;

    let module = verified.solution.module();
    let path = output_override.map_or_else(
        || PathBuf::from(args.file.file_stem().unwrap_or_default()).with_extension("lean"),
        Path::to_path_buf,
    );
    std::fs::write(&path, &module.text).map_err(|error| OutputError::Export {
        path: path.clone(),
        error,
    })?;

    writeln!(
        out,
        "Wrote {} Lean proof obligation(s) to {}",
        module.statements,
        path.display()
    )
    .map_err(OutputError::Stdout)
}

pub(crate) fn write_report_and_exprs(
    out: &mut dyn Write,
    args: &KernelArgs,
    kernel: &AnalyzedKernel,
    report: &str,
) -> Result<(), OutputError> {
    writeln!(out, "{}: {report}", args.file.display()).map_err(OutputError::Stdout)?;

    let (Some(path), Ok(exprs)) = (&args.emit_exprs_path, &kernel.outputs) else {
        return Ok(());
    };

    File::create(path)
        .and_then(|file| {
            let mut writer = BufWriter::new(file);
            revolta_expr::text::write_text(&mut writer, exprs)?;
            writer.flush()
        })
        .map_err(|error| OutputError::Export {
            path: path.clone(),
            error,
        })?;

    writeln!(out, "Wrote output expressions to {}", path.display()).map_err(OutputError::Stdout)
}
