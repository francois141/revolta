//! Emit pipeline failure reports and CLI errors.

use std::fmt;
use std::io::{self, Write};
use std::process::ExitCode;

use revolta_pipeline::PipelineError;

use crate::cli::KernelArgs;
use crate::output::{OutputError, write_report_and_exprs};

pub(crate) fn report_pipeline_failure(
    out: &mut dyn Write,
    args: &KernelArgs,
    error: PipelineError,
) -> io::Result<ExitCode> {
    let (Some(kernel), Some(report)) = (error.kernel(), error.format_report(args.print_outputs))
    else {
        return emit_error(out, &error);
    };

    if let Err(err) = write_report_and_exprs(out, args, kernel, &report) {
        return report_output_error(out, err);
    }

    Ok(ExitCode::FAILURE)
}

pub(crate) fn report_output_error(out: &mut dyn Write, error: OutputError) -> io::Result<ExitCode> {
    match error {
        OutputError::Stdout(err) => Err(err),
        OutputError::Export { path, error } => {
            emit_error(out, &format!("failed to write {}: {error}", path.display()))
        }
    }
}

pub(crate) fn emit_error(out: &mut dyn Write, error: &impl fmt::Display) -> io::Result<ExitCode> {
    writeln!(out, "error: {error}")?;
    Ok(ExitCode::FAILURE)
}
