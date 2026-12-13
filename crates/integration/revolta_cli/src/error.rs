//! Emit pipeline failure reports and CLI errors.

use std::fmt;
use std::io::{self, Write};
use std::process::ExitCode;

use revolta_pipeline::PipelineError;

use crate::cli::KernelArgs;
use crate::output::report_kernel;

pub(crate) fn report_pipeline_failure(
    out: &mut dyn Write,
    args: &KernelArgs,
    error: PipelineError,
) -> io::Result<ExitCode> {
    let Some(kernel) = error.kernel() else {
        return emit_error(out, &error);
    };

    if let Some(code) = report_kernel(out, args, kernel)? {
        return Ok(code);
    }

    // Keep only the first line so graph witnesses already printed above are not repeated.
    let text = error.to_string();
    let verdict = text.lines().next().unwrap_or_default();
    emit_error(out, &verdict)
}

pub(crate) fn emit_error(out: &mut dyn Write, error: &impl fmt::Display) -> io::Result<ExitCode> {
    writeln!(out, "error: {error}")?;
    Ok(ExitCode::FAILURE)
}
