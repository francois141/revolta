//! Emit verified kernel reports and write `.vexpr`/`.lean` files.

use std::fs::File;
use std::io::{self, BufWriter, Write};
use std::path::{Path, PathBuf};
use std::process::ExitCode;

use revolta_pipeline::{
    AnalyzedKernel, CanonicalSolution, KernelVerification, LeanSolution, ListedChecks,
};

use crate::cli::KernelArgs;
use crate::error::emit_error;

pub(crate) fn report_race_verified(
    out: &mut dyn Write,
    args: &KernelArgs,
    kernel: &AnalyzedKernel,
) -> io::Result<ExitCode> {
    report_verified(out, args, kernel, "GRAPH VERIFICATION: VERIFIED")
}

pub(crate) fn report_canonical_verified(
    out: &mut dyn Write,
    args: &KernelArgs,
    verified: &KernelVerification<CanonicalSolution>,
) -> io::Result<ExitCode> {
    let verdict = if verified.solution.is_fully_checked() {
        "VERIFIED: every graph check passed and the outputs equal the spec".to_string()
    } else {
        let report = &verified.solution.equiv_report;
        format!(
            "SAMPLED: every graph check passed and {}/{} sampled outputs equal the spec",
            report.elements_checked, report.elements_total
        )
    };
    let footer = format!("{}\n{verdict}", verified.format_report());
    report_verified(out, args, &verified.kernel, &footer)
}

pub(crate) fn report_lean_extracted(
    out: &mut dyn Write,
    args: &KernelArgs,
    output_override: Option<&Path>,
    verified: KernelVerification<LeanSolution>,
) -> io::Result<ExitCode> {
    if let Some(code) = report_kernel(out, args, &verified.kernel)? {
        return Ok(code);
    }

    let challenge = verified.solution.challenge;
    let path = output_override.map_or_else(
        || PathBuf::from(args.file.file_stem().unwrap_or_default()).with_extension("lean"),
        Path::to_path_buf,
    );

    if let Err(err) = std::fs::write(&path, &challenge.lean_source) {
        return emit_error(out, &format!("failed to write {}: {err}", path.display()));
    }

    writeln!(
        out,
        "Wrote {} Lean proof obligation(s) to {} (proofs still required)",
        challenge.statement_count,
        path.display()
    )?;
    Ok(ExitCode::SUCCESS)
}

pub(crate) fn report_kernel(
    out: &mut dyn Write,
    args: &KernelArgs,
    kernel: &AnalyzedKernel,
) -> io::Result<Option<ExitCode>> {
    let times = &kernel.stage_times;
    let frontend_secs = (times.parse + times.execute + times.graph + times.lift).as_secs_f64();
    let outputs = kernel.format_outputs(args.print_outputs);

    writeln!(out, "{}: {} kernel", args.file.display(), kernel.isa)?;
    writeln!(out, "  time: {frontend_secs:.3}s")?;
    writeln!(out, "{outputs}")?;
    writeln!(out, "{}", kernel.format_graph(ListedChecks::Every))?;

    if let (Some(path), Ok(exprs)) = (&args.emit_exprs_path, &kernel.outputs) {
        let written = File::create(path).and_then(|file| {
            let mut writer = BufWriter::new(file);
            revolta_expr::text::write_text(&mut writer, exprs)?;
            writer.flush()
        });
        if let Err(err) = written {
            let code = emit_error(out, &format!("failed to write {}: {err}", path.display()))?;
            return Ok(Some(code));
        }
        writeln!(out, "Wrote output expressions to {}", path.display())?;
    }

    Ok(None)
}

fn report_verified(
    out: &mut dyn Write,
    args: &KernelArgs,
    kernel: &AnalyzedKernel,
    footer: &str,
) -> io::Result<ExitCode> {
    if let Some(code) = report_kernel(out, args, kernel)? {
        return Ok(code);
    }

    writeln!(out, "{footer}")?;
    Ok(ExitCode::SUCCESS)
}
