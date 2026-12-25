//! Assemble verification reports for race, canonical, Lean, and failed runs.

use std::fmt::{self, Write};

use revolta_expr::SymbolicOutputs;

use super::graph::{ListedChecks, write_graph};
use crate::backend::{
    CanonicalCheckError, CanonicalCoverage, CanonicalSolution, Inequivalence, LeanSolution,
};
use crate::error::{EquivalenceFailure, PipelineError};
use crate::result::{AnalyzedKernel, KernelVerification};

pub const DEFAULT_OUTPUTS_SHOWN: u64 = 8;

impl AnalyzedKernel {
    pub fn format_report(&self, max_outputs: u64) -> String {
        build_report(self, max_outputs, |_| Ok(()))
    }
}

impl PipelineError {
    pub fn format_report(&self, max_outputs: u64) -> Option<String> {
        match self {
            Self::GraphCheckFailed(kernel) => Some(kernel.format_report(max_outputs)),
            Self::EquivalenceFailed { kernel, cause } | Self::KernelsDiffer { kernel, cause } => {
                Some(build_report(kernel, max_outputs, |out| {
                    write_equivalence_failure(out, cause)
                }))
            }
            _ => None,
        }
    }
}

impl KernelVerification<CanonicalSolution> {
    pub fn format_report(&self, max_outputs: u64) -> String {
        build_report(&self.kernel, max_outputs, |out| {
            out.write_char('\n')?;
            write_canonical_section(out, self)
        })
    }
}

impl KernelVerification<CanonicalCoverage> {
    pub fn format_report(&self, max_outputs: u64) -> String {
        build_report(&self.kernel, max_outputs, |out| match self.solution {
            CanonicalCoverage::Full { .. } => write!(
                out,
                "\nVERIFIED: every graph check passed and the kernels' outputs are equal"
            ),
            CanonicalCoverage::Sampled { checked, total } => write!(
                out,
                "\nSAMPLED: every graph check passed and {checked}/{total} sampled outputs of the \
                 kernels are equal"
            ),
        })
    }
}

impl KernelVerification<LeanSolution> {
    pub fn format_report(&self, max_outputs: u64) -> String {
        build_report(&self.kernel, max_outputs, |out| match &self.solution {
            LeanSolution::AwaitingProof { module } => write!(
                out,
                "\n{} Lean statement(s), awaiting proof",
                module.statements
            ),
            LeanSolution::Proved { module, proof } => {
                write!(out, "\n{} Lean statement(s); {proof}", module.statements)
            }
        })
    }
}

fn build_report(
    kernel: &AnalyzedKernel,
    max_outputs: u64,
    write_tail: impl FnOnce(&mut String) -> fmt::Result,
) -> String {
    let mut out = String::new();
    let t = &kernel.stage_times;
    let frontend_secs = (t.parse + t.execute + t.graph + t.lift).as_secs_f64();

    (|| -> fmt::Result {
        writeln!(out, "{} kernel\n  time: {frontend_secs:.3}s", kernel.isa)?;
        write_outputs(&mut out, &kernel.outputs, max_outputs)?;
        out.push('\n');
        write_graph(&mut out, kernel, ListedChecks::Every)?;
        write_tail(&mut out)
    })()
    .expect("infallible String formatting");
    out
}

fn write_equivalence_failure(out: &mut impl Write, cause: &EquivalenceFailure) -> fmt::Result {
    match cause {
        EquivalenceFailure::IndexSetMismatch { .. } => write!(out, "\nNOT VERIFIED: {cause}"),
        EquivalenceFailure::Canonical(CanonicalCheckError::NotEquivalent(
            Inequivalence::Refuted { .. },
        )) => write!(out, "\nREFUTED: {cause}"),
        EquivalenceFailure::Canonical(CanonicalCheckError::NotEquivalent(
            Inequivalence::Inconclusive { .. },
        )) => write!(out, "\nINCONCLUSIVE: {cause}"),
        EquivalenceFailure::LeanUnproved { .. } => write!(out, "\n{cause}"),
        EquivalenceFailure::OutputsUnavailable(_)
        | EquivalenceFailure::Spec(_)
        | EquivalenceFailure::Canonical(CanonicalCheckError::Equiv(_))
        | EquivalenceFailure::LeanExtract(_)
        | EquivalenceFailure::LeanProve(_) => write!(out, "\nerror: {cause}"),
    }
}

fn write_outputs(
    out: &mut impl Write,
    outputs: &Result<SymbolicOutputs, String>,
    limit: u64,
) -> fmt::Result {
    let symbolic = match outputs {
        Ok(s) if s.outputs.is_empty() => return write!(out, "  no outputs written"),
        Ok(s) => s,
        Err(reason) => return write!(out, "  no outputs: {reason}"),
    };

    for (idx, (array, elements)) in symbolic.outputs.iter().enumerate() {
        if idx > 0 {
            writeln!(out)?;
        }
        write!(
            out,
            "  output '{array}': {} element(s) written",
            elements.len()
        )?;

        for &(i, expr) in elements.iter().take(limit as usize) {
            write!(
                out,
                "\n    {array}[{i}] = {}",
                symbolic.arena.display_expr(expr)
            )?;
        }

        let hidden = (elements.len() as u64).saturating_sub(limit);
        if hidden > 0 {
            write!(out, "\n    ... ({hidden} more)")?;
        }
    }

    Ok(())
}

fn write_canonical_section(
    out: &mut impl Write,
    verification: &KernelVerification<CanonicalSolution>,
) -> fmt::Result {
    let report = &verification.solution.equiv_report;
    write!(
        out,
        "VC check: {:.3}s (decision procedure {:.3}s)  elements: ",
        verification.solve_time.as_secs_f64(),
        report.check_time().as_secs_f64(),
    )?;

    if report.elements_checked == report.elements_total {
        write!(out, "{}", report.elements_total)?;
    } else {
        write!(out, "{}/{}", report.elements_checked, report.elements_total)?;
    }
    if report.elements_solved < report.elements_checked {
        write!(out, " ({} solved)", report.elements_solved)?;
    }

    if report.check_iters.len() > 1 {
        write!(out, "\n  decision procedure iterations (s): [")?;
        for (i, d) in report.check_iters.iter().enumerate() {
            let sep = if i > 0 { ", " } else { "" };
            write!(out, "{sep}{:.3}", d.as_secs_f64())?;
        }
        write!(out, "]")?;
    }

    match report.coverage() {
        CanonicalCoverage::Full { .. } => writeln!(
            out,
            "\nVERIFIED: every graph check passed and the outputs equal the spec"
        )?,
        CanonicalCoverage::Sampled { checked, total } => writeln!(
            out,
            "\nSAMPLED: every graph check passed and {checked}/{total} sampled outputs equal \
             the spec"
        )?,
    }

    let f = &verification.kernel.stage_times;
    let timings = [
        ("parse", f.parse),
        ("execute", f.execute),
        ("graph", f.graph),
        ("lift", f.lift),
        ("unfold", verification.solution.unfold_time),
        ("rewrite", report.rewrite_time),
        ("pair", report.pair_time),
        ("group", report.group_time),
        ("decide", report.check_time()),
    ];

    write!(out, "stages:")?;
    for (i, (name, d)) in timings.iter().enumerate() {
        let sep = if i == 0 { " " } else { "  " };
        write!(out, "{sep}{name} {:.3}s", d.as_secs_f64())?;
    }

    Ok(())
}
