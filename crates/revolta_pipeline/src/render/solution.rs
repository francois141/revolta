//! Format the canonical solver's verification report and per-stage timings.

use std::fmt::{self, Write};

use revolta_equivalence::EquivCheckReport;

use crate::backend::CanonicalSolution;
use crate::result::KernelVerification;

impl KernelVerification<CanonicalSolution> {
    /// Format element counts, verdict, and per-stage timings.
    pub fn format_report(&self) -> String {
        let mut out = String::new();
        write_canonical_report(&mut out, self).expect("infallible String formatting");
        out
    }
}

fn write_canonical_report(
    out: &mut impl Write,
    verification: &KernelVerification<CanonicalSolution>,
) -> fmt::Result {
    let report = &verification.solution.equiv_report;
    let decide_secs = report.check_time().as_secs_f64();
    let solve_secs = verification.solve_time.as_secs_f64();

    write!(
        out,
        "VC check: {solve_secs:.3}s (decision procedure {decide_secs:.3}s)  elements: "
    )?;
    write_element_counts(out, report)?;

    if report.check_iters.len() > 1 {
        write!(out, "\n  decision procedure iterations (s): [")?;
        for (iter_idx, duration) in report.check_iters.iter().enumerate() {
            if iter_idx > 0 {
                write!(out, ", ")?;
            }
            write!(out, "{:.3}", duration.as_secs_f64())?;
        }
        write!(out, "]")?;
    }

    if verification.solution.is_fully_checked() {
        write!(out, "\nEQUIVALENT (matches spec)\n")?;
    } else {
        write!(out, "\nSAMPLED EQUIVALENT (checked elements match spec)\n")?;
    }
    write_stage_timings(out, verification)
}

fn write_element_counts(out: &mut impl Write, report: &EquivCheckReport) -> fmt::Result {
    if report.elements_checked == report.elements_total {
        write!(out, "{}", report.elements_total)?;
    } else {
        write!(out, "{}/{}", report.elements_checked, report.elements_total)?;
    }

    // Show distinct solved count when identical outputs shared one solve.
    if report.elements_solved < report.elements_checked {
        write!(out, " ({} solved)", report.elements_solved)?;
    }
    Ok(())
}

fn write_stage_timings(
    out: &mut impl Write,
    verification: &KernelVerification<CanonicalSolution>,
) -> fmt::Result {
    let frontend_times = &verification.kernel.stage_times;
    let solver_times = &verification.solution.prep_times;
    let equiv_report = &verification.solution.equiv_report;
    let timings = [
        ("parse", frontend_times.parse),
        ("execute", frontend_times.execute),
        ("graph", frontend_times.graph),
        ("lift", frontend_times.lift),
        ("unfold", solver_times.unfold),
        ("rewrite", solver_times.rewrite),
        ("pair", equiv_report.pair_time),
        ("group", equiv_report.group_time),
        ("decide", equiv_report.check_time()),
    ];

    write!(out, "stages:")?;
    for (stage_idx, (stage_name, duration)) in timings.iter().enumerate() {
        let separator = if stage_idx == 0 { " " } else { "  " };
        write!(
            out,
            "{separator}{stage_name} {:.3}s",
            duration.as_secs_f64()
        )?;
    }
    Ok(())
}
