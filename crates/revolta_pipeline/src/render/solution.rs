//! What a backend made of a kernel: the canonical backend's report, the Lean backend's
//! statements.

use std::fmt;

use revolta_equivalence::EquivCheckReport;

use crate::backend::{CanonicalSolution, LeanSolution};
use crate::verify::KernelVerification;

/// The canonical backend's report on a kernel it verified: its time, the elements it checked,
/// and every stage's time from parsing to deciding.
pub struct CanonicalReport<'a> {
    verification: &'a KernelVerification<CanonicalSolution>,
}

impl KernelVerification<CanonicalSolution> {
    /// The canonical backend's time, elements and stage times for this kernel.
    pub fn report(&self) -> CanonicalReport<'_> {
        CanonicalReport { verification: self }
    }
}

impl fmt::Display for CanonicalReport<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let verification = self.verification;
        let report = &verification.solution.report;
        let decide = report.check_time().as_secs_f64();
        let solve = verification.solve_time.as_secs_f64();

        write!(f, "VC check: {solve:.3}s (decision procedure {decide:.3}s)")?;
        write!(f, "  elements: {}", element_counts(report))?;

        if report.check_iters.len() > 1 {
            let iterations: Vec<String> = report
                .check_iters
                .iter()
                .map(|d| format!("{:.3}", d.as_secs_f64()))
                .collect();
            let iterations = iterations.join(", ");
            write!(f, "\n  decision procedure iterations (s): [{iterations}]")?;
        }

        write!(f, "\nEQUIVALENT (matches spec)\n")?;
        stages(f, verification)
    }
}

/// Checked elements out of the total (when sampled), and how many the decision procedure
/// solved when elements equal up to their inputs shared a solve.
fn element_counts(report: &EquivCheckReport) -> String {
    let mut counts = match report.elements_checked == report.elements_total {
        true => format!("{}", report.elements_total),
        false => format!("{}/{}", report.elements_checked, report.elements_total),
    };

    if report.elements_solved < report.elements_checked {
        counts.push_str(&format!(" ({} solved)", report.elements_solved));
    }
    counts
}

/// Each stage's seconds, in pipeline order: the frontend's four, then the canonical backend's.
fn stages(
    f: &mut fmt::Formatter<'_>,
    verification: &KernelVerification<CanonicalSolution>,
) -> fmt::Result {
    let frontend = &verification.kernel.run.times;
    let solver = &verification.solution.times;
    let report = &verification.solution.report;
    let stages = [
        ("parse", frontend.parse),
        ("execute", frontend.execute),
        ("graph", frontend.graph),
        ("lift", frontend.lift),
        ("unfold", solver.unfold),
        ("rewrite", solver.rewrite),
        ("pair", report.pair_time),
        ("group", report.group_time),
        ("decide", report.check_time()),
    ];

    let line: Vec<String> = stages
        .iter()
        .map(|(name, time)| format!("{name} {:.3}s", time.as_secs_f64()))
        .collect();
    write!(f, "stages: {}", line.join("  "))
}

impl fmt::Display for LeanSolution {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let statements = self.challenge.statements;

        match &self.proof {
            Some(proof) => write!(f, "{statements} Lean statement(s); {proof}"),
            None => write!(f, "{statements} Lean statement(s), not given to a prover"),
        }
    }
}
