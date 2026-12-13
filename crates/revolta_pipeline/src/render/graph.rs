//! A kernel's graph checks, their witnesses' events by thread and source line.

use std::fmt;

use revolta_graph::{
    EventId, ExecContext, GraphConclusion, ProgramPoint, PropertySummary, Terminal, Verdict,
};

use crate::verify::AnalyzedKernel;

const BLOCKED_SHOWN: usize = 3;
const FINDINGS_SHOWN: usize = 3;

/// Which graph checks a `GraphRendering` lists.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ListedChecks {
    Every,

    /// Those with the verdict that kept the kernel from verifying: `FAIL` if any, else `UNKNOWN`.
    Failing,
}

/// A kernel's graph checks: the conclusion, where the trace stopped unless it completed, and
/// the listed checks, each with its first findings and their events by source line.
pub struct GraphRendering<'a> {
    kernel: &'a AnalyzedKernel,
    listed: ListedChecks,
}

impl AnalyzedKernel {
    /// The graph checks `listed` names, with the conclusion they reached.
    pub fn graph(&self, listed: ListedChecks) -> GraphRendering<'_> {
        GraphRendering {
            kernel: self,
            listed,
        }
    }

    /// `e<id> <context> line <n>: <statement>` for one event of the kernel's graph.
    pub fn event_source(&self, id: EventId) -> String {
        let event = self.run.graph.event(id);
        let context = match event.ctx {
            ExecContext::Thread(t) => format!("t{}", t.0),
            ExecContext::Async(op) => format!("async op {}", op.0),
            ExecContext::Generation(g) => format!("generation {}", g.0),
        };
        let event_id = format!("e{}", id.0);
        format!("{event_id:<6} {context:<12} {}", self.statement(event.pc))
    }

    /// `line <n>: <statement>` of the instruction at `pc`, else its kind (NKI records no spans:
    /// its instructions may come from helper modules).
    fn statement(&self, pc: Option<ProgramPoint>) -> String {
        let info = pc.and_then(|pc| self.run.graph.provenance().instructions.get(pc.0 as usize));

        match info.map(|info| (info.kind, info.span)) {
            Some((_, Some((low, _)))) if low <= self.source.len() => {
                let line = self.source[..low].matches('\n').count() + 1;
                let text = self.source[low..].lines().next().unwrap_or("");
                let words: Vec<&str> = text.split_whitespace().collect();
                format!("line {line}: {}", words.join(" "))
            }
            Some((kind, _)) => format!("{kind} (no source line)"),
            None => "no instruction".to_string(),
        }
    }
}

impl fmt::Display for GraphRendering<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let kernel = self.kernel;
        let report = &kernel.run.report;
        let (conclusion, failing) = match report.conclusion() {
            GraphConclusion::Verified => ("every graph check passed", None),
            GraphConclusion::Rejected { .. } => {
                ("the graph checks rejected the kernel", Some(Verdict::Fail))
            }
            GraphConclusion::Unknown { .. } => (
                "the graph checks could not verify the kernel",
                Some(Verdict::Unknown),
            ),
        };

        write!(f, "{conclusion}")?;
        trace_end(f, kernel, &report.terminal)?;

        let listed = |summary: &&PropertySummary| match self.listed {
            ListedChecks::Every => true,
            ListedChecks::Failing => Some(summary.verdict) == failing,
        };
        for summary in report.summaries().iter().filter(listed) {
            check(f, kernel, summary)?;
        }
        Ok(())
    }
}

fn trace_end(f: &mut fmt::Formatter<'_>, kernel: &AnalyzedKernel, end: &Terminal) -> fmt::Result {
    match end {
        Terminal::Completed => Ok(()),
        Terminal::Stuck { blocked } if blocked.is_empty() => {
            write!(f, "\n  the trace is stuck without a blocked thread")
        }
        Terminal::Stuck { blocked } => {
            write!(
                f,
                "\n  the trace deadlocked with {} blocked thread(s)",
                blocked.len()
            )?;
            for thread in blocked.iter().take(BLOCKED_SHOWN) {
                let at = kernel.statement(Some(thread.pc));
                write!(f, "\n    t{:<4} {at}", thread.thread.0)?;
            }
            if blocked.len() > BLOCKED_SHOWN {
                write!(f, "\n    ... ({} more)", blocked.len() - BLOCKED_SHOWN)?;
            }
            Ok(())
        }
        Terminal::Aborted { pc, reason, .. } => {
            write!(
                f,
                "\n  the trace aborted, so the graph is only a prefix: {reason}"
            )?;
            match pc {
                Some(_) => write!(f, "\n    {}", kernel.statement(*pc)),
                None => Ok(()),
            }
        }
    }
}

fn check(
    f: &mut fmt::Formatter<'_>,
    kernel: &AnalyzedKernel,
    summary: &PropertySummary,
) -> fmt::Result {
    let property = summary.property;
    let name = format!("{} ({})", property.name(), property.algorithm());
    write!(f, "\n  {name:<55} {}", summary.verdict.name())?;

    for finding in summary.findings.iter().take(FINDINGS_SHOWN) {
        write!(f, "\n      {finding}")?;
        for &event in &finding.events {
            write!(f, "\n        {}", kernel.event_source(event))?;
        }
    }

    let unshown = summary.findings.len().saturating_sub(FINDINGS_SHOWN);
    if unshown > 0 {
        write!(f, "\n      ... ({unshown} more)")?;
    }
    Ok(())
}
