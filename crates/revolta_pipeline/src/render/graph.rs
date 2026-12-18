//! Format event-graph check verdicts and witness events with source locations.

use std::fmt::{self, Write};

use revolta_common::report::position;
use revolta_graph::{
    EventId, ExecContext, GraphConclusion, ProgramPoint, PropertySummary, Terminal, Verdict,
};

use crate::result::AnalyzedKernel;

const MAX_BLOCKED_SHOWN: usize = 3;
const MAX_FINDINGS_SHOWN: usize = 3;

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum ListedChecks {
    #[default]
    Every,
    /// Only the checks that prevented verification (`FAIL` if any failed, otherwise `UNKNOWN`).
    Failing,
}

impl AnalyzedKernel {
    pub fn format_graph(&self, listed: ListedChecks) -> String {
        let mut out = String::new();
        write_graph(&mut out, self, listed).expect("infallible String formatting");
        out
    }

    pub(crate) fn graph_conclusion_summary(&self) -> &'static str {
        let (headline, _) = describe_conclusion(&self.graph_report.conclusion());
        headline
    }
}

fn write_graph(out: &mut impl Write, kernel: &AnalyzedKernel, listed: ListedChecks) -> fmt::Result {
    let report = &kernel.graph_report;
    let (headline, failing_verdict) = describe_conclusion(&report.conclusion());

    write!(out, "{headline}")?;
    write_trace_termination(out, kernel, &report.terminal)?;

    let should_list = |check: &&PropertySummary| match listed {
        ListedChecks::Every => true,
        ListedChecks::Failing => Some(check.verdict) == failing_verdict,
    };
    for check in report.summaries().iter().filter(should_list) {
        write_check_summary(out, kernel, check)?;
    }
    Ok(())
}

fn describe_conclusion(conclusion: &GraphConclusion) -> (&'static str, Option<Verdict>) {
    match conclusion {
        GraphConclusion::Verified => ("every graph check passed", None),
        GraphConclusion::Rejected { .. } => {
            ("the graph checks rejected the kernel", Some(Verdict::Fail))
        }
        GraphConclusion::Unknown { .. } => (
            "the graph checks could not verify the kernel",
            Some(Verdict::Unknown),
        ),
    }
}

fn write_trace_termination(
    out: &mut impl Write,
    kernel: &AnalyzedKernel,
    terminal: &Terminal,
) -> fmt::Result {
    match terminal {
        Terminal::Completed => Ok(()),
        Terminal::Stuck { blocked } if blocked.is_empty() => {
            write!(out, "\n  the trace is stuck without a blocked thread")
        }
        Terminal::Stuck { blocked } => {
            write!(
                out,
                "\n  the trace deadlocked with {} blocked thread(s)",
                blocked.len()
            )?;
            for thread in blocked.iter().take(MAX_BLOCKED_SHOWN) {
                let source = format_instruction_source(kernel, Some(thread.pc));
                write!(out, "\n    t{:<4} {source}", thread.thread.0)?;
            }
            let hidden = blocked.len().saturating_sub(MAX_BLOCKED_SHOWN);
            if hidden > 0 {
                write!(out, "\n    ... ({hidden} more)")?;
            }
            Ok(())
        }
        Terminal::Aborted { pc, reason, .. } => {
            write!(
                out,
                "\n  the trace aborted, so the graph is only a prefix: {reason}"
            )?;
            if let Some(pc) = *pc {
                write!(out, "\n    {}", format_instruction_source(kernel, Some(pc)))?;
            }
            Ok(())
        }
    }
}

fn write_check_summary(
    out: &mut impl Write,
    kernel: &AnalyzedKernel,
    check: &PropertySummary,
) -> fmt::Result {
    let property = check.property;
    let label = format!("{} ({})", property.name(), property.algorithm());
    write!(out, "\n  {label:<55} {}", check.verdict.name())?;

    for finding in check.findings.iter().take(MAX_FINDINGS_SHOWN) {
        write!(out, "\n      {finding}")?;
        for &event in &finding.events {
            write!(out, "\n        {}", format_event_source(kernel, event))?;
        }
    }

    let hidden = check.findings.len().saturating_sub(MAX_FINDINGS_SHOWN);
    if hidden > 0 {
        write!(out, "\n      ... ({hidden} more)")?;
    }
    Ok(())
}

fn format_event_source(kernel: &AnalyzedKernel, id: EventId) -> String {
    let event = kernel.graph.event(id);
    let context = match event.ctx {
        ExecContext::Thread(thread) => format!("t{}", thread.0),
        ExecContext::Async(op) => format!("async op {}", op.0),
        ExecContext::Generation(generation) => format!("generation {}", generation.0),
    };
    let event_id = format!("e{}", id.0);
    let source = format_instruction_source(kernel, event.pc);
    format!("{event_id:<6} {context:<12} {source}")
}

fn format_instruction_source(kernel: &AnalyzedKernel, pc: Option<ProgramPoint>) -> String {
    let instr_info = pc.and_then(|pc| kernel.graph.provenance().instructions.get(pc.0 as usize));

    match instr_info.map(|info| (info.kind, info.span)) {
        Some((_, Some((byte_offset, _)))) if byte_offset <= kernel.source.len() => {
            let source_pos = position(&kernel.source, byte_offset);
            let words: Vec<&str> = source_pos.line_text.split_whitespace().collect();
            format!("line {}: {}", source_pos.line, words.join(" "))
        }
        // NKI records no source spans because instructions may come from helper modules.
        Some((kind, _)) => format!("{kind} (no source line)"),
        None => "no instruction".to_string(),
    }
}
