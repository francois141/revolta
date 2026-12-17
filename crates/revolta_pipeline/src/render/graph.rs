//! Format event-graph check verdicts and witness events with source locations.

use std::fmt::{self, Write};

use revolta_common::report::position;
use revolta_graph::{
    EventId, ExecContext, GraphConclusion, ProgramPoint, PropertySummary, Terminal, Verdict,
};

use crate::result::AnalyzedKernel;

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
}

const BLOCKED_SHOWN: usize = 3;
const FINDINGS_SHOWN: usize = 3;

fn write_graph(out: &mut impl Write, kernel: &AnalyzedKernel, listed: ListedChecks) -> fmt::Result {
    let report = &kernel.graph_report;
    let (conclusion, failing_verdict) = match report.conclusion() {
        GraphConclusion::Verified => ("every graph check passed", None),
        GraphConclusion::Rejected { .. } => {
            ("the graph checks rejected the kernel", Some(Verdict::Fail))
        }
        GraphConclusion::Unknown { .. } => (
            "the graph checks could not verify the kernel",
            Some(Verdict::Unknown),
        ),
    };

    write!(out, "{conclusion}")?;
    write_trace_termination(out, kernel, &report.terminal)?;

    let should_list = |summary: &&PropertySummary| match listed {
        ListedChecks::Every => true,
        ListedChecks::Failing => Some(summary.verdict) == failing_verdict,
    };
    for summary in report.summaries().iter().filter(should_list) {
        write_check_summary(out, kernel, summary)?;
    }
    Ok(())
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
            for thread in blocked.iter().take(BLOCKED_SHOWN) {
                let source = format_instruction_source(kernel, Some(thread.pc));
                write!(out, "\n    t{:<4} {source}", thread.thread.0)?;
            }
            if blocked.len() > BLOCKED_SHOWN {
                write!(out, "\n    ... ({} more)", blocked.len() - BLOCKED_SHOWN)?;
            }
            Ok(())
        }
        Terminal::Aborted { pc, reason, .. } => {
            write!(
                out,
                "\n  the trace aborted, so the graph is only a prefix: {reason}"
            )?;
            if pc.is_some() {
                write!(out, "\n    {}", format_instruction_source(kernel, *pc))?;
            }
            Ok(())
        }
    }
}

fn write_check_summary(
    out: &mut impl Write,
    kernel: &AnalyzedKernel,
    summary: &PropertySummary,
) -> fmt::Result {
    let property = summary.property;
    let label = format!("{} ({})", property.name(), property.algorithm());
    write!(out, "\n  {label:<55} {}", summary.verdict.name())?;

    for finding in summary.findings.iter().take(FINDINGS_SHOWN) {
        write!(out, "\n      {finding}")?;
        for &event in &finding.events {
            write!(out, "\n        {}", format_event_source(kernel, event))?;
        }
    }

    let hidden_count = summary.findings.len().saturating_sub(FINDINGS_SHOWN);
    if hidden_count > 0 {
        write!(out, "\n      ... ({hidden_count} more)")?;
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
