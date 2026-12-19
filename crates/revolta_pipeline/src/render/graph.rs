//! Format event-graph check verdicts and witness events with source locations.

use std::fmt::{self, Write};

use revolta_common::report::position;
use revolta_graph::{
    EventId, ExecContext, Finding, GraphConclusion, ProgramPoint, Property, PropertyResult,
    Terminal, Verdict,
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
        let (headline, _) = describe_conclusion(self.graph_report.conclusion());
        headline
    }
}

fn write_graph(out: &mut impl Write, kernel: &AnalyzedKernel, listed: ListedChecks) -> fmt::Result {
    let report = &kernel.graph_report;
    let (headline, failing_verdict) = describe_conclusion(report.conclusion());

    write!(out, "{headline}")?;
    write_trace_termination(out, kernel, &report.terminal)?;

    for property in Property::ALL {
        let verdict = report.verdict(property);
        if listed == ListedChecks::Failing && Some(verdict) != failing_verdict {
            continue;
        }

        let label = format!("{} ({})", property.name(), property.algorithm());
        write!(out, "\n  {label:<55} {}", verdict.name())?;

        match property {
            Property::Separation => write_result(out, kernel, &report.separation)?,
            Property::Prefixes => write_result(out, kernel, &report.prefixes)?,
            Property::Conflicts => write_result(out, kernel, &report.conflicts)?,
            Property::Rules => write_result(out, kernel, &report.rules)?,
        }
    }

    Ok(())
}

fn describe_conclusion(conclusion: GraphConclusion) -> (&'static str, Option<Verdict>) {
    let headline = match conclusion {
        GraphConclusion::Verified => return ("every graph check passed", None),
        GraphConclusion::Rejected => "the graph checks rejected the kernel",
        GraphConclusion::Unknown => "the graph checks could not verify the kernel",
    };

    (headline, Some(conclusion.verdict()))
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

fn write_result<'a, E, V>(
    out: &mut impl Write,
    kernel: &AnalyzedKernel,
    result: &'a PropertyResult<E, V>,
) -> fmt::Result
where
    &'a V: Into<Finding>,
{
    let source = |event| format_event_source(kernel, event);

    match result {
        PropertyResult::Pass(_) => Ok(()),
        PropertyResult::Fail(violations) => {
            write_findings(out, violations.iter().map(Into::into), source)
        }
        PropertyResult::Unknown(unresolved) => {
            write_findings(out, unresolved.iter().map(Into::into), source)
        }
    }
}

fn write_findings(
    out: &mut impl Write,
    findings: impl ExactSizeIterator<Item = Finding>,
    source: impl Fn(EventId) -> String,
) -> fmt::Result {
    let hidden = findings.len().saturating_sub(MAX_FINDINGS_SHOWN);

    for finding in findings.take(MAX_FINDINGS_SHOWN) {
        write!(out, "\n      {finding}")?;

        for event in finding.events {
            write!(out, "\n        {}", source(event))?;
        }
    }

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