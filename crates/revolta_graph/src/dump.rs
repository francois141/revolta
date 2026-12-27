use std::fmt::{self, Write};

use id_collections::Id;

use crate::model::*;
use crate::{EventGraph, EventId, Key, Value};

impl EventGraph {
    pub fn write_dump(&self, out: &mut impl Write) -> fmt::Result {
        let p = &self.provenance;
        writeln!(out, "revolta-graph 5")?;
        writeln!(
            out,
            "kernel {:?} block {},{},{} grid {},{},{} targets {}",
            p.kernel,
            p.block_dim.0,
            p.block_dim.1,
            p.block_dim.2,
            p.grid_dim.0,
            p.grid_dim.1,
            p.grid_dim.2,
            p.targets.join(",")
        )?;

        if let Some(description) = p.thread_description {
            writeln!(out, "threads are {description}")?;
        }

        for (o, obj) in self.objects.iter() {
            write!(out, "object o{} ", o.0)?;
            match &obj.kind {
                SyncObjectKind::NamedBarrier { id } => write!(out, "named-barrier {}", id)?,
                SyncObjectKind::PhasedBarrier { name, .. } => out.write_str(name)?,
                SyncObjectKind::Collective => write!(out, "collective")?,
                SyncObjectKind::AsyncGroupWait { thread, family } => {
                    write!(out, "wait-groups t{} family={family:?}", thread.0)?
                }
                SyncObjectKind::Dependency { producer } => {
                    write!(out, "dependency t{}", producer.0)?
                }
            }

            writeln!(
                out,
                " init={} inval={}",
                opt_event(obj.init),
                opt_event(obj.inval)
            )?;
        }

        for (g, genr) in self.generations.iter() {
            write!(
                out,
                "generation g{} o{}#{} ",
                g.0, genr.object.0, genr.index
            )?;

            match genr.kind {
                GenerationKind::Barrier { arrivals } => match arrivals {
                    BarrierArrivals::AllThreads => write!(out, "barrier full-cta")?,
                    BarrierArrivals::Count(n) => write!(out, "barrier count={}", n)?,
                },
                GenerationKind::Phase => match &self.object(genr.object).kind {
                    SyncObjectKind::PhasedBarrier { phase_name, .. } => {
                        out.write_str(phase_name)?
                    }
                    _ => write!(out, "phase")?,
                },
                GenerationKind::PreInit => write!(out, "pre-init")?,
                GenerationKind::Collective { pc, side, ordering } => write!(
                    out,
                    "collective pc{} {} {}",
                    pc.0,
                    match side {
                        CollectiveSide::Entry => "entry",
                        CollectiveSide::Exit => "exit",
                    },
                    match ordering {
                        MemberOrdering::Synchronizing => "synchronizing",
                        MemberOrdering::ExecutionOnly => "execution-only",
                    }
                )?,
                GenerationKind::AsyncGroupWait { keep_pending } => {
                    write!(out, "wait-group keep={}", keep_pending)?
                }
                GenerationKind::Dependency => write!(out, "dependency")?,
            }

            write!(
                out,
                " complete={} surplus={}",
                opt_event(genr.completion),
                genr.evidence.surplus_arrivals,
            )?;
            write_annotations(out, genr.annotations.as_slice())?;

            for c in &genr.contributions {
                write!(out, "  contrib e{} ", c.event.0)?;
                match c.kind {
                    ContributionKind::Blocking => writeln!(out, "blocking")?,
                    ContributionKind::Arrival { count, ordering } => writeln!(
                        out,
                        "arrive count={count} {}",
                        match ordering {
                            ArrivalOrdering::Release => "release",
                            ArrivalOrdering::Relaxed => "relaxed",
                        }
                    )?,
                    ContributionKind::Exited => writeln!(out, "exited")?,
                    ContributionKind::AsyncCompletion { op } => {
                        writeln!(out, "async-completion a{}", op.0)?
                    }
                    ContributionKind::CounterUpdate => writeln!(out, "counter-update")?,
                    ContributionKind::FenceRelease => writeln!(out, "fence-release")?,
                }
            }

            if !genr.releases.is_empty() {
                write!(out, "  release")?;
                for r in &genr.releases {
                    write!(out, " e{}", r.0)?;
                }
                writeln!(out)?;
            }
        }

        for update in self.counter_updates() {
            writeln!(
                out,
                "update g{} e{} arrivals={} bytes={}",
                update.generation.0, update.event.0, update.delta.arrivals, update.delta.bytes
            )?;
        }

        for (op, a) in self.async_ops.iter() {
            write!(out, "op a{} {} ", op.0, a.dump_name)?;
            if let Some(t) = self.issuer(op) {
                write!(out, "issuer=t{} pc{} issue=e{}", t.0, a.pc.0, a.issues[0].0)?;
            } else {
                write!(out, "pc{} issues=[", a.pc.0)?;
                for (i, &issue) in a.issues.iter().enumerate() {
                    let t = self.thread_of(issue).expect("an issue belongs to a thread");
                    let separator = if i == 0 { "" } else { "," };
                    write!(out, "{separator}t{}:e{}", t.0, issue.0)?;
                }
                write!(out, "]")?;
            }

            write!(out, " complete={} tracking=", opt_event(a.completion))?;
            let tracking: Vec<String> = a.tracking.iter().map(|g| format!("g{}", g.0)).collect();
            writeln!(out, "[{}] effects={}", tracking.join(","), a.effects.len())?;
        }

        for (id, ev) in self.events.iter() {
            write!(out, "e{} ", id.0)?;
            match ev.ctx {
                ExecContext::Thread(t) => write!(out, "t{}", t.0)?,
                ExecContext::Async(op) => write!(out, "a{}", op.0)?,
                ExecContext::Generation(g) => write!(out, "g{}", g.0)?,
            }

            match ev.pc {
                Some(pc) => write!(out, " pc{} ", pc.0)?,
                None => write!(out, " - ")?,
            }

            match ev.kind {
                EventKind::Access(acc) => {
                    let a = &self.accesses[acc];
                    match a.mode {
                        AccessMode::Read => write!(out, "read ")?,
                        AccessMode::Write => write!(out, "write ")?,
                    }

                    match a.ordering {
                        OrderingKind::Ordinary => write!(out, "ordinary")?,
                        OrderingKind::Commuting(group) => {
                            out.write_str(self.commuting_groups[group].dump_name)?
                        }
                    }

                    write!(out, " {} by ", a.space.name())?;
                    match a.attributed {
                        Attribution::Thread(t) => write!(out, "t{} ", t.0)?,
                        Attribution::AllIssuers => write!(out, "all issuers ")?,
                    }

                    match a.footprint {
                        Footprint::Bytes { addr, width } => {
                            write!(out, "[{:#x},+{})", addr, width)?
                        }
                        Footprint::Rectangle(rect) => write!(
                            out,
                            "{}s[{},+{}) cols[{},+{})",
                            a.space.grid().row_name,
                            rect.row.0,
                            rect.rows,
                            rect.col.0,
                            rect.cols
                        )?,
                    }

                    if let Some(v) = a.value {
                        match self.values[v] {
                            StoredValue::Scalar(e) => write!(out, " = n{}", e.to_index())?,
                            StoredValue::Pair(lo, hi) => {
                                write!(out, " = (n{}, n{})", lo.to_index(), hi.to_index())?
                            }
                            StoredValue::Quad(lanes) => write!(
                                out,
                                " = (n{}, n{}, n{}, n{})",
                                lanes[0].to_index(),
                                lanes[1].to_index(),
                                lanes[2].to_index(),
                                lanes[3].to_index()
                            )?,
                            StoredValue::Opaque => write!(out, " = opaque")?,
                        }
                    }
                }
                EventKind::Contribute(g) => write!(out, "contribute g{}", g.0)?,
                EventKind::WaitStart { object } => write!(out, "wait-start o{}", object.0)?,
                EventKind::Resume(g) => write!(out, "resume g{}", g.0)?,
                EventKind::GenerationComplete(g) => write!(out, "complete g{}", g.0)?,
                EventKind::AsyncIssue(op) => write!(out, "issue a{}", op.0)?,
                EventKind::AsyncComplete(op) => write!(out, "async-complete a{}", op.0)?,
                EventKind::ObjectInit(o) => write!(out, "init o{}", o.0)?,
                EventKind::ObjectInval(o) => write!(out, "inval o{}", o.0)?,
                EventKind::Custom(_) => write!(out, "{}", self.custom_descriptions[&id])?,
                EventKind::Exit => write!(out, "exit")?,
            }

            write_annotations(out, self.annotations(id))?;
        }

        match &self.terminal {
            Terminal::Completed => writeln!(out, "terminal completed")?,
            Terminal::Stuck { blocked } => {
                writeln!(out, "terminal stuck")?;

                for b in blocked {
                    write!(out, "  blocked t{} pc{} ", b.thread.0, b.pc.0)?;
                    match &b.on {
                        BlockedOn::Barrier { generation } => {
                            writeln!(out, "barrier g{}", generation.0)?
                        }
                        BlockedOn::Collective {
                            generation,
                            missing,
                        } => {
                            let missing: Vec<String> =
                                missing.iter().map(|t| format!("t{}", t.0)).collect();

                            writeln!(
                                out,
                                "collective g{} missing [{}]",
                                generation.0,
                                missing.join(",")
                            )?
                        }
                        BlockedOn::Wait { object, state } => {
                            write!(out, "wait o{}", object.0)?;
                            write_annotations(out, state.as_slice())?;
                        }
                    }
                }
            }
            Terminal::Aborted {
                thread,
                pc,
                cause,
                reason,
            } => {
                let cause = match cause {
                    AbortCause::Unsupported => "unsupported",
                    AbortCause::Error => "error",
                };

                write!(out, "terminal aborted {cause}")?;
                if let Some(t) = thread {
                    write!(out, " t{}", t.0)?;
                }
                if let Some(pc) = pc {
                    write!(out, " pc{}", pc.0)?;
                }

                writeln!(out, ": {}", reason)?;
            }
        }

        Ok(())
    }

    pub fn dump(&self) -> String {
        let mut text = String::new();
        self.write_dump(&mut text)
            .expect("writing to a String cannot fail");

        text
    }
}

fn opt_event(e: Option<EventId>) -> String {
    match e {
        Some(e) => format!("e{}", e.0),
        None => "-".to_string(),
    }
}

fn write_annotations(out: &mut impl Write, annotations: &[(Key, Value)]) -> fmt::Result {
    for (key, value) in annotations {
        write!(out, " {}=", key.name().escape_debug())?;
        match value {
            Value::Text(text) => write!(out, "{text:?}")?,
            Value::Int(n) => write!(out, "{n}")?,
        }
    }

    writeln!(out)
}
