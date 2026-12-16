//! Key/value properties of events, and the hardware orders a producer declares over them.
//!
//! Every event has the *intrinsic* properties [`EventGraph::property`] derives from the graph
//! (the `Key` constants below); a producer adds its own with
//! [`crate::GraphBuilder::annotate`]. Over them it declares, with
//! [`crate::GraphBuilder::declare`], the pairs its hardware performs [`InOrder`]: causal order
//! the graph's edges do not show. What a program must establish is a custom check
//! ([`crate::labels`]), not a declaration.

use std::borrow::Cow;

use crate::graph::EventGraph;
use crate::ids::EventId;
use crate::labels::Placement;
use crate::model::{AccessMode, EventKind, ExecContext, Footprint, OrderingKind, Space};

/// A property name.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct Key(&'static str);

impl Key {
    /// The event's built-in or custom kind name.
    pub const KIND: Key = Key::of("kind");
    /// The instruction kind at the event's program point (the provenance's).
    pub const INSTRUCTION: Key = Key::of("instruction");
    /// An access's `read` or `write`.
    pub const MODE: Key = Key::of("mode");
    pub const ORDERING: Key = Key::of("ordering");
    pub const SPACE: Key = Key::of("space");
    /// The first address of a byte access.
    pub const ADDRESS: Key = Key::of("address");
    /// The kind name of the async operation an `Async` event or an issue belongs to.
    pub const ASYNC: Key = Key::of("async");
    /// The thread that performs a thread event, or that issued an async event's operation.
    pub const ISSUER: Key = Key::of("issuer");

    pub const INTRINSIC: [Key; 8] = [
        Key::KIND,
        Key::INSTRUCTION,
        Key::MODE,
        Key::ORDERING,
        Key::SPACE,
        Key::ADDRESS,
        Key::ASYNC,
        Key::ISSUER,
    ];

    pub const fn of(name: &'static str) -> Key {
        Key(name)
    }

    pub const fn name(&self) -> &'static str {
        self.0
    }

    pub fn is_intrinsic(&self) -> bool {
        Key::INTRINSIC.contains(self)
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum Value {
    Text(Cow<'static, str>),
    Int(i64),
}

impl Value {
    pub const fn text(text: &'static str) -> Value {
        Value::Text(Cow::Borrowed(text))
    }
}

#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Annotations(Vec<(Key, Value)>);

impl Annotations {
    pub fn add(&mut self, key: Key, value: Value) {
        assert!(
            !key.is_intrinsic(),
            "{} is an intrinsic property",
            key.name()
        );
        self.0.push((key, value));
    }

    pub fn get(&self, key: Key) -> Option<Value> {
        self.0
            .iter()
            .find(|(k, _)| *k == key)
            .map(|(_, v)| v.clone())
    }

    pub fn as_slice(&self) -> &[(Key, Value)] {
        &self.0
    }
}

/// One condition on an event's properties.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Condition {
    Present(Key),
    Absent(Key),
    Equals(Key, Value),
}

/// A conjunction of conditions.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct Pattern(pub Vec<Condition>);

impl Pattern {
    pub fn new() -> Pattern {
        Pattern(Vec::new())
    }

    pub fn with(mut self, key: Key, value: Value) -> Pattern {
        self.0.push(Condition::Equals(key, value));
        self
    }

    pub fn without(mut self, key: Key) -> Pattern {
        self.0.push(Condition::Absent(key));
        self
    }

    pub fn having(mut self, key: Key) -> Pattern {
        self.0.push(Condition::Present(key));
        self
    }
}

/// Which pairs of matching events a declaration relates.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Pairing {
    /// Events whose footprints ([`EventGraph::footprint`]) overlap in one space.
    Overlap,
    /// Events carrying `key` with one value.
    SameValue(Key),
}

/// A value a path step must share with one end of the pair.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Agreement {
    Free,
    WithFirst(Key),
    WithSecond(Key),
}

/// One event of a path: a thread event matching `pattern`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Step {
    pub pattern: Pattern,
    pub placement: Placement,
    pub agreement: Agreement,
}

impl Step {
    pub fn new(pattern: Pattern, placement: Placement) -> Step {
        Step {
            pattern,
            placement,
            agreement: Agreement::Free,
        }
    }

    pub fn agreeing(mut self, agreement: Agreement) -> Step {
        self.agreement = agreement;
        self
    }
}

/// A chain `first < s1 < ... < sn < second` of happens-before through one event per step.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Path(pub Vec<Step>);

/// A `first` event and a later `second` event in `scope` that the hardware performs in trace
/// order, with no synchronization the graph records; with `through`, only where that path runs
/// from the first event's issue (the event itself on a thread) to the second.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct InOrder {
    pub name: String,
    pub first: Pattern,
    pub second: Pattern,
    pub scope: Pairing,
    pub through: Option<Path>,
}

impl EventGraph {
    /// The pairs the producer declared in order, in declaration order.
    pub fn in_order(&self) -> &[InOrder] {
        &self.in_order
    }

    pub fn footprint(&self, event: EventId) -> Option<(Space, Footprint)> {
        match self.events[event].kind {
            EventKind::Access(a) => {
                let access = &self.accesses[a];
                Some((access.space, access.footprint))
            }
            _ => None,
        }
    }

    /// Whether two events' footprints overlap in one space.
    pub fn overlaps(&self, a: EventId, b: EventId) -> bool {
        match (self.footprint(a), self.footprint(b)) {
            (Some((sa, fa)), Some((sb, fb))) => sa == sb && fa.overlaps(&fb),
            _ => false,
        }
    }

    /// `event`'s properties the producer annotated, in annotation order.
    pub fn annotations(&self, event: EventId) -> &[(Key, Value)] {
        self.annotations
            .get(&event)
            .map_or(&[], Annotations::as_slice)
    }

    /// `event`'s value of `key`: intrinsic, else annotated.
    pub fn property(&self, event: EventId, key: &Key) -> Option<Value> {
        if key.is_intrinsic() {
            return self.intrinsic(event, key);
        }
        self.annotations.get(&event)?.get(*key)
    }

    pub fn matches(&self, event: EventId, pattern: &Pattern) -> bool {
        pattern.0.iter().all(|condition| match condition {
            Condition::Present(key) => self.property(event, key).is_some(),
            Condition::Absent(key) => self.property(event, key).is_none(),
            Condition::Equals(key, value) => self.property(event, key).as_ref() == Some(value),
        })
    }

    fn intrinsic(&self, event: EventId, key: &Key) -> Option<Value> {
        let ev = &self.events[event];
        let access = match ev.kind {
            EventKind::Access(a) => Some(&self.accesses[a]),
            _ => None,
        };
        let text = |t: &'static str| Some(Value::text(t));
        match key.name() {
            "kind" => text(kind_name(ev.kind)),
            "instruction" => {
                let pc = ev.pc?;
                let info = self.provenance.instructions.get(pc.0 as usize)?;
                text(info.kind)
            }
            "mode" => text(match access?.mode {
                AccessMode::Read => "read",
                AccessMode::Write => "write",
            }),
            "ordering" => text(match access?.ordering {
                OrderingKind::Ordinary => "ordinary",
                OrderingKind::Commuting(group) => self.commuting_groups[group].ordering,
            }),
            "space" => text(access?.space.name()),
            "address" => match access?.footprint {
                Footprint::Bytes { addr, .. } => Some(Value::Int(addr as i64)),
                Footprint::Rectangle(_) => None,
            },
            "async" => {
                let op = match (ev.ctx, ev.kind) {
                    (ExecContext::Async(op), _) | (_, EventKind::AsyncIssue(op)) => op,
                    _ => return None,
                };
                text(self.async_ops[op].kind)
            }
            "issuer" => {
                let thread = match ev.ctx {
                    ExecContext::Thread(t) => t,
                    ExecContext::Async(op) => self.async_ops[op].issuer,
                    ExecContext::Generation(_) => return None,
                };
                Some(Value::Int(i64::from(thread.0)))
            }
            _ => None,
        }
    }
}

macro_rules! builtin_kinds {
    ($($pattern:pat => $name:literal),+ $(,)?) => {
        pub(crate) fn is_builtin_kind(name: &str) -> bool {
            matches!(name, $($name)|+)
        }

        fn kind_name(kind: EventKind) -> &'static str {
            match kind {
                $($pattern => $name,)+
                EventKind::Custom(name) => name,
            }
        }
    };
}

builtin_kinds! {
    EventKind::Access(_) => "access",
    EventKind::Contribute(_) => "contribute",
    EventKind::WaitStart { .. } => "wait",
    EventKind::Resume(_) => "resume",
    EventKind::GenerationComplete(_) => "complete",
    EventKind::AsyncIssue(_) => "issue",
    EventKind::AsyncComplete(_) => "async_complete",
    EventKind::ObjectInit(_) => "init",
    EventKind::ObjectInval(_) => "inval",
    EventKind::Exit => "exit",
}
