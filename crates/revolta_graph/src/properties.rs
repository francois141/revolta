use std::borrow::Cow;

use crate::{
    AccessMode, EventGraph, EventId, EventKind, ExecContext, Footprint, OrderingKind, Placement,
    Space,
};

pub(crate) const ATOMIC_ORDERING: &str = "atomic";

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct Key(&'static str);

impl Key {
    pub const KIND: Key = Key::of("kind");
    pub const INSTRUCTION: Key = Key::of("instruction");
    pub const MODE: Key = Key::of("mode");
    pub const ORDERING: Key = Key::of("ordering");
    pub const SPACE: Key = Key::of("space");
    pub const ADDRESS: Key = Key::of("address");
    pub const ASYNC: Key = Key::of("async");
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

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Pairing {
    Overlap,
    SameValue(Key),
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Agreement {
    Free,
    WithFirst(Key),
    WithSecond(Key),
}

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

/// The race checker trusts this hardware guarantee. Use a custom check for ordering
/// the program must establish. For an async first event, `through` starts at its issue.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct InOrder {
    pub name: String,
    pub first: Pattern,
    pub second: Pattern,
    pub scope: Pairing,
    pub through: Option<Path>,
}

impl EventGraph {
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

    pub fn overlaps(&self, a: EventId, b: EventId) -> bool {
        match (self.footprint(a), self.footprint(b)) {
            (Some((sa, fa)), Some((sb, fb))) => sa == sb && fa.overlaps(&fb),
            _ => false,
        }
    }

    pub fn annotations(&self, event: EventId) -> &[(Key, Value)] {
        self.annotations
            .get(&event)
            .map_or(&[], Annotations::as_slice)
    }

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
                OrderingKind::Atomic(_) => ATOMIC_ORDERING,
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
