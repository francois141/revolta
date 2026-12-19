//! What each name refers to: global declarations and definitions, and the variables and
//! arguments of the expression being checked.

use std::collections::HashMap;
use std::rc::Rc;

use revolta_common::span::Span;

use crate::core::{DimName, IndexVar, ParamName, Role, TensorName};
use crate::syntax::ast::{Expr, Ident, Parameter};

use super::shape::Extent;
use super::term::{Domain, Term};

#[derive(Debug, Clone)]
pub(super) enum Symbol {
    Dim(DimName),
    Param(ParamName),
    Tensor(TensorInfo),
    Function(Rc<FunctionDef>),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum TensorKind {
    Declared(Role),
    Intermediate,
}

/// Whether a declared output has been defined yet; it cannot be read before.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum Definedness {
    Undefined,
    Defined,
}

#[derive(Debug, Clone)]
pub(super) struct TensorInfo {
    pub name: TensorName,
    /// Where the tensor is first named: its declaration, or an intermediate's definition.
    pub span: Span,
    pub kind: TensorKind,
    /// Each axis's extent; an intermediate defined element by element may leave one
    /// unknown, and is then only read element by element.
    pub shape: Vec<Option<Extent>>,
    pub domain: Domain,
    pub definedness: Definedness,
}

/// Where a function was defined: one the spec never calls is an error only in the spec.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum Origin {
    Prelude,
    Spec,
}

/// `name(params) = body`: applied elementwise, its body checked anew at every call.
#[derive(Debug)]
pub(super) struct FunctionDef {
    pub name: Ident,
    pub params: Vec<Parameter>,
    pub body: Expr,
    pub origin: Origin,
}

impl FunctionDef {
    /// Whether `self` was defined before `other`. The prelude comes before the spec, and
    /// each is read in order, so where a name is written orders the functions of one source.
    pub(super) fn defined_before(&self, other: &FunctionDef) -> bool {
        match (self.origin, other.origin) {
            (Origin::Prelude, Origin::Spec) => true,
            (Origin::Spec, Origin::Prelude) => false,
            (Origin::Prelude, Origin::Prelude) | (Origin::Spec, Origin::Spec) => {
                self.name.span.start < other.name.span.start
            }
        }
    }
}

#[derive(Debug, Clone)]
pub(super) enum Local {
    Var(IndexVar),
    Argument(Term),
}

/// Whether names beyond a frame stay visible: a function body sees only its own
/// parameters and other functions.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum Boundary {
    Open,
    Function,
}

/// The names every statement sees: dims, params, tensors and functions.
#[derive(Debug, Default)]
pub(super) struct Globals(HashMap<String, Symbol>);

impl Globals {
    pub(super) fn get(&self, name: &str) -> Option<&Symbol> {
        self.0.get(name)
    }

    pub(super) fn insert(&mut self, name: &str, symbol: Symbol) {
        self.0.insert(name.to_string(), symbol);
    }

    /// Every global, ordered by where the spec first names it.
    pub(super) fn in_source_order(&self) -> Vec<&Symbol> {
        let mut symbols: Vec<&Symbol> = self.0.values().collect();
        symbols.sort_by_key(|symbol| symbol.span().map(|span| span.start));
        symbols
    }
}

impl Symbol {
    /// Where the spec first names this symbol; dims and params keep no location.
    fn span(&self) -> Option<Span> {
        match self {
            Self::Tensor(info) => Some(info.span),
            Self::Function(function) => Some(function.name.span),
            Self::Dim(_) | Self::Param(_) => None,
        }
    }
}

#[derive(Debug)]
struct Frame {
    names: HashMap<String, Local>,
    boundary: Boundary,
}

/// The result of looking a name up.
pub(super) enum Found<'a> {
    Local(&'a Local),
    Global(&'a Symbol),
    Missing,
}

/// The variables and arguments bound around the expression being checked, innermost
/// frame last.
#[derive(Debug, Default)]
pub(super) struct Locals(Vec<Frame>);

impl Locals {
    pub(super) fn push(&mut self, boundary: Boundary) {
        self.0.push(Frame {
            names: HashMap::new(),
            boundary,
        });
    }

    pub(super) fn pop(&mut self) {
        self.0.pop();
    }

    pub(super) fn bind(&mut self, name: &str, local: Local) {
        let frame = self.0.last_mut().expect("a frame to bind in");
        frame.names.insert(name.to_string(), local);
    }

    /// What `name` means here: the innermost local, else a global, of which a function
    /// body sees only functions.
    pub(super) fn lookup<'a>(&'a self, globals: &'a Globals, name: &str) -> Found<'a> {
        for frame in self.0.iter().rev() {
            if let Some(local) = frame.names.get(name) {
                return Found::Local(local);
            }
            if frame.boundary == Boundary::Function {
                return match globals.get(name) {
                    Some(symbol @ Symbol::Function(_)) => Found::Global(symbol),
                    _ => Found::Missing,
                };
            }
        }

        match globals.get(name) {
            Some(symbol) => Found::Global(symbol),
            None => Found::Missing,
        }
    }
}
