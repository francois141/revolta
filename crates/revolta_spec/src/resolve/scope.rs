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
pub(crate) enum Symbol {
    Dim(DimName),
    Param(ParamName),
    Tensor(TensorInfo),
    Function(Rc<FunctionDef>),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum TensorKind {
    Declared(Role),
    Intermediate,
}

/// Whether a declared output has been defined yet; it cannot be read before.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Definedness {
    Undefined,
    Defined,
}

#[derive(Debug, Clone)]
pub(crate) struct TensorInfo {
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
pub(crate) enum Origin {
    Prelude,
    Spec,
}

/// `name(params) = body`: applied elementwise, its body checked anew at every call.
#[derive(Debug)]
pub(crate) struct FunctionDef {
    pub name: Ident,
    pub params: Vec<Parameter>,
    pub body: Expr,
    pub origin: Origin,
}

#[derive(Debug, Clone)]
pub(crate) enum Local {
    Var(IndexVar),
    Argument(Term),
}

/// Whether names beyond a frame stay visible: a function body sees only its own
/// parameters and other functions.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Boundary {
    Open,
    Function,
}

#[derive(Debug)]
struct Frame {
    names: HashMap<String, Local>,
    boundary: Boundary,
}

/// The result of looking a name up.
pub(crate) enum Found<'a> {
    Local(&'a Local),
    Global(&'a Symbol),
    Missing,
}

#[derive(Debug, Default)]
pub(crate) struct Scope {
    globals: HashMap<String, Symbol>,
    frames: Vec<Frame>,
}

impl Scope {
    pub(crate) fn global(&self, name: &str) -> Option<&Symbol> {
        self.globals.get(name)
    }

    pub(crate) fn insert_global(&mut self, name: &str, symbol: Symbol) {
        self.globals.insert(name.to_string(), symbol);
    }

    pub(crate) fn globals(&self) -> impl Iterator<Item = &Symbol> {
        self.globals.values()
    }

    pub(crate) fn push(&mut self, boundary: Boundary) {
        self.frames.push(Frame {
            names: HashMap::new(),
            boundary,
        });
    }

    pub(crate) fn pop(&mut self) {
        self.frames.pop();
    }

    pub(crate) fn bind(&mut self, name: &str, local: Local) {
        let frame = self.frames.last_mut().expect("a frame to bind in");
        frame.names.insert(name.to_string(), local);
    }

    pub(crate) fn lookup(&self, name: &str) -> Found<'_> {
        for frame in self.frames.iter().rev() {
            if let Some(local) = frame.names.get(name) {
                return Found::Local(local);
            }
            if frame.boundary == Boundary::Function {
                return match self.globals.get(name) {
                    Some(symbol @ Symbol::Function(_)) => Found::Global(symbol),
                    _ => Found::Missing,
                };
            }
        }

        match self.globals.get(name) {
            Some(symbol) => Found::Global(symbol),
            None => Found::Missing,
        }
    }
}
