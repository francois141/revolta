//! The syntax tree to the resolved spec, statement by statement: declarations name
//! tensors, definitions are checked and lowered to one formula per element, and the
//! whole spec is checked for outputs never defined and names never read.

mod check;
mod formula;
mod lower;
mod scope;
mod shape;
mod term;

use std::collections::HashSet;
use std::rc::Rc;

use revolta_common::span::Span;

use crate::core::{
    Definition, DimName, IndexExpr, ParamName, Role, Spec, SpecExpr, TensorDecl, TensorName,
};
use crate::error::{ErrorKind, SpecError};
use crate::syntax::ast::{DeclKind, Expr, Ident, Parameter, SpecAst, Statement, TensorShape};
use crate::syntax::parse;

use check::{Checker, err, reserved};
use formula::{ElementDepths, Target, find_name, unwritten_decidable};
use scope::{Definedness, FunctionDef, Origin, Symbol, TensorInfo, TensorKind};
use shape::{Extent, broadcast, render};
use term::{Domain, Term};

const PRELUDE: &str = include_str!("prelude.rvspec");

pub fn resolve(ast: &SpecAst) -> Result<Spec, SpecError> {
    let mut resolver = Resolver {
        checker: Checker::new(prelude()),
        spec: Spec::default(),
        depths: ElementDepths::default(),
    };

    for statement in &ast.statements {
        resolver.statement(statement)?;
    }
    resolver.finish()
}

/// The prelude's functions; it is short enough to parse for every spec.
fn prelude() -> Vec<Rc<FunctionDef>> {
    let ast = parse(PRELUDE).expect("the prelude parses");
    let function = |statement| match statement {
        Statement::Function { name, params, body } => Rc::new(FunctionDef {
            name,
            params,
            body,
            origin: Origin::Prelude,
        }),
        _ => panic!("the prelude only defines functions"),
    };
    ast.statements.into_iter().map(function).collect()
}

struct Resolver {
    checker: Checker,
    spec: Spec,
    depths: ElementDepths,
}

impl Resolver {
    fn statement(&mut self, statement: &Statement) -> Result<(), SpecError> {
        match statement {
            Statement::Dims(names) => {
                for name in names {
                    self.declare_name(name)?;
                    let dim = DimName(name.name.clone());
                    self.checker.declare(&name.name, Symbol::Dim(dim.clone()));
                    self.spec.dims.push(dim);
                }
                Ok(())
            }
            Statement::Params(names) => {
                for name in names {
                    self.declare_name(name)?;
                    let param = ParamName(name.name.clone());
                    self.checker
                        .declare(&name.name, Symbol::Param(param.clone()));
                    self.spec.params.push(param);
                }
                Ok(())
            }
            Statement::Declare { kind, tensors } => tensors
                .iter()
                .try_for_each(|tensor| self.declare_tensor(*kind, tensor)),
            Statement::Function { name, params, body } => self.function(name, params, body),
            Statement::Define { name, vars, body } => self.define(name, vars.as_deref(), body),
        }
    }

    /// Checks that `name` is new: not a builtin, not in the prelude, not declared.
    fn declare_name(&self, name: &Ident) -> Result<(), SpecError> {
        let taken = reserved(&name.name) || self.checker.global(&name.name).is_some();
        match taken {
            true => Err(err(name.span, ErrorKind::DuplicateName(name.name.clone()))),
            false => Ok(()),
        }
    }

    fn declare_tensor(&mut self, kind: DeclKind, tensor: &TensorShape) -> Result<(), SpecError> {
        self.declare_name(&tensor.name)?;
        let shape = tensor
            .extents
            .iter()
            .map(|extent| self.checker.extent(extent, "an extent"))
            .collect::<Result<Vec<_>, _>>()?;

        let (role, domain, definedness) = match kind {
            DeclKind::Input(padding) => (Role::Input(padding), Domain::Value, Definedness::Defined),
            DeclKind::Index => (Role::Index, Domain::Integer, Definedness::Defined),
            DeclKind::Output => (Role::Output, Domain::Value, Definedness::Undefined),
        };

        let name = TensorName(tensor.name.name.clone());
        self.spec.tensors.push(TensorDecl {
            name: name.clone(),
            role,
            shape: shape.iter().map(|e| e.expr().clone()).collect(),
        });

        let info = TensorInfo {
            name,
            span: tensor.name.span,
            kind: TensorKind::Declared(role),
            shape: shape.into_iter().map(Some).collect(),
            domain,
            definedness,
        };
        self.checker
            .declare(&tensor.name.name, Symbol::Tensor(info));
        Ok(())
    }

    fn function(
        &mut self,
        name: &Ident,
        params: &[Parameter],
        body: &Expr,
    ) -> Result<(), SpecError> {
        self.declare_name(name)?;
        let names: Vec<&Ident> = params.iter().map(|p| &p.name).collect();
        distinct_bindable(&names)?;

        let function = FunctionDef {
            name: name.clone(),
            params: params.to_vec(),
            body: body.clone(),
            origin: Origin::Spec,
        };
        let symbol = Symbol::Function(Rc::new(function));
        self.checker.declare(&name.name, symbol);
        Ok(())
    }

    fn define(
        &mut self,
        name: &Ident,
        vars: Option<&[Ident]>,
        body: &Expr,
    ) -> Result<(), SpecError> {
        let declared = self.definable(name)?;
        let target = match declared {
            Some(_) => Target::Output,
            None => Target::Intermediate,
        };
        let (definition, shape, domain) = match vars {
            Some(vars) => self.define_elements(name, vars, declared.as_deref(), body)?,
            None => self.define_whole(name, declared.as_deref(), body)?,
        };

        if !unwritten_decidable(&definition.body, target) {
            let span = find_name(body, "unwritten").unwrap_or(body.span);
            return Err(err(span, ErrorKind::MisplacedUnwritten));
        }
        self.depths
            .record(&definition.tensor, &definition.body)
            .map_err(|kind| err(body.span, kind))?;
        self.spec.definitions.push(definition);

        self.mark_defined(name, target, shape, domain);
        Ok(())
    }

    /// Checks that `name` can be defined now: a new name, or an output declared and not
    /// yet defined, whose shape is returned.
    fn definable(&self, name: &Ident) -> Result<Option<Vec<Extent>>, SpecError> {
        match self.checker.global(&name.name) {
            None => self.declare_name(name).map(|()| None),
            Some(Symbol::Tensor(info))
                if info.kind == TensorKind::Declared(Role::Output)
                    && info.definedness == Definedness::Undefined =>
            {
                let shape: Option<Vec<Extent>> = info.shape.iter().cloned().collect();
                Ok(Some(shape.expect("a declared output's shape is known")))
            }
            Some(Symbol::Tensor(info)) if info.definedness == Definedness::Defined => {
                let kind = match info.kind {
                    TensorKind::Declared(Role::Input(_) | Role::Index) => {
                        ErrorKind::NotDefinable(name.name.clone())
                    }
                    _ => ErrorKind::DuplicateName(name.name.clone()),
                };
                Err(err(name.span, kind))
            }
            Some(_) => Err(err(name.span, ErrorKind::NotDefinable(name.name.clone()))),
        }
    }

    /// Records that `name` holds its value, so later statements can read it.
    fn mark_defined(
        &mut self,
        name: &Ident,
        target: Target,
        shape: Vec<Option<Extent>>,
        domain: Domain,
    ) {
        let (kind, span) = match (target, self.checker.global(&name.name)) {
            (Target::Output, Some(Symbol::Tensor(declared))) => {
                (TensorKind::Declared(Role::Output), declared.span)
            }
            _ => (TensorKind::Intermediate, name.span),
        };
        let info = TensorInfo {
            name: TensorName(name.name.clone()),
            span,
            kind,
            shape,
            domain,
            definedness: Definedness::Defined,
        };
        self.checker.declare(&name.name, Symbol::Tensor(info));
    }

    /// `name[vars] = body`: each variable ranges over the declared axis, or, for an
    /// intermediate, over the axis it is the whole subscript of, when there is one.
    fn define_elements(
        &mut self,
        name: &Ident,
        vars: &[Ident],
        declared: Option<&[Extent]>,
        body: &Expr,
    ) -> Result<(Definition, Vec<Option<Extent>>, Domain), SpecError> {
        if let Some(shape) = declared
            && shape.len() != vars.len()
        {
            let (tensor, rank, found) = (TensorName(name.name.clone()), shape.len(), vars.len());
            return Err(err(
                name.span,
                ErrorKind::DefinitionArity {
                    tensor,
                    rank,
                    found,
                },
            ));
        }

        distinct_bindable(&vars.iter().collect::<Vec<_>>())?;
        let (bound, term) = self.checker.with_vars(vars, body)?;

        if term.rank() != 0 {
            let (left, right) = ("[]".to_string(), render(&term.shape));
            return Err(err(body.span, ErrorKind::ShapeMismatch { left, right }));
        }

        let shape = match declared {
            Some(shape) => shape.iter().cloned().map(Some).collect(),
            None => bound
                .iter()
                .zip(vars)
                .map(|(var, ident)| self.checker.subscripted_extent(var, ident.span))
                .collect::<Result<Vec<_>, _>>()?,
        };

        let definition = Definition {
            tensor: TensorName(name.name.clone()),
            vars: bound,
            shape: shape
                .iter()
                .map(|e| e.as_ref().map(|e| e.expr().clone()))
                .collect(),
            body: self.lower(&term, &[], body.span)?,
        };
        Ok((definition, shape, term.domain))
    }

    /// `name = body`: a whole tensor, its shape the body's, or a declared output's when
    /// the body broadcasts to it.
    fn define_whole(
        &mut self,
        name: &Ident,
        declared: Option<&[Extent]>,
        body: &Expr,
    ) -> Result<(Definition, Vec<Option<Extent>>, Domain), SpecError> {
        let term = self.checker.term(body)?;
        let shape = match declared {
            None => term.shape.clone(),
            Some(declared) => match broadcast(declared, &term.shape) {
                Some(shape) if shape.len() == declared.len() => declared.to_vec(),
                _ => {
                    let (left, right) = (render(declared), render(&term.shape));
                    return Err(err(body.span, ErrorKind::ShapeMismatch { left, right }));
                }
            },
        };

        let vars: Vec<_> = (0..shape.len())
            .map(|_| self.checker.fresh_var("i"))
            .collect();
        let index: Vec<IndexExpr> = vars.iter().cloned().map(IndexExpr::Var).collect();
        let body = self.lower(&term, &index[index.len() - term.rank()..], body.span)?;

        let definition = Definition {
            tensor: TensorName(name.name.clone()),
            vars,
            shape: shape.iter().map(|e| Some(e.expr().clone())).collect(),
            body,
        };
        Ok((
            definition,
            shape.into_iter().map(Some).collect(),
            term.domain,
        ))
    }

    fn lower(
        &mut self,
        term: &Term,
        index: &[IndexExpr],
        span: Span,
    ) -> Result<SpecExpr, SpecError> {
        self.checker
            .lower(term, index)
            .ok_or_else(|| err(span, ErrorKind::TooLarge))
    }

    fn finish(mut self) -> Result<Spec, SpecError> {
        if self.spec.outputs().next().is_none() {
            return Err(ErrorKind::NoOutputs.into());
        }

        let mut unread = Vec::new();
        for symbol in self.checker.globals() {
            let (name, span) = match symbol {
                Symbol::Tensor(info) => match (info.kind, info.definedness) {
                    (TensorKind::Declared(Role::Output), Definedness::Undefined) => {
                        let kind = ErrorKind::MissingDefinition(info.name.clone());
                        return Err(err(info.span, kind));
                    }
                    (TensorKind::Declared(Role::Output), Definedness::Defined) => continue,
                    (
                        TensorKind::Declared(Role::Input(_) | Role::Index)
                        | TensorKind::Intermediate,
                        _,
                    ) => (&info.name.0, info.span),
                },
                Symbol::Function(function) if function.origin == Origin::Spec => {
                    (&function.name.name, function.name.span)
                }
                Symbol::Function(_) | Symbol::Dim(_) | Symbol::Param(_) => continue,
            };
            if !self.checker.was_read(name) {
                unread.push((span, name.clone()));
            }
        }

        if let Some((span, name)) = unread.into_iter().min_by_key(|(span, _)| span.start) {
            return Err(err(span, ErrorKind::Unused(name)));
        }

        self.spec.extent_checks = self.checker.into_extent_checks();
        Ok(self.spec)
    }
}

/// Checks that names bound together differ, and that none means something to the
/// language itself.
fn distinct_bindable(names: &[&Ident]) -> Result<(), SpecError> {
    let mut seen = HashSet::new();
    match names
        .iter()
        .find(|name| reserved(&name.name) || !seen.insert(&name.name))
    {
        Some(name) => Err(err(name.span, ErrorKind::DuplicateName(name.name.clone()))),
        None => Ok(()),
    }
}
