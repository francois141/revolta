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
    Definition, DimName, Fresh, IndexExpr, IndexVar, ParamName, Role, Spec, SpecExpr, TensorDecl,
    TensorName,
};
use crate::error::{ErrorKind, NameKind, SpecError};
use crate::syntax::ast::{DeclKind, Expr, Ident, Parameter, SpecAst, Statement, TensorShape};
use crate::syntax::parse;

use check::{Checker, Findings, agreed_extent, bindable};
use formula::{ElementDepths, Target, unwritten_decidable};
use scope::{Definedness, FunctionDef, Globals, Origin, Symbol, TensorInfo, TensorKind};
use shape::{Extent, broadcast, mismatch};
use term::{Domain, Term};

const PRELUDE: &str = include_str!("prelude.rvspec");

pub fn resolve(ast: &SpecAst) -> Result<Spec, SpecError> {
    let mut resolver = Resolver::default();
    for function in prelude() {
        let name = function.name.name.clone();
        resolver.globals.insert(&name, Symbol::Function(function));
    }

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

#[derive(Default)]
struct Resolver {
    globals: Globals,
    fresh: Fresh,
    /// The tensors and spec functions read so far.
    reads: HashSet<String>,
    depths: ElementDepths,
    spec: Spec,
}

/// What a definition's body gives each element: a value in terms of one variable per axis.
struct Formula {
    vars: Vec<IndexVar>,
    shape: Vec<Option<Extent>>,
    domain: Domain,
    body: SpecExpr,
}

impl Resolver {
    /// Runs `check` with a checker of the globals declared so far, and keeps what it
    /// found.
    fn checked<T>(
        &mut self,
        check: impl FnOnce(&mut Checker) -> Result<T, SpecError>,
    ) -> Result<T, SpecError> {
        let mut checker = Checker::new(&self.globals, &mut self.fresh);
        let result = check(&mut checker);
        let Findings {
            reads,
            extent_checks,
        } = checker.finish();
        self.reads.extend(reads);
        self.spec.extent_checks.extend(extent_checks);
        result
    }

    fn statement(&mut self, statement: &Statement) -> Result<(), SpecError> {
        match statement {
            Statement::Dims(names) => names.iter().try_for_each(|name| self.declare_dim(name)),
            Statement::Params(names) => names.iter().try_for_each(|name| self.declare_param(name)),
            Statement::Declare { kind, tensors } => tensors
                .iter()
                .try_for_each(|tensor| self.declare_tensor(*kind, tensor)),
            Statement::Function { name, params, body } => self.function(name, params, body),
            Statement::Define { name, vars, body } => self.define(name, vars.as_deref(), body),
        }
    }

    /// Checks that `name` is new: not reserved, not in the prelude, not declared.
    fn declare_name(&self, name: &Ident) -> Result<(), SpecError> {
        bindable(name)?;
        if self.globals.get(&name.name).is_some() {
            return Err(duplicate(name));
        }
        Ok(())
    }

    fn declare_dim(&mut self, name: &Ident) -> Result<(), SpecError> {
        self.declare_name(name)?;
        let dim = DimName(name.name.clone());
        self.globals.insert(&name.name, Symbol::Dim(dim.clone()));
        self.spec.dims.push(dim);
        Ok(())
    }

    fn declare_param(&mut self, name: &Ident) -> Result<(), SpecError> {
        self.declare_name(name)?;
        let param = ParamName(name.name.clone());
        self.globals
            .insert(&name.name, Symbol::Param(param.clone()));
        self.spec.params.push(param);
        Ok(())
    }

    fn declare_tensor(&mut self, kind: DeclKind, tensor: &TensorShape) -> Result<(), SpecError> {
        self.declare_name(&tensor.name)?;
        let shape = self.checked(|checker| {
            tensor
                .extents
                .iter()
                .map(|extent| checker.extent(extent, "an extent"))
                .collect::<Result<Vec<_>, _>>()
        })?;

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
        self.globals.insert(&tensor.name.name, Symbol::Tensor(info));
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
        self.globals
            .insert(&name.name, Symbol::Function(Rc::new(function)));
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
        let formula = match vars {
            Some(vars) => self.element_formula(name, vars, declared.as_deref(), body)?,
            None => self.whole_formula(declared.as_deref(), body)?,
        };

        if !unwritten_decidable(&formula.body, target) {
            let span = body.find_name(&["unwritten"]).unwrap_or(body.span);
            return Err(SpecError::at(span, ErrorKind::MisplacedUnwritten));
        }
        let tensor = TensorName(name.name.clone());
        self.depths
            .record(&tensor, &formula.body)
            .map_err(|kind| SpecError::at(body.span, kind))?;

        let extent_expr = |extent: &Option<Extent>| extent.as_ref().map(|e| e.expr().clone());
        self.spec.definitions.push(Definition {
            tensor,
            vars: formula.vars,
            shape: formula.shape.iter().map(extent_expr).collect(),
            body: formula.body,
        });
        self.mark_defined(name, target, formula.shape, formula.domain);
        Ok(())
    }

    /// Checks that `name` can be defined now: a new name, or an output declared and not
    /// yet defined, whose shape is returned.
    fn definable(&self, name: &Ident) -> Result<Option<Vec<Extent>>, SpecError> {
        let existing = match self.globals.get(&name.name) {
            None => return self.declare_name(name).map(|()| None),
            Some(existing) => existing,
        };

        let kind = match existing {
            Symbol::Dim(_) => NameKind::Dim,
            Symbol::Param(_) => NameKind::Param,
            Symbol::Function(_) => NameKind::Function,
            Symbol::Tensor(info) => match (info.kind, info.definedness) {
                (TensorKind::Declared(Role::Input(_)), _) => NameKind::Input,
                (TensorKind::Declared(Role::Index), _) => NameKind::Index,
                (TensorKind::Declared(Role::Output), Definedness::Undefined) => {
                    let shape: Option<Vec<Extent>> = info.shape.iter().cloned().collect();
                    return Ok(Some(shape.expect("a declared output's shape is known")));
                }
                (TensorKind::Declared(Role::Output) | TensorKind::Intermediate, _) => {
                    return Err(duplicate(name));
                }
            },
        };
        let error = ErrorKind::NotDefinable {
            name: name.name.clone(),
            kind,
        };
        Err(SpecError::at(name.span, error))
    }

    /// Records that `name` holds its value, so later statements can read it.
    fn mark_defined(
        &mut self,
        name: &Ident,
        target: Target,
        shape: Vec<Option<Extent>>,
        domain: Domain,
    ) {
        let (kind, span) = match (target, self.globals.get(&name.name)) {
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
        self.globals.insert(&name.name, Symbol::Tensor(info));
    }

    /// `name[vars] = body`: each variable ranges over the declared axis, or, for an
    /// intermediate, over the axis it is the whole subscript of, when there is one.
    fn element_formula(
        &mut self,
        name: &Ident,
        vars: &[Ident],
        declared: Option<&[Extent]>,
        body: &Expr,
    ) -> Result<Formula, SpecError> {
        if let Some(shape) = declared
            && shape.len() != vars.len()
        {
            let arity = ErrorKind::DefinitionArity {
                tensor: TensorName(name.name.clone()),
                rank: shape.len(),
                found: vars.len(),
            };
            return Err(SpecError::at(name.span, arity));
        }

        distinct_bindable(&vars.iter().collect::<Vec<_>>())?;
        let (bound, term) = self.checked(|checker| checker.with_vars(vars, body))?;
        if term.rank() != 0 {
            return Err(mismatch(&[], &term.shape, body.span));
        }

        let shape = match declared {
            Some(shape) => shape.iter().cloned().map(Some).collect(),
            None => bound
                .vars
                .iter()
                .zip(&bound.whole_subscripts)
                .zip(vars)
                .map(|((var, extents), ident)| agreed_extent(var, extents, ident.span))
                .collect::<Result<Vec<_>, _>>()?,
        };

        Ok(Formula {
            vars: bound.vars,
            shape,
            domain: term.domain,
            body: self.lower(&term, &[], body.span)?,
        })
    }

    /// `name = body`: a whole tensor, its shape the body's, or a declared output's when
    /// the body broadcasts to it.
    fn whole_formula(
        &mut self,
        declared: Option<&[Extent]>,
        body: &Expr,
    ) -> Result<Formula, SpecError> {
        let term = self.checked(|checker| checker.term(body))?;
        let shape = match declared {
            None => term.shape.clone(),
            Some(declared) => match broadcast(declared, &term.shape) {
                Some(shape) if shape.len() == declared.len() => declared.to_vec(),
                _ => return Err(mismatch(declared, &term.shape, body.span)),
            },
        };

        let vars: Vec<IndexVar> = (0..shape.len()).map(|_| self.fresh.var("i")).collect();
        let index: Vec<IndexExpr> = vars.iter().cloned().map(IndexExpr::Var).collect();
        let own_axes = &index[index.len() - term.rank()..];

        Ok(Formula {
            vars,
            shape: shape.into_iter().map(Some).collect(),
            domain: term.domain,
            body: self.lower(&term, own_axes, body.span)?,
        })
    }

    fn lower(
        &mut self,
        term: &Term,
        index: &[IndexExpr],
        span: Span,
    ) -> Result<SpecExpr, SpecError> {
        lower::lower(&mut self.fresh, term, index)
            .ok_or_else(|| SpecError::at(span, ErrorKind::TooLarge))
    }

    /// Checks the spec as a whole: it has an output, every output is defined, and every
    /// input, intermediate and spec function is read. Errors come in source order.
    fn finish(self) -> Result<Spec, SpecError> {
        if self.spec.outputs().next().is_none() {
            return Err(ErrorKind::NoOutputs.into());
        }

        let globals = self.globals.in_source_order();
        for symbol in &globals {
            if let Symbol::Tensor(info) = symbol
                && info.kind == TensorKind::Declared(Role::Output)
                && info.definedness == Definedness::Undefined
            {
                let kind = ErrorKind::MissingDefinition(info.name.clone());
                return Err(SpecError::at(info.span, kind));
            }
        }

        for symbol in globals {
            let (name, span) = match symbol {
                Symbol::Tensor(info) => match info.kind {
                    TensorKind::Declared(Role::Output) => continue,
                    TensorKind::Declared(Role::Input(_) | Role::Index)
                    | TensorKind::Intermediate => (&info.name.0, info.span),
                },
                Symbol::Function(function) => match function.origin {
                    Origin::Spec => (&function.name.name, function.name.span),
                    Origin::Prelude => continue,
                },
                Symbol::Dim(_) | Symbol::Param(_) => continue,
            };
            if !self.reads.contains(name) {
                return Err(SpecError::at(span, ErrorKind::Unused(name.clone())));
            }
        }

        Ok(self.spec)
    }
}

fn duplicate(name: &Ident) -> SpecError {
    SpecError::at(name.span, ErrorKind::DuplicateName(name.name.clone()))
}

/// Checks that names bound together differ, and that none is reserved.
fn distinct_bindable(names: &[&Ident]) -> Result<(), SpecError> {
    let mut seen = HashSet::new();
    for name in names {
        bindable(name)?;
        if !seen.insert(&name.name) {
            return Err(duplicate(name));
        }
    }
    Ok(())
}
