//! The syntax tree to the resolved spec, statement by statement: declarations name
//! tensors, definitions are checked and lowered to one formula per element, and the
//! whole spec is checked for outputs never defined and names never read.

mod calls;
mod check;
mod lower;
mod scope;
mod shape;
mod term;

use std::collections::{HashMap, HashSet};
use std::rc::Rc;

use revolta_common::span::Span;

use crate::core::{
    Definition, DimName, IndexExpr, ParamName, Role, Spec, SpecExpr, TensorDecl, TensorName,
};
use crate::error::{ErrorKind, SpecError};
use crate::syntax::ast::{
    DeclKind, Expr, ExprKind, Ident, Parameter, SpecAst, Statement, TensorShape,
};
use crate::syntax::parse;

use check::{Checker, err, reserved};
use lower::{Fresh, Lowering, MAX_LOWERED};
use scope::{Boundary, Definedness, FunctionDef, Origin, Scope, Symbol, TensorInfo, TensorKind};
use shape::{Extent, broadcast, render};
use term::{Domain, Term};

const PRELUDE: &str = include_str!("prelude.rvspec");

/// The most expressions a spec may check, counting a function body once per call.
const MAX_CHECKED: usize = 1_000_000;

pub fn resolve(ast: &SpecAst) -> Result<Spec, SpecError> {
    let mut resolver = Resolver {
        checker: Checker {
            scope: Scope::default(),
            fresh: Fresh::default(),
            reads: HashSet::new(),
            calls: Vec::new(),
            observed: Default::default(),
            budget: MAX_CHECKED,
            depth: 0,
            extent_checks: Vec::new(),
        },
        spec: Spec::default(),
        depths: HashMap::new(),
    };

    for function in prelude() {
        let name = function.name.name.clone();
        resolver
            .checker
            .scope
            .insert_global(&name, Symbol::Function(function));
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

struct Resolver {
    checker: Checker,
    spec: Spec,
    /// How deeply computing an element of each definition recurses, through the
    /// definitions it reads.
    depths: HashMap<TensorName, usize>,
}

/// The deepest an element's computation may recurse, through definitions that read each
/// other, so that unfolding never exhausts the stack.
const MAX_FORMULA_DEPTH: usize = 128;

impl Resolver {
    fn statement(&mut self, statement: &Statement) -> Result<(), SpecError> {
        match statement {
            Statement::Dims(names) => {
                for name in names {
                    self.declare_name(name)?;
                    let dim = DimName(name.name.clone());
                    self.checker
                        .scope
                        .insert_global(&name.name, Symbol::Dim(dim.clone()));
                    self.spec.dims.push(dim);
                }
                Ok(())
            }
            Statement::Params(names) => {
                for name in names {
                    self.declare_name(name)?;
                    let param = ParamName(name.name.clone());
                    self.checker
                        .scope
                        .insert_global(&name.name, Symbol::Param(param.clone()));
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
        let taken = reserved(&name.name) || self.checker.scope.global(&name.name).is_some();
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
            .scope
            .insert_global(&tensor.name.name, Symbol::Tensor(info));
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
        self.checker.scope.insert_global(&name.name, symbol);
        Ok(())
    }

    fn define(
        &mut self,
        name: &Ident,
        vars: Option<&[Ident]>,
        body: &Expr,
    ) -> Result<(), SpecError> {
        let declared = match self.checker.scope.global(&name.name) {
            None => {
                self.declare_name(name)?;
                None
            }
            Some(Symbol::Tensor(info))
                if info.kind == TensorKind::Declared(Role::Output)
                    && info.definedness == Definedness::Undefined =>
            {
                let shape: Option<Vec<Extent>> = info.shape.iter().cloned().collect();
                Some(shape.expect("a declared output's shape is known"))
            }
            Some(Symbol::Tensor(info)) if info.definedness == Definedness::Defined => {
                let kind = match info.kind {
                    TensorKind::Declared(Role::Input(_) | Role::Index) => {
                        ErrorKind::NotDefinable(name.name.clone())
                    }
                    _ => ErrorKind::DuplicateName(name.name.clone()),
                };
                return Err(err(name.span, kind));
            }
            Some(_) => return Err(err(name.span, ErrorKind::NotDefinable(name.name.clone()))),
        };

        let (definition, shape, domain) = match vars {
            Some(vars) => self.define_elements(name, vars, declared.as_deref(), body)?,
            None => self.define_whole(name, declared.as_deref(), body)?,
        };
        let whole_value_allowed = match declared {
            Some(_) => unwritten_decidable(&definition.body),
            None => !mentions_unwritten(&definition.body),
        };
        if !whole_value_allowed {
            let span = find_name(body, "unwritten").unwrap_or(body.span);
            return Err(err(span, ErrorKind::MisplacedUnwritten));
        }
        let depth = value_depth(&definition.body, &self.depths);
        if depth > MAX_FORMULA_DEPTH {
            return Err(err(body.span, ErrorKind::TooDeep));
        }
        self.depths.insert(definition.tensor.clone(), depth);
        self.spec.definitions.push(definition);

        let tensor = TensorName(name.name.clone());
        let kind = match declared {
            Some(_) => TensorKind::Declared(Role::Output),
            None => TensorKind::Intermediate,
        };
        let span = match self.checker.scope.global(&name.name) {
            Some(Symbol::Tensor(info)) => info.span,
            _ => name.span,
        };
        let definedness = Definedness::Defined;
        let info = TensorInfo {
            name: tensor,
            span,
            kind,
            shape,
            domain,
            definedness,
        };
        self.checker
            .scope
            .insert_global(&name.name, Symbol::Tensor(info));
        Ok(())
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
        self.checker.scope.push(Boundary::Open);
        let bound = vars
            .iter()
            .map(|var| self.checker.local_var(var))
            .collect::<Result<Vec<_>, _>>();
        let term = bound.and_then(|bound| Ok((bound, self.checker.term(body)?)));
        self.checker.scope.pop();
        let (bound, term) = term?;

        if term.rank() != 0 {
            let (left, right) = ("[]".to_string(), render(&term.shape));
            return Err(err(body.span, ErrorKind::ShapeMismatch { left, right }));
        }

        let shape = match declared {
            Some(shape) => shape.iter().cloned().map(Some).collect(),
            None => bound
                .iter()
                .zip(vars)
                .map(
                    |(var, ident)| match self.checker.observed.contains_key(var) {
                        true => self.checker.inferred_range(var, ident.span).map(Some),
                        false => Ok(None),
                    },
                )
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
            .map(|_| self.checker.fresh.var("i"))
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

    /// The core form of `term`: an integer definition stays an integer so subscripts can
    /// read it.
    fn lower(
        &mut self,
        term: &Term,
        index: &[IndexExpr],
        span: Span,
    ) -> Result<SpecExpr, SpecError> {
        let mut lowering = Lowering {
            fresh: &mut self.checker.fresh,
            budget: MAX_LOWERED,
        };
        let lowered = match term.domain {
            Domain::Integer => SpecExpr::Integer(lowering.integer(term, index)),
            Domain::Value => lowering.value(term, index),
        };
        match lowering.budget {
            0 => Err(err(span, ErrorKind::TooLarge)),
            _ => Ok(lowered),
        }
    }

    fn finish(mut self) -> Result<Spec, SpecError> {
        if self.spec.outputs().next().is_none() {
            return Err(ErrorKind::NoOutputs.into());
        }

        let mut unread = Vec::new();
        for symbol in self.checker.scope.globals() {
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
            if !self.checker.reads.contains(name) {
                unread.push((span, name.clone()));
            }
        }

        if let Some((span, name)) = unread.into_iter().min_by_key(|(span, _)| span.start) {
            return Err(err(span, ErrorKind::Unused(name)));
        }

        self.spec.extent_checks = std::mem::take(&mut self.checker.extent_checks);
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

/// Whether every `unwritten` in an output's body is decided by `where`s on integers, as
/// `footprint` decides which elements the kernel writes.
fn unwritten_decidable(body: &SpecExpr) -> bool {
    match body {
        SpecExpr::Unwritten => true,
        SpecExpr::Where(select)
            if is_integer(&select.condition.lhs) && is_integer(&select.condition.rhs) =>
        {
            unwritten_decidable(&select.then) && unwritten_decidable(&select.otherwise)
        }
        _ => !mentions_unwritten(body),
    }
}

fn is_integer(expr: &SpecExpr) -> bool {
    matches!(expr, SpecExpr::Int(_) | SpecExpr::Integer(_))
}

fn mentions_unwritten(expr: &SpecExpr) -> bool {
    matches!(expr, SpecExpr::Unwritten) || expr.children().into_iter().any(mentions_unwritten)
}

fn find_name(expr: &Expr, name: &str) -> Option<Span> {
    match &expr.kind {
        ExprKind::Name(found) if found == name => Some(expr.span),
        _ => expr
            .children()
            .into_iter()
            .find_map(|child| find_name(child, name)),
    }
}

fn value_depth(expr: &SpecExpr, depths: &HashMap<TensorName, usize>) -> usize {
    let below = match expr {
        SpecExpr::Integer(index) => integer_depth(index, depths),
        SpecExpr::Read { tensor, indices } => read_depth(tensor, indices, depths),
        SpecExpr::Reduce(reduction) => [&reduction.start, &reduction.end]
            .map(|bound| integer_depth(bound, depths))
            .into_iter()
            .chain([value_depth(&reduction.body, depths)])
            .max()
            .unwrap_or(0),
        _ => expr
            .children()
            .into_iter()
            .map(|child| value_depth(child, depths))
            .max()
            .unwrap_or(0),
    };
    below + 1
}

fn integer_depth(expr: &IndexExpr, depths: &HashMap<TensorName, usize>) -> usize {
    let below = match expr {
        IndexExpr::Int(_) | IndexExpr::Var(_) | IndexExpr::Dim(_) => 0,
        IndexExpr::Read { tensor, indices } => read_depth(tensor, indices, depths),
        IndexExpr::Binary(_, left, right) => {
            integer_depth(left, depths).max(integer_depth(right, depths))
        }
    };
    below + 1
}

fn read_depth(
    tensor: &TensorName,
    indices: &[IndexExpr],
    depths: &HashMap<TensorName, usize>,
) -> usize {
    let index = indices.iter().map(|i| integer_depth(i, depths)).max();
    let element = depths.get(tensor).copied().unwrap_or(0);
    element.max(index.unwrap_or(0))
}
