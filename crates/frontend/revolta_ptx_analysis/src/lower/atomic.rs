//! Lowering of `atom` and `red`.

use std::collections::HashMap;

use crate::frontend::ast::{
    Address, AddressBase, AtomInstr, AtomOp, Expr, FunctionBody, InstructionOp, MemSemantics,
    Operand as AstOperand, RedInstr, RedOp, ScalarType, StateSpace, Statement,
};
use crate::ir::types::ScalarTypeExt;
use crate::ir::{LoweredInstr, Predicate, Reduction};

use super::context::LoweringContext;
use super::error::LowerResult;

/// How many times a function's instructions name each identifier.
#[derive(Debug, Default)]
pub(super) struct Mentions(HashMap<String, usize>);

impl Mentions {
    pub(super) fn of(body: &FunctionBody) -> Self {
        let mut mentions = Self::default();
        mentions.statements(&body.statements);
        mentions
    }

    /// Whether the destination `dst` is named by its own instruction only.
    fn never_read(&self, dst: &AstOperand) -> bool {
        match dst {
            AstOperand::Underscore => true,
            AstOperand::Ident(name) | AstOperand::Symbol(name) => {
                self.0.get(&name.to_string()) == Some(&1)
            }
            _ => false,
        }
    }

    fn statements(&mut self, statements: &[Statement]) {
        for statement in statements {
            match statement {
                Statement::Block(inner) => self.statements(inner),
                Statement::Instruction(instr) => {
                    if let Some(guard) = &instr.predicate {
                        self.name(&guard.reg.to_string());
                    }
                    self.instruction(&instr.op);
                }
                Statement::Label(_) | Statement::Variable(_) | Statement::Directive(_) => {}
            }
        }
    }

    fn instruction(&mut self, op: &InstructionOp) {
        match op {
            InstructionOp::Unparsed { operands, .. } => self.operands(operands),
            InstructionOp::Parsed(crate::frontend::ast::ParsedInstruction::Call(call)) => {
                self.operands(&call.return_operands);
                self.operands(&call.arguments);
            }
            InstructionOp::Parsed(_) => {}
        }
    }

    fn operands(&mut self, operands: &[AstOperand]) {
        for operand in operands {
            self.operand(operand);
        }
    }

    fn operand(&mut self, operand: &AstOperand) {
        match operand {
            AstOperand::Ident(name)
            | AstOperand::Symbol(name)
            | AstOperand::VectorElement(name, _)
            | AstOperand::PredicateOperand { name, .. } => self.name(&name.to_string()),
            AstOperand::PredicatePair(a, b) => {
                self.name(&a.to_string());
                self.name(&b.to_string());
            }
            AstOperand::Expr(expr) => self.expr(expr),
            AstOperand::Address(address) => self.address(address),
            AstOperand::TensorCoordAddress { descriptor, coords } => {
                self.address(descriptor);
                self.operands(coords);
            }
            AstOperand::Vector(elements) => self.operands(elements),
            AstOperand::ImmInt(_)
            | AstOperand::ImmUInt(_)
            | AstOperand::ImmFloat(_)
            | AstOperand::Underscore => {}
        }
    }

    fn address(&mut self, address: &Address) {
        if let AddressBase::Register(name) | AddressBase::Symbol(name) = &address.base {
            self.name(&name.to_string());
        }
        if let Some(offset) = &address.offset {
            self.expr(offset);
        }
    }

    fn expr(&mut self, expr: &Expr) {
        match expr {
            Expr::Ident(name) => self.name(&name.to_string()),
            Expr::Unary(_, e) => self.expr(e),
            Expr::Binary(a, _, b) => {
                self.expr(a);
                self.expr(b);
            }
            Expr::Ternary(c, a, b) => {
                self.expr(c);
                self.expr(a);
                self.expr(b);
            }
            Expr::IntLitS(_) | Expr::IntLitU(_) => {}
        }
    }

    fn name(&mut self, name: &str) {
        *self.0.entry(name.to_string()).or_default() += 1;
    }
}

pub(super) fn lower_atom(
    ctx: &mut LoweringContext,
    atom: &AtomInstr,
    predicate: Option<Predicate>,
) -> LowerResult<()> {
    let AtomInstr {
        semantics,
        // One CTA runs, and every scope includes its threads.
        scope: _,
        space,
        op,
        ty,
        dst,
        addr,
        src_b,
        src_c,
    } = atom;

    if !modeled(*semantics, *ty) || (*op == AtomOp::Cas) != src_c.is_some() {
        return lower_unmodeled(ctx, format!("{atom:?}"), predicate);
    }

    let result = if ctx.mentions.never_read(dst) {
        None
    } else {
        Some(ctx.resolve_dst(dst)?)
    };
    let swap = src_c.as_ref().map(|c| ctx.resolve_operand(c)).transpose()?;

    let (space, base, offset) = location(ctx, *space, addr, "atom")?;
    let instr = LoweredInstr::Atomic {
        op: *op,
        result,
        space,
        base,
        offset,
        src: ctx.resolve_operand(src_b)?,
        swap,
        ty: *ty,
    };
    ctx.emit(instr, predicate)
}

pub(super) fn lower_red(
    ctx: &mut LoweringContext,
    red: &RedInstr,
    predicate: Option<Predicate>,
) -> LowerResult<()> {
    let RedInstr {
        semantics,
        scope: _,
        space,
        op,
        ty,
        addr,
        src,
    } = red;

    if !modeled(*semantics, *ty) || Reduction::new(*op, *ty).is_none() {
        return lower_unmodeled(ctx, format!("{red:?}"), predicate);
    }

    let op = match op {
        RedOp::And => AtomOp::And,
        RedOp::Or => AtomOp::Or,
        RedOp::Xor => AtomOp::Xor,
        RedOp::Add => AtomOp::Add,
        RedOp::Inc => AtomOp::Inc,
        RedOp::Dec => AtomOp::Dec,
        RedOp::Min => AtomOp::Min,
        RedOp::Max => AtomOp::Max,
    };

    let (space, base, offset) = location(ctx, *space, addr, "red")?;
    let instr = LoweredInstr::Atomic {
        op,
        result: None,
        space,
        base,
        offset,
        src: ctx.resolve_operand(src)?,
        swap: None,
        ty: *ty,
    };
    ctx.emit(instr, predicate)
}

/// An acquire or release would order other accesses, which the recorded graph would miss.
fn modeled(semantics: MemSemantics, ty: ScalarType) -> bool {
    semantics == MemSemantics::Relaxed && !ty.is_packed_pair() && matches!(ty.bits(), 32 | 64)
}

pub(super) fn lower_unmodeled(
    ctx: &mut LoweringContext,
    instruction: String,
    predicate: Option<Predicate>,
) -> LowerResult<()> {
    ctx.emit(LoweredInstr::Unmodeled { instruction }, predicate)
}

fn location(
    ctx: &LoweringContext,
    space: Option<StateSpace>,
    addr: &AstOperand,
    instruction: &str,
) -> LowerResult<(crate::ir::AddressSpace, crate::ir::Operand, i64)> {
    let space = ctx.convert_access_space(space, instruction)?;
    Ok(match addr {
        AstOperand::Address(addr) => (
            space,
            ctx.resolve_address(addr)?,
            ctx.get_address_offset(addr),
        ),
        _ => (space, ctx.resolve_operand(addr)?, 0),
    })
}
