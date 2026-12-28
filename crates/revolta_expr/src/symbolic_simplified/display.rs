//! Bounded text formatting for simplified expressions.

use std::fmt::{self, Write};

use super::node::{ExprArena, ExprId, ExprNode};

const MAX_DISPLAY_BYTES: usize = 50 * 1024 * 1024;

impl ExprArena {
    /// Format an expression, returning a placeholder if unmemoized DAG expansion exceeds 50 MB.
    pub fn display_expr(&self, expr_id: ExprId) -> String {
        let mut writer = LimitedWriter {
            output: String::new(),
            remaining_bytes: MAX_DISPLAY_BYTES,
        };
        match self.write_expr(expr_id, &mut writer) {
            Ok(()) => writer.output,
            Err(_) => format!(
                "<expression exceeds {}MB when printed - likely heavy internal \
                 sharing in this unmemoized display path; pass --print-outputs 0 \
                 to skip printing, or use 'revolta verify-kernel', which checks \
                 equivalence without ever formatting raw expressions>",
                MAX_DISPLAY_BYTES / (1024 * 1024)
            ),
        }
    }

    fn write_expr(&self, expr_id: ExprId, out: &mut LimitedWriter) -> fmt::Result {
        stacker::maybe_grow(64 * 1024, 8 * 1024 * 1024, || self.write_node(expr_id, out))
    }

    fn write_node(&self, expr_id: ExprId, out: &mut LimitedWriter) -> fmt::Result {
        use ExprNode::*;
        use Notation::*;

        let notation = match *self.node(expr_id) {
            IntConst(value) => return write!(out, "{value}"),
            RealConst(ref value) => return write!(out, "{value}"),
            BoolConst(value) => return write!(out, "{value}"),
            Symbol(symbol_id) => return write!(out, "{symbol_id}"),
            ParamSymbol(name_id) => return write!(out, "{}", self.string(name_id)),
            InputElement { array, index } => {
                return write!(out, "{}[{index}]", self.string(array));
            }
            Discarded => return write!(out, "discarded"),
            Undefined => return write!(out, "undefined"),
            SymbolicRead { array, index } => {
                write!(out, "{}[", self.string(array))?;
                self.write_expr(index, out)?;
                return write!(out, "]");
            }
            Select(condition, true_branch, false_branch) => {
                write!(out, "(")?;
                self.write_expr(condition, out)?;
                write!(out, " ? ")?;
                self.write_expr(true_branch, out)?;
                write!(out, " : ")?;
                self.write_expr(false_branch, out)?;
                return write!(out, ")");
            }

            Add(left, right) => Infix("+", left, right),
            Sub(left, right) => Infix("-", left, right),
            Mul(left, right) => Infix("*", left, right),
            Div(left, right) => Infix("/", left, right),
            Rem(left, right) => Infix("%", left, right),
            BitAnd(left, right) => Infix("&", left, right),
            BitOr(left, right) => Infix("|", left, right),
            BitXor(left, right) => Infix("^", left, right),
            Shl(left, right) => Infix("<<", left, right),
            Shr(left, right) => Infix(">>", left, right),
            LShr(left, right) => Infix(">>>", left, right),
            Eq(left, right) => Infix("==", left, right),
            Ne(left, right) => Infix("!=", left, right),
            Lt(left, right) => Infix("<", left, right),
            Le(left, right) => Infix("<=", left, right),
            Gt(left, right) => Infix(">", left, right),
            Ge(left, right) => Infix(">=", left, right),
            And(left, right) => Infix("&&", left, right),
            Or(left, right) => Infix("||", left, right),

            Neg(operand) => Prefix("-", operand),
            BitNot(operand) => Prefix("~", operand),
            Not(operand) => Prefix("!", operand),

            Exp(operand) => UnaryCall("exp", operand),
            Log(operand) => UnaryCall("log", operand),
            Sqrt(operand) => UnaryCall("sqrt", operand),
            Erf(operand) => UnaryCall("erf", operand),
            Gelu(operand) => UnaryCall("gelu", operand),
            Abs(operand) => UnaryCall("abs", operand),
            Sign(operand) => UnaryCall("sign", operand),
            RoundEven(operand) => UnaryCall("rint", operand),
            Trunc(operand) => UnaryCall("trunc", operand),
            Floor(operand) => UnaryCall("floor", operand),
            Popc(operand) => UnaryCall("popc", operand),
            ToFloat(operand) => UnaryCall("float", operand),

            Max(left, right) => BinaryCall("max", left, right),
            Min(left, right) => BinaryCall("min", left, right),
        };

        match notation {
            Infix(operator, left, right) => {
                write!(out, "(")?;
                self.write_expr(left, out)?;
                write!(out, " {operator} ")?;
                self.write_expr(right, out)?;
                write!(out, ")")
            }
            Prefix(operator, operand) => {
                write!(out, "({operator}")?;
                self.write_expr(operand, out)?;
                write!(out, ")")
            }
            UnaryCall(name, operand) => {
                write!(out, "{name}(")?;
                self.write_expr(operand, out)?;
                write!(out, ")")
            }
            BinaryCall(name, left, right) => {
                write!(out, "{name}(")?;
                self.write_expr(left, out)?;
                write!(out, ", ")?;
                self.write_expr(right, out)?;
                write!(out, ")")
            }
        }
    }
}

enum Notation {
    Infix(&'static str, ExprId, ExprId),
    Prefix(&'static str, ExprId),
    UnaryCall(&'static str, ExprId),
    BinaryCall(&'static str, ExprId, ExprId),
}

struct LimitedWriter {
    output: String,
    remaining_bytes: usize,
}

impl Write for LimitedWriter {
    fn write_str(&mut self, text: &str) -> fmt::Result {
        if text.len() > self.remaining_bytes {
            return Err(fmt::Error);
        }
        self.remaining_bytes -= text.len();
        self.output.push_str(text);
        Ok(())
    }
}
