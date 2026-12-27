use crate::frontend::ast::{RedOp, ScalarType};
use crate::ir::BinOp;
use crate::ir::types::ScalarTypeExt;

#[derive(Debug, Clone, Copy)]
pub struct Reduction {
    op: BinOp,
    ty: ScalarType,
    name: &'static str,
}

impl Reduction {
    pub fn new(op: RedOp, ty: ScalarType) -> Option<Self> {
        use ScalarType::*;
        let (op, name) = match (op, ty) {
            (RedOp::Add, U32) => (BinOp::Add, "red.add.u32"),
            (RedOp::Add, S32) => (BinOp::Add, "red.add.s32"),
            (RedOp::Add, U64) => (BinOp::Add, "red.add.u64"),
            (RedOp::Add, F32) => (BinOp::Add, "red.add.f32"),
            (RedOp::Add, F64) => (BinOp::Add, "red.add.f64"),
            (RedOp::Add, F16 | F16x2) => (BinOp::Add, "red.add.noftz.f16"),
            (RedOp::Add, Bf16 | Bf16x2) => (BinOp::Add, "red.add.noftz.bf16"),
            (RedOp::Min, U32) => (BinOp::Min, "red.min.u32"),
            (RedOp::Min, S32) => (BinOp::Min, "red.min.s32"),
            (RedOp::Min, U64) => (BinOp::Min, "red.min.u64"),
            (RedOp::Min, S64) => (BinOp::Min, "red.min.s64"),
            (RedOp::Max, U32) => (BinOp::Max, "red.max.u32"),
            (RedOp::Max, S32) => (BinOp::Max, "red.max.s32"),
            (RedOp::Max, U64) => (BinOp::Max, "red.max.u64"),
            (RedOp::Max, S64) => (BinOp::Max, "red.max.s64"),
            (RedOp::And, B32) => (BinOp::And, "red.and.b32"),
            (RedOp::And, B64) => (BinOp::And, "red.and.b64"),
            (RedOp::Or, B32) => (BinOp::Or, "red.or.b32"),
            (RedOp::Or, B64) => (BinOp::Or, "red.or.b64"),
            (RedOp::Xor, B32) => (BinOp::Xor, "red.xor.b32"),
            (RedOp::Xor, B64) => (BinOp::Xor, "red.xor.b64"),
            _ => return None,
        };
        Some(Self { op, ty, name })
    }

    pub fn name(self) -> &'static str {
        self.name
    }

    pub fn operation(self) -> BinOp {
        self.op
    }

    pub fn ty(self) -> ScalarType {
        self.ty
    }

    pub fn element_type(self) -> ScalarType {
        self.ty.packed_lane().unwrap_or(self.ty)
    }
}
