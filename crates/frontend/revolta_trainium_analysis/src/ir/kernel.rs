//! A lowered kernel: its parameters, tensors, instructions and returned tensor. `Display`
//! renders it the way the fixtures' expected `.ir` files hold it.

use std::collections::BTreeSet;
use std::fmt;

use id_collections::IdVec;

use super::{
    Accumulation, ArithOp, Copied, CopySource, CoreId, Descriptors, DynamicRows, ElementOp,
    Initial, InstrId, Layout, LoweredInstr, MatmulPass, Mover, Order, Origin, Reduction, RowBase,
    ScalarOperand, ScalarStep, Selection, Sign, Tensor, TensorId, TensorRegion,
};

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LoweredKernel {
    pub name: String,
    /// The arguments in order, each an HBM tensor.
    pub params: Vec<TensorId>,
    pub tensors: IdVec<TensorId, Tensor>,
    pub instructions: IdVec<InstrId, LoweredInstr>,
    /// Where each instruction was emitted, by the same ids as `instructions`.
    pub origins: IdVec<InstrId, Origin>,
    /// The HBM tensors it allocates and returns, in order, each once.
    pub returned: Vec<TensorId>,
}

impl LoweredKernel {
    /// The cores its instructions run on.
    pub fn cores(&self) -> BTreeSet<CoreId> {
        self.origins.values().map(|origin| origin.core).collect()
    }
}

impl fmt::Display for LoweredKernel {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let name = |tensor: TensorId| self.tensors[tensor].name.as_str();
        let region = |region: &TensorRegion| match &region.layout {
            Layout::Rectangle { start, selections } => {
                let whole = start.0.iter().all(|&start| start == 0)
                    && region.shape == self.tensors[region.tensor].shape
                    && selections.iter().all(|&s| s == Selection::Slice);
                if whole {
                    return name(region.tensor).to_string();
                }
                let dims: Vec<String> = start
                    .0
                    .iter()
                    .zip(&region.shape.0)
                    .zip(selections)
                    .map(|((start, extent), selection)| match selection {
                        Selection::Index => start.to_string(),
                        Selection::Slice => format!("{start}:{}", start + extent),
                    })
                    .collect();
                format!("{}[{}]", name(region.tensor), dims.join(", "))
            }
            Layout::Pattern { offset, steps, .. } => {
                let pairs: Vec<String> = steps
                    .iter()
                    .zip(&region.shape.0)
                    .map(|(step, count)| format!("[{step}, {count}]"))
                    .collect();
                let pattern = pairs.join(", ");
                format!("{}.ap([{pattern}], offset={offset})", name(region.tensor))
            }
        };
        let dynamic = |rows: &DynamicRows| {
            let base = match rows.base {
                RowBase::PerPartition => "vector_offset",
                RowBase::Shared => "scalar_offset",
            };
            format!(
                "{}.ap({:?}, offset={}, {base}={} * {})",
                name(rows.tensor.tensor),
                rows.pattern,
                rows.offset,
                region(&rows.index),
                rows.stride,
            )
        };
        let scalar = |operand: &ScalarOperand| match operand {
            ScalarOperand::Constant(value) => value.to_string(),
            ScalarOperand::Broadcast(tile) => region(tile),
        };

        // `dst = expr`, or `dst, res = expr reduce op` with a reduction.
        let reduced = |dst: String, expr: String, reduce: Option<&Reduction>| match reduce {
            Some(Reduction { op, res }) => {
                format!("{dst}, {} = {expr} reduce {}", region(res), op.name())
            }
            None => format!("{dst} = {expr}"),
        };

        let params: Vec<&str> = self.params.iter().map(|&param| name(param)).collect();
        write!(f, "kernel {}({})", self.name, params.join(", "))?;
        if self.returned.is_empty() {
            writeln!(f)?;
        } else {
            let returned: Vec<&str> = self.returned.iter().map(|&tensor| name(tensor)).collect();
            writeln!(f, " -> {}", returned.join(", "))?;
        }

        for tensor in self.tensors.values() {
            let memory = tensor.memory.name();
            write!(f, "  {}: {memory}{}", tensor.name, tensor.shape)?;
            if let Initial::Integers(contents) = &tensor.initial {
                let contents: Vec<String> = contents.iter().map(u64::to_string).collect();
                write!(f, " = [{}]", contents.join(", "))?;
            }
            match tensor.address {
                Some(address) => writeln!(
                    f,
                    " at ({}, {}), {} bytes each",
                    address.partition, address.offset, address.element_bytes
                )?,
                None => writeln!(f)?,
            }
        }

        for (instr, instruction) in self.instructions.iter() {
            match instruction {
                LoweredInstr::Mov { dst, src, mover } => {
                    let op = match mover {
                        Mover::Dma(Descriptors::CompilerChosen) => "dma",
                        Mover::Dma(Descriptors::OutOfBand) => "dma[dge_mode=none]",
                        Mover::Dma(Descriptors::Hardware) => "dma[dge_mode=hwdge]",
                        Mover::Dma(Descriptors::Software) => "dma[dge_mode=swdge]",
                        Mover::Engine => "mov",
                    };
                    write!(f, "  {} = {op}({})", region(dst), region(src))?
                }
                LoweredInstr::Arith { op, dst, lhs, rhs } => write!(
                    f,
                    "  {} = {}({}, {})",
                    region(dst),
                    op.name(),
                    region(lhs),
                    region(rhs)
                )?,
                LoweredInstr::Activation {
                    func,
                    dst,
                    data,
                    scale,
                    bias,
                    reduce,
                } => {
                    let mut data = region(data);
                    if let Some(scale) = scale {
                        data = format!("multiply({data}, {})", scalar(scale));
                    }
                    if let Some(bias) = bias {
                        data = format!("add({data}, {})", scalar(bias));
                    }
                    let expr = format!("{}({data})", func.name());
                    write!(f, "  {}", reduced(region(dst), expr, reduce.as_ref()))?
                }
                LoweredInstr::NonzeroWithCount {
                    dst,
                    src,
                    index_offset,
                    padding,
                } => write!(
                    f,
                    "  {} = nonzero_with_count({}, index_offset={index_offset}, padding_val={padding})",
                    region(dst),
                    region(src)
                )?,
                LoweredInstr::Iota {
                    dst,
                    pattern,
                    offset,
                    channel_multiplier,
                } => {
                    let pattern: Vec<String> = pattern
                        .iter()
                        .map(|(step, count)| format!("[{step}, {count}]"))
                        .collect();
                    write!(
                        f,
                        "  {} = iota([{}], offset={offset}, channel_multiplier={channel_multiplier})",
                        region(dst),
                        pattern.join(", ")
                    )?
                }
                LoweredInstr::RangeSelect {
                    dst,
                    on_true,
                    bounds,
                    comparisons,
                    range_start,
                    on_false,
                    reduce,
                } => {
                    let expr = format!(
                        "range_select({}, {}({}), {}({}), start={range_start}, else={on_false})",
                        region(on_true),
                        comparisons[0].name(),
                        region(&bounds[0]),
                        comparisons[1].name(),
                        region(&bounds[1]),
                    );
                    write!(f, "  {}", reduced(region(dst), expr, reduce.as_ref()))?
                }
                LoweredInstr::Gather { dst, data, index } => write!(
                    f,
                    "  {} = gather({}, {})",
                    region(dst),
                    region(data),
                    region(index)
                )?,
                LoweredInstr::DmaGather { dst, rows } => {
                    write!(f, "  {} = dma {}", region(dst), dynamic(rows))?
                }
                LoweredInstr::DmaScatter { rows, src } => {
                    write!(f, "  {} = dma {}", dynamic(rows), region(src))?
                }
                LoweredInstr::Memset { dst, value } => {
                    write!(f, "  {} = memset({value})", region(dst))?
                }
                LoweredInstr::Identity { dst } => write!(f, "  {} = identity", region(dst))?,
                LoweredInstr::RegisterLoad { src, value } => {
                    write!(f, "  register = {} (traced as {value})", region(src))?
                }
                LoweredInstr::Reduce {
                    op,
                    dst,
                    data,
                    sign,
                } => {
                    let reduce = format!("reduce {}({})", op.name(), region(data));
                    match sign {
                        Sign::Kept => write!(f, "  {} = {reduce}", region(dst))?,
                        Sign::Negated => write!(f, "  {} = neg({reduce})", region(dst))?,
                    }
                }
                LoweredInstr::TensorScalar {
                    dst,
                    data,
                    first,
                    second,
                    reduce,
                } => {
                    let applied = |step: &ScalarStep, acc: String| {
                        let operand = scalar(&step.operand);
                        let [left, right] = match step.order {
                            Order::Given => [acc, operand],
                            Order::Reversed => [operand, acc],
                        };
                        format!("{}({left}, {right})", step.op.name())
                    };
                    let mut expr = applied(first, region(data));
                    if let Some(step) = second {
                        expr = applied(step, expr);
                    }
                    write!(f, "  {}", reduced(region(dst), expr, reduce.as_ref()))?
                }
                LoweredInstr::ScalarTensorTensor {
                    dst,
                    data,
                    op0,
                    operand0,
                    op1,
                    operand1,
                    reduce,
                } => {
                    let applied = |(op, order): (ElementOp, Order), first: String, second| {
                        let [left, right] = match order {
                            Order::Given => [first, second],
                            Order::Reversed => [second, first],
                        };
                        format!("{}({left}, {right})", op.name())
                    };
                    let step = applied(*op0, region(data), scalar(operand0));
                    let expr = applied(*op1, step, region(operand1));
                    write!(f, "  {}", reduced(region(dst), expr, reduce.as_ref()))?
                }
                LoweredInstr::PartitionReduce { op, dst, data } => write!(
                    f,
                    "  {} = reduce partitions {}({})",
                    region(dst),
                    op.name(),
                    region(data)
                )?,
                LoweredInstr::Cumulative {
                    dst,
                    src,
                    op0,
                    imm0,
                    op1,
                    initial,
                } => {
                    let start = match initial {
                        Some(initial) => format!("acc = {}; ", scalar(initial)),
                        None => String::new(),
                    };
                    write!(
                        f,
                        "  {} = cumulative({start}acc = {}({}({}, {imm0}), acc))",
                        region(dst),
                        op1.name(),
                        op0.name(),
                        region(src),
                    )?
                }
                LoweredInstr::Scan {
                    dst,
                    data0,
                    data1,
                    initial,
                    op0,
                    op1,
                } => {
                    let applied = |(op, order): (ArithOp, Order), first: String, second| {
                        let [left, right] = match order {
                            Order::Given => [first, second],
                            Order::Reversed => [second, first],
                        };
                        format!("{}({left}, {right})", op.name())
                    };
                    let step = applied(*op0, region(data0), "acc".to_string());
                    let step = applied(*op1, step, region(data1));
                    write!(
                        f,
                        "  {} = scan(acc = {}; acc = {step})",
                        region(dst),
                        scalar(initial)
                    )?
                }
                LoweredInstr::Matmul {
                    dst,
                    stationary,
                    moving,
                    accumulation,
                    pass,
                    zero_one,
                } => {
                    let accumulate = match accumulation {
                        Accumulation::FirstOverwrites => "",
                        Accumulation::Overwrite => ", accumulate=False",
                        Accumulation::Accumulate => ", accumulate=True",
                    };
                    let transpose = match pass {
                        MatmulPass::Multiply => "",
                        MatmulPass::Transpose => ", is_transpose=True",
                    };
                    let zero_one: String = zero_one
                        .iter()
                        .map(|operand| format!(", zero_one={}", region(operand)))
                        .collect();
                    write!(
                        f,
                        "  {} = matmul({}, {}{accumulate}{transpose}{zero_one})",
                        region(dst),
                        region(stationary),
                        region(moving)
                    )?
                }
                LoweredInstr::SelectReduce {
                    dst,
                    predicate,
                    on_true,
                    on_false,
                    selected_where,
                    reduce,
                } => {
                    let reverse = match selected_where {
                        Copied::Nonzero => "",
                        Copied::Zero => ", reverse_pred",
                    };
                    let expr = format!(
                        "select({}, {}, {}{reverse})",
                        region(predicate),
                        region(on_true),
                        scalar(on_false),
                    );
                    write!(f, "  {}", reduced(region(dst), expr, reduce.as_ref()))?
                }
                LoweredInstr::CopyPredicated {
                    dst,
                    src,
                    predicate,
                    copied_where,
                } => {
                    let reverse = match copied_where {
                        Copied::Nonzero => "",
                        Copied::Zero => ", reverse_pred",
                    };
                    let src = match src {
                        CopySource::Tile(src) => region(src),
                        CopySource::Constant(value) => value.to_string(),
                    };
                    write!(
                        f,
                        "  {} = copy_predicated({src}, {}{reverse})",
                        region(dst),
                        region(predicate)
                    )?
                }
                LoweredInstr::Shuffle { dst, src, mask } => {
                    let mask: Vec<String> = mask
                        .iter()
                        .map(|entry| entry.map_or("_".to_string(), |from| from.to_string()))
                        .collect();
                    write!(
                        f,
                        "  {} = shuffle({}, [{}])",
                        region(dst),
                        region(src),
                        mask.join(", ")
                    )?
                }
                LoweredInstr::DmaSum { dst, srcs } => write!(
                    f,
                    "  {} = dma add({}, {})",
                    region(dst),
                    region(&srcs[0]),
                    region(&srcs[1])
                )?,
                LoweredInstr::CoreBarrier { data } => {
                    write!(f, "  core_barrier({})", region(data))?
                }
                LoweredInstr::Transpose {
                    dst, data, mover, ..
                } => {
                    let op = match mover {
                        Mover::Dma(Descriptors::CompilerChosen) => "dma_transpose",
                        Mover::Dma(Descriptors::OutOfBand) => "dma_transpose[dge_mode=none]",
                        Mover::Dma(Descriptors::Hardware) => "dma_transpose[dge_mode=hwdge]",
                        Mover::Dma(Descriptors::Software) => "dma_transpose[dge_mode=swdge]",
                        Mover::Engine => "transpose",
                    };
                    write!(f, "  {} = {op}({})", region(dst), region(data))?
                }
            }
            writeln!(f, "{}", self.origins[instr])?;
        }
        Ok(())
    }
}
