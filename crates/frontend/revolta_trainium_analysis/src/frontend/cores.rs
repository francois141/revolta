//! The kernels the cores of one logical NeuronCore run, joined into one kernel. Cores share
//! the arguments and the `nl.shared_hbm` tensors, and only `nisa.core_barrier` orders one
//! core's instructions against another's.

use std::collections::{BTreeMap, BTreeSet, VecDeque};
use std::fmt;

use super::ast::{
    Barrier, CoreId, Dtype, HbmDecl, HbmSharing, Instruction, Kernel, LoopId, NoReorderId, Operand,
    Partitions, Reordering, Statement, TensorName, TileDecl,
};

/// Why the kernels of two cores do not make one kernel.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum CoreError {
    /// The cores reach different numbers of barriers, so one waits forever.
    BarrierCount([usize; 2]),
    /// The cores name different data at their `barrier`th barrier, or cores other than all.
    BarrierMismatch { barrier: usize },
    /// A `core_barrier` on a tensor other than an argument or a `nl.shared_hbm` one.
    PrivateBarrier(TensorName),
    /// The cores return different tensors.
    Returned,
}

impl fmt::Display for CoreError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::BarrierCount([first, other]) => write!(
                f,
                "one core reaches {first} `core_barrier`s and another {other}: one waits forever"
            ),
            Self::BarrierMismatch { barrier } => write!(
                f,
                "the cores do not synchronize on the same data and cores at `core_barrier` {barrier}"
            ),
            Self::PrivateBarrier(tensor) => write!(
                f,
                "`core_barrier` synchronizes on data in `nl.shared_hbm`, not on `{tensor}`"
            ),
            Self::Returned => write!(f, "the cores do not return the same shared tensors"),
        }
    }
}

impl std::error::Error for CoreError {}

/// The kernel whose statements are those of `kernels`, core by core between barriers: one
/// order the hardware allows. An instruction's origin names its core.
pub fn join_cores(kernels: Vec<Kernel>) -> Result<Kernel, CoreError> {
    let count = kernels.len();
    let mut shared = SharedTensors::default();
    let mut cores = Vec::new();
    for (core, kernel) in (0u32..).zip(kernels) {
        cores.push(Renaming::new(CoreId(core), &kernel, &mut shared).apply(kernel));
    }

    let mut cores = cores.into_iter();
    let first = cores.next().expect("a kernel runs on one core at least");
    let mut segments = Segments::of(first.body);
    for core in cores {
        if core.returned != first.returned {
            return Err(CoreError::Returned);
        }
        segments.join(Segments::of(core.body))?;
    }

    Ok(Kernel {
        body: segments.into_body(count, &shared, &first.params)?,
        ..first
    })
}

/// The `nl.shared_hbm` tensors declared so far. As in NKI, the cores' `n`th allocations of
/// one name, shape and dtype are one tensor.
#[derive(Default)]
struct SharedTensors {
    by_allocation: BTreeMap<(String, Vec<u64>, String, usize), TensorName>,
    names: BTreeSet<TensorName>,
}

/// One core's names, loops and tile addresses in the joined kernel.
struct Renaming {
    core: CoreId,
    tensors: BTreeMap<TensorName, TensorName>,
    /// The declarations another core made already.
    declared: BTreeSet<TensorName>,
}

/// Loop and `no_reorder` ids of distinct cores are this far apart.
const ID_STRIDE: u32 = 1 << 24;

impl Renaming {
    fn new(core: CoreId, kernel: &Kernel, shared: &mut SharedTensors) -> Self {
        let mut renaming = Self {
            core,
            tensors: BTreeMap::new(),
            declared: BTreeSet::new(),
        };
        for param in &kernel.params {
            let name = param.name.clone();
            renaming.tensors.insert(name.clone(), name);
        }

        let mut allocations = BTreeMap::new();
        for statement in &kernel.body {
            let (name, joined) = match statement {
                Statement::Instruction(_) | Statement::Barrier(_) => continue,
                Statement::Declare(tile) => (&tile.name, renaming.private(&tile.name)),
                Statement::DeclareHbm(tensor) => {
                    let joined = match &tensor.sharing {
                        HbmSharing::Private => renaming.private(&tensor.name),
                        HbmSharing::Shared { allocation } => {
                            renaming.shared(tensor, allocation, &mut allocations, shared)
                        }
                    };
                    (&tensor.name, joined)
                }
            };
            renaming.tensors.insert(name.clone(), joined);
        }
        renaming
    }

    /// Core 0 keeps its names, which its kernel has alone when it runs on one core.
    fn private(&self, name: &TensorName) -> TensorName {
        match self.core {
            CoreId(0) => name.clone(),
            CoreId(core) => TensorName(format!("core{core}:{name}")),
        }
    }

    fn shared(
        &mut self,
        tensor: &HbmDecl,
        allocation: &str,
        allocations: &mut BTreeMap<(String, Vec<u64>, String), usize>,
        shared: &mut SharedTensors,
    ) -> TensorName {
        let shape: Vec<u64> = tensor.shape.iter().map(|extent| extent.get()).collect();
        let key = (allocation.to_string(), shape, tensor.dtype.to_string());
        let sequence = allocations.entry(key.clone()).or_default();
        let (allocation, shape, dtype) = key;
        let key = (allocation, shape, dtype, *sequence);
        *sequence += 1;

        if let Some(name) = shared.by_allocation.get(&key) {
            self.declared.insert(name.clone());
            return name.clone();
        }
        let name = self.private(&tensor.name);
        shared.by_allocation.insert(key, name.clone());
        shared.names.insert(name.clone());
        name
    }

    fn apply(&self, kernel: Kernel) -> Kernel {
        let body = kernel
            .body
            .into_iter()
            .filter_map(|statement| self.statement(statement))
            .collect();
        let returned = kernel.returned.iter().map(|name| self.name(name)).collect();
        Kernel {
            body,
            returned,
            ..kernel
        }
    }

    fn name(&self, name: &TensorName) -> TensorName {
        self.tensors[name].clone()
    }

    fn statement(&self, statement: Statement) -> Option<Statement> {
        Some(match statement {
            Statement::Declare(tile) => {
                let address = tile.address.map(|mut address| {
                    address.partition += u64::from(self.core.0 * Partitions::MAX);
                    address
                });
                let renewed_by = tile
                    .renewed_by
                    .map(|loop_id| LoopId(loop_id.0 + self.core.0 * ID_STRIDE));
                Statement::Declare(TileDecl {
                    name: self.name(&tile.name),
                    dtype: self.dtype(tile.dtype),
                    address,
                    renewed_by,
                    ..tile
                })
            }
            Statement::DeclareHbm(tensor) => {
                let name = self.name(&tensor.name);
                if self.declared.contains(&name) {
                    return None;
                }
                Statement::DeclareHbm(HbmDecl {
                    name,
                    dtype: self.dtype(tensor.dtype),
                    ..tensor
                })
            }
            Statement::Instruction(instruction) => {
                Statement::Instruction(self.instruction(instruction))
            }
            Statement::Barrier(barrier) => Statement::Barrier(barrier),
        })
    }

    fn dtype(&self, dtype: Dtype) -> Dtype {
        match dtype {
            Dtype::Of(tensor) => Dtype::Of(self.name(&tensor)),
            Dtype::Named(_) => dtype,
        }
    }

    fn instruction(&self, mut instruction: Instruction) -> Instruction {
        let origin = &mut instruction.origin;
        let base = self.core.0 * ID_STRIDE;
        origin.core = self.core;
        for iteration in &mut origin.loops {
            iteration.loop_id = LoopId(iteration.loop_id.0 + base);
        }
        if let Reordering::Forbidden { block } = &mut origin.reordering {
            *block = NoReorderId(block.0 + base);
        }

        instruction.operands = instruction
            .operands
            .into_iter()
            .map(|(keyword, operand)| (keyword, self.operand(operand)))
            .collect();
        instruction
    }

    fn operand(&self, operand: Operand) -> Operand {
        match operand {
            Operand::Tensor(tensor) => Operand::Tensor(self.name(&tensor)),
            Operand::Region { tensor, dims } => Operand::Region {
                tensor: self.name(&tensor),
                dims,
            },
            Operand::Pattern {
                tensor,
                pattern,
                offset,
            } => Operand::Pattern {
                tensor: self.name(&tensor),
                pattern,
                offset,
            },
            Operand::Broadcast { tensor, shape } => Operand::Broadcast {
                tensor: self.name(&tensor),
                shape,
            },
            Operand::Indirect {
                tensor,
                index,
                count,
            } => Operand::Indirect {
                tensor: self.name(&tensor),
                index: self.name(&index),
                count,
            },
            Operand::Dynamic {
                tensor,
                pattern,
                offset,
                index,
                base,
                stride,
                extent,
            } => Operand::Dynamic {
                tensor: self.name(&tensor),
                pattern,
                offset,
                index: Box::new(self.operand(*index)),
                base,
                stride,
                extent,
            },
            Operand::Member(_)
            | Operand::Scalar(_)
            | Operand::Int(_)
            | Operand::Ints(_)
            | Operand::Pairs(_)
            | Operand::Bool(_)
            | Operand::None => operand,
        }
    }
}

/// A body cut at its barriers: `runs[i]` ends at `barriers[i]`, the last run at the end.
struct Segments {
    runs: Vec<Vec<Statement>>,
    barriers: VecDeque<Instruction>,
}

impl Segments {
    fn of(body: Vec<Statement>) -> Self {
        let mut segments = Self {
            runs: vec![Vec::new()],
            barriers: VecDeque::new(),
        };
        for statement in body {
            match statement {
                Statement::Instruction(instruction) if instruction.opcode == "core_barrier" => {
                    segments.barriers.push_back(instruction);
                    segments.runs.push(Vec::new());
                }
                statement => {
                    let run = segments.runs.last_mut().expect("one run at least");
                    run.push(statement);
                }
            }
        }
        segments
    }

    fn join(&mut self, other: Self) -> Result<(), CoreError> {
        if self.barriers.len() != other.barriers.len() {
            let counts = [self.barriers.len(), other.barriers.len()];
            return Err(CoreError::BarrierCount(counts));
        }

        for (barrier, (mine, theirs)) in self.barriers.iter().zip(&other.barriers).enumerate() {
            let agree = |keyword| mine.operands.get(keyword) == theirs.operands.get(keyword);
            if !agree("data") || !agree("cores") {
                return Err(CoreError::BarrierMismatch { barrier });
            }
        }

        for (run, theirs) in self.runs.iter_mut().zip(other.runs) {
            run.extend(theirs);
        }
        Ok(())
    }

    fn into_body(
        mut self,
        cores: usize,
        shared: &SharedTensors,
        params: &[super::ast::Param],
    ) -> Result<Vec<Statement>, CoreError> {
        let all: Vec<u64> = (0..cores as u64).collect();
        let mut body = Vec::new();
        for (barrier, run) in self.runs.into_iter().enumerate() {
            body.extend(run);
            let Some(mut instruction) = self.barriers.pop_front() else {
                continue;
            };

            let mut operand = |keyword| instruction.operands.remove(keyword);
            let (Some(Operand::Ints(named)), Some(data)) = (operand("cores"), operand("data"))
            else {
                return Err(CoreError::BarrierMismatch { barrier });
            };
            if named != all {
                return Err(CoreError::BarrierMismatch { barrier });
            }

            if let Some(tensor) = data.tensor()
                && !shared.names.contains(tensor)
                && !params.iter().any(|param| param.name == *tensor)
            {
                return Err(CoreError::PrivateBarrier(tensor.clone()));
            }
            body.push(Statement::Barrier(Barrier {
                data,
                origin: instruction.origin,
            }));
        }
        Ok(body)
    }
}
