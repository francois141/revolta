//! A resolved spec at concrete sizes: every dim given a value, every declared tensor a
//! concrete shape, every index tensor its integers. One spec serves many sizes.

use std::collections::{HashMap, HashSet};

use crate::core::{
    Definition, DimName, IndexExpr, Padding, ParamName, Requirement, Role, Spec, TensorName,
};
use crate::error::{Context, ErrorKind, SpecError};

/// A row-major shape, flattening a multi-dimensional index as a kernel's address
/// arithmetic does, so a spec's elements line up with the kernel's.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Shape(Vec<u64>);

impl Shape {
    pub fn new(extents: impl Into<Vec<u64>>) -> Self {
        Self(extents.into())
    }

    pub fn extents(&self) -> &[u64] {
        &self.0
    }

    pub fn rank(&self) -> usize {
        self.0.len()
    }

    pub fn size(&self) -> u64 {
        self.0.iter().product()
    }

    /// The flat offset of `index`, or `None` when it lies outside the shape.
    pub fn flatten(&self, index: &[i64]) -> Option<u64> {
        offset(&self.0, index)
    }

    /// Every multi-dimensional index, in ascending flat order.
    pub fn indices(&self) -> impl Iterator<Item = Vec<i64>> + '_ {
        (0..self.size()).map(move |mut flat| {
            let mut index = vec![0; self.rank()];
            for (slot, &extent) in index.iter_mut().zip(&self.0).rev() {
                *slot = (flat % extent) as i64;
                flat /= extent;
            }
            index
        })
    }
}

/// The row-major offset of `index` within `extents`, or `None` when it lies outside them.
pub(crate) fn offset(extents: &[u64], index: &[i64]) -> Option<u64> {
    debug_assert_eq!(index.len(), extents.len());
    let inside = index
        .iter()
        .zip(extents)
        .all(|(&i, &extent)| i >= 0 && (i as u64) < extent);

    inside.then(|| {
        index
            .iter()
            .zip(extents)
            .fold(0, |flat, (&i, &extent)| flat * extent + i as u64)
    })
}

/// A declared tensor at concrete sizes.
#[derive(Debug, Clone)]
pub struct ConcreteTensor {
    pub role: Role,
    pub shape: Shape,
}

impl ConcreteTensor {
    pub fn padding(&self) -> Padding {
        match self.role {
            Role::Input(padding) => padding,
            Role::Index | Role::Output => Padding::None,
        }
    }
}

/// Everything unfolding needs: a resolved spec with every size known.
#[derive(Debug, Clone)]
pub struct Instance {
    pub dims: HashMap<DimName, i64>,
    pub params: HashSet<ParamName>,
    pub tensors: HashMap<TensorName, ConcreteTensor>,
    pub indices: HashMap<TensorName, Vec<i64>>,
    pub definitions: HashMap<TensorName, Definition>,
    /// Each defined tensor's extents; an intermediate's axis no subscript bounds has none.
    pub defined_extents: HashMap<TensorName, Vec<Option<u64>>>,
    pub outputs: Vec<TensorName>,
}

impl Instance {
    /// The value of an integer expression over dims alone, as an extent is.
    pub fn size(&self, expr: &IndexExpr) -> Result<i64, SpecError> {
        size_of(expr, &self.dims)
    }
}

/// `spec` with each dim valued from `dims` and each index tensor's integers, row-major,
/// from `indices`.
pub fn instantiate(
    spec: &Spec,
    dims: &HashMap<String, u64>,
    indices: &HashMap<String, Vec<i64>>,
) -> Result<Instance, SpecError> {
    let dims = dim_values(spec, dims)?;
    let tensors = concrete_tensors(spec, &dims)?;
    let indices = index_values(spec, &tensors, indices)?;
    check_extents(spec, &dims)?;
    let defined_extents = defined_extents(spec, &dims)?;

    Ok(Instance {
        dims,
        params: spec.params.iter().cloned().collect(),
        tensors,
        indices,
        definitions: spec
            .definitions
            .iter()
            .map(|d| (d.tensor.clone(), d.clone()))
            .collect(),
        defined_extents,
        outputs: spec.outputs().cloned().collect(),
    })
}

/// Checks what resolving left for dims to decide, in the order the spec wrote it.
fn check_extents(spec: &Spec, dims: &HashMap<DimName, i64>) -> Result<(), SpecError> {
    for check in &spec.extent_checks {
        let at = |error: SpecError| SpecError::at(check.span, error.kind);
        match &check.requirement {
            Requirement::SameSize(left, right) => {
                let left = size_of(left, dims).map_err(at)?;
                let right = size_of(right, dims).map_err(at)?;
                if left != right {
                    return Err(at(ErrorKind::SizeMismatch { left, right }.into()));
                }
            }
            Requirement::NonNegative(extent) => {
                let size = size_of(extent, dims).map_err(at)?;
                if size < 0 {
                    return Err(at(ErrorKind::NegativeSize(size).into()));
                }
            }
            Requirement::WithinAxis { end, extent } => {
                let end = size_of(end, dims).map_err(at)?;
                let extent = size_of(extent, dims).map_err(at)?;
                if end > extent {
                    return Err(at(ErrorKind::SliceBeyondAxis { end, extent }.into()));
                }
            }
        }
    }
    Ok(())
}

fn dim_values(
    spec: &Spec,
    given: &HashMap<String, u64>,
) -> Result<HashMap<DimName, i64>, SpecError> {
    spec.dims
        .iter()
        .map(|dim| match given.get(&dim.0) {
            Some(&value) => {
                match i64::try_from(value) {
                    Ok(value) => Ok((dim.clone(), value)),
                    Err(_) => Err(SpecError::from(ErrorKind::IntegerOverflow)
                        .within(Context::Dim(dim.clone()))),
                }
            }
            None => Err(ErrorKind::MissingDimValue(dim.clone()).into()),
        })
        .collect()
}

fn defined_extents(
    spec: &Spec,
    dims: &HashMap<DimName, i64>,
) -> Result<HashMap<TensorName, Vec<Option<u64>>>, SpecError> {
    let mut extents = HashMap::new();
    for definition in &spec.definitions {
        let within = |e: SpecError| e.within(Context::Shape(definition.tensor.clone()));
        let mut concrete = Vec::with_capacity(definition.shape.len());
        for extent in &definition.shape {
            concrete.push(match extent {
                Some(extent) => {
                    let extent = size_of(extent, dims).map_err(within)?;
                    Some(non_negative(&definition.tensor, extent)?)
                }
                None => None,
            });
        }
        extents.insert(definition.tensor.clone(), concrete);
    }
    Ok(extents)
}

fn non_negative(tensor: &TensorName, extent: i64) -> Result<u64, SpecError> {
    match u64::try_from(extent) {
        Ok(extent) => Ok(extent),
        Err(_) => {
            let tensor = tensor.clone();
            Err(ErrorKind::NegativeExtent { tensor, extent }.into())
        }
    }
}

fn concrete_tensors(
    spec: &Spec,
    dims: &HashMap<DimName, i64>,
) -> Result<HashMap<TensorName, ConcreteTensor>, SpecError> {
    let mut tensors = HashMap::new();
    for decl in &spec.tensors {
        let within = |e: SpecError| e.within(Context::Shape(decl.name.clone()));
        let mut extents = Vec::with_capacity(decl.shape.len());
        for extent in &decl.shape {
            let extent = size_of(extent, dims).map_err(within)?;
            extents.push(non_negative(&decl.name, extent)?);
        }
        let size = extents
            .iter()
            .try_fold(1u64, |size, &extent| size.checked_mul(extent));
        if size.is_none_or(|size| size > i64::MAX as u64) {
            return Err(within(ErrorKind::IntegerOverflow.into()));
        }

        let shape = Shape::new(extents);
        tensors.insert(
            decl.name.clone(),
            ConcreteTensor {
                role: decl.role,
                shape,
            },
        );
    }
    Ok(tensors)
}

/// Each index tensor's integers, checked in declaration order; a name that is not an
/// index tensor is reported first, the least such name.
fn index_values(
    spec: &Spec,
    tensors: &HashMap<TensorName, ConcreteTensor>,
    given: &HashMap<String, Vec<i64>>,
) -> Result<HashMap<TensorName, Vec<i64>>, SpecError> {
    let unknown = given.keys().filter(|name| {
        let tensor = tensors.get(&TensorName(name.to_string()));
        !matches!(tensor, Some(t) if t.role == Role::Index)
    });
    if let Some(name) = unknown.min() {
        return Err(ErrorKind::NotAnIndexTensor(name.clone()).into());
    }

    let mut values = HashMap::new();
    for decl in spec.tensors.iter().filter(|decl| decl.role == Role::Index) {
        let (name, tensor) = (&decl.name, &tensors[&decl.name]);
        let Some(integers) = given.get(&name.0) else {
            return Err(ErrorKind::MissingIndices(name.clone()).into());
        };

        let expected = tensor.shape.size();
        if integers.len() as u64 != expected {
            let (tensor, found) = (name.clone(), integers.len());
            return Err(ErrorKind::IndicesLength {
                tensor,
                expected,
                found,
            }
            .into());
        }
        values.insert(name.clone(), integers.clone());
    }
    Ok(values)
}

fn size_of(expr: &IndexExpr, dims: &HashMap<DimName, i64>) -> Result<i64, SpecError> {
    match expr {
        IndexExpr::Int(value) => Ok(*value),
        IndexExpr::Dim(dim) => Ok(dims[dim]),
        IndexExpr::Binary(op, left, right) => {
            let (left, right) = (size_of(left, dims)?, size_of(right, dims)?);
            Ok(op.apply(left, right)?)
        }
        IndexExpr::Var(_) | IndexExpr::Read { .. } => {
            unreachable!("resolve builds extents from dims and integers alone")
        }
    }
}
