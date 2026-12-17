//! A resolved spec at concrete sizes: every dim given a value, every declared tensor a
//! concrete shape, every index tensor its integers. One spec serves many sizes.

use std::collections::{HashMap, HashSet};

use crate::core::{Definition, DimName, IndexExpr, Padding, ParamName, Role, Spec, TensorName};
use crate::error::{ErrorKind, SpecError};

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
    let indices = index_values(&tensors, indices)?;

    for check in &spec.size_checks {
        let (left, right) = (size_of(&check.left, &dims)?, size_of(&check.right, &dims)?);
        if left != right {
            return Err(SpecError::at(
                check.span,
                ErrorKind::SizeMismatch { left, right },
            ));
        }
    }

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
        outputs: spec.outputs().cloned().collect(),
    })
}

fn dim_values(
    spec: &Spec,
    given: &HashMap<String, u64>,
) -> Result<HashMap<DimName, i64>, SpecError> {
    spec.dims
        .iter()
        .map(|dim| match given.get(&dim.0) {
            Some(&value) => Ok((dim.clone(), value as i64)),
            None => Err(ErrorKind::MissingDimValue(dim.clone()).into()),
        })
        .collect()
}

fn concrete_tensors(
    spec: &Spec,
    dims: &HashMap<DimName, i64>,
) -> Result<HashMap<TensorName, ConcreteTensor>, SpecError> {
    let mut tensors = HashMap::new();
    for decl in &spec.tensors {
        let mut extents = Vec::with_capacity(decl.shape.len());
        for extent in &decl.shape {
            let extent = size_of(extent, dims)?;
            if extent < 0 {
                let tensor = decl.name.clone();
                return Err(ErrorKind::NegativeExtent { tensor, extent }.into());
            }
            extents.push(extent as u64);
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

fn index_values(
    tensors: &HashMap<TensorName, ConcreteTensor>,
    given: &HashMap<String, Vec<i64>>,
) -> Result<HashMap<TensorName, Vec<i64>>, SpecError> {
    if let Some(name) = given.keys().find(|name| {
        let tensor = tensors.get(&TensorName(name.to_string()));
        !matches!(tensor, Some(t) if t.role == Role::Index)
    }) {
        return Err(ErrorKind::NotAnIndexTensor(name.clone()).into());
    }

    let mut values = HashMap::new();
    for (name, tensor) in tensors.iter().filter(|(_, t)| t.role == Role::Index) {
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
            op.apply(left, right)
                .ok_or_else(|| ErrorKind::DivisionByZero.into())
        }
        IndexExpr::Var(_) | IndexExpr::Read { .. } => {
            unreachable!("resolve builds extents from dims and integers alone")
        }
    }
}
