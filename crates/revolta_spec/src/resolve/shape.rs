//! Symbolic extents: integer expressions over dims, compared as polynomials so that
//! `M + N` and `N + M` are the same size.

use std::collections::BTreeMap;
use std::fmt;

use crate::core::{IndexExpr, IndexOp};

/// One axis's size, as written and in normal form.
#[derive(Debug, Clone)]
pub(crate) struct Extent {
    expr: IndexExpr,
    normal: Polynomial,
}

impl Extent {
    /// `expr`'s extent, when it is built from dims and integers alone.
    pub(crate) fn new(expr: IndexExpr) -> Option<Self> {
        let normal = Polynomial::of(&expr)?;
        Some(Self { expr, normal })
    }

    pub(crate) fn int(value: i64) -> Self {
        Self::new(IndexExpr::Int(value)).expect("an integer is an extent")
    }

    pub(crate) fn expr(&self) -> &IndexExpr {
        &self.expr
    }

    pub(crate) fn binary(op: IndexOp, left: &Self, right: &Self) -> Self {
        let expr = IndexExpr::binary(op, left.expr.clone(), right.expr.clone());
        Self::new(expr).expect("extents combine into an extent")
    }

    pub(crate) fn product<'a>(extents: impl IntoIterator<Item = &'a Self>) -> Self {
        extents
            .into_iter()
            .fold(Self::int(1), |acc, extent| match acc.normal.constant() {
                Some(1) => extent.clone(),
                _ => Self::binary(IndexOp::Mul, &acc, extent),
            })
    }
}

impl PartialEq for Extent {
    fn eq(&self, other: &Self) -> bool {
        self.normal == other.normal
    }
}

impl fmt::Display for Extent {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}", self.expr)
    }
}

/// A shape's rendering in errors, as `[M, N]`.
pub(crate) fn render(shape: &[Extent]) -> String {
    let extents: Vec<String> = shape.iter().map(Extent::to_string).collect();
    format!("[{}]", extents.join(", "))
}

/// The shape of `a op b` for an elementwise `op`: the longer shape, when the shorter one
/// equals its trailing axes. Axes of size 1 are never stretched.
pub(crate) fn broadcast(a: &[Extent], b: &[Extent]) -> Option<Vec<Extent>> {
    let (long, short) = if a.len() >= b.len() { (a, b) } else { (b, a) };
    let trailing = &long[long.len() - short.len()..];
    (trailing == short).then(|| long.to_vec())
}

/// A factor that no polynomial rule simplifies: a dim, or a floor division or remainder
/// kept whole.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord)]
enum Atom {
    Dim(String),
    Opaque(IndexOp, Polynomial, Polynomial),
}

/// A sum of integer multiples of products of atoms.
#[derive(Debug, Clone, Default, PartialEq, Eq, PartialOrd, Ord)]
struct Polynomial(BTreeMap<Vec<Atom>, i64>);

impl Polynomial {
    fn of(expr: &IndexExpr) -> Option<Self> {
        match expr {
            IndexExpr::Int(value) => Some(Self::term(Vec::new(), *value)),
            IndexExpr::Dim(dim) => Some(Self::term(vec![Atom::Dim(dim.0.clone())], 1)),
            IndexExpr::Var(_) | IndexExpr::Read { .. } => None,
            IndexExpr::Binary(op, left, right) => {
                let (left, right) = (Self::of(left)?, Self::of(right)?);
                Some(match op {
                    IndexOp::Add => left.plus(&right, 1),
                    IndexOp::Sub => left.plus(&right, -1),
                    IndexOp::Mul => left.times(&right),
                    IndexOp::FloorDiv | IndexOp::Mod => match (left.constant(), right.constant()) {
                        (Some(a), Some(b)) if b != 0 => Self::term(Vec::new(), op.apply(a, b)?),
                        _ => Self::term(vec![Atom::Opaque(*op, left, right)], 1),
                    },
                })
            }
        }
    }

    fn term(atoms: Vec<Atom>, coefficient: i64) -> Self {
        let mut terms = BTreeMap::new();
        if coefficient != 0 {
            terms.insert(atoms, coefficient);
        }
        Self(terms)
    }

    fn constant(&self) -> Option<i64> {
        match self.0.len() {
            0 => Some(0),
            1 => self.0.get(&Vec::new()).copied(),
            _ => None,
        }
    }

    fn plus(&self, other: &Self, sign: i64) -> Self {
        let mut terms = self.0.clone();
        for (atoms, coefficient) in &other.0 {
            *terms.entry(atoms.clone()).or_insert(0) += sign * coefficient;
        }
        terms.retain(|_, coefficient| *coefficient != 0);
        Self(terms)
    }

    fn times(&self, other: &Self) -> Self {
        let mut product = Self::default();
        for (a, x) in &self.0 {
            for (b, y) in &other.0 {
                let mut atoms: Vec<Atom> = a.iter().chain(b).cloned().collect();
                atoms.sort();
                product = product.plus(&Self::term(atoms, x * y), 1);
            }
        }
        product
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::core::DimName;

    fn dim(name: &str) -> IndexExpr {
        IndexExpr::Dim(DimName(name.to_string()))
    }

    fn extent(expr: IndexExpr) -> Extent {
        Extent::new(expr).unwrap()
    }

    #[test]
    fn sums_and_products_compare_up_to_reordering() {
        let m_plus_n = extent(dim("M") + dim("N"));
        let n_plus_m = extent(dim("N") + dim("M"));
        assert_eq!(m_plus_n, n_plus_m);

        let twice = extent(IndexExpr::Int(2) * dim("M"));
        let sum = extent(dim("M") + dim("M"));
        assert_eq!(twice, sum);
        assert_ne!(twice, extent(dim("M")));
    }

    #[test]
    fn floor_division_is_kept_whole() {
        let quotient = IndexExpr::binary(IndexOp::FloorDiv, dim("H"), dim("S"));
        let back = extent(quotient.clone() * dim("S"));
        assert_ne!(back, extent(dim("H")));
        assert_eq!(extent(quotient.clone()), extent(quotient));
    }

    #[test]
    fn broadcasting_matches_trailing_axes_only() {
        let (m, n) = (extent(dim("M")), extent(dim("N")));
        assert!(broadcast(&[m.clone(), n.clone()], std::slice::from_ref(&n)).is_some());
        assert!(broadcast(&[m.clone(), n.clone()], std::slice::from_ref(&m)).is_none());
        assert!(broadcast(std::slice::from_ref(&m), &[]).is_some());
    }
}
