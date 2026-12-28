//! Symbolic extents: integer expressions over dims, compared as polynomials so that
//! `M + N` and `N + M` are the same size.

use std::collections::BTreeMap;
use std::fmt;

use revolta_common::span::Span;

use crate::core::{IndexExpr, IndexOp};
use crate::error::{ErrorKind, SpecError};
use crate::limits::MAX_EXTENT_TERMS;

/// One axis's size, as written and in normal form.
#[derive(Debug, Clone)]
pub(super) struct Extent {
    expr: IndexExpr,
    normal: Polynomial,
}

impl Extent {
    /// `expr`'s extent, when it is built from dims and integers alone.
    pub(super) fn new(expr: IndexExpr) -> Option<Self> {
        let normal = Polynomial::of(&expr)?;
        Some(Self { expr, normal })
    }

    pub(super) fn int(value: i64) -> Self {
        Self::new(IndexExpr::Int(value)).expect("an integer is an extent")
    }

    pub(super) fn expr(&self) -> &IndexExpr {
        &self.expr
    }

    /// The extent's value, when it involves no dim.
    pub(super) fn constant(&self) -> Option<i64> {
        self.normal.constant()
    }

    pub(super) fn binary(op: IndexOp, left: &Self, right: &Self) -> Self {
        let expr = IndexExpr::binary(op, left.expr.clone(), right.expr.clone());
        Self::new(expr).expect("extents combine into an extent")
    }

    pub(super) fn product<'a>(extents: impl IntoIterator<Item = &'a Self>) -> Self {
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

/// The error of two shapes that an operation needs to match.
pub(super) fn mismatch(left: &[Extent], right: &[Extent], span: Span) -> SpecError {
    let (left, right) = (render(left), render(right));
    SpecError::at(span, ErrorKind::ShapeMismatch { left, right })
}

/// A shape's rendering in errors, as `[M, N]`.
fn render(shape: &[Extent]) -> String {
    let extents: Vec<String> = shape.iter().map(Extent::to_string).collect();
    format!("[{}]", extents.join(", "))
}

/// The shape of `a op b` for an elementwise `op`: the longer shape, when the shorter one
/// equals its trailing axes. Axes of size 1 are never stretched.
pub(super) fn broadcast(a: &[Extent], b: &[Extent]) -> Option<Vec<Extent>> {
    let (long, short) = if a.len() >= b.len() { (a, b) } else { (b, a) };
    let trailing = &long[long.len() - short.len()..];
    (trailing == short).then(|| long.to_vec())
}

/// Whether two shapes agree on every axis but `axis`.
pub(super) fn same_except_along(axis: usize, a: &[Extent], b: &[Extent]) -> bool {
    a.len() == b.len() && (0..a.len()).all(|other| other == axis || a[other] == b[other])
}

/// A factor that no polynomial rule simplifies: a dim, a floor division or remainder
/// kept whole, or an expression too large to expand or whose coefficients overflow,
/// kept as written so that it equals only itself.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord)]
enum Atom {
    Dim(String),
    Opaque(IndexOp, Polynomial, Polynomial),
    Whole(String),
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
                let expanded = match op {
                    IndexOp::Add => left.plus(&right, 1),
                    IndexOp::Sub => left.plus(&right, -1),
                    IndexOp::Mul => left.times(&right),
                    IndexOp::FloorDiv | IndexOp::Mod | IndexOp::Max => {
                        match (left.constant(), right.constant()) {
                            (Some(a), Some(b)) => {
                                op.apply(a, b).ok().map(|v| Self::term(Vec::new(), v))
                            }
                            _ => Some(Self::term(vec![Atom::Opaque(*op, left, right)], 1)),
                        }
                    }
                };
                let whole = || Self::term(vec![Atom::Whole(expr.to_string())], 1);
                Some(expanded.unwrap_or_else(whole))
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

    /// `self + sign * other`, or `None` when a coefficient overflows or the sum has too
    /// many terms.
    fn plus(&self, other: &Self, sign: i64) -> Option<Self> {
        let mut terms = self.0.clone();
        for (atoms, coefficient) in &other.0 {
            let sum = terms.entry(atoms.clone()).or_insert(0);
            *sum = sum.checked_add(sign.checked_mul(*coefficient)?)?;
        }
        terms.retain(|_, coefficient| *coefficient != 0);
        (terms.len() <= MAX_EXTENT_TERMS).then_some(Self(terms))
    }

    fn times(&self, other: &Self) -> Option<Self> {
        if self.0.len() * other.0.len() > MAX_EXTENT_TERMS {
            return None;
        }
        let mut product = Self::default();
        for (a, x) in &self.0 {
            for (b, y) in &other.0 {
                let mut atoms: Vec<Atom> = a.iter().chain(b).cloned().collect();
                atoms.sort();
                product = product.plus(&Self::term(atoms, x.checked_mul(*y)?), 1)?;
            }
        }
        Some(product)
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
