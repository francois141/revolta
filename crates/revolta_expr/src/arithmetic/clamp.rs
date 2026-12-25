//! An instruction's output clamp, exact over the reals: `.relu` is `max(x, 0)` and `.sat` is
//! `min(max(x, 0), 1)` (the ISAs' NaN flushing is out of the model). One form, so a reading
//! of a saturated value (libdevice's `expf`) matches what every frontend builds.

use crate::symbolic_full::{ExprArena, ExprId, ExprNode, Real, Type};

/// `max(x, 0)`.
pub fn relu(arena: &mut ExprArena, ty: Type, x: ExprId) -> ExprId {
    let zero = arena.real(Real::zero());
    arena.max(ty, x, zero)
}

/// `min(max(x, 0), 1)`.
pub fn saturate(arena: &mut ExprArena, ty: Type, x: ExprId) -> ExprId {
    let floored = relu(arena, ty, x);
    let one = arena.real(Real::one());
    arena.min(ty, floored, one)
}

/// Whether `e` is `min(max(x, 0), 1)`, a saturated value.
pub fn is_saturated(arena: &ExprArena, e: ExprId) -> bool {
    let is = |e: ExprId, c: f64| arena.as_f64(e) == Some(c);
    let ExprNode::Min(p, q) = *arena.node(e) else {
        return false;
    };
    let low = match (is(p, 1.0), is(q, 1.0)) {
        (true, _) => q,
        (_, true) => p,
        _ => return false,
    };
    matches!(*arena.node(low), ExprNode::Max(a, b) if is(a, 0.0) || is(b, 0.0))
}

/// `x` clamped to `[-limit, limit]`; `x` itself when its own clamps already keep it there.
pub fn within(arena: &mut ExprArena, ty: Type, x: ExprId, limit: f64) -> ExprId {
    if lower_bound(arena, x) >= -limit && upper_bound(arena, x) <= limit {
        return x;
    }

    let [low, high] =
        [-limit, limit].map(|bound| arena.real(Real::from_f64(bound).expect("a finite limit")));
    let raised = arena.max(ty, x, low);
    arena.min(ty, raised, high)
}

fn lower_bound(arena: &ExprArena, e: ExprId) -> f64 {
    match *arena.value_node(e) {
        ExprNode::Max(a, b) => lower_bound(arena, a).max(lower_bound(arena, b)),
        ExprNode::Min(a, b) => lower_bound(arena, a).min(lower_bound(arena, b)),
        _ => arena.as_f64(e).unwrap_or(f64::NEG_INFINITY),
    }
}

fn upper_bound(arena: &ExprArena, e: ExprId) -> f64 {
    match *arena.value_node(e) {
        ExprNode::Max(a, b) => upper_bound(arena, a).max(upper_bound(arena, b)),
        ExprNode::Min(a, b) => upper_bound(arena, a).min(upper_bound(arena, b)),
        _ => arena.as_f64(e).unwrap_or(f64::INFINITY),
    }
}
