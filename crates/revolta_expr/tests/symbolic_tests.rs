use revolta_expr::symbolic::*;
use revolta_expr::symbolic_simplified::rewrite::rewrite_activations;

#[test]
fn test_constant_folding() {
    let mut arena = ExprArena::new();

    // Integer arithmetic
    let a = arena.int(3);
    let b = arena.int(4);
    let e = arena.add(a, b);
    assert_eq!(arena.as_i64(e), Some(7));

    let a = arena.int(10);
    let b = arena.int(3);
    let e = arena.sub(a, b);
    assert_eq!(arena.as_i64(e), Some(7));

    let a = arena.int(3);
    let b = arena.int(4);
    let e = arena.mul(a, b);
    assert_eq!(arena.as_i64(e), Some(12));

    let a = arena.int(10);
    let b = arena.int(3);
    let e = arena.div(a, b);
    assert_eq!(arena.as_i64(e), Some(3));

    // Shifts
    let a = arena.int(1);
    let b = arena.int(4);
    let e = arena.shl(a, b);
    assert_eq!(arena.as_i64(e), Some(16));

    // Bitwise
    let a = arena.int(0xFF);
    let b = arena.int(0x0F);
    let e = arena.bit_and(a, b);
    assert_eq!(arena.as_i64(e), Some(0x0F));
}

#[test]
fn test_identity_simplification() {
    let mut arena = ExprArena::new();

    // x + 0 = x
    let x = arena.symbol();
    let zero = arena.int(0);
    let e = arena.add(x, zero);
    assert_eq!(e, x);

    // 0 + x = x
    let x = arena.symbol();
    let zero = arena.int(0);
    let e = arena.add(zero, x);
    assert_eq!(e, x);

    // x * 1 = x
    let x = arena.symbol();
    let one = arena.int(1);
    let e = arena.mul(x, one);
    assert_eq!(e, x);

    // 1 * x = x
    let x = arena.symbol();
    let one = arena.int(1);
    let e = arena.mul(one, x);
    assert_eq!(e, x);

    // x - 0 = x
    let x = arena.symbol();
    let zero = arena.int(0);
    let e = arena.sub(x, zero);
    assert_eq!(e, x);

    // x / 1 = x
    let x = arena.symbol();
    let one = arena.int(1);
    let e = arena.div(x, one);
    assert_eq!(e, x);
}

#[test]
fn test_logical_shift_right() {
    let mut arena = ExprArena::new();

    // 128 >>> 1 = 64
    let a = arena.int(128);
    let b = arena.int(1);
    let e = arena.lshr(a, b);
    assert_eq!(arena.as_i64(e), Some(64));

    // -1 >>> 1 should be a large positive number (logical shift)
    let a = arena.int(-1);
    let b = arena.int(1);
    let e = arena.lshr(a, b);
    assert_eq!(arena.as_i64(e), Some(i64::MAX));

    // Nested: (128 >>> 1) << 2 = 256
    let a = arena.int(128);
    let b = arena.int(1);
    let c = arena.int(2);
    let step1 = arena.lshr(a, b);
    let e = arena.shl(step1, c);
    assert_eq!(arena.as_i64(e), Some(256));
}

#[test]
fn test_query_methods() {
    let mut arena = ExprArena::new();

    let int_ten = arena.int(10);
    assert_eq!(arena.as_i64(int_ten), Some(10));
    assert_eq!(arena.as_int_const(int_ten), Some(10));
    assert_eq!(arena.as_f64(int_ten), Some(10.0));
    assert_eq!(arena.as_bool(int_ten), Some(true));

    let real_val = arena.float_from_f64(2.5).unwrap();
    assert_eq!(arena.as_f64(real_val), Some(2.5));
    assert_eq!(arena.as_int_const(real_val), None);

    let bool_false = arena.bool_val(false);
    assert_eq!(arena.as_bool(bool_false), Some(false));
    assert_eq!(arena.as_int_const(bool_false), None);

    let sym = arena.symbol();
    assert_eq!(arena.as_i64(sym), None);
}

#[test]
fn test_select_folding() {
    let mut arena = ExprArena::new();

    let t = arena.bool_val(true);
    let a = arena.int(1);
    let b = arena.int(2);
    let e = arena.select(t, a, b);
    assert_eq!(e, a);

    let f = arena.bool_val(false);
    let c = arena.int(3);
    let d = arena.int(4);
    let e = arena.select(f, c, d);
    assert_eq!(e, d);
}

#[test]
fn test_select_folds_sign_idiom() {
    let mut arena = ExprArena::new();

    // (v != 0) ? ((v > 0) ? c : -c) : 0, the setp+selp+selp pattern
    // nvcc/Triton emit for a signed step - should fold to sign(v) * c.
    let v = arena.symbol();
    let zero = arena.int(0);
    let c = arena.float_from_f64(-0.0001).unwrap();
    let neg_c = arena.float_from_f64(0.0001).unwrap();

    let is_positive = arena.gt(v, zero);
    let inner = arena.select(is_positive, c, neg_c);
    let is_nonzero = arena.ne(v, zero);
    let folded = arena.select(is_nonzero, inner, zero);

    let &ExprNode::Mul(sign_id, c_id) = arena.node(folded) else {
        panic!("expected sign(v) * c, got {:?}", arena.node(folded));
    };
    assert!(matches!(arena.node(sign_id), ExprNode::Sign(inner) if *inner == v));
    let (ExprNode::RealConst(folded_c), ExprNode::RealConst(orig_c)) =
        (arena.node(c_id), arena.node(c))
    else {
        panic!("expected the folded multiplier to stay a real constant");
    };
    assert_eq!(folded_c, orig_c);

    // A mismatched second branch (not the negation of the first) must
    // not fold - it isn't the sign idiom.
    let mut arena = ExprArena::new();
    let v = arena.symbol();
    let zero = arena.int(0);
    let c = arena.float_from_f64(-0.0001).unwrap();
    let other = arena.float_from_f64(0.5).unwrap();
    let is_positive = arena.gt(v, zero);
    let inner = arena.select(is_positive, c, other);
    let is_nonzero = arena.ne(v, zero);
    let not_folded = arena.select(is_nonzero, inner, zero);
    assert!(matches!(arena.node(not_folded), ExprNode::Select(..)));

    // Distinct reads of the same input element with reversed zero comparisons still fold.
    let arr = arena.intern_string("x");
    let (x1, x2) = (arena.input_element(arr, 3), arena.input_element(arr, 3));
    let (one, neg_one) = (arena.int(1), arena.int(-1));
    let (x2_pos, x1_zero) = (arena.lt(zero, x2), arena.eq(zero, x1));
    let rev_inner = arena.select(x2_pos, one, neg_one);
    let rev_folded = arena.select(x1_zero, zero, rev_inner);
    assert_eq!(arena.node(rev_folded), &ExprNode::Sign(x1));

    // Infinite arms stay unfolded because `sign(0) * inf` is undefined while the select is `0`.
    let pos_inf = real_of(&mut arena, f64::INFINITY);
    let neg_inf = real_of(&mut arena, f64::NEG_INFINITY);
    let inf_inner = arena.select(is_positive, pos_inf, neg_inf);
    let inf_sel = arena.select(is_nonzero, inf_inner, zero);
    assert!(matches!(arena.node(inf_sel), ExprNode::Select(..)));
}

// ---------------------------------------------------------------
// Exact real folding
// ---------------------------------------------------------------

fn real_of(arena: &mut ExprArena, v: f64) -> ExprId {
    arena.float_from_f64(v).unwrap()
}

fn real_const(arena: &ExprArena, e: ExprId) -> &Real {
    match arena.node(e) {
        ExprNode::RealConst(r) => r,
        other => panic!("expected RealConst, got {:?}", other),
    }
}

/// Division folds to the exact rational: the fold algebra and canon's field algebra coincide
/// by construction (else one value under two constants flips verdicts).
#[test]
fn div_folds_to_the_exact_rational() {
    let mut ar = ExprArena::new();
    let one = real_of(&mut ar, 1.0);
    let three = real_of(&mut ar, 3.0);
    let d = ar.div(one, three);
    let third = Real::from_rational(rug::Rational::from((1, 3)));
    assert_eq!(real_const(&ar, d), &third);
    // And distinct from the f64 approximation of 1/3.
    assert_ne!(real_const(&ar, d), &Real::from_f64(1.0 / 3.0).unwrap());
}

/// The exact sum of two f64 constants is not the f64 the hardware
/// would produce: `0.1 + 0.2` folds to the exact rational sum, which
/// differs from the literal 0.30000000000000004 (0d3FD3333333333334).
#[test]
fn addition_is_exact_not_rounded() {
    let mut ar = ExprArena::new();
    let a = real_of(&mut ar, 0.1);
    let b = real_of(&mut ar, 0.2);
    let sum = ar.add(a, b);
    assert_ne!(
        real_const(&ar, sum),
        &Real::from_f64(0.1 + 0.2).unwrap(),
        "the exact sum must not equal the rounded f64 sum"
    );
    let exact = Real::from_rational(
        rug::Rational::from_f64(0.1).unwrap() + rug::Rational::from_f64(0.2).unwrap(),
    );
    assert_eq!(real_const(&ar, sum), &exact);
}

/// x / 0 (including 0 / 0) builds the node unfolded instead of minting
/// a NaN or folding to 0; canon then errors loudly on the formally
/// zero denominator.
#[test]
fn division_by_concrete_zero_stays_symbolic() {
    let mut ar = ExprArena::new();
    let z1 = real_of(&mut ar, 0.0);
    let z2 = real_of(&mut ar, 0.0);
    let e = ar.div(z1, z2);
    assert!(matches!(ar.node(e), ExprNode::Div(_, _)));

    let one = real_of(&mut ar, 1.0);
    let z3 = real_of(&mut ar, 0.0);
    let e = ar.div(one, z3);
    assert!(matches!(ar.node(e), ExprNode::Div(_, _)));

    let iz1 = ar.int(0);
    let iz2 = ar.int(0);
    let e = ar.div(iz1, iz2);
    assert!(matches!(ar.node(e), ExprNode::Div(_, _)));
}

/// A zero *numerator* over a non-concrete divisor also stays unfolded, for either zero: folding
/// `0 / x` to 0 would hide a formally-zero `x` from canon's loud division error.
#[test]
fn zero_numerator_over_symbolic_divisor_stays_symbolic() {
    let mut ar = ExprArena::new();

    let iz = ar.int(0);
    let s = ar.symbol();
    let e = ar.div(iz, s);
    assert!(matches!(ar.node(e), ExprNode::Div(_, _)));

    let rz = real_of(&mut ar, 0.0);
    let e = ar.div(rz, s);
    assert!(matches!(ar.node(e), ExprNode::Div(_, _)));

    // Fully concrete quotients still fold.
    let iz = ar.int(0);
    let three = ar.int(3);
    let e = ar.div(iz, three);
    assert_eq!(ar.as_i64(e), Some(0));
    let rz = real_of(&mut ar, 0.0);
    let rthree = real_of(&mut ar, 3.0);
    let e = ar.div(rz, rthree);
    assert_eq!(real_const(&ar, e), &Real::zero());
}

/// `abs` folds integer and real constants exactly (an integer wraps
/// at i64::MIN; the interpreter re-reads it at the instruction's
/// width) and builds a node over a symbolic argument.
#[test]
fn abs_folds_constants() {
    let mut ar = ExprArena::new();
    let i = ar.int(-7);
    let e = ar.abs(i);
    assert_eq!(ar.as_i64(e), Some(7));
    let i = ar.int(i64::MIN);
    let e = ar.abs(i);
    assert_eq!(ar.as_i64(e), Some(i64::MIN));
    let r = real_of(&mut ar, -2.5);
    let e = ar.abs(r);
    assert_eq!(real_const(&ar, e).to_f64(), 2.5);
    let x = ar.symbol();
    let e = ar.abs(x);
    assert!(matches!(ar.node(e), ExprNode::Abs(a) if *a == x));
}

/// The extended-real fold table: the unambiguous forms fold, the
/// undefined forms (inf - inf, 0 * inf, inf / inf, x / 0) build nodes.
#[test]
fn extended_real_folds() {
    let mut ar = ExprArena::new();
    let pinf = real_of(&mut ar, f64::INFINITY);
    let ninf = real_of(&mut ar, f64::NEG_INFINITY);
    let two = real_of(&mut ar, 2.0);
    let neg3 = real_of(&mut ar, -3.0);
    let zero = real_of(&mut ar, 0.0);

    // inf +/- finite, neg, abs.
    let e = ar.add(pinf, two);
    assert_eq!(real_const(&ar, e).repr(), &RealRepr::PosInf);
    let e = ar.sub(ninf, two);
    assert_eq!(real_const(&ar, e).repr(), &RealRepr::NegInf);
    let e = ar.neg(pinf);
    assert_eq!(real_const(&ar, e).repr(), &RealRepr::NegInf);
    let e = ar.abs(ninf);
    assert_eq!(real_const(&ar, e).repr(), &RealRepr::PosInf);

    // inf * nonzero follows the sign rules.
    let e = ar.mul(pinf, neg3);
    assert_eq!(real_const(&ar, e).repr(), &RealRepr::NegInf);
    let e = ar.mul(ninf, neg3);
    assert_eq!(real_const(&ar, e).repr(), &RealRepr::PosInf);

    // Undefined forms stay unfolded.
    let e = ar.add(pinf, ninf);
    assert!(matches!(ar.node(e), ExprNode::Add(_, _)));
    let e = ar.sub(pinf, pinf);
    assert!(matches!(ar.node(e), ExprNode::Sub(_, _)));
    let e = ar.mul(zero, pinf);
    assert!(matches!(ar.node(e), ExprNode::Mul(_, _)));
    let e = ar.div(pinf, pinf);
    assert!(matches!(ar.node(e), ExprNode::Div(_, _)));
    let e = ar.div(two, pinf);
    assert!(matches!(ar.node(e), ExprNode::Div(_, _)));

    // Comparisons use the extended-real total order.
    let e = ar.lt(ninf, two);
    assert_eq!(ar.as_bool(e), Some(true));
    let e = ar.ge(pinf, two);
    assert_eq!(ar.as_bool(e), Some(true));
    let e = ar.le(ninf, ninf);
    assert_eq!(ar.as_bool(e), Some(true));
    let e = ar.lt(ninf, ninf);
    assert_eq!(ar.as_bool(e), Some(false));
}

/// The *integer* zero annihilates `0 * x` like the real zero except against a concrete infinity
/// (0 * inf stays unfolded), in both operand orders.
#[test]
fn integer_zero_times_infinity_stays_unfolded() {
    let mut ar = ExprArena::new();
    let iz = ar.int(0);
    let pinf = real_of(&mut ar, f64::INFINITY);
    let ninf = real_of(&mut ar, f64::NEG_INFINITY);
    let x = ar.symbol();

    for (a, b) in [(iz, pinf), (pinf, iz), (iz, ninf), (ninf, iz)] {
        let e = ar.mul(a, b);
        assert!(matches!(ar.node(e), ExprNode::Mul(_, _)));
    }

    // The annihilation itself is intact for everything else.
    let e = ar.mul(iz, x);
    assert_eq!(ar.as_i64(e), Some(0));
    let two = real_of(&mut ar, 2.0);
    let e = ar.mul(iz, two);
    assert_eq!(ar.as_i64(e), Some(0));
}

#[test]
fn absorbing_constants_do_not_erase_undefined_operands() {
    let mut arena = ExprArena::new();
    let int_zero = arena.int(0);
    let one = arena.int(1);
    let real_zero = real_of(&mut arena, 0.0);
    let pos_inf = real_of(&mut arena, f64::INFINITY);
    let neg_inf = real_of(&mut arena, f64::NEG_INFINITY);
    let false_const = arena.bool_val(false);
    let true_const = arena.bool_val(true);
    let undefined = arena.undefined();
    let discarded = arena.discarded();
    let compound = arena.add(undefined, one);
    let mut reloaded: ExprArena =
        serde_json::from_str(&serde_json::to_string(&arena).unwrap()).unwrap();

    for target in [&mut arena, &mut reloaded] {
        for operand in [undefined, discarded, compound] {
            for root in [
                target.mul(int_zero, operand),
                target.mul(operand, int_zero),
                target.mul(real_zero, operand),
                target.mul(operand, real_zero),
                target.lshr(int_zero, operand),
                target.add(pos_inf, operand),
                target.add(operand, neg_inf),
                target.sub(neg_inf, operand),
                target.sub(operand, pos_inf),
                target.and(false_const, operand),
                target.and(operand, false_const),
                target.or(true_const, operand),
                target.or(operand, true_const),
            ] {
                assert!(!matches!(
                    target.node(root),
                    ExprNode::IntConst(_) | ExprNode::RealConst(_) | ExprNode::BoolConst(_)
                ));
            }
        }
    }
}

/// The layout the arena's economics rest on, statically: `Real` is pointer-sized (a boxed repr
/// with a `NonNull` niche) and `ExprNode` stays 16 bytes on GiB-scale arenas.
#[test]
fn real_and_expr_node_stay_small() {
    assert_eq!(std::mem::size_of::<Real>(), 8);
    assert_eq!(std::mem::size_of::<ExprNode>(), 16);
}

/// Max/min: concrete pairs fold totally; the running-max/min seeds
/// (-inf for max, +inf for min) still absorb against symbolic values.
#[test]
fn max_min_absorption_and_exact_folds() {
    let mut ar = ExprArena::new();
    let ninf = real_of(&mut ar, f64::NEG_INFINITY);
    let pinf = real_of(&mut ar, f64::INFINITY);
    let two = real_of(&mut ar, 2.0);
    let x = ar.symbol();

    let e = ar.max(ninf, x);
    assert_eq!(e, x);
    let e = ar.max(x, ninf);
    assert_eq!(e, x);
    let e = ar.min(pinf, x);
    assert_eq!(e, x);
    let e = ar.min(x, pinf);
    assert_eq!(e, x);

    let e = ar.max(ninf, two);
    assert_eq!(real_const(&ar, e), &Real::from_f64(2.0).unwrap());
    let e = ar.max(pinf, two);
    assert_eq!(real_const(&ar, e).repr(), &RealRepr::PosInf);
    let e = ar.min(ninf, two);
    assert_eq!(real_const(&ar, e).repr(), &RealRepr::NegInf);

    let e = ar.max(x, x);
    assert_eq!(e, x);
}

/// Concrete real eq/ne now fold (exact comparisons; previously only
/// integers folded and a concrete float `setp.eq` guard failed as
/// not-concrete).
#[test]
fn real_eq_ne_fold() {
    let mut ar = ExprArena::new();
    let a = real_of(&mut ar, 1.5);
    let b = real_of(&mut ar, 1.5);
    let c = real_of(&mut ar, 2.5);
    let e = ar.eq(a, b);
    assert_eq!(ar.as_bool(e), Some(true));
    let e = ar.eq(a, c);
    assert_eq!(ar.as_bool(e), Some(false));
    let e = ar.ne(a, c);
    assert_eq!(ar.as_bool(e), Some(true));
}

/// NaN is rejected at every ingestion point.
#[test]
fn nan_is_rejected() {
    assert_eq!(Real::from_f64(f64::NAN), Err(NanError));
    let mut ar = ExprArena::new();
    assert!(ar.float_from_f64(f64::NAN).is_err());
    assert!(
        ar.float_from_f64(f64::from_bits(0x7FF8_0000_0000_0000))
            .is_err()
    );
}

/// to_float folds exactly: a large i64 becomes the rational it
/// denotes, not the nearest f64 (canon treats ToFloat as identity, so
/// the eager fold must be exact too).
#[test]
fn to_float_is_exact() {
    let mut ar = ExprArena::new();
    let big = ar.int(i64::MAX);
    let f = ar.to_float(big);
    let exact = Real::from_i64(i64::MAX);
    assert_eq!(real_const(&ar, f), &exact);
    assert_ne!(exact, Real::from_f64(i64::MAX as f64).unwrap());
}

/// Display: integers print bare, f64-representable dyadics print in
/// f64's shortest form, exact non-representable rationals print p/q.
#[test]
fn real_display() {
    let mut ar = ExprArena::new();
    let e = real_of(&mut ar, 42.0);
    assert_eq!(ar.display_expr(e), "42");
    let e = real_of(&mut ar, 0.0);
    assert_eq!(ar.display_expr(e), "0");
    let e = real_of(&mut ar, -0.0);
    assert_eq!(ar.display_expr(e), "0");
    let e = real_of(&mut ar, 0.1);
    assert_eq!(ar.display_expr(e), "0.1");
    let e = real_of(&mut ar, -2.5);
    assert_eq!(ar.display_expr(e), "-2.5");
    let e = real_of(&mut ar, f64::INFINITY);
    assert_eq!(ar.display_expr(e), "inf");
    let e = real_of(&mut ar, f64::NEG_INFINITY);
    assert_eq!(ar.display_expr(e), "-inf");
    let one = real_of(&mut ar, 1.0);
    let three = real_of(&mut ar, 3.0);
    let e = ar.div(one, three);
    assert_eq!(ar.display_expr(e), "1/3");
}

/// `validate` accepts every arena the constructors can build...
#[test]
fn validate_accepts_constructed_arenas() {
    let mut ar = ExprArena::new();
    let x = ar.param_symbol("x");
    let y = ar.symbol();
    let s = ar.add(x, y);
    let m = ar.max(s, x);
    let _ = ar.select(m, s, x);
    assert_eq!(ar.validate(), Ok(()));
}

/// ...and rejects forward/self references (e.g. `Add(0, 0)` at node 0, which would recurse
/// without bound) and out-of-range string ids, which only a corrupt or crafted dump contains.
#[test]
fn validate_rejects_malformed_arenas() {
    let arena = |json: &str| serde_json::from_str::<ExprArena>(json).unwrap();
    let cyclic = arena(r#"{"nodes": [{"Add": [0, 0]}], "strings": []}"#);
    assert!(cyclic.validate().is_err());

    let forward = arena(r#"{"nodes": [{"Neg": 1}, {"IntConst": 1}], "strings": []}"#);
    assert!(forward.validate().is_err());

    let oob_string = arena(r#"{"nodes": [{"ParamSymbol": 3}], "strings": ["x"]}"#);
    assert!(oob_string.validate().is_err());
}

/// `display_expr` re-walks shared subexpressions, so 30 levels of self-adds print ~2^30 leaves
/// from a ~30-node arena, far past the 50MB cap; it must end quickly with the placeholder.
#[test]
fn display_expr_caps_exponentially_shared_expressions() {
    let mut arena = ExprArena::new();
    let mut e = arena.symbol();
    for _ in 0..30 {
        e = arena.add(e, e);
    }
    let text = arena.display_expr(e);
    assert!(text.len() < 51 * 1024 * 1024);
    assert!(text.contains("exceeds"), "unexpected output: {text}");
}

// Test that `sign` folds negative, zero, and positive integer and real constants to -1, 0, and 1,
// while keeping a symbolic argument as an unfolded `Sign` node.
#[test]
fn sign_folds_negative_zero_and_positive_constants() {
    let mut arena = ExprArena::new();

    for (input, expected) in [(-7, -1), (0, 0), (9, 1)] {
        let constant = arena.int(input);
        let signed = arena.sign(constant);
        assert_eq!(arena.as_i64(signed), Some(expected));
    }

    for (input, expected) in [
        (f64::NEG_INFINITY, -1.0),
        (-2.5, -1.0),
        (-0.0, 0.0),
        (0.0, 0.0),
        (2.5, 1.0),
        (f64::INFINITY, 1.0),
    ] {
        let constant = real_of(&mut arena, input);
        let signed = arena.sign(constant);
        let expected_real = Real::from_f64(expected).unwrap();
        assert_eq!(real_const(&arena, signed), &expected_real);
    }

    let symbol = arena.symbol();
    let signed = arena.sign(symbol);
    assert!(matches!(arena.node(signed), ExprNode::Sign(inner) if *inner == symbol));
}

// Test that `rewrite_activations` dispatches `Select`, `Mul`, `Add`, and `Div` root patterns while
// returning `None` without cloning when no activation pattern matches.
#[test]
fn rewrite_activations_dispatches_select_mul_add_and_div_roots() {
    let mut plain_arena = ExprArena::new();
    let plain_array = plain_arena.intern_string("a");
    let plain_input = plain_arena.input_element(plain_array, 0);
    let plain_one = plain_arena.int(1);
    let mut plain_roots = [plain_arena.add(plain_input, plain_one)];
    assert!(rewrite_activations(&plain_arena, &mut plain_roots).is_none());

    let mut arena = ExprArena::new();
    let array_name = arena.intern_string("a");
    let input = arena.input_element(array_name, 0);
    let zero = arena.int(0);
    let one = arena.int(1);
    let minus_one = arena.int(-1);

    // `Select` root: `hardtanh` clamp `(x > -1 ? x : -1) < 1 ? (x > -1 ? x : -1) : 1`.
    let above_minus_one = arena.gt(input, minus_one);
    let lower_clamped = arena.select(above_minus_one, input, minus_one);
    let below_one = arena.lt(lower_clamped, one);
    let select_root = arena.select(below_one, lower_clamped, one);

    // `Mul` root: `leaky_relu` multiplier `x * (x > 0 ? 1 : 0.25)`.
    let quarter = arena.float_from_f64(0.25).unwrap();
    let above_zero = arena.gt(input, zero);
    let slope_select = arena.select(above_zero, one, quarter);
    let mul_root = arena.mul(input, slope_select);

    // `Add` root: `denormal_log` `ln2 * (log(c ? x * 2^32 : x) / ln2) + (c ? -32 * ln2 : 0)`.
    let tiny_bound = arena.float_from_f64(2f64.powi(-126)).unwrap();
    let is_tiny = arena.lt(input, tiny_bound);
    let scale_32 = arena.float_from_f64(2f64.powi(32)).unwrap();
    let scaled_input = arena.mul(input, scale_32);
    let guarded_arg = arena.select(is_tiny, scaled_input, input);
    let ln2 = arena
        .float_from_f64(f64::from(std::f32::consts::LN_2))
        .unwrap();
    let neg_32_ln2 = arena
        .float_from_f64(f64::from(-32.0f32 * std::f32::consts::LN_2))
        .unwrap();
    let log_guarded = arena.log(guarded_arg);
    let log2_guarded = arena.div(log_guarded, ln2);
    let scaled_log = arena.mul(ln2, log2_guarded);
    let log_correction = arena.select(is_tiny, neg_32_ln2, zero);
    let add_root = arena.add(scaled_log, log_correction);

    // `Div` root: `torch_gelu` sigmoid `x / (1 + exp(-2 * sqrt(2/pi) * (x + 0.044715 * x^3)))`.
    let input_squared = arena.mul(input, input);
    let input_cubed = arena.mul(input_squared, input);
    let cubic_coefficient = arena.float_from_f64(f64::from(0.044_715f32)).unwrap();
    let scaled_cube = arena.mul(cubic_coefficient, input_cubed);
    let cubic_polynomial = arena.add(input, scaled_cube);
    let neg_two_sqrt = arena.float_from_f64(f64::from(-1.595_769_f32)).unwrap();
    let gelu_exponent = arena.mul(neg_two_sqrt, cubic_polynomial);
    let gelu_exp = arena.exp(gelu_exponent);
    let sigmoid_denominator = arena.add(one, gelu_exp);
    let div_root = arena.div(input, sigmoid_denominator);
    let shifted_gelu = arena.add(div_root, one);

    let mut roots = [select_root, mul_root, add_root, shifted_gelu];
    let rewritten = rewrite_activations(&arena, &mut roots).expect("all four roots rewrite");
    let rendered = roots.map(|root| rewritten.display_expr(root));
    assert_eq!(
        rendered,
        [
            "min(max(a[0], -1), 1)",
            "(max(a[0], 0) + (0.25 * min(a[0], 0)))",
            "log(a[0])",
            "(gelu(a[0]) + 1)",
        ]
    );
}
