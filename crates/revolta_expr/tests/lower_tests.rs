use revolta_expr::symbolic_full::{ExprArena, ExprId, ExprNode, PrmtSelector, Type, Width};
use revolta_expr::{FullOutputs, Lowering};

const F32: Type = Type::Float(Width(32));
const B32: Type = Type::Bits(Width(32));

// Test that `symbolic_full` keeps unfolded operation nodes while recording their folded values,
// and that lowering collapses the output to that single folded node.
#[test]
fn full_operations_stay_unfolded_and_lower_to_folded_values() {
    let mut arena = ExprArena::new();
    let array_a = arena.intern_string("a");
    let first_input = arena.input_element(array_a, 0);
    let second_input = arena.input_element(array_a, 1);

    // Build `(1 < 2) ? (a[0] * 1.0) : a[1]`.
    let (one, two) = (arena.int(1), arena.int(2));
    let condition = arena.lt(Type::Pred, one, two);
    let unit_scale = arena.float_from_f64(1.0).unwrap();
    let scaled_first = arena.mul(Type::Real, first_input, unit_scale);
    let selected = arena.select(Type::Real, condition, scaled_first, second_input);

    assert_eq!(arena.node(condition), &ExprNode::Lt(one, two));
    assert_eq!(
        arena.node(scaled_first),
        &ExprNode::Mul(first_input, unit_scale)
    );
    assert_eq!(
        arena.node(selected),
        &ExprNode::Select(condition, scaled_first, second_input)
    );
    assert_eq!(arena.as_bool(condition), Some(true));
    assert_eq!(arena.value(selected), first_input);

    let lowered = FullOutputs {
        arena,
        outputs: vec![("out".to_string(), vec![(0, selected)])],
    }
    .lower(Lowering::Folded)
    .unwrap();
    assert_eq!(lowered.arena.node_count(), 1);
    assert_eq!(
        lowered
            .arena
            .display_expr(lowered.element("out", 0).unwrap()),
        "a[0]"
    );
}

// Test that float sign-bit XOR and magnitude AND masks lower to `-x` and `abs(x)`, while the
// same mask on an untyped 32-bit word stays bitwise.
#[test]
fn float_sign_masks_lower_to_negation_and_abs_while_word_masks_stay_bitwise() {
    let (mut arena, input) = arena_with_input();
    let sign_bit = arena.int(0x8000_0000);
    let magnitude_mask = arena.int(0x7fff_ffff);

    let negated_float = arena.bit_xor(F32, input, sign_bit);
    let abs_float = arena.bit_and(F32, magnitude_mask, input);
    let xored_word = arena.bit_xor(B32, input, sign_bit);

    assert_eq!(
        lower_roots(arena, [negated_float, abs_float, xored_word]),
        ["(-a[0])", "abs(a[0])", "(a[0] ^ 2147483648)"]
    );
}

// Test that `prmt` with selector `0x3120` extracts all four bytes and swaps bytes 1 and 2.
#[test]
fn prmt_lowers_to_shifted_and_masked_bytes() {
    let (mut arena, input_word) = arena_with_input();
    let zero = arena.int(0);
    let permuted = arena.prmt(input_word, zero, PrmtSelector(0x3120));

    assert_eq!(
        lower_expr(arena, permuted),
        "((((0 | (a[0] & 255)) | (((a[0] >>> 16) & 255) << 8)) | (((a[0] >>> 8) & 255) << 16)) \
         | (((a[0] >>> 24) & 255) << 24))"
    );
}

// Test that packed single-bit masks with factor 2 lower to `2 * bit` (or `2 * (1 - bit)` when
// complemented) across bit 0 (`shl`), an interior bit (`lshr`), bit 31, and both `BitAnd` orders.
#[test]
fn packed_single_bit_masks_lower_to_scaled_extracted_bit() {
    for bit_index in [0, 7, 31] {
        for (complemented, swapped) in [(false, false), (false, true), (true, false), (true, true)]
        {
            let (mut arena, input_word) = arena_with_input();
            let (one, two) = (arena.int(1), arena.int(2));
            let shifted_word = if bit_index == 0 {
                arena.shl(B32, input_word, one)
            } else {
                let shift_amount = arena.int(bit_index - 1);
                arena.lshr(B32, input_word, shift_amount)
            };
            let source_word = if complemented {
                arena.bit_xor(B32, shifted_word, two)
            } else {
                shifted_word
            };
            let masked = if swapped {
                arena.bit_and(B32, two, source_word)
            } else {
                arena.bit_and(B32, source_word, two)
            };

            let bit_expr = if bit_index == 0 {
                "(a[0] & 1)".to_string()
            } else {
                format!("((a[0] >>> {bit_index}) & 1)")
            };
            let expected = if complemented {
                format!("(2 * (1 - {bit_expr}))")
            } else {
                format!("(2 * {bit_expr})")
            };
            assert_eq!(lower_expr(arena, masked), expected, "bit {bit_index}");
        }
    }
}

// Test that multi-bit masks and bit-31 sign masks are not rewritten as single-bit extractions.
#[test]
fn multibit_and_sign_bit_masks_stay_opaque() {
    for mask_bits in [3, 6, 0x8000_0000] {
        let (mut arena, input_word) = arena_with_input();
        let mask = arena.int(mask_bits);
        let masked = arena.bit_and(B32, input_word, mask);
        assert_eq!(lower_expr(arena, masked), format!("(a[0] & {mask_bits})"));
    }
}

// Test that simulation-time comparisons against `±inf` fold for provably finite leaves and
// compound expressions (`max`, `abs`), while partial operations (`log`, `div`) and `Undefined`
// stay unfolded even under `max` or `abs`.
#[test]
fn simulation_infinity_comparisons_preserve_finiteness_without_over_folding() {
    let mut arena = ExprArena::new();
    let array_a = arena.intern_string("a");
    let first_input = arena.input_element(array_a, 0);
    let second_input = arena.input_element(array_a, 1);
    let param = arena.param_symbol("alpha");
    let fresh_sym = arena.symbol();
    let zero = arena.float_from_f64(0.0).unwrap();
    let neg_inf = arena.float_from_f64(f64::NEG_INFINITY).unwrap();
    let pos_inf = arena.float_from_f64(f64::INFINITY).unwrap();

    let max_zero = arena.max(F32, first_input, zero);
    let abs_input = arena.abs(F32, first_input);
    let max_inputs = arena.max(F32, first_input, second_input);
    for finite_expr in [
        first_input,
        param,
        fresh_sym,
        max_zero,
        abs_input,
        max_inputs,
    ] {
        let ne_neg_inf = arena.ne(Type::Pred, finite_expr, neg_inf);
        assert_eq!(arena.as_bool(ne_neg_inf), Some(true));
    }

    let log_input = arena.log(F32, first_input);
    let max_log_zero = arena.max(F32, log_input, zero);
    for maybe_neg_inf in [log_input, max_log_zero] {
        let eq_neg_inf = arena.eq(Type::Pred, maybe_neg_inf, neg_inf);
        assert_eq!(arena.as_bool(eq_neg_inf), None);
    }

    let quotient = arena.div(F32, first_input, second_input);
    let abs_quotient = arena.abs(F32, quotient);
    for maybe_pos_inf in [quotient, abs_quotient] {
        let lt_pos_inf = arena.lt(Type::Pred, maybe_pos_inf, pos_inf);
        assert_eq!(arena.as_bool(lt_pos_inf), None);
    }

    let undef = arena.undefined();
    let undef_eq_neg_inf = arena.eq(Type::Pred, undef, neg_inf);
    assert_eq!(arena.as_bool(undef_eq_neg_inf), None);

    let int_zero = arena.int(0);
    let discarded = arena.discarded();
    let true_const = arena.bool_val(true);
    let false_const = arena.bool_val(false);
    let compound_undef = arena.div(F32, first_input, undef);
    let zero_times_undef = arena.mul(F32, zero, compound_undef);
    let int_zero_times_undef = arena.mul(B32, int_zero, undef);
    let zero_times_discarded = arena.mul(B32, int_zero, discarded);
    let zero_shifted_by_undef = arena.lshr(B32, int_zero, undef);
    let inf_plus_undef = arena.add(F32, neg_inf, compound_undef);
    let false_and_undef = arena.and(Type::Pred, false_const, undef);
    let true_or_undef = arena.or(Type::Pred, true_const, undef);
    let live_branch_only = arena.select(F32, true_const, first_input, undef);
    let prmt_live_only = arena.prmt(first_input, undef, PrmtSelector(0x3210));
    let prmt_reads_undef = arena.prmt(first_input, undef, PrmtSelector(0x4210));

    let dependence = arena.undefined_dependence();
    for bad_node in [
        undef_eq_neg_inf,
        zero_times_undef,
        int_zero_times_undef,
        zero_times_discarded,
        zero_shifted_by_undef,
        inf_plus_undef,
        false_and_undef,
        true_or_undef,
        prmt_reads_undef,
    ] {
        assert!(dependence[bad_node]);
    }
    assert!(!dependence[live_branch_only]);
    assert!(!dependence[prmt_live_only]);

    let lowered_zero_times_undef = lower_expr(arena, zero_times_undef);
    assert_eq!(lowered_zero_times_undef, "(0 * (a[0] / undefined))");
}

// Test that folded base-2 lowering collapses exact FP32 `log2(e)` and `ln 2` constants to `exp`
// and `log`, while leaving 1-ULP neighbor constants uncollapsed.
#[test]
fn folded_base2_lowering_matches_only_exact_f32_log2e_and_ln2() {
    let (mut arena, input) = arena_with_input();
    let mut float_node = |value: f32| arena.float_from_f64(f64::from(value)).unwrap();
    let next_ulp = |value: f32| f32::from_bits(value.to_bits() + 1);
    let exact_log2e = float_node(std::f32::consts::LOG2_E);
    let perturbed_log2e = float_node(next_ulp(std::f32::consts::LOG2_E));
    let exact_ln2 = float_node(std::f32::consts::LN_2);
    let perturbed_ln2 = float_node(next_ulp(std::f32::consts::LN_2));

    let exact_scaled = arena.mul(F32, input, exact_log2e);
    let exact_exp = arena.exp2(F32, exact_scaled);
    let perturbed_scaled = arena.mul(F32, input, perturbed_log2e);
    let perturbed_exp = arena.exp2(F32, perturbed_scaled);

    let base2_log = arena.log2(F32, input);
    let exact_log = arena.mul(F32, base2_log, exact_ln2);
    let perturbed_log = arena.mul(F32, base2_log, perturbed_ln2);

    let [exp_ok, exp_perturbed, log_ok, log_perturbed] =
        lower_roots(arena, [exact_exp, perturbed_exp, exact_log, perturbed_log]);
    assert_eq!(exp_ok, "exp(a[0])");
    assert_ne!(exp_perturbed, "exp(a[0])");
    assert_eq!(log_ok, "log(a[0])");
    assert_ne!(log_perturbed, "log(a[0])");
}

fn arena_with_input() -> (ExprArena, ExprId) {
    let mut arena = ExprArena::new();
    let array_a = arena.intern_string("a");
    let input = arena.input_element(array_a, 0);
    (arena, input)
}

fn lower_expr(arena: ExprArena, root: ExprId) -> String {
    let [rendered] = lower_roots(arena, [root]);
    rendered
}

fn lower_roots<const N: usize>(arena: ExprArena, roots: [ExprId; N]) -> [String; N] {
    let elements = (0..).zip(roots).collect();
    let lowered = FullOutputs {
        arena,
        outputs: vec![("out".to_string(), elements)],
    }
    .lower(Lowering::Folded)
    .unwrap();
    std::array::from_fn(|index| {
        let root = lowered.element("out", index as u64).unwrap();
        lowered.arena.display_expr(root)
    })
}
