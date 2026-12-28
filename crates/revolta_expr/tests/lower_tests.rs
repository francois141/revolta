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
