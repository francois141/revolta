use revolta_expr::arithmetic::encoding::{self, FloatFormat};
use revolta_expr::arithmetic::{compare, exponent, float_fields, lut, packed, permute, select};
use revolta_expr::symbolic_full::{ExprArena, ExprNode, PrmtSelector, Real, Type, Width};

#[test]
fn packed_and_only_keeps_or_clears_whole_lanes() {
    let mut arena = ExprArena::new();
    let pair = [arena.symbol(), arena.symbol()];
    let [low, high] = pair;
    let zero = arena.real(Real::zero());
    let mask = |masks| packed::mask_lanes(pair, masks, 0xffff, zero);

    assert_eq!(mask([0xffff, 0]), Some([low, zero]));
    assert_eq!(mask([0, 0xffff]), Some([zero, high]));
    assert_eq!(mask([0xffff; 2]), Some(pair));
    assert_eq!(mask([0; 2]), Some([zero; 2]));
    assert_eq!(mask([0x7f80, 0]), None);
    assert_eq!(mask([0xffff, 1]), None);

    let zero = arena.int(0);
    let full = i64::from(u32::MAX);
    assert_eq!(packed::mask_lane(low, full, full, zero), Some(low));
    assert_eq!(packed::mask_lane(low, 0xffff, full, zero), None);
}

#[test]
fn packed_or_requires_a_known_zero_in_each_lane() {
    let mut arena = ExprArena::new();
    let [a, b, c, d] = std::array::from_fn(|_| arena.symbol());
    let z = arena.int(0);
    let real_zero = arena.real(Real::zero());
    let is_zero = |value| arena.as_int_const(value) == Some(0);

    let left = [a, z, c, z];
    let right = [z, b, z, d];
    assert_eq!(
        packed::merge_disjoint(left, right, is_zero),
        Some([a, b, c, d])
    );
    assert_eq!(
        packed::merge_disjoint(right, left, is_zero),
        Some([a, b, c, d])
    );
    assert_eq!(
        packed::merge_disjoint([a, z], [z, z], is_zero),
        Some([a, z])
    );

    assert_eq!(packed::merge_disjoint([a, z], [b, z], is_zero), None);
    assert_eq!(
        packed::merge_disjoint([a, z], [real_zero, b], is_zero),
        None
    );
}

#[test]
fn packed_shifts_move_whole_lanes_and_fill_with_the_supplied_zero() {
    let mut arena = ExprArena::new();
    let [a, b, c, d] = std::array::from_fn(|_| arena.symbol());
    let zero = arena.real(Real::zero());
    assert_eq!(permute::shift_left([a, b], 1, zero), [zero, a]);
    assert_eq!(permute::shift_right([a, b], 1, zero), [b, zero]);

    let lanes = [a, b, c, d];
    let z = arena.int(0);
    assert_eq!(permute::shift_left(lanes, 0, z), lanes);
    assert_eq!(permute::shift_left(lanes, 1, z), [z, a, b, c]);
    assert_eq!(permute::shift_left(lanes, 2, z), [z, z, a, b]);
    assert_eq!(permute::shift_left(lanes, 3, z), [z, z, z, a]);
    assert_eq!(permute::shift_left(lanes, 4, z), [z; 4]);

    assert_eq!(permute::shift_right(lanes, 0, z), lanes);
    assert_eq!(permute::shift_right(lanes, 1, z), [b, c, d, z]);
    assert_eq!(permute::shift_right(lanes, 2, z), [c, d, z, z]);
    assert_eq!(permute::shift_right(lanes, 3, z), [d, z, z, z]);
    assert_eq!(permute::shift_right(lanes, 4, z), [z; 4]);
}

#[test]
fn packed_bytes_use_the_same_order_for_ptx_and_amd() {
    let mut arena = ExprArena::new();
    let [a, b, c, d, e, f, g, h] = std::array::from_fn(|_| arena.symbol());
    let words = [[a, b, c, d].map(Some), [e, f, g, h].map(Some)];
    let ptx = PrmtSelector(0x6341).bytes().map(|source| source.index());
    let amd = 0x0603_0401_u32.to_le_bytes();

    assert_eq!(ptx, amd);
    assert_eq!(permute::bytes(words, ptx), Ok([b, e, d, g]));
    assert_eq!(permute::bytes(words, [0, 0, 7, 7]), Ok([a, a, h, h]));
    assert_eq!(
        permute::bytes(words, [1, 4, 3, 8]),
        Err(permute::UnavailableByte(8))
    );
}

#[test]
fn packed_bytes_require_only_the_selected_lanes() {
    let mut arena = ExprArena::new();
    let [a, b] = std::array::from_fn(|_| arena.symbol());
    let words = [a, b].map(|value| [Some(value), None, None, None]);

    assert_eq!(permute::bytes(words, [0, 4, 4, 0]), Ok([a, b, b, a]));
    assert_eq!(
        permute::bytes(words, [0, 4, 5, 0]),
        Err(permute::UnavailableByte(5))
    );
}

#[test]
fn packed_halves_require_two_aligned_bytes_in_order() {
    let mut arena = ExprArena::new();
    let [a, b, c, d] = std::array::from_fn(|_| arena.symbol());
    let words = [[a, b].map(Some), [c, d].map(Some)];

    assert_eq!(permute::halves(words, [0, 1, 4, 5]), Some([a, c]));
    assert_eq!(permute::halves(words, [6, 7, 2, 3]), Some([d, b]));
    assert_eq!(permute::halves(words, [1, 2, 4, 5]), None);
    assert_eq!(permute::halves(words, [0, 1, 5, 4]), None);
    assert_eq!(permute::halves(words, [0, 1, 8, 9]), None);
}

#[test]
fn packed_halves_require_only_the_selected_halves() {
    let mut arena = ExprArena::new();
    let [a, b] = std::array::from_fn(|_| arena.symbol());
    let words = [[None, Some(a)], [None, Some(b)]];
    let ptx = PrmtSelector(0x7632).bytes().map(|source| source.index());
    let amd = 0x0706_0302_u32.to_le_bytes();

    assert_eq!(ptx, amd);
    assert_eq!(permute::halves(words, amd), Some([a, b]));
    assert_eq!(permute::halves(words, [0, 1, 6, 7]), None);
    assert_eq!(permute::halves(words, [2, 3, 4, 5]), None);
}

// Test narrow-format bit layouts (`F16`, `Bf16`, `E4m3` without infinity, `E5m2` matching `F16`'s
// upper byte) and verify `encode` inverts decoding while rejecting inexact values.
#[test]
fn narrow_formats_decode_and_round_trip_through_encode() {
    let mut arena = ExprArena::new();
    let mut decode_bits = |format: FloatFormat, bits: u64| {
        let node = encoding::constant(&mut arena, format, bits)?;
        arena.as_f64(node)
    };

    assert_eq!(decode_bits(FloatFormat::F16, 0x7BFF), Some(65504.0));
    assert_eq!(decode_bits(FloatFormat::F16, 0x0001), Some(2f64.powi(-24)));
    assert_eq!(decode_bits(FloatFormat::E4m3, 0x7e), Some(448.0));
    assert_eq!(decode_bits(FloatFormat::E4m3, 0x7f), None);
    for byte in 0..=u8::MAX {
        assert_eq!(
            decode_bits(FloatFormat::E5m2, u64::from(byte)),
            decode_bits(FloatFormat::F16, u64::from(byte) << 8),
        );
    }

    for format in [
        FloatFormat::F16,
        FloatFormat::Bf16,
        FloatFormat::E4m3,
        FloatFormat::E5m2,
    ] {
        for bits in 0..(1u64 << u32::from(format.width().0)) {
            let Some(node) = encoding::constant(&mut arena, format, bits) else {
                continue;
            };
            let ExprNode::RealConst(real) = arena.node(node) else {
                panic!("expected RealConst from encoding::constant");
            };
            let expected = if real.to_f64() == 0.0 { 0 } else { bits };
            assert_eq!(format.encode(real), Some(expected));
        }
    }

    let encode_f64 =
        |format: FloatFormat, value: f64| format.encode(&Real::from_f64(value).unwrap());
    assert_eq!(encode_f64(FloatFormat::F32, 0.1), None);
    assert_eq!(encode_f64(FloatFormat::E4m3, -2f64.powi(-10)), Some(0x80));
    assert_eq!(encode_f64(FloatFormat::E4m3, f64::INFINITY), None);
}

#[test]
fn select_readings_lift_clamps_rescaled_roots_and_equal_arms() {
    let mut arena = ExprArena::new();
    let f32_type = Type::Float(Width(32));
    let array_name = arena.intern_string("a");
    let first_input = arena.input_element(array_name, 0);
    let second_input = arena.input_element(array_name, 1);
    let undef = arena.undefined();
    let zero = arena.float_from_f64(0.0).unwrap();
    let four = arena.float_from_f64(4.0).unwrap();

    let is_positive = arena.lt(Type::Pred, zero, first_input);
    let clamped_below =
        select::real_arms(&mut arena, f32_type, is_positive, first_input, zero).unwrap();
    assert_eq!(arena.node(clamped_below), &ExprNode::Max(zero, first_input));

    let is_below_four = arena.lt(Type::Pred, first_input, four);
    let clamped_above =
        select::real_arms(&mut arena, f32_type, is_below_four, first_input, four).unwrap();
    assert_eq!(arena.node(clamped_above), &ExprNode::Min(four, first_input));

    let quadrupled = arena.mul(f32_type, first_input, four);
    let undef_below_four = arena.lt(Type::Pred, undef, four);
    let [pos_root, neg_root, undef_root] = [
        (is_below_four, 0.5),
        (is_below_four, -0.5),
        (undef_below_four, 0.5),
    ]
    .map(|(condition, factor)| {
        let guarded = arena.select(f32_type, condition, quadrupled, first_input);
        let root = arena.sqrt(f32_type, guarded);
        let scale = arena.float_from_f64(factor).unwrap();
        let scaled = arena.mul(f32_type, scale, root);
        select::real_arms(&mut arena, f32_type, condition, scaled, root)
    });
    assert_eq!(arena.node(pos_root.unwrap()), &ExprNode::Sqrt(first_input));
    assert_eq!([neg_root, undef_root], [None, None]);

    let is_equal = arena.eq(Type::Pred, first_input, second_input);
    let repeated_first = arena.input_element(array_name, 0);
    let undef_is_zero = arena.eq(Type::Pred, undef, zero);
    assert_eq!(
        select::equal_arms(&arena, is_equal, second_input, repeated_first),
        Some(repeated_first)
    );
    assert_eq!(select::equal_arms(&arena, undef_is_zero, undef, zero), None);
    assert_eq!(
        select::real_arms(&mut arena, f32_type, is_equal, second_input, first_input),
        None
    );
}

#[test]
fn bit_and_exponent_lifters_preserve_undefined_operands() {
    let mut arena = ExprArena::new();
    let f32_type = Type::Float(Width(32));
    let b32_type = Type::Bits(Width(32));
    let array_name = arena.intern_string("a");
    let input = arena.input_element(array_name, 0);
    let undef = arena.undefined();

    let self_eq = compare::bits_equality(&mut arena, FloatFormat::F32, true, undef, undef)
        .unwrap()
        .unwrap();
    assert_eq!(arena.as_bool(self_eq), None);

    let undef_bf16_exp = float_fields::bf16_field(&mut arena, undef, 0x7f80);
    let max_bf16_exp = arena.int(0x7f80);
    let bf16_eq =
        float_fields::compare_bf16_field(&mut arena, true, undef_bf16_exp, max_bf16_exp).unwrap();
    assert_eq!(arena.as_bool(bf16_eq), None);

    let zero_real = arena.float_from_f64(0.0).unwrap();
    let two_real = arena.float_from_f64(2.0).unwrap();
    let zero_word = arena.int(0);
    let minus_two_word = arena.int(i64::from(-2i32 as u32));
    let defined_cond = arena.lt(Type::Pred, input, two_real);
    let undef_cond = arena.lt(Type::Pred, undef, two_real);
    let [collapsed, preserved] = [defined_cond, undef_cond].map(|condition| {
        let arg_shift = arena.select(f32_type, condition, two_real, zero_real);
        let shifted_arg = arena.add(f32_type, input, arg_shift);
        let base_exp = arena.exp2(f32_type, shifted_arg);
        let exp_shift = arena.select(b32_type, condition, minus_two_word, zero_word);
        exponent::scale_by_power_of_two(&mut arena, f32_type, base_exp, exp_shift).unwrap()
    });

    assert_eq!(arena.node(collapsed), &ExprNode::Exp2(input));
    let dependence = arena.undefined_dependence();
    for bad_node in [self_eq, bf16_eq, preserved] {
        assert!(dependence[bad_node]);
    }
}

// Test that `lut::evaluate` folds concrete integer words through the truth table while leaving
// float constants symbolic without truncating them to integer bitmasks.
#[test]
fn lut_folds_integer_words_and_leaves_float_constants_symbolic() {
    let mut arena = ExprArena::new();
    let word_a = arena.int(0b1010);
    let word_b = arena.int(0b1100);
    let zero = arena.int(0);

    // Table `0xc0` computes `a & b`.
    let folded_out = lut::evaluate(&mut arena, 0xc0, [word_a, word_b, zero]);
    let lut::LutValue::Word(folded) = folded_out else {
        panic!("expected concrete word result");
    };
    assert_eq!(arena.as_int_const(folded), Some(0b1000));

    let one_point_five = arena.float_from_f64(1.5).unwrap();
    let all_ones = arena.int(i64::from(u32::MAX));
    let unfolded_out = lut::evaluate(&mut arena, 0xc0, [one_point_five, all_ones, zero]);
    let lut::LutValue::Word(unfolded) = unfolded_out else {
        panic!("expected symbolic word result");
    };
    assert_eq!(arena.as_int_const(unfolded), None);
}
