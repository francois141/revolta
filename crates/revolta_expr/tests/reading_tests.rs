use revolta_expr::arithmetic::{same_value, select};
use revolta_expr::symbolic_full::{ExprArena, ExprNode, Type, Width};

// Test that ordering selects against constants lift to `Max` / `Min` while equality selects
// collapse to the fallback arm.
#[test]
fn select_readings_lift_constant_clamps_and_collapse_equal_arms() {
    let mut arena = ExprArena::new();
    let f32_type = Type::Float(Width(32));
    let array_name = arena.intern_string("a");
    let first_input = arena.input_element(array_name, 0);
    let second_input = arena.input_element(array_name, 1);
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

    let is_equal = arena.eq(Type::Pred, first_input, second_input);
    assert_eq!(
        select::equal_arms(&arena, is_equal, second_input, first_input),
        Some(first_input)
    );
    assert_eq!(
        select::real_arms(&mut arena, f32_type, is_equal, second_input, first_input),
        None
    );
}

/// Two sums built separately from the same operands in the same order are one value however
/// deep they are; a different operand at the bottom makes another.
#[test]
fn same_value_compares_whole_operations_in_operand_order() {
    let mut arena = ExprArena::new();
    let a = arena.intern_string("a");
    let elements: Vec<_> = (0..12).map(|i| arena.input_element(a, i)).collect();
    let sum = |arena: &mut ExprArena, first| {
        let start = arena.input_element(a, first);
        elements[1..]
            .iter()
            .fold(start, |acc, &x| arena.add(Type::Real, acc, x))
    };
    let (one, other, different) = (sum(&mut arena, 0), sum(&mut arena, 0), sum(&mut arena, 1));
    assert!(same_value(&arena, one, other));
    assert!(!same_value(&arena, one, different));
}
