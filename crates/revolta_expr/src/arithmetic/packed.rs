pub fn merge_disjoint_lane<T: Copy>(left: T, right: T, is_zero: impl Fn(T) -> bool) -> Option<T> {
    if is_zero(right) {
        Some(left)
    } else if is_zero(left) {
        Some(right)
    } else {
        None
    }
}

pub fn merge_disjoint<T: Copy, const N: usize>(
    mut left: [T; N],
    right: [T; N],
    is_zero: impl Fn(T) -> bool,
) -> Option<[T; N]> {
    for (dst, src) in left.iter_mut().zip(right) {
        *dst = merge_disjoint_lane(*dst, src, &is_zero)?;
    }
    Some(left)
}

pub fn mask_lane<T>(value: T, mask: i64, all_ones: i64, zero: T) -> Option<T> {
    if mask == 0 {
        Some(zero)
    } else if mask == all_ones {
        Some(value)
    } else {
        None
    }
}

pub fn mask_lanes<T: Copy, const N: usize>(
    mut values: [T; N],
    masks: [i64; N],
    all_ones: i64,
    zero: T,
) -> Option<[T; N]> {
    for lane in 0..N {
        values[lane] = mask_lane(values[lane], masks[lane], all_ones, zero)?;
    }

    Some(values)
}
