use crate::symbolic_full::ExprId;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct UnavailableByte(pub u8);

pub fn bytes(
    words: [[Option<ExprId>; 4]; 2],
    [a, b, c, d]: [u8; 4],
) -> Result<[ExprId; 4], UnavailableByte> {
    let bytes = words.as_flattened();
    let pick = |index: u8| match bytes.get(usize::from(index)) {
        Some(Some(value)) => Ok(*value),
        _ => Err(UnavailableByte(index)),
    };

    Ok([pick(a)?, pick(b)?, pick(c)?, pick(d)?])
}

pub fn halves(
    [[a, b], [c, d]]: [[Option<ExprId>; 2]; 2],
    [lo0, lo1, hi0, hi1]: [u8; 4],
) -> Option<[ExprId; 2]> {
    let pick = |pair: [u8; 2]| match pair {
        [0, 1] => a,
        [2, 3] => b,
        [4, 5] => c,
        [6, 7] => d,
        _ => None,
    };

    Some([pick([lo0, lo1])?, pick([hi0, hi1])?])
}
