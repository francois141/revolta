use id_collections::{Id, IdVec};

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct Position(pub u32);

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct VectorClock<I: Id> {
    positions: IdVec<I, Position>,
}

impl<I: Id> VectorClock<I> {
    pub fn zero(components: usize) -> Self {
        Self {
            positions: IdVec::from_vec(vec![Position(0); components]),
        }
    }

    pub fn position(&self, component: I) -> Position {
        self.positions[component]
    }

    pub fn tick(&mut self, component: I) -> Position {
        let position = &mut self.positions[component];
        position.0 = position.0.checked_add(1).expect("vector clock overflow");
        *position
    }

    pub fn advance_to(&mut self, component: I, position: Position) {
        let current = &mut self.positions[component];
        *current = (*current).max(position);
    }

    pub fn join(&mut self, other: &Self) {
        self.combine(other, Position::max);
    }

    pub fn meet(&mut self, other: &Self) {
        self.combine(other, Position::min);
    }

    fn combine(&mut self, other: &Self, merge: impl Fn(Position, Position) -> Position) {
        assert_eq!(
            self.positions.len(),
            other.positions.len(),
            "vector clock size mismatch"
        );

        for (current, &incoming) in self.positions.values_mut().zip(other.positions.values()) {
            *current = merge(*current, incoming);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[id_collections::id_type]
    struct Actor(u32);

    #[test]
    fn advancing_one_component_preserves_the_others_and_never_moves_backwards() {
        let mut clock = VectorClock::zero(2);
        assert_eq!(clock.tick(Actor(0)), Position(1));
        assert_eq!(clock.position(Actor(1)), Position(0));

        clock.advance_to(Actor(1), Position(5));
        clock.advance_to(Actor(1), Position(3));
        assert_eq!(clock.tick(Actor(1)), Position(6));
        assert_eq!(clock.position(Actor(0)), Position(1));
    }

    #[test]
    fn join_takes_the_maximum_of_each_component() {
        let mut first = VectorClock::zero(2);
        first.tick(Actor(0));
        let mut second = first.clone();

        first.tick(Actor(0));
        second.tick(Actor(1));
        first.join(&second);

        assert_eq!(first.position(Actor(0)), Position(2));
        assert_eq!(first.position(Actor(1)), Position(1));
        assert_eq!(second.position(Actor(0)), Position(1));
    }

    #[test]
    fn meet_keeps_only_the_common_prefix_of_each_component() {
        let mut first = VectorClock::zero(2);
        first.tick(Actor(0));
        let mut second = first.clone();
        first.tick(Actor(0));
        second.tick(Actor(1));

        first.meet(&second);

        assert_eq!(first.position(Actor(0)), Position(1));
        assert_eq!(first.position(Actor(1)), Position(0));
    }

    #[test]
    #[should_panic(expected = "vector clock size mismatch")]
    fn different_clock_sizes_cannot_be_joined() {
        VectorClock::<Actor>::zero(1).join(&VectorClock::zero(2));
    }

    #[test]
    #[should_panic(expected = "vector clock overflow")]
    fn ticking_cannot_wrap_to_zero() {
        let mut clock = VectorClock::zero(1);
        clock.advance_to(Actor(0), Position(u32::MAX));
        clock.tick(Actor(0));
    }
}
