//! [`conflict`] checks overlapping effects against the memory order from [`crate::happens_before`]
//! and the producer's [`declared`] order. If either effect writes, the pair must be ordered
//! unless the effects commute.

pub(crate) mod conflict;
pub(crate) mod declared;
