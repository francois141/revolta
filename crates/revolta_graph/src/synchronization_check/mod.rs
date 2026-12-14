//! [`separation`] checks generation membership using the execution order from [`crate::happens_before`].
//! The producer's [`PREFIX`](crate::custom_rules::prefix) checks establish that all updates
//! have been applied when a generation completes.

pub(crate) mod counter;
pub(crate) mod separation;
