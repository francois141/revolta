use id_collections::id_type;

/// Event IDs give trace order. Comparing them cannot establish happens-before.
#[id_type]
pub struct EventId(pub u32);

#[id_type]
pub struct ThreadIdx(pub u32);

#[id_type]
pub struct ProgramPoint(pub u32);

#[id_type]
pub struct AccessId(pub u32);

#[id_type]
pub struct CommutingGroupId(u32);

#[id_type]
pub struct ValueId(pub u32);

#[id_type]
pub struct SyncObjectId(pub u32);

#[id_type]
pub struct GenerationId(pub u32);

#[id_type]
pub struct AsyncOpId(pub u32);

#[id_type]
pub struct CheckId(pub u32);
