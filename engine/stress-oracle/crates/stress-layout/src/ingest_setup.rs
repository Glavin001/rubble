//! The contact ingest's buffers as data (stress-gpu `ingest.rs`, `shaders/coupling.slang`;
//! engine/docs/world-on-cuda.md C6): its records, every buffer it owns by a stable id with
//! its size and first contents, and the order its kernels bind them in ([`BINDINGS`]). A
//! host makes what [`setup`] lists; its passes' parameters are the plan's
//! (`plan::ingest`, `Cmd::Params`).

use crate::fracture_setup::{Access, BufferSpec, Init, Kind};

/// What the coupling knows of an engine collider (coupling.slang `ColliderInfo`).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, bytemuck::Pod, bytemuck::Zeroable)]
pub struct ColliderInfo {
    /// (GPU chunk or `NONE`, body code, kind, chunk side taken (0/1)).
    pub a: [u32; 4],
    /// (mass (inf: anchored or static), Young's modulus, radius, -) as the other side of
    /// a contact sees this collider's body.
    pub b: [f32; 4],
}

pub const NONE: u32 = u32::MAX;
pub const KIND_SKIP: u32 = 0;
pub const KIND_STATIC: u32 = 1;
pub const KIND_BODY: u32 = 2;

/// A chunk-side record or a manifold (coupling.slang `Record`): `ids` = (GPU chunk,
/// other body code, slot, valid); `point` (w: |impulse| summed); `impulse` (w: closing
/// speed, impulse-weighted); `other` (mass, modulus, radius).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, bytemuck::Pod, bytemuck::Zeroable)]
pub struct Record {
    pub ids: [u32; 4],
    pub point: [f32; 4],
    pub impulse: [f32; 4],
    pub other: [f32; 4],
    /// The contact's identity (coupling.slang `Record::key`): substep, this side's
    /// collider, the other's, feature id * 2 + side.
    pub key: [u32; 4],
}

/// A pass's parameters (coupling.slang `IngestParams`; the plan's `Cmd::Params` words).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, bytemuck::Pod, bytemuck::Zeroable)]
pub struct IngestParams {
    pub row_offset: u32,
    pub max_rows: u32,
    pub substep: u32,
    pub chunk_count: u32,
    pub record_count: u32,
    pub max_bodies: u32,
    pub h: f32,
    pub gate: u32,
}

/// An engine body (engine-schema `BodyState`), bytes.
pub const BODY_BYTES: u64 = 112;

/// A buffer the ingest owns.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum Buffer {
    /// Bound in the gate's slot by a pass without the quiet gate.
    NoGate,
    /// The engine's bodies at the frame's start.
    StartBodies,
    /// The collider table (by engine collider id).
    ColliderInfo,
    Records,
    Sort,
    Manifolds,
    Counts,
    /// Per substep, the engine's contact rows.
    RowCounts,
    /// Per block of 1024 chunks, the scan's block totals and starts.
    ScanBlocks,
    /// Bound in the awake list's, the solver points' and the vehicle pool's slots by a pass
    /// without them.
    NoAwake,
    /// The prep kernels' workgroup counts as indirect arguments (`plan::ingest::IND_*`).
    Indirect,
}

impl Buffer {
    pub const ALL: [Buffer; 11] = [Buffer::NoGate, Buffer::StartBodies, Buffer::ColliderInfo, Buffer::Records, Buffer::Sort, Buffer::Manifolds, Buffer::Counts, Buffer::RowCounts, Buffer::ScanBlocks, Buffer::NoAwake, Buffer::Indirect];
}

/// A binding slot of the ingest's kernels (`coupling.slang`), in [`BINDINGS`] order.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Bind {
    /// The pass's parameters (a uniform per pass: `Cmd::Params`).
    Params,
    /// The engine's contacts, colliders, bodies (substep end) and step counters.
    Contacts,
    Colliders,
    Bodies,
    StartBodies,
    Counters,
    ColliderInfo,
    Records,
    Sort,
    Manifolds,
    Counts,
    RowCounts,
    ScanBlocks,
    /// The quiet gate's sizes (a gated merge: the fracture's), else [`Buffer::NoGate`].
    Gate,
    /// The engine's awake body indices (`begin_frame_active`), else [`Buffer::NoAwake`].
    AwakeList,
    /// The engine's contacts again, as its persistent storage's meta.
    ContactMeta,
    /// The engine's persistent solver points (a persistent substep), else [`Buffer::NoAwake`].
    SolverPoints,
    /// The engine's vehicle pool (the wheels' pass, `plan::ingest::wheels`), else
    /// [`Buffer::NoAwake`].
    VehiclePool,
}

/// The coupling module's binding slots, in order.
pub const BINDINGS: [Bind; 18] = [
    Bind::Params,
    Bind::Contacts,
    Bind::Colliders,
    Bind::Bodies,
    Bind::StartBodies,
    Bind::Counters,
    Bind::ColliderInfo,
    Bind::Records,
    Bind::Sort,
    Bind::Manifolds,
    Bind::Counts,
    Bind::RowCounts,
    Bind::ScanBlocks,
    Bind::Gate,
    Bind::AwakeList,
    Bind::ContactMeta,
    Bind::SolverPoints,
    Bind::VehiclePool,
];

impl Bind {
    pub const fn access(self) -> Access {
        match self {
            Bind::Params => Access::Uniform,
            Bind::Contacts | Bind::Colliders | Bind::Bodies | Bind::Counters | Bind::ColliderInfo | Bind::AwakeList | Bind::ContactMeta | Bind::SolverPoints | Bind::VehiclePool => Access::Read,
            Bind::StartBodies | Bind::Records | Bind::Sort | Bind::Manifolds | Bind::Counts | Bind::RowCounts | Bind::ScanBlocks | Bind::Gate => Access::ReadWrite,
        }
    }

    /// The ingest's own buffer in the slot (the gate's when ungated); `None`: the pass's
    /// parameters or the engine's.
    pub const fn own(self) -> Option<Buffer> {
        Some(match self {
            Bind::StartBodies => Buffer::StartBodies,
            Bind::ColliderInfo => Buffer::ColliderInfo,
            Bind::Records => Buffer::Records,
            Bind::Sort => Buffer::Sort,
            Bind::Manifolds => Buffer::Manifolds,
            Bind::Counts => Buffer::Counts,
            Bind::RowCounts => Buffer::RowCounts,
            Bind::ScanBlocks => Buffer::ScanBlocks,
            Bind::Gate => Buffer::NoGate,
            Bind::AwakeList | Bind::SolverPoints | Bind::VehiclePool => Buffer::NoAwake,
            Bind::Params | Bind::Contacts | Bind::Colliders | Bind::Bodies | Bind::Counters | Bind::ContactMeta => return None,
        })
    }
}

const EMPTY_TABLE: [ColliderInfo; 1] = [ColliderInfo { a: [NONE, NONE, KIND_SKIP, 0], b: [0.0; 4] }];

/// The collider table as written: one skipped entry for none.
pub fn table(colliders: &[ColliderInfo]) -> &[ColliderInfo] {
    if colliders.is_empty() {
        &EMPTY_TABLE
    } else {
        colliders
    }
}

/// The collider table's bytes with room for `capacity` colliders (at least the host's).
pub fn table_bytes(colliders: usize, capacity: u32) -> u64 {
    (std::mem::size_of::<ColliderInfo>() * colliders.max(capacity as usize).max(1)) as u64
}

/// A zeroed storage buffer of at least 16 bytes.
fn zeroed(buf: Buffer, label: &'static str, bytes: u64) -> BufferSpec<Buffer> {
    BufferSpec { buf, label, size: bytes.max(16), kind: Kind::Storage, init: Init::Zeroed }
}

/// The per-substep buffers (records, their sort, the manifolds), made anew when the
/// substeps grow.
pub fn per_substep(max_rows: u32, max_substeps: u32, chunk_count: u32) -> [BufferSpec<Buffer>; 3] {
    let records = (2 * max_rows as u64 * max_substeps as u64).max(1);
    let n = chunk_count as u64;
    let record = std::mem::size_of::<Record>() as u64;
    [zeroed(Buffer::Records, "ingest records", record * records), zeroed(Buffer::Sort, "ingest sort", 4 * (2 * n + 1 + records)), zeroed(Buffer::Manifolds, "ingest manifolds", record * records)]
}

/// An ingest for up to `max_substeps` engine substeps per frame of up to `max_rows`
/// contact rows each, into `chunk_count` GPU chunks, for an engine of `max_bodies` bodies;
/// `colliders` is the collider table. Every buffer, in [`Buffer::ALL`] order.
pub fn setup(max_rows: u32, max_substeps: u32, max_bodies: u32, chunk_count: u32, colliders: &[ColliderInfo]) -> Vec<BufferSpec<Buffer>> {
    let n = chunk_count as u64;
    let mut table_bytes: Vec<u8> = bytemuck::cast_slice(table(colliders)).to_vec();
    if table_bytes.len() < 16 {
        table_bytes.resize(16, 0);
    }
    let [records, sort, manifolds] = per_substep(max_rows, max_substeps, chunk_count);
    vec![
        zeroed(Buffer::NoGate, "ingest no gate", 16),
        zeroed(Buffer::StartBodies, "ingest start bodies", BODY_BYTES * max_bodies as u64),
        BufferSpec { buf: Buffer::ColliderInfo, label: "ingest collider info", size: table_bytes.len() as u64, kind: Kind::Storage, init: Init::Bytes(table_bytes) },
        records,
        sort,
        manifolds,
        zeroed(Buffer::Counts, "ingest counts", 4 * (2 * n + 1)),
        zeroed(Buffer::RowCounts, "ingest row counts", 4 * 1024),
        zeroed(Buffer::ScanBlocks, "ingest scan blocks", 4 * n.div_ceil(1024)),
        zeroed(Buffer::NoAwake, "ingest no awake", 16),
        BufferSpec { buf: Buffer::Indirect, label: "ingest indirect", size: crate::plan::ingest::INDIRECT_BYTES, kind: Kind::Indirect, init: Init::Zeroed },
    ]
}
