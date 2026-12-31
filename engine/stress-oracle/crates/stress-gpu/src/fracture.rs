//! GPU-resident bond-graph fracture over a rigid engine with fixed slots
//! (`shaders/fracture.slang`, engine/docs/stress-threshold-gpu.md): the threshold profile's
//! frame without the host. Every chunk's colliders keep their engine slots for good and the
//! engine holds a body slot for as many bodies as there can be, so a split allocates
//! nothing: each broken body's largest piece keeps the body (the minimum edit), every other
//! piece takes a free slot, and the chunks' colliders are re-parented in place.
//!
//! A frame is recorded into the caller's encoder: the loads and breaks, then a one-thread
//! gate that sizes every split kernel's indirect dispatch (zero when no bond broke). Nothing
//! is read back to run it; [`GpuFracture::counters`] is a diagnostic read.
//!
//! [`reference_split`] is the same split on the host (f64), for the tests: the topology and
//! the slots must match exactly, the mass properties to f32.

use crate::gpu::{groups, Binding, Gpu, Kernel};
use crate::ingest::{EngineBuffers, EngineIngest, NONE};
use crate::shaders;
use stress_layout::plan::{self, arg, Buf, Cmd};
use stress_layout::fracture::{CrushParams, FractureParams, BODY_WORDS, CS_STATE, LP_CHUNK};
pub use stress_layout::fracture::{StrikeWindow, WindowStriker, WindowTables, ERROR_WINDOW, NEAR_LAST, WINDOW_PIECES, WINDOW_ROUND, WINDOW_SIDES, 
    Base, Capacity, ChunkRecord, Counters, CrushTables, Events, ExtTables, FractureTables, FrameRecord, Layout, PartRecord, Shot, ShotPart, COUNTER_WORDS, CRUSH_ERROR_EVENTS, CRUSH_ERROR_FRAGMENTS, CRUSH_EVENT_WORDS, CRUSH_POOL_SPAN, C_CRUSH_EVENTS, ERROR_EVENTS, INFO_SUPPORT, LP_BODY, LP_CHUNK as LP_CHUNK_WORDS, MAX_SHOTS,
};
use stress_layout::fracture_setup::{self as setup, Bind, Buffer};
use stress_layout::fracture_writes::{self as writes, FrameState, Write};

// The fracture's plain data (its tables, room, layout and uniforms' records) lives in
// stress-layout (`stress_layout::fracture`), its buffers as data in `fracture_setup` and the
// host's writes in `fracture_writes`: this host allocates, writes and dispatches them.

/// A crush, as `fr_crush_apply` records it (rubble's frame, Y up).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CrushEvent {
    pub chunk: u32,
    /// Its first fragment's index in the pool (`CrushTables::pool`); `None`: removed.
    pub first_fragment: Option<u32>,
    /// 1 contact loads, 2 a predicted strike, 3 a blast window, 4 the support-loss flow
    /// (loads through its bonds).
    pub cause: u32,
    /// Its body as the split left it (alone): solver position, orientation, velocities.
    pub position: [f32; 3],
    pub orientation: [f32; 4],
    pub linear_velocity: [f32; 3],
    pub angular_velocity: [f32; 3],
    pub mass: f32,
    pub volume: f32,
    /// The highest (p, q) it met (Pa).
    pub peak_pressure: f32,
    pub peak_deviator: f32,
    /// Each fragment's half extents (its box frame); zero when removed.
    pub fragment_half: [f32; 3],
}

impl CrushEvent {
    /// `count` events from their words (`GpuFracture::crush_events_range`).
    pub fn decode(words: &[[f32; 4]], count: u32) -> Vec<CrushEvent> {
        words
            .chunks_exact(6)
            .take(count as usize)
            .map(|r| {
                let first = r[0][1].to_bits();
                CrushEvent {
                    chunk: r[0][0].to_bits(),
                    first_fragment: (first != u32::MAX).then_some(first),
                    cause: r[0][2].to_bits() & 0xf,
                    position: [r[1][0], r[1][1], r[1][2]],
                    mass: r[1][3],
                    orientation: r[2],
                    linear_velocity: [r[3][0], r[3][1], r[3][2]],
                    peak_pressure: r[3][3],
                    angular_velocity: [r[4][0], r[4][1], r[4][2]],
                    peak_deviator: r[4][3],
                    fragment_half: [r[5][0], r[5][1], r[5][2]],
                    volume: r[5][3],
                }
            })
            .collect()
    }
}

const ARGS: u64 = arg::COUNT;
const ARG_CHUNKS: u64 = arg::CHUNKS;
const ARG_BONDS: u64 = arg::BONDS;
const ARG_BODIES: u64 = arg::BODIES;
const ARG_SCAN_CHUNKS: u64 = arg::SCAN_CHUNKS;
const ARG_SCAN_BODIES: u64 = arg::SCAN_BODIES;
const ARG_ONE: u64 = arg::ONE;
const ARG_CS_BODIES: u64 = arg::CS_BODIES;
const ARG_CS_ROWS: u64 = arg::CS_ROWS;
const ARG_CS_PICK: u64 = arg::CS_PICK;
const ARG_CS_LIST: u64 = arg::CS_LIST;
const ARG_CS_CHUNKS: u64 = arg::CS_CHUNKS;
const ARG_CS_BONDS: u64 = arg::CS_BONDS;
const ARG_CS_SLOTS: u64 = arg::CS_SLOTS;
const ARG_CS_SAVE: u64 = arg::CS_SAVE;
const ARG_CRUSH_CHUNKS: u64 = arg::CRUSH_CHUNKS;
const ARG_CRUSH_SCAN: u64 = arg::CRUSH_SCAN;
const ARG_CRUSH_ONE: u64 = arg::CRUSH_ONE;
// The quiet gate's (`fr_quiet`, coupling.slang `ingest_gate`): the frame's loads and
// threshold breaks; the ingest's own slots follow (19..23), then the gate's state.
const ARG_Q_CHUNKS: u64 = arg::Q_CHUNKS;
const ARG_Q_BONDS: u64 = arg::Q_BONDS;
const ARG_Q_STATE: u64 = arg::Q_STATE;
// The frame's strike and crush gates' (`fr_strike_gate`, `fr_crush_bonds_gate`).
const ARG_STRIKE_CHUNKS: u64 = arg::STRIKE_CHUNKS;
const ARG_STRIKE_BONDS: u64 = arg::STRIKE_BONDS;
const ARG_STRIKE_BODIES: u64 = arg::STRIKE_BODIES;
const ARG_STRIKE_SHOTS: u64 = arg::STRIKE_SHOTS;
const ARG_STRIKE_ONE: u64 = arg::STRIKE_ONE;
const ARG_STRIKE_IL_RUN: u64 = arg::STRIKE_IL_RUN;
const ARG_STRIKE_GI_SOLVE: u64 = arg::STRIKE_GI_SOLVE;
const ARG_CRUSH_BONDS: u64 = arg::CRUSH_BONDS;
const ARG_CRUSH_MARK: u64 = arg::CRUSH_MARK;


/// An in-step contact strike's record (`fr_cs_record`), per body slot struck in the last
/// step that had one: the contact point and the direction the striker pushes in (the
/// stress frame), its closing speed, the strike's effective mass and impulse `J = m_eff v`,
/// the load path's peak force `pi J / (2 tau)` and the threshold rule's Hertz force `J /
/// tau`, the striker's face radius, modulus, mass and body, the struck chunk, and when within
/// the step the two meet (s).
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct ContactStrike {
    pub contact: [f32; 3],
    pub peak: f32,
    pub direction: [f32; 3],
    pub speed: f32,
    pub m_eff: f32,
    pub face: f32,
    pub modulus: f32,
    pub body: u32,
    pub chunk: u32,
    pub hertz: f32,
    pub mass: f32,
    pub t_in: f32,
}

impl ContactStrike {
    pub fn impulse(&self) -> f32 {
        self.m_eff * self.speed
    }
}

/// An analytic strike's record (`fr_il_strike`), per body slot struck this frame.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct StrikeRecord {
    pub thickness: f32,
    pub ballistic_speed: f32,
    pub residual_speed: f32,
    /// Bits: 1 damage, 2 crater, 4 spall, 8 perforate.
    pub outcome: u32,
    pub crater_depth: f32,
    pub spall_depth: f32,
    pub contact_radius: f32,
    pub ballistic_energy: f32,
}

/// The fracture module's binding slots (`stress_layout::fracture_setup::BINDINGS`).
const BINDINGS: [Binding; setup::BINDINGS.len()] = {
    let mut out = [Binding::Uniform; setup::BINDINGS.len()];
    let mut i = 0;
    while i < out.len() {
        out[i] = match setup::BINDINGS[i].access() {
            setup::Access::Uniform => Binding::Uniform,
            setup::Access::Read => Binding::Storage,
            setup::Access::ReadWrite => Binding::StorageRw,
        };
        i += 1;
    }
    out
};

/// The entry points only chunk crushing runs (`FractureTables::crush`): built only with
/// it, so a fracture without crushing needs no more storage buffers per stage than its
/// core kernels bind (8, WebGPU's default limit; `fr_crush_apply` binds 10).
pub const CRUSH_ENTRIES: [&str; 14] = [
    "fr_crush_loads",
    "fr_strike_crush",
    "fr_crush_bill",
    "fr_crush_push",
    "fr_crush_bonds",
    "fr_crush_bonds_gate",
    "fr_crush_mark",
    "fr_crush_gate",
    "fr_crush_apply",
    "fr_crush_end",
    "fr_crush_blast",
    "fr_strike_patch",
    "fr_strike_cover",
    "fr_strike_claim",
];

/// The entry points only the load path, the analytic strike and the in-step contact
/// fracture run (`FractureTables::load_model`, `strike_model`, `contact_sweeps`): built only
/// with one of them, so the threshold rule needs no more storage buffers per stage than its
/// core kernels bind (8, WebGPU's default limit; `fr_cs_solve` binds 10).
pub const MODEL_ENTRIES: [&str; 55] = [
    "fr_gi_begin",
    "fr_gi_solve",
    "fr_lp_view",
    "fr_lp_view_force",
    "fr_lp_clear",
    "fr_lp_sum",
    "fr_lp_relief",
    "fr_lp_block",
    "fr_lp_along",
    "fr_lp_restart",
    "fr_lp_sweep_even",
    "fr_lp_sweep_odd",
    "fr_lp_breaks",
    "fr_il_first_reset",
    "fr_il_first",
    "fr_il_begin",
    "fr_il_tube_count",
    "fr_il_tube_base",
    "fr_il_tube_collect",
    "fr_il_run",
    "fr_il_strike",
    "fr_il_mark",
    "fr_il_breaks",
    "fr_il_carry",
    "fr_cs_begin",
    "fr_cs_contacts",
    "fr_cs_pick_a",
    "fr_cs_pick_b",
    "fr_cs_pick_c",
    "fr_cs_pick_d",
    "fr_cs_record",
    "fr_cs_hertz",
    "fr_cs_count",
    "fr_cs_base",
    "fr_cs_collect",
    "fr_cs_gate",
    "fr_cs_solve",
    "fr_cs_gate2",
    "fr_cs_save",
    "fr_cs_fix",
    "fr_cs_clean",
    "fr_csl_begin",
    "fr_csl_tube_count",
    "fr_csl_tube_base",
    "fr_csl_tube_collect",
    "fr_csl_run",
    "fr_csl_strike",
    "fr_csl_mark",
    "fr_csl_breaks",
    "fr_csl_carry",
    "fr_gp_pieces",
    "fr_gp_mass",
    "fr_gp_carry",
    "fr_gp_striker",
    "fr_gp_clean",
];

/// The entry points only the strike window runs (`FractureTables::window`): built only with it.
pub const WINDOW_ENTRIES: [&str; 29] = [
    "fr_sw_clear",
    "fr_sw_find",
    "fr_sw_strikers",
    "fr_sw_mask",
    "fr_sw_path",
    "fr_sw_reach",
    "fr_sw_key",
    "fr_sw_index",
    "fr_sw_touches",
    "fr_sw_near",
    "fr_sw_count",
    "fr_sw_pack",
    "fr_sw_tie",
    "fr_sw_touch",
    "fr_sw_meets",
    "fr_sw_sort",
    "fr_sw_gate",
    "fr_sw_tiles",
    "fr_sw_beside",
    "fr_sw_twin",
    "fr_sw_run",
    "fr_sw_breaks",
    "fr_sw_rows_a",
    "fr_sw_rep",
    "fr_sw_sum",
    "fr_sw_apply",
    "fr_sw_leave",
    "fr_sw_rows_b",
    "fr_sw_clean",
];

/// What a group of the strike window's keeps in its own memory (strike_tiles.slangh `g_sw_*`).
const WINDOW_GROUP_BYTES: u32 = 32 << 10;

/// The groups of a launch the window's pieces are shared out to at first; where a device does not
/// run as many side by side, the kernels go on with fewer (strike_tiles.slangh `fr_sw_beside`).
/// `STRESS_WINDOW_GROUPS` asks for another number (tests).
fn window_groups() -> u32 {
    std::env::var("STRESS_WINDOW_GROUPS").ok().and_then(|v| v.parse().ok()).unwrap_or(40).clamp(1, stress_layout::fracture::SW_TILES)
}

/// Every fracture entry point (`fracture.slang`), crush ones included.
/// `fr_il_run`'s groups per row (`fracture.slang` `IL_RUN_ROW`).
#[allow(dead_code)]
const IL_RUN_ROW: u32 = plan::RUN_ROW;

pub fn entries() -> &'static [&'static str] {
    &ENTRIES
}

const ENTRIES: [&str; 141] = [
    "fr_loads",
    "fr_breaks",
    "fr_gate",
    "fr_uf_init",
    "fr_body_init",
    "fr_uf_union",
    "fr_uf_flatten",
    "fr_best_count",
    "fr_best_root",
    "fr_mark",
    "fr_scan_blocks",
    "fr_scan_top",
    "fr_scan_add",
    "fr_freelist",
    "fr_assign",
    "fr_piece",
    "fr_commit",
    "fr_reparent",
    "fr_body_clear",
    "fr_view_chunks",
    "fr_view_shots",
    "fr_view_bonds",
    "fr_strike_reset",
    "fr_strike_bounds",
    "fr_strike_find",
    "fr_strike_entry",
    "fr_strike_nearest",
    "fr_strike_force",
    "fr_strike_breaks",
    "fr_events_reset",
    "fr_lp_clear",
    "fr_lp_sum",
    "fr_lp_relief",
    "fr_lp_block",
    "fr_lp_along",
    "fr_lp_restart",
    "fr_lp_sweep_even",
    "fr_lp_sweep_odd",
    "fr_lp_breaks",
    "fr_il_first_reset",
    "fr_il_first",
    "fr_il_begin",
    "fr_il_tube_count",
    "fr_il_tube_base",
    "fr_il_tube_collect",
    "fr_il_run",
    "fr_il_strike",
    "fr_il_mark",
    "fr_il_breaks",
    "fr_il_carry",
    "fr_cs_begin",
    "fr_cs_contacts",
    "fr_cs_pick_a",
    "fr_cs_pick_b",
    "fr_cs_pick_c",
    "fr_cs_pick_d",
    "fr_cs_record",
    "fr_cs_hertz",
    "fr_cs_count",
    "fr_cs_base",
    "fr_cs_collect",
    "fr_cs_gate",
    "fr_cs_solve",
    "fr_cs_gate2",
    "fr_cs_save",
    "fr_cs_fix",
    "fr_cs_clean",
    "fr_csl_begin",
    "fr_csl_tube_count",
    "fr_csl_tube_base",
    "fr_csl_tube_collect",
    "fr_csl_run",
    "fr_csl_strike",
    "fr_csl_mark",
    "fr_csl_breaks",
    "fr_csl_carry",
    "fr_gp_pieces",
    "fr_gp_mass",
    "fr_gp_carry",
    "fr_gp_striker",
    "fr_gp_clean",
    "fr_crush_loads",
    "fr_strike_crush",
    "fr_crush_bill",
    "fr_crush_push",
    "fr_crush_bonds",
    "fr_crush_mark",
    "fr_crush_gate",
    "fr_crush_apply",
    "fr_crush_end",
    "fr_crush_blast",
    "fr_strike_patch",
    "fr_strike_cover",
    "fr_strike_claim",
    "fr_host_breaks",
    "fr_frame_begin",
    "fr_quiet",
    "fr_lp_view",
    "fr_lp_view_force",
    "fr_stress_clear",
    "fr_stress_breaks",
    "fr_strike_radial",
    "fr_gi_begin",
    "fr_gi_solve",
    // The host's events (`HOST_ENTRIES`), built only with them.
    "fr_host_dirty",
    "fr_host_loads",
    "fr_host_cut",
    "fr_host_park",
    "fr_host_sum",
    "fr_host_apply",
    "fr_strike_gate",
    "fr_crush_bonds_gate",
    "fr_sw_clear",
    "fr_sw_find",
    "fr_sw_strikers",
    "fr_sw_mask",
    "fr_sw_path",
    "fr_sw_reach",
    "fr_sw_key",
    "fr_sw_index",
    "fr_sw_touches",
    "fr_sw_near",
    "fr_sw_count",
    "fr_sw_pack",
    "fr_sw_tie",
    "fr_sw_touch",
    "fr_sw_meets",
    "fr_sw_sort",
    "fr_sw_gate",
    "fr_sw_tiles",
    "fr_sw_beside",
    "fr_sw_twin",
    "fr_sw_run",
    "fr_sw_breaks",
    "fr_sw_rows_a",
    "fr_sw_rep",
    "fr_sw_sum",
    "fr_sw_apply",
    "fr_sw_leave",
    "fr_sw_rows_b",
    "fr_sw_clean",
];

pub use stress_layout::host_events::{ChunkLoad, HostTables, Removal, HOST_ENTRIES, SOLVER_SUPPORTS};

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, bytemuck::Pod, bytemuck::Zeroable)]
struct ViewParams {
    mode: u32,
    shot_count: u32,
    impactor_base: u32,
    pad0: u32,
    rest_speed: f32,
    pad1: f32,
    pad2: f32,
    pad3: f32,
}
// The set-up's view placeholder is this record, zeroed.
const _: () = assert!(std::mem::size_of::<ViewParams>() as u64 == setup::VIEW_PARAMS_BYTES);

/// What the view kernels draw from (`fracture.slang` `fr_view_*`), set once per renderer.
pub struct ViewTables {
    /// Per chunk 3 float4: (renderer object as bits, render centre (structure frame));
    /// rotation (structure frame, x, y, z, w); (material colour, surface: render.rs
    /// `material_surface`).
    pub chunks: Vec<[[f32; 4]; 3]>,
    /// The shots' engine bodies.
    pub shot_bodies: Vec<u32>,
    /// The renderer's first shot object.
    pub impactor_base: u32,
}

struct View {
    params: wgpu::Buffer,
    chunks: wgpu::Buffer,
    shots: wgpu::Buffer,
    shot_count: u32,
    impactor_base: u32,
    /// The renderer's buffers the groups bind, and the groups (chunks, shots, bonds).
    bound: Option<(wgpu::Buffer, wgpu::Buffer, [wgpu::BindGroup; 3])>,
    mode: u32,
}

/// `STRESS_FRACTURE_RECORDER=legacy`: the frame as the host recorded it before the plan
/// (`stress_layout::plan`), the reference the plan's replay is checked against.
pub(crate) fn legacy_recorder() -> bool {
    static LEGACY: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *LEGACY.get_or_init(|| std::env::var("STRESS_FRACTURE_RECORDER").is_ok_and(|v| v == "legacy"))
}

/// `STRESS_FRACTURE_SPLIT=0` (a diagnostic): bonds break, bodies never split.
fn split_on() -> bool {
    !std::env::var("STRESS_FRACTURE_SPLIT").is_ok_and(|v| v == "0")
}

fn cs_pass<'e>(encoder: &'e mut wgpu::CommandEncoder, at: Option<wgpu::ComputePassTimestampWrites<'_>>) -> wgpu::ComputePass<'e> {
    encoder.begin_compute_pass(&wgpu::ComputePassDescriptor { label: Some("contact fracture"), timestamp_writes: at })
}

/// The in-step contact fracture's timestamps (`STRESS_CS_TIMING=1`).
struct CsTiming {
    queries: wgpu::QuerySet,
    resolve: wgpu::Buffer,
    read: wgpu::Buffer,
}

const CS_STAMPS: u32 = plan::CS_STAMPS;
/// The load path's frame stages' timestamps, after the in-step pass's.
const LP_STAMPS: u32 = plan::LP_STAMPS;

impl CsTiming {
    fn new(gpu: &Gpu) -> Option<CsTiming> {
        if !std::env::var("STRESS_CS_TIMING").is_ok_and(|v| v == "1") || !gpu.device.features().contains(wgpu::Features::TIMESTAMP_QUERY) {
            return None;
        }
        let n = CS_STAMPS + LP_STAMPS;
        let queries = gpu.device.create_query_set(&wgpu::QuerySetDescriptor { label: Some("contact fracture timing"), ty: wgpu::QueryType::Timestamp, count: n });
        let resolve = gpu.device.create_buffer(&wgpu::BufferDescriptor { label: Some("contact fracture timing"), size: 256 + 8 * LP_STAMPS as u64, usage: wgpu::BufferUsages::QUERY_RESOLVE | wgpu::BufferUsages::COPY_SRC, mapped_at_creation: false });
        let read = storage_bytes(gpu, "contact fracture timing", 8 * n as u64, wgpu::BufferUsages::empty());
        Some(CsTiming { queries, resolve, read })
    }
}

pub struct GpuFracture {
    pub layout: Layout,
    /// The room it was made with.
    room: Capacity,
    /// One per `ENTRIES` entry; `None` for the crush entries without crushing.
    kernels: Vec<Option<Kernel>>,
    pub(crate) params: FractureParams,
    params_buf: wgpu::Buffer,
    scan_new: wgpu::Buffer,
    scan_free: wgpu::Buffer,
    pub chunks: wgpu::Buffer,
    pub info: wgpu::Buffer,
    pub bonds: wgpu::Buffer,
    pub parts: wgpu::Buffer,
    pub work: wgpu::Buffer,
    pub atom: wgpu::Buffer,
    pub frames: wgpu::Buffer,
    pub loads: wgpu::Buffer,
    /// The gate's sizes (`fr_gate` writes them), and their copy the indirect dispatches read
    /// (a buffer bound for writing cannot drive a dispatch in the same usage scope).
    pub sizes: wgpu::Buffer,
    pub args: wgpu::Buffer,
    pub geometry: wgpu::Buffer,
    pub shots: wgpu::Buffer,
    pub ext: wgpu::Buffer,
    pub lp: wgpu::Buffer,
    /// The stress view (`fr_lp_view`): each frame, every chunk's largest failure index by
    /// mode into `lp` at [`Layout::lp_view`], for a host to draw. Off by default; the load
    /// path only. The frame's breaks are the same with it or without.
    pub stress_view: bool,
    /// What each joint carries and how far each chunk is from balance ([`Self::set_force_view`]).
    force_view: bool,
    /// [`Self::film_window`].
    pub(crate) film: Option<crate::window_film::WindowFilm>,
    /// Per engine contact row the in-step contact fracture's saved anchors (2 float4).
    /// `STRESS_CS_TIMING=1`: its stages' timestamps.
    cs_timing: Option<CsTiming>,
    /// `RUBBLE_GPU_TRACE`: every kernel of the frame submitted alone, and named.
    trace: Option<(wgpu::Device, wgpu::Queue)>,
    /// This step's event lists were opened by the in-step contact fracture (which records
    /// its breaks and splits into them before the frame's own): the frame keeps them.
    events_opened: bool,
    /// The host's state between frames (its mirror of the GPU's frame state, the quiet
    /// gate's reset, the host's breaks not yet written): what decides its writes.
    state: FrameState,
    engine_counters: Option<wgpu::Buffer>,
    /// Chunk crushing's tables, state and params (placeholders without it).
    pub crush_tab: wgpu::Buffer,
    pub crush_rw: wgpu::Buffer,
    /// The strike window's records (a placeholder without it), and its substeps' numbers.
    pub window: wgpu::Buffer,
    crush_buf: wgpu::Buffer,
    crush: CrushParams,
    /// Bind groups per kernel (the scans: the new-piece scan's, then the free slots').
    binds: Vec<Option<wgpu::BindGroup>>,
    scan_binds: Vec<wgpu::BindGroup>,
    /// What the core kernels bind in the view's slots, and the view once set.
    /// One per view slot (a buffer bound read-only and read-write in one dispatch is
    /// invalid): view chunks, objects, lines, shots.
    placeholder: [wgpu::Buffer; 4],
    placeholder_uniform: wgpu::Buffer,
    view: Option<View>,
    engine_bodies: Option<wgpu::Buffer>,
    engine_colliders: Option<wgpu::Buffer>,
    engine_contacts: Option<wgpu::Buffer>,
    ingest_buffers: Option<[wgpu::Buffer; 3]>,
    /// `Profile::BlastGpu`: Blast's stress solver decides the bonds in place of `fr_breaks`.
    blast: Option<crate::blast::BlastFrame>,
    /// What each frame changed, for a host (`fracture_log.slang`).
    pub log: crate::fracture_log::FractureLog,
    /// The step the log stamps on this frame's changes, when the host counts steps its own way
    /// (else the engine's).
    log_stamp: Option<u32>,
}

/// A buffer as a set-up describes it (`stress_layout::fracture_setup`, `ingest_setup`).
pub(crate) fn make<B>(gpu: &Gpu, spec: &setup::BufferSpec<B>) -> wgpu::Buffer {
    use setup::{Init, Kind};
    match (spec.kind, &spec.init) {
        (Kind::Uniform, Init::Bytes(b)) if b.len() as u64 == spec.size => gpu.uniform_slice(spec.label, b),
        (Kind::Storage, Init::Bytes(b)) if b.len() as u64 == spec.size => gpu.storage(spec.label, b),
        (kind, init) => {
            let usage = match kind {
                Kind::Uniform => wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                Kind::Storage => wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC | wgpu::BufferUsages::COPY_DST,
                Kind::Indirect => wgpu::BufferUsages::INDIRECT | wgpu::BufferUsages::COPY_DST,
                Kind::IndirectStorage => wgpu::BufferUsages::INDIRECT | wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            };
            let buf = gpu.device.create_buffer(&wgpu::BufferDescriptor { label: Some(spec.label), size: spec.size, usage, mapped_at_creation: false });
            if let Init::Bytes(b) = init {
                if !b.is_empty() {
                    gpu.write_buffer(&buf, 0, b);
                }
            }
            buf
        }
    }
}

fn storage_bytes(gpu: &Gpu, label: &str, bytes: u64, extra: wgpu::BufferUsages) -> wgpu::Buffer {
    gpu.device.create_buffer(&wgpu::BufferDescriptor {
        label: Some(label),
        size: bytes.max(16).next_multiple_of(16),
        usage: wgpu::BufferUsages::STORAGE
            | wgpu::BufferUsages::COPY_SRC
            | wgpu::BufferUsages::COPY_DST
            | extra,
        mapped_at_creation: false,
    })
}

impl GpuFracture {
    /// The fracture of `t`, bound to the engine's buffers and the ingest's (both must keep
    /// their buffers while it lives; [`Self::rebind`] after either replaces one).
    pub fn new(
        gpu: &Gpu,
        t: &FractureTables,
        engine: &EngineBuffers,
        ingest: &EngineIngest,
    ) -> Result<GpuFracture, String> {
        let room = Capacity {
            chunks: t.chunk_count(),
            bonds: t.bond_count(),
            parts: t.parts.len() as u32,
            events: Events::default(),
        };
        Self::with_capacity(gpu, t, room, engine, ingest)
    }

    /// [`Self::new`] with room for `room` chunks, bonds and parts: `t`'s records first,
    /// the rest free (a free chunk's body is NONE, a free bond is broken) until
    /// [`Self::append`] places more. `t.frames` and `t.free` cover every body slot.
    pub fn with_capacity(
        gpu: &Gpu,
        t: &FractureTables,
        room: Capacity,
        engine: &EngineBuffers,
        ingest: &EngineIngest,
    ) -> Result<GpuFracture, String> {
        let s = setup::setup(t, room)?;
        let (layout, mut params, crush) = (s.layout, s.params, s.crush);
        let crush_on = s.crush_on;
        if crush_on {
            // The crush kernels bind more storage buffers than the core ones: on a device
            // that allows fewer, a clear error rather than a pipeline that cannot be built.
            for entry in CRUSH_ENTRIES {
                let need = crate::reflection::entry_storage(shaders::FRACTURE.name, entry).unwrap_or(0);
                if need > gpu.storage_limit {
                    return Err(format!(
                        "fracture crush: {entry} binds {need} storage buffers per shader stage and this device allows {} (WebGPU's default is 8): request a device with maxStorageBuffersPerShaderStage of at least {}, or place the destructible without crushing",
                        gpu.storage_limit,
                        CRUSH_ENTRIES.iter().filter_map(|e| crate::reflection::entry_storage(shaders::FRACTURE.name, e)).max().unwrap_or(need)
                    ));
                }
            }
        }
        let models_on = s.models_on;
        if models_on {
            // As the crush kernels: a clear error on a device that allows fewer.
            let most = MODEL_ENTRIES.iter().filter_map(|e| crate::reflection::entry_storage(shaders::FRACTURE.name, e)).max().unwrap_or(0);
            if most > gpu.storage_limit {
                return Err(format!(
                    "fracture: the load path, the analytic strike and the in-step contact fracture bind up to {most} storage buffers per shader stage and this device allows {} (WebGPU's default is 8): request a device with maxStorageBuffersPerShaderStage of at least {most}, or use the threshold rule without the in-step contact fracture",
                    gpu.storage_limit
                ));
            }
        }
        let (host_on, window_on) = (s.host_on, s.window_on);
        if window_on {
            let limits = gpu.device.limits();
            if limits.max_compute_workgroup_storage_size < WINDOW_GROUP_BYTES || limits.max_compute_invocations_per_workgroup < stress_layout::fracture::SW_LANES {
                return Err(format!(
                    "fracture: the strike window's groups hold {} threads and {WINDOW_GROUP_BYTES} bytes and this device allows {} and {}: request a device with maxComputeInvocationsPerWorkgroup and maxComputeWorkgroupStorageSize of at least those, or use another impact response",
                    stress_layout::fracture::SW_LANES,
                    limits.max_compute_invocations_per_workgroup,
                    limits.max_compute_workgroup_storage_size
                ));
            }
            params.sw_groups = window_groups();
            let most = WINDOW_ENTRIES.iter().filter_map(|e| crate::reflection::entry_storage(shaders::FRACTURE.name, e)).max().unwrap_or(0);
            if most > gpu.storage_limit {
                return Err(format!(
                    "fracture: the strike window binds up to {most} storage buffers per shader stage and this device allows {} (WebGPU's default is 8): request a device with maxStorageBuffersPerShaderStage of at least {most}, or use another impact response",
                    gpu.storage_limit
                ));
            }
        }
        let kernels = ENTRIES
            .iter()
            .map(|entry| ((crush_on || !CRUSH_ENTRIES.contains(entry)) && (models_on || !MODEL_ENTRIES.contains(entry)) && (host_on || !HOST_ENTRIES.contains(entry)) && (window_on || !WINDOW_ENTRIES.contains(entry))).then(|| gpu.compute(&shaders::FRACTURE, entry, &BINDINGS)))
            .collect();
        // Every buffer as the set-up describes it, in `Buffer::ALL` order.
        let mut made: Vec<Option<wgpu::Buffer>> = s.buffers.iter().map(|spec| Some(make(gpu, spec))).collect();
        let mut take = |b: Buffer| made[Buffer::ALL.iter().position(|&a| a == b).expect("a fracture buffer")].take().expect("set up once");
        let (work, frames) = (take(Buffer::Work), take(Buffer::Frames));
        let log = crate::fracture_log::FractureLog::new(gpu, layout, &work, &frames, t);
        let mut f = GpuFracture {
            stress_view: false,
            force_view: false,
            film: None,
            layout,
            room,
            kernels,
            params,
            params_buf: take(Buffer::Params),
            scan_new: take(Buffer::ScanNew),
            scan_free: take(Buffer::ScanFree),
            chunks: take(Buffer::Chunks),
            info: take(Buffer::Info),
            bonds: take(Buffer::Bonds),
            parts: take(Buffer::Parts),
            work,
            atom: take(Buffer::Atom),
            frames,
            loads: take(Buffer::Loads),
            sizes: take(Buffer::Sizes),
            args: take(Buffer::Args),
            geometry: take(Buffer::Geometry),
            shots: take(Buffer::Shots),
            crush_tab: take(Buffer::CrushTab),
            crush_rw: take(Buffer::CrushRw),
            window: take(Buffer::Window),
            crush_buf: take(Buffer::CrushParams),
            crush,
            ext: take(Buffer::Ext),
            lp: take(Buffer::Lp),
            cs_timing: CsTiming::new(gpu),
            trace: engine_gpu::trace::on().then(|| (gpu.device.clone(), gpu.queue.clone())),
            events_opened: false,
            state: FrameState::of_setup(&s),
            engine_counters: None,
            binds: Vec::new(),
            scan_binds: Vec::new(),
            placeholder: [Buffer::ViewChunksPlaceholder, Buffer::ObjectsPlaceholder, Buffer::LinesPlaceholder, Buffer::ShotBodiesPlaceholder].map(&mut take),
            placeholder_uniform: take(Buffer::ViewParamsPlaceholder),
            view: None,
            engine_bodies: None,
            engine_colliders: None,
            engine_contacts: None,
            ingest_buffers: None,
            blast: None,
            log,
            log_stamp: None,
        };
        f.rebind(gpu, engine, ingest);
        Ok(f)
    }

    /// The bind groups, against the engine's and the ingest's buffers as they are now.
    pub fn rebind(&mut self, gpu: &Gpu, engine: &EngineBuffers, ingest: &EngineIngest) {
        self.state.reset_quiet();
        let group = |scan: &wgpu::Buffer, k: &Kernel| {
            // The slots in `stress_layout::fracture_setup::BINDINGS` order.
            let buffers: [&wgpu::Buffer; setup::BINDINGS.len()] = std::array::from_fn(|i| match setup::BINDINGS[i] {
                Bind::Scan => scan,
                Bind::EngineBodies => engine.bodies,
                Bind::EngineColliders => engine.colliders,
                Bind::EngineContacts => engine.contacts,
                Bind::EngineScratch => engine.scratch,
                Bind::IngestColliderInfo => &ingest.collider_info,
                Bind::IngestManifolds => &ingest.manifolds,
                Bind::IngestSort => &ingest.sort,
                b => self.own(b.own().expect("the fracture's own")),
            });
            gpu.bind(&k.group, &buffers)
        };
        let binds = self.kernels.iter().map(|k| k.as_ref().map(|k| group(&self.scan_new, k))).collect();
        let scan_binds: Vec<wgpu::BindGroup> = [10, 11, 12].iter().map(|&i| group(&self.scan_free, self.kernels[i].as_ref().expect("scan kernel"))).collect();
        self.binds = binds;
        self.scan_binds = scan_binds;
        if let Some(v) = self.view.as_mut() {
            v.bound = None;
        }
        self.engine_bodies = Some(engine.bodies.clone());
        self.engine_counters = Some(engine.counters.clone());
        self.engine_contacts = Some(engine.contacts.clone());
        self.engine_colliders = Some(engine.colliders.clone());
        self.ingest_buffers = Some([ingest.collider_info.clone(), ingest.manifolds.clone(), ingest.sort.clone()]);
        self.rebind_blast(gpu);
    }

    /// Diagnostic (the set-up's check, `tests/fracture_setup.rs`): every buffer the fracture
    /// owns, by its set-up id (`stress_layout::fracture_setup::Buffer::ALL` order).
    #[doc(hidden)]
    pub fn owned_buffers(&self) -> Vec<(Buffer, &wgpu::Buffer)> {
        Buffer::ALL.iter().map(|&b| (b, self.own(b))).collect()
    }

    /// Diagnostic: the host's copies of the uniforms it writes (params, crush params).
    #[doc(hidden)]
    pub fn uniform_bytes(&self) -> Vec<(&'static str, Vec<u8>)> {
        vec![("params", bytemuck::bytes_of(&self.params).to_vec()), ("crush_params", bytemuck::bytes_of(&self.crush).to_vec())]
    }

    /// The room it was made with (`stress_layout::fracture_setup::setup`'s).
    pub fn room(&self) -> Capacity {
        self.room
    }

    /// Whether hits are worked out in the strike window.
    /// The force view (`fr_lp_view_force`): each frame, what every joint carries and how far
    /// every chunk's forces are from balance, for a host to draw ([`Self::force_view_range`]).
    /// Off by default; the frame's breaks are the same with it or without. It goes in the strike
    /// window's records, so it needs a load path with one.
    pub fn set_force_view(&mut self, on: bool) -> Result<(), String> {
        let room = self.params.sw_pieces as u64 * stress_layout::fracture::SW_PIECE as u64 + self.params.sw_sides as u64 * stress_layout::fracture::SW_SIDE as u64;
        let need = (self.layout.e + self.layout.n) as u64;
        if on && (self.params.load_model != 1 || need > room) {
            return Err(format!("the force view needs the load path with a strike window of {need} records; this has {room}"));
        }
        self.force_view = on;
        Ok(())
    }

    /// Where the force view is: its buffer, offset and size, per bond a float4 (its force along
    /// its two tangents and its normal, pulled positive (N); its largest failure index), then per
    /// chunk one (force left over, load (N); couple left over (N m); most of a joint (N)).
    pub fn force_view_range(&self) -> Option<(&wgpu::Buffer, u64, u64)> {
        self.force_view.then(|| (&self.window, 16 * stress_layout::fracture::SW_HEAD as u64, 16 * (self.layout.e + self.layout.n) as u64))
    }

    pub fn has_strike_window(&self) -> bool {
        self.params.sw_pieces > 0
    }

    /// Diagnostic: where `atom` holds the strike window's words.
    pub fn window_atom(&self) -> u32 {
        self.params.sw_atom
    }

    /// Chunks and bonds in use (the high-water marks [`Self::append`] raised).
    pub fn used(&self) -> (u32, u32) {
        (self.params.chunk_used, self.params.bond_used)
    }

    /// Place `t`'s chunks, bonds and parts at `at` (written before the next submission;
    /// nothing in use is touched). `t`'s bond ends are already table chunk indices (`at.chunk`
    /// on), each chunk record's first part already a table part index, its parts' colliders
    /// engine colliders. `frames` sets body slots' frames (the bodies the new chunks are
    /// on), `free` the body slots a split may give new pieces. `scales` are the fixed-point
    /// scales for every table now in use ([`FractureTables::scales`] over all of them;
    /// `None`: kept).
    pub fn append(
        &mut self,
        gpu: &Gpu,
        at: Base,
        t: &FractureTables,
        frames: &[(u32, FrameRecord)],
        free: &[u32],
        scales: Option<[f32; 3]>,
    ) -> Result<(), String> {
        self.state.reset_quiet();
        if let Some(h) = self.state.host.as_mut() {
            h.mark_stale();
        }
        let (parts_room, geometry_bytes) = (self.parts.size() / 32, self.geometry.size());
        let (ws, placed) = writes::append(&self.layout, &mut self.params, parts_room, geometry_bytes, at, t, frames, free, scales);
        self.apply_all(gpu, &ws);
        if placed.is_ok() {
            self.log.placed(gpu, at, t, frames);
        }
        placed
    }

    /// Free `chunks` chunks and `bonds` bonds placed at `at` (their records stay; a free
    /// chunk's body is NONE, a free bond broken) and take `slots` out of the body slots a
    /// split may use. Written before the next submission.
    pub fn retire(&self, gpu: &Gpu, at: Base, chunks: u32, bonds: u32, slots: &[u32]) {
        self.state.reset_quiet();
        self.apply_all(gpu, &writes::retire(&self.layout, at, chunks, bonds, slots));
        self.log.freed(gpu, at, chunks, bonds);
    }

    /// The fracture's own buffer `b`.
    fn own(&self, b: Buffer) -> &wgpu::Buffer {
        match b {
            Buffer::Params => &self.params_buf,
            Buffer::Chunks => &self.chunks,
            Buffer::Bonds => &self.bonds,
            Buffer::Parts => &self.parts,
            Buffer::Work => &self.work,
            Buffer::Atom => &self.atom,
            Buffer::Frames => &self.frames,
            Buffer::Loads => &self.loads,
            Buffer::Sizes => &self.sizes,
            Buffer::Args => &self.args,
            Buffer::ScanNew => &self.scan_new,
            Buffer::ScanFree => &self.scan_free,
            Buffer::Window => &self.window,
            Buffer::Info => &self.info,
            Buffer::ViewParamsPlaceholder => &self.placeholder_uniform,
            Buffer::ViewChunksPlaceholder => &self.placeholder[0],
            Buffer::ObjectsPlaceholder => &self.placeholder[1],
            Buffer::LinesPlaceholder => &self.placeholder[2],
            Buffer::ShotBodiesPlaceholder => &self.placeholder[3],
            Buffer::Geometry => &self.geometry,
            Buffer::Shots => &self.shots,
            Buffer::Ext => &self.ext,
            Buffer::Lp => &self.lp,
            Buffer::CrushTab => &self.crush_tab,
            Buffer::CrushRw => &self.crush_rw,
            Buffer::CrushParams => &self.crush_buf,
        }
    }

    /// A host write (`stress_layout::fracture_writes`), before the next submission.
    fn apply(&self, gpu: &Gpu, w: &Write) {
        gpu.write_buffer(self.own(w.buf), w.offset, &w.bytes);
    }

    fn apply_all(&self, gpu: &Gpu, ws: &[Write]) {
        for w in ws {
            self.apply(gpu, w);
        }
    }

    /// The view's tables (once per renderer layout).
    pub fn set_view(&mut self, gpu: &Gpu, t: &ViewTables) {
        let chunks: Vec<[f32; 4]> = t.chunks.iter().flatten().copied().collect();
        self.view = Some(View {
            params: gpu.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("fracture view params"),
                size: std::mem::size_of::<ViewParams>() as u64,
                usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            }),
            chunks: gpu.storage("fracture view chunks", &chunks),
            shots: gpu.storage("fracture view shots", &t.shot_bodies),
            shot_count: t.shot_bodies.len() as u32,
            impactor_base: t.impactor_base,
            bound: None,
            mode: u32::MAX,
        });
    }

    /// The renderer's objects (`objects`: chunks and shots) and, with `bonds`, its bond
    /// lines (`lines`, 2 vertices per bond) from the engine's bodies as they are: recorded
    /// into `encoder` after the frame's work. `mode`: 0 materials, 1 body state, 2 bodies,
    /// 3 materials untinted.
    pub fn encode_view(
        &mut self,
        gpu: &Gpu,
        encoder: &mut wgpu::CommandEncoder,
        objects: &wgpu::Buffer,
        lines: &wgpu::Buffer,
        mode: u32,
        bonds: bool,
    ) {
        let Some(v) = self.view.as_mut() else { return };
        if v.mode != mode {
            v.mode = mode;
            let p = ViewParams { mode, shot_count: v.shot_count, impactor_base: v.impactor_base, rest_speed: 0.05, ..Default::default() };
            gpu.write_buffer(&v.params, 0, bytemuck::bytes_of(&p));
        }
        if v.bound
            .as_ref()
            .is_none_or(|(o, l, _)| o != objects || l != lines)
        {
            let bodies = self.engine_bodies.as_ref().expect("engine bound");
            let colliders = self.engine_colliders.as_ref().expect("engine bound");
            let ing = self.ingest_buffers.as_ref().expect("ingest bound");
            let group = |i: usize| {
                let contacts = self.engine_contacts.as_ref().expect("engine bound");
                let buffers: [&wgpu::Buffer; 29] = [
                    &self.params_buf, &self.chunks, &self.bonds, &self.parts, &self.work, &self.atom, &self.frames, bodies, colliders, &ing[0], &ing[1], &ing[2], &self.loads, &self.sizes, &self.scan_new, &self.info, &v.params, &v.chunks, objects, lines, &v.shots, &self.geometry, &self.shots, &self.ext, &self.lp, contacts, &self.crush_tab, &self.crush_rw, &self.crush_buf,
                ];
                gpu.bind(&self.kernels[i].as_ref().expect("view kernel").group, &buffers)
            };
            let at = |name: &str| ENTRIES.iter().position(|e| *e == name).expect("view entry");
            let groups = [
                group(at("fr_view_chunks")),
                group(at("fr_view_shots")),
                group(at("fr_view_bonds")),
            ];
            v.bound = Some((objects.clone(), lines.clone(), groups));
        }
        let (_, _, groups) = v.bound.as_ref().expect("bound");
        let mut pass = encoder.begin_compute_pass(&Default::default());
        let run = |pass: &mut wgpu::ComputePass<'_>, name: &str, group: &wgpu::BindGroup, n: u32| {
            let k = self.kernels[ENTRIES.iter().position(|e| *e == name).expect("view entry")].as_ref().expect("view kernel");
            pass.set_pipeline(&k.pipeline);
            pass.set_bind_group(0, group, &[]);
            pass.dispatch_workgroups(groups_of(n), 1, 1);
        };
        run(&mut pass, "fr_view_chunks", &groups[0], self.layout.n);
        run(&mut pass, "fr_view_shots", &groups[1], v.shot_count.max(1));
        if bonds {
            run(&mut pass, "fr_view_bonds", &groups[2], self.layout.e);
        }
    }

    fn kernel(&self, name: &str) -> (usize, &Kernel) {
        let i = ENTRIES.iter().position(|e| *e == name).expect("fracture entry");
        (i, self.kernels[i].as_ref().unwrap_or_else(|| panic!("fracture: {name} is built only with crushing or the model that runs it")))
    }

    /// Blast's stress solver decides the bonds (`Profile::BlastGpu`) in place of `fr_breaks`'
    /// contact-force threshold: `blast`'s graph is the fracture's chunks and bonds, index for
    /// index.
    pub fn set_blast(&mut self, gpu: &Gpu, blast: crate::blast::BlastFrame) -> Result<(), String> {
        let g = &blast.solver.graph;
        if g.node_count() != self.layout.n as usize || g.bond_count() != self.layout.e as usize {
            return Err(format!("fracture: a Blast graph of {} nodes and {} bonds for {} chunks and {} bonds", g.node_count(), g.bond_count(), self.layout.n, self.layout.e));
        }
        self.blast = Some(blast);
        // Crushing in Blast's frame takes the bonds' virial from Blast's solved forces.
        if self.crush.enabled != 0 {
            self.crush.bond_virial = 1;
            self.apply(gpu, &writes::crush_params(&self.crush));
        }
        self.rebind_blast(gpu);
        Ok(())
    }

    /// Blast's solver, when set.
    pub fn blast(&self) -> Option<&crate::blast::BlastFrame> {
        self.blast.as_ref()
    }

    pub fn blast_mut(&mut self) -> Option<&mut crate::blast::BlastFrame> {
        self.blast.as_mut()
    }

    fn rebind_blast(&mut self, gpu: &Gpu) {
        let (Some(blast), Some(bodies)) = (self.blast.as_mut(), self.engine_bodies.as_ref()) else { return };
        let l = self.layout;
        let f = crate::blast::FractureBuffers {
            work: &self.work,
            atom: &self.atom,
            frames: &self.frames,
            bodies,
            loads: &self.loads,
            w_alive: l.w_alive(),
            a_dirty: l.a_dirty(),
            a_counters: l.a_counters(),
            a_events: l.a_events(),
            ev_broken_cap: l.events.broken,
            crush: (self.crush.enabled != 0).then_some((&self.crush_rw, self.crush.r_virial)),
        };
        blast.bind(gpu, &f);
    }

    /// The frame's loads and breaks, then its splits (gated on the GPU). `step` is the
    /// engine's next step (a re-parented body's generation).
    pub fn encode_frame(&mut self, gpu: &Gpu, encoder: &mut wgpu::CommandEncoder, step: u32) {
        self.frame(gpu, encoder, step, None);
    }

    /// The ingest's merge of `substeps` substeps and [`Self::encode_frame`], behind the quiet
    /// gate (`fr_quiet`, coupling.slang `ingest_gate`). A frame in which no contact row
    /// touches a chunk and no chunk carries a pulse, after two such frames, leaves every
    /// word the merge, the loads and the threshold's breaks write as it already is: those
    /// passes then dispatch no group, and every other pass runs as in any frame. Decided on
    /// the GPU, nothing read back. `STRESS_QUIET_GATE=0`: without the gate (an A/B).
    #[allow(clippy::too_many_arguments)]
    pub fn encode_frame_merged(&mut self, gpu: &Gpu, encoder: &mut wgpu::CommandEncoder, step: u32, ingest: &EngineIngest, engine: &EngineBuffers, substeps: u32, rows: Option<u32>) {
        if std::env::var("STRESS_QUIET_GATE").is_ok_and(|v| v == "0") {
            match rows {
                Some(rows) => ingest.merge_with_rows(gpu, encoder, engine, rows),
                None => ingest.merge(gpu, encoder, engine, substeps),
            }
            self.frame(gpu, encoder, step, None);
        } else {
            self.frame(gpu, encoder, step, Some((ingest, engine, substeps, rows)));
        }
    }

    /// A frame from the plan (`stress_layout::plan::frame`), replayed; with
    /// `STRESS_FRACTURE_RECORDER=legacy`, as the host recorded it before the plan.
    fn frame(&mut self, gpu: &Gpu, encoder: &mut wgpu::CommandEncoder, step: u32, merge: Option<(&EngineIngest, &EngineBuffers, u32, Option<u32>)>) {
        if legacy_recorder() {
            return self.frame_recorded(gpu, encoder, step, merge);
        }
        // The pool's halves swap every frame, and the step and log stamp move on: on the GPU
        // (`fr_frame_begin`), the host writing them only off the expected sequence.
        self.sync_frame(gpu, step, true);
        let gated = merge.is_some();
        // The quiet gate's streak zeroed after a reset; a frame without the gate resets it.
        if let Some(w) = self.state.quiet(gated) {
            self.apply(gpu, &w);
        }
        let host_breaks = self.upload_host_breaks(gpu) as u64;
        let (ws, host_events) = self.state.host_frame(&self.layout);
        self.apply_all(gpu, &ws);
        // Opened before the step's in-step contact fracture, which recorded into them.
        let events = self.state.frame_events(&self.layout);
        let load_path = self.params.load_model == 1;
        let host = writes::FrameHost { gated, solver: self.blast.is_some(), stress_view: self.stress_view, force_view: self.force_view, events, host_breaks, timed: self.cs_timing.is_some(), split: split_on(), host: host_events };
        let opts = writes::frame_opts(&self.params, &self.layout, &self.crush, host);
        self.replay(encoder, &plan::frame(&opts), merge.map(|m| (gpu, m.0, m.1, m.2, m.3)));
        if let (true, Some(t)) = (load_path, &self.cs_timing) {
            encoder.resolve_query_set(&t.queries, CS_STAMPS..CS_STAMPS + LP_STAMPS, &t.resolve, 256);
            encoder.copy_buffer_to_buffer(&t.resolve, 256, &t.read, 8 * CS_STAMPS as u64, 8 * LP_STAMPS as u64);
        }
    }

    /// The plan's commands, in order: copies between passes, each pass's dispatches
    /// together. `merge`: the ingest whose gated merge the list places.
    fn replay(&mut self, encoder: &mut wgpu::CommandEncoder, cmds: &[Cmd], merge: Option<(&Gpu, &EngineIngest, &EngineBuffers, u32, Option<u32>)>) {
        let mut i = 0;
        while i < cmds.len() {
            let cmd = cmds[i];
            i += 1;
            match cmd {
                Cmd::Copy { src, src_offset, dst, dst_offset, size } => {
                    encoder.copy_buffer_to_buffer(self.plan_buffer(src), src_offset, self.plan_buffer(dst), dst_offset, size);
                }
                Cmd::IngestMerge => {
                    let (gpu, ingest, engine, substeps, rows) = merge.expect("a gated frame's ingest");
                    ingest.merge_gated(gpu, encoder, engine, substeps, rows, &self.sizes, &self.args, ARG_Q_CHUNKS as u32);
                }
                Cmd::Solver => {
                    let (view, dt) = (self.stress_view, self.params.dt as f64);
                    let blast = self.blast.as_mut().expect("the plan's solver");
                    blast.stress_view = view;
                    blast.record(encoder, dt);
                }
                Cmd::Pass { label, stamp } => {
                    let timestamp_writes = stamp.and_then(|s| {
                        self.cs_timing.as_ref().map(|t| wgpu::ComputePassTimestampWrites {
                            query_set: &t.queries,
                            beginning_of_pass_write_index: (!s.end).then_some(s.index),
                            end_of_pass_write_index: s.end.then_some(s.index),
                        })
                    });
                    let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor { label, timestamp_writes });
                    while let Some(&cmd) = cmds.get(i) {
                        let traced = self.trace.clone().zip(match cmd {
                            Cmd::Dispatch { entry, .. } | Cmd::DispatchRows { entry, .. } | Cmd::Indirect { entry, .. } => Some(entry),
                            _ => None,
                        });
                        match cmd {
                            Cmd::Dispatch { module: plan::Module::Fracture, entry, items } => {
                                self.direct(&mut pass, entry, items as usize);
                                // A filmed window: the launch ends at each copy, the next goes on.
                                while entry == "fr_sw_run" && items == 1 && self.film.as_ref().is_some_and(|f| f.filming()) {
                                    drop(pass);
                                    self.film.as_mut().expect("filming").copy(encoder, &self.window, self.params.sw_pieces);
                                    pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor { label, timestamp_writes: None });
                                    self.direct(&mut pass, entry, items as usize);
                                }
                            }
                            Cmd::DispatchRows { module: plan::Module::Fracture, entry, groups, row } => self.direct_rows(&mut pass, entry, groups as usize, row),
                            Cmd::Indirect { module: plan::Module::Fracture, entry, arg, scan } => {
                                self.indirect(&mut pass, entry, arg, scan.map(usize::from));
                            }
                            Cmd::Indirect { module: plan::Module::FractureLog, entry, arg, .. } => self.log.indirect(&mut pass, entry, &self.args, 12 * arg),
                            Cmd::Dispatch { .. } | Cmd::DispatchRows { .. } => unreachable!("the fracture log's entries are indirect"),
                            _ => break,
                        }
                        if let Some(((device, queue), entry)) = traced {
                            drop(pass);
                            engine_gpu::trace::ran(&device, &queue, encoder, entry);
                            pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor { label, timestamp_writes: None });
                        }
                        i += 1;
                    }
                }
                Cmd::Dispatch { entry, .. } | Cmd::DispatchRows { entry, .. } | Cmd::Indirect { entry, .. } | Cmd::IndirectAt { entry, .. } | Cmd::Groups { entry, .. } => unreachable!("{entry}: a dispatch outside a pass"),
                Cmd::Params { .. } => unreachable!("the fracture's parameters are its own to write"),
            }
        }
    }

    fn plan_buffer(&self, buf: Buf) -> &wgpu::Buffer {
        match buf {
            Buf::Sizes => &self.sizes,
            Buf::Args => &self.args,
            Buf::Work => &self.work,
            Buf::EngineCounters => self.engine_counters.as_ref().expect("engine bound"),
            Buf::EngineBodies | Buf::StartBodies | Buf::RowCounts | Buf::IngestIndirect => unreachable!("the ingest's buffers"),
            Buf::SolverArgs | Buf::SolverDispatch | Buf::WideMeta | Buf::WideDispatch => unreachable!("the solver's buffers"),
        }
    }

    fn frame_recorded(&mut self, gpu: &Gpu, encoder: &mut wgpu::CommandEncoder, step: u32, merge: Option<(&EngineIngest, &EngineBuffers, u32, Option<u32>)>) {
        assert!(self.state.host.is_none(), "fracture: the host's events run only in the plan's frame (not STRESS_FRACTURE_RECORDER=legacy)");
        // The pool's halves swap every frame, and the step and log stamp move on: on the GPU
        // (`fr_frame_begin`), the host writing them only off the expected sequence.
        self.sync_frame(gpu, step, true);
        let gated = merge.is_some();
        // The quiet gate's streak zeroed after a reset; a frame without the gate resets it.
        if let Some(w) = self.state.quiet(gated) {
            self.apply(gpu, &w);
        }
        {
            let mut pass = encoder.begin_compute_pass(&Default::default());
            self.direct(&mut pass, "fr_frame_begin", 1);
            if gated {
                self.direct(&mut pass, "fr_quiet", 1);
            }
        }
        if let Some((ingest, engine, substeps, rows)) = merge {
            ingest.merge_gated(gpu, encoder, engine, substeps, rows, &self.sizes, &self.args, ARG_Q_CHUNKS as u32);
        }
        // The chunks and bonds in use (a shared fracture's tables are sized for its room).
        let (n, e, b) = (self.params.chunk_used as usize, self.params.bond_used as usize, self.layout.b as usize);
        let crush = self.crush.enabled != 0;
        let host_breaks = self.upload_host_breaks(gpu);
        // Opened before the step's in-step contact fracture, which recorded into them.
        let events = self.layout.events != Events::default() && !std::mem::take(&mut self.events_opened);
        if events || host_breaks > 0 {
            let mut pass = encoder.begin_compute_pass(&Default::default());
            if events {
                // Before the host's breaks, which it records.
                self.direct(&mut pass, "fr_events_reset", 1);
            }
            if host_breaks > 0 {
                self.direct(&mut pass, "fr_host_breaks", host_breaks);
            }
        }
        if self.params.load_model == 1 && self.cs_timing.is_some() {
            // `STRESS_CS_TIMING=1`: the load path's stages, a pass each.
            let at = |i: u32| {
                let t = self.cs_timing.as_ref().expect("timing");
                wgpu::ComputePassTimestampWrites { query_set: &t.queries, beginning_of_pass_write_index: None, end_of_pass_write_index: Some(CS_STAMPS + i) }
            };
            drop(encoder.begin_compute_pass(&wgpu::ComputePassDescriptor { label: None, timestamp_writes: Some(at(0)) }));
            let loads: &[&str] = if crush { &["fr_loads", "fr_crush_loads"] } else { &["fr_loads"] };
            let stages: [&[&str]; 5] = [loads, &["fr_lp_clear", "fr_lp_sum", "fr_lp_relief"], &["fr_lp_block", "fr_lp_along", "fr_lp_restart"], &[], &["fr_lp_breaks"]];
            for (i, names) in stages.iter().enumerate() {
                let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor { label: None, timestamp_writes: Some(at(i as u32 + 1)) });
                for name in names.iter() {
                    let size = match *name {
                        "fr_lp_clear" => b,
                        "fr_lp_breaks" => e,
                        _ => n,
                    };
                    self.direct(&mut pass, name, size);
                }
                if i == 3 {
                    for s in 0..self.params.sweeps {
                        self.direct(&mut pass, if s % 2 == 0 { "fr_lp_sweep_even" } else { "fr_lp_sweep_odd" }, n);
                    }
                }
            }
            let t = self.cs_timing.as_ref().expect("timing");
            encoder.resolve_query_set(&t.queries, CS_STAMPS..CS_STAMPS + LP_STAMPS, &t.resolve, 256);
            encoder.copy_buffer_to_buffer(&t.resolve, 256, &t.read, 8 * CS_STAMPS as u64, 8 * LP_STAMPS as u64);
        }
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor { label: Some("fracture loads"), timestamp_writes: None });
            if self.params.load_model == 1 && self.cs_timing.is_some() {
                // Done above, timed.
            } else {
            if gated {
                self.indirect(&mut pass, "fr_loads", ARG_Q_CHUNKS, None);
            } else {
                self.direct(&mut pass, "fr_loads", n);
            }
            if crush && self.blast.is_none() {
                // Before the breaks: the chunk's bonds as the frame's loads met them.
                if gated && self.crush.flow == 0 && self.crush.bond_virial == 0 {
                    self.indirect(&mut pass, "fr_crush_loads", ARG_Q_CHUNKS, None);
                } else {
                    self.direct(&mut pass, "fr_crush_loads", n);
                }
            }
            if self.blast.is_some() {
                // Blast's solver decides the bonds, between the passes.
            } else if self.params.load_model == 0 {
                if self.stress_view {
                    self.direct(&mut pass, "fr_stress_clear", n);
                    self.direct(&mut pass, "fr_stress_breaks", e);
                }
                if gated {
                    self.indirect(&mut pass, "fr_breaks", ARG_Q_BONDS, None);
                } else {
                    self.direct(&mut pass, "fr_breaks", e);
                }
            } else {
                self.direct(&mut pass, "fr_lp_clear", b);
                self.direct(&mut pass, "fr_lp_sum", n);
                self.direct(&mut pass, "fr_lp_relief", n);
                self.direct(&mut pass, "fr_lp_block", n);
                self.direct(&mut pass, "fr_lp_along", n);
                self.direct(&mut pass, "fr_lp_restart", n);
                for s in 0..self.params.sweeps {
                    self.direct(&mut pass, if s % 2 == 0 { "fr_lp_sweep_even" } else { "fr_lp_sweep_odd" }, n);
                }
                if self.stress_view {
                    self.direct(&mut pass, "fr_lp_view", n);
                }
                self.direct(&mut pass, "fr_lp_breaks", e);
            }
            }
        }
        if let Some(blast) = self.blast.as_mut() {
            blast.stress_view = self.stress_view;
            blast.record(encoder, self.params.dt as f64);
        }
        if self.params.shot_count > 0 {
            {
                let mut pass = encoder.begin_compute_pass(&Default::default());
                if crush && self.blast.is_some() {
                    // After Blast's solve: its bond forces as the solve met them (blast_virial).
                    self.direct(&mut pass, "fr_crush_loads", n);
                }
                self.direct(&mut pass, "fr_strike_reset", b);
                self.direct(&mut pass, "fr_strike_bounds", n);
                self.direct(&mut pass, "fr_strike_find", b);
                self.direct(&mut pass, "fr_strike_gate", 1);
            }
            encoder.copy_buffer_to_buffer(&self.sizes, 12 * ARG_STRIKE_CHUNKS, &self.args, 12 * ARG_STRIKE_CHUNKS, 12 * 7);
            {
                let mut pass = encoder.begin_compute_pass(&Default::default());
                self.indirect(&mut pass, "fr_strike_entry", ARG_STRIKE_CHUNKS, None);
                self.indirect(&mut pass, "fr_strike_nearest", ARG_STRIKE_CHUNKS, None);
                if crush {
                    // Before fr_strike_force, which drops a strike it finds no entry for:
                    // the contact patch, the chunks on it, their crush from each shot's
                    // kinetic energy.
                    self.indirect(&mut pass, "fr_strike_patch", ARG_STRIKE_BODIES, None);
                    self.indirect(&mut pass, "fr_strike_cover", ARG_STRIKE_CHUNKS, None);
                    self.indirect(&mut pass, "fr_strike_claim", ARG_STRIKE_CHUNKS, None);
                    self.indirect(&mut pass, "fr_strike_crush", ARG_STRIKE_SHOTS, None);
                }
                self.indirect(&mut pass, "fr_strike_force", ARG_STRIKE_BODIES, None);
                if self.params.strike_model == 0 {
                    self.indirect(&mut pass, "fr_strike_breaks", ARG_STRIKE_BONDS, None);
                } else if self.params.strike_model == 2 {
                    self.indirect(&mut pass, "fr_strike_radial", ARG_STRIKE_BONDS, None);
                } else {
                    let gi = self.params.gi_mode != 0;
                    if gi {
                        self.indirect(&mut pass, "fr_gi_begin", ARG_STRIKE_ONE, None);
                    }
                    self.indirect(&mut pass, "fr_il_first_reset", ARG_STRIKE_ONE, None);
                    self.indirect(&mut pass, "fr_il_first", ARG_STRIKE_BODIES, None);
                    self.indirect(&mut pass, "fr_il_begin", ARG_STRIKE_BODIES, None);
                    self.indirect(&mut pass, "fr_il_tube_count", ARG_STRIKE_CHUNKS, None);
                    self.indirect(&mut pass, "fr_il_tube_base", ARG_STRIKE_BODIES, None);
                    self.indirect(&mut pass, "fr_il_tube_collect", ARG_STRIKE_CHUNKS, None);
                    self.indirect(&mut pass, "fr_il_run", ARG_STRIKE_IL_RUN, None);
                    self.indirect(&mut pass, "fr_il_strike", ARG_STRIKE_BODIES, None);
                    if gi {
                        self.indirect(&mut pass, "fr_cs_count", ARG_STRIKE_CHUNKS, None);
                        self.indirect(&mut pass, "fr_cs_base", ARG_STRIKE_ONE, None);
                        self.indirect(&mut pass, "fr_cs_collect", ARG_STRIKE_CHUNKS, None);
                        self.indirect(&mut pass, "fr_gi_solve", ARG_STRIKE_GI_SOLVE, None);
                        self.indirect(&mut pass, "fr_cs_clean", ARG_STRIKE_ONE, None);
                    }
                    self.indirect(&mut pass, "fr_il_mark", ARG_STRIKE_CHUNKS, None);
                    self.indirect(&mut pass, "fr_il_breaks", ARG_STRIKE_BONDS, None);
                }
                if crush {
                    self.indirect(&mut pass, "fr_crush_bill", ARG_STRIKE_SHOTS, None);
                    self.indirect(&mut pass, "fr_crush_push", ARG_STRIKE_BODIES, None);
                }
                if crush {
                    self.direct(&mut pass, "fr_crush_bonds_gate", 1);
                }
            }
        } else if crush {
            let mut pass = encoder.begin_compute_pass(&Default::default());
            if self.blast.is_some() {
                // After Blast's solve: its bond forces as the solve met them (blast_virial).
                self.direct(&mut pass, "fr_crush_loads", n);
            }
            self.direct(&mut pass, "fr_crush_bonds_gate", 1);
        }
        if crush {
            encoder.copy_buffer_to_buffer(&self.sizes, 12 * ARG_CRUSH_BONDS, &self.args, 12 * ARG_CRUSH_BONDS, 24);
        }
        {
            let mut pass = encoder.begin_compute_pass(&Default::default());
            if crush {
                self.indirect(&mut pass, "fr_crush_bonds", ARG_CRUSH_BONDS, None);
            }
            self.direct(&mut pass, "fr_gate", 1);
        }
        self.record_split(encoder);
        if self.params.strike_model == 1 && self.params.shot_count > 0 {
            let mut pass = encoder.begin_compute_pass(&Default::default());
            self.indirect(&mut pass, "fr_il_carry", ARG_STRIKE_CHUNKS, None);
        }
        if crush {
            self.record_crush(encoder, true);
        }
        self.record_log(gpu, encoder, step);
    }

    /// Diagnostic (waits on the GPU; after a frame of [`Self::encode_frame_merged`]): whether
    /// the quiet gate skipped the frame's merge, loads and threshold breaks, and then how
    /// many words those passes write are not what they would have written (zero: every
    /// chunk's load, its carried pulses in both halves, and the merge's per-chunk words).
    pub fn quiet_frame(&self, gpu: &Gpu, ingest: &EngineIngest) -> (bool, usize) {
        let state: Vec<u32> = gpu.read_range(&self.sizes, 3 * ARG_Q_STATE as usize, 3);
        if state[2] == 0 {
            return (false, 0);
        }
        let n = self.params.chunk_used as usize;
        let live: Vec<u32> = gpu.read_range(&self.work, self.layout.w_body() as usize, n);
        let loads: Vec<[f32; 4]> = gpu.read_range(&self.loads, 0, n);
        let pulses: Vec<u32> = gpu.read_range(&self.work, self.layout.w_pulses() as usize, 4 * n);
        let mut wrong = ingest.merged_nonzero(gpu);
        for k in (0..n).filter(|&k| live[k] != NONE) {
            wrong += loads[k].iter().filter(|x| x.to_bits() != 0).count();
            // Each half's carried count (its start is 0 when the frame is run).
            wrong += pulses[4 * k..4 * k + 4].iter().filter(|&&w| w != 0).count();
        }
        (true, wrong)
    }

    /// The step the next frames' log entries carry (`None`: the engine's step).
    pub fn set_log_stamp(&mut self, stamp: Option<u32>) {
        self.log_stamp = stamp;
    }

    /// The frame's change log after its split (`fracture_log.slang`), sized by the same gate.
    fn record_log(&mut self, _gpu: &Gpu, encoder: &mut wgpu::CommandEncoder, _step: u32) {
        encoder.copy_buffer_to_buffer(&self.sizes, 0, &self.args, 0, 12 * ARGS);
        self.log.record(encoder, &self.args, ARG_BONDS, ARG_CHUNKS, ARG_BODIES);
    }

    /// After the split: each chunk crushed this frame ranked (chunk order), its event and
    /// fragments written and its body parked (gated: nothing on a frame with no crush).
    fn record_crush(&self, encoder: &mut wgpu::CommandEncoder, mark_gated: bool) {
        {
            let mut pass = encoder.begin_compute_pass(&Default::default());
            if mark_gated {
                self.indirect(&mut pass, "fr_crush_mark", ARG_CRUSH_MARK, None);
            } else {
                self.direct(&mut pass, "fr_crush_mark", self.layout.n as usize);
            }
            self.direct(&mut pass, "fr_crush_gate", 1);
        }
        encoder.copy_buffer_to_buffer(&self.sizes, 0, &self.args, 0, 12 * ARGS);
        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor { label: Some("fracture crush"), timestamp_writes: None });
        let pass = &mut pass;
        self.indirect(pass, "fr_scan_blocks", ARG_CRUSH_SCAN, None);
        self.indirect(pass, "fr_scan_top", ARG_CRUSH_ONE, None);
        self.indirect(pass, "fr_scan_add", ARG_CRUSH_CHUNKS, None);
        self.indirect(pass, "fr_crush_apply", ARG_CRUSH_CHUNKS, None);
        self.indirect(pass, "fr_crush_end", ARG_CRUSH_ONE, None);
    }

    /// Whether the fracture crushes chunks (`FractureTables::crush`).
    pub fn crushes(&self) -> bool {
        self.crush.enabled != 0
    }

    /// Whether the support-loss flow loads the chunks (`CrushTables::flow`).
    pub fn crush_flow(&self) -> bool {
        self.crush.enabled != 0 && self.crush.flow != 0
    }

    /// Every bond's compressive flow load (N; 0: none) for the crush estimate from the
    /// next frame on (`CrushTables::flow`). Written before the next submission.
    pub fn set_crush_flow(&self, gpu: &Gpu, loads: &[f32]) -> Result<(), String> {
        self.apply(gpu, &writes::crush_flow(&self.layout, &self.crush, loads)?);
        Ok(())
    }

    /// Per chunk a blast window's crush damage and its peak (p, q) (`fracture.slang`
    /// `fr_crush_blast`), consumed by the next [`GpuFracture::encode_split_crush`] with
    /// `blast`. Written before the next submission.
    pub fn set_crush_blast(&self, gpu: &Gpu, words: &[[f32; 4]]) -> Result<(), String> {
        self.apply(gpu, &writes::crush_blast(&self.layout, &self.crush, words)?);
        Ok(())
    }

    /// The split of the bonds already marked broken (as [`GpuFracture::encode_split`]),
    /// with crushing: `blast` first records the damage [`GpuFracture::set_crush_blast`]
    /// wrote (cause Blast) and breaks the crushed chunks' bonds; after the split the
    /// crushed chunks' events and fragments (as a frame's).
    pub fn encode_split_crush(&mut self, gpu: &Gpu, encoder: &mut wgpu::CommandEncoder, step: u32, blast: bool) {
        if legacy_recorder() {
            return self.split_crush_recorded(gpu, encoder, step, blast);
        }
        self.set_step(gpu, step);
        let host_breaks = self.upload_host_breaks(gpu) as u64;
        let events = self.state.frame_events(&self.layout);
        let cmds = plan::split_only(events, host_breaks, self.crushes().then_some(blast), self.layout.n as u64, self.layout.e as u64, split_on());
        self.replay(encoder, &cmds, None);
    }

    fn split_crush_recorded(&mut self, gpu: &Gpu, encoder: &mut wgpu::CommandEncoder, step: u32, blast: bool) {
        self.set_step(gpu, step);
        let crush = self.crushes();
        let host_breaks = self.upload_host_breaks(gpu);
        let events = self.layout.events != Events::default() && !std::mem::take(&mut self.events_opened);
        {
            let mut pass = encoder.begin_compute_pass(&Default::default());
            if events {
                self.direct(&mut pass, "fr_events_reset", 1);
            }
            if host_breaks > 0 {
                self.direct(&mut pass, "fr_host_breaks", host_breaks);
            }
            if crush && blast {
                self.direct(&mut pass, "fr_crush_blast", self.layout.n as usize);
                self.direct(&mut pass, "fr_crush_bonds", self.layout.e as usize);
            }
            self.direct(&mut pass, "fr_gate", 1);
        }
        self.record_split(encoder);
        if crush {
            self.record_crush(encoder, false);
        }
        self.record_log(gpu, encoder, step);
    }

    /// Where this frame's crush events are in `crush_rw` (bytes: offset, size), for a
    /// readback; their count is the counters' word [`C_CRUSH_EVENTS`].
    pub fn crush_events_range(&self) -> (u64, u64) {
        self.crush.events_range()
    }

    /// Diagnostic read: each chunk's crush state (damage, peak p, peak q, flags as bits:
    /// 1 crushed, cause << 4).
    pub fn crush_state(&self, gpu: &Gpu) -> Vec<[f32; 4]> {
        if !self.crushes() {
            return Vec::new();
        }
        gpu.read_range(&self.crush_rw, 0, self.layout.n as usize)
    }

    /// Diagnostic read: this frame's crush events.
    pub fn crush_events(&self, gpu: &Gpu) -> Vec<CrushEvent> {
        if !self.crushes() {
            return Vec::new();
        }
        let c: Vec<u32> = gpu.read_range(&self.atom, self.layout.a_counters() as usize, COUNTER_WORDS);
        let words: Vec<[f32; 4]> = gpu.read_range(&self.crush_rw, self.crush.r_events as usize, 6 * self.crush.max_events as usize);
        CrushEvent::decode(&words, c[C_CRUSH_EVENTS].min(self.crush.max_events))
    }

    /// Diagnostic read: chunks crushed and fragment pool entries taken, in all.
    pub fn crush_counts(&self, gpu: &Gpu) -> (u32, u32) {
        let c: Vec<u32> = gpu.read_range(&self.atom, self.layout.a_counters() as usize, COUNTER_WORDS);
        (c[9], c[8])
    }


    /// The in-step contact fracture (`fracture.slang` `fr_cs_*`), encoded within the
    /// engine's step where its contacts are made and kept (`WgpuSim::step_encode_with` at
    /// `"warm"`, its rows from [`Self::set_contact_rows`]): this step's contacts closing
    /// faster than `strike_speed` on a structure are its strikes, each struck structure's
    /// largest judged by the profile's stress solver (the threshold rule, the load path or
    /// the analytic strike), what breaks split, and the rows of the moved colliders
    /// re-anchored to their pieces, before the step solves. Nothing is read back; without a
    /// strike the solve and the split dispatch nothing.
    pub fn encode_contact_fracture(&mut self, encoder: &mut wgpu::CommandEncoder) {
        if self.params.cs_sweeps == 0 {
            return;
        }
        if legacy_recorder() {
            return self.contact_fracture_recorded(encoder);
        }
        // The step's event lists start here (`encode_frame` then keeps them).
        let events = self.state.contact_events(&self.layout);
        let opts = writes::contact_opts(&self.params, &self.layout, events, self.cs_timing.is_some(), split_on()).expect("the in-step contact fracture's sweeps");
        self.replay(encoder, &plan::contact_fracture(&opts), None);
        if let Some(t) = &self.cs_timing {
            encoder.resolve_query_set(&t.queries, 0..CS_STAMPS, &t.resolve, 0);
            encoder.copy_buffer_to_buffer(&t.resolve, 0, &t.read, 0, 8 * CS_STAMPS as u64);
        }
    }

    fn contact_fracture_recorded(&mut self, encoder: &mut wgpu::CommandEncoder) {
        if self.layout.events != Events::default() {
            // The step's event lists start here: the contact fracture's breaks and splits are
            // the step's first (`encode_frame` then keeps them).
            let mut p = encoder.begin_compute_pass(&Default::default());
            self.direct(&mut p, "fr_events_reset", 1);
            self.events_opened = true;
        }
        // The step's contact rows' count (`StepCounters` word 2) where the kernels read it.
        let counters = self.engine_counters.as_ref().expect("engine bound");
        encoder.copy_buffer_to_buffer(counters, 8, &self.work, 4 * self.layout.w_cs_rows() as u64, 4);
        let load_path = self.params.load_model == 1;
        let analytic = !load_path && self.params.strike_model == 1;
        let stamp = |i: u32, end: bool| -> Option<wgpu::ComputePassTimestampWrites<'_>> {
            self.cs_timing.as_ref().map(|t| wgpu::ComputePassTimestampWrites {
                query_set: &t.queries,
                beginning_of_pass_write_index: (!end).then_some(i),
                end_of_pass_write_index: end.then_some(i),
            })
        };
        // The detection, sized by the step's contact rows; then everything after it sized by
        // what it found (`fr_cs_gate`): a step without a strike dispatches no group past here.
        {
            let mut p = cs_pass(encoder, stamp(0, false));
            self.direct(&mut p, "fr_cs_begin", 1);
        }
        encoder.copy_buffer_to_buffer(&self.sizes, 0, &self.args, 0, 12 * ARGS);
        {
            let mut p = cs_pass(encoder, stamp(1, true));
            self.indirect(&mut p, "fr_cs_contacts", ARG_CS_ROWS, None);
            self.direct(&mut p, "fr_cs_gate", 1);
        }
        encoder.copy_buffer_to_buffer(&self.sizes, 0, &self.args, 0, 12 * ARGS);
        {
            // The profile's verdict.
            let mut p = cs_pass(encoder, stamp(2, true));
            for stage in ["fr_cs_pick_a", "fr_cs_pick_b", "fr_cs_pick_c", "fr_cs_pick_d"] {
                self.indirect(&mut p, stage, ARG_CS_PICK, None);
            }
            self.indirect(&mut p, "fr_cs_record", ARG_CS_LIST, None);
            if load_path {
                self.indirect(&mut p, "fr_cs_count", ARG_CS_CHUNKS, None);
                self.indirect(&mut p, "fr_cs_base", ARG_CS_LIST, None);
                self.indirect(&mut p, "fr_cs_collect", ARG_CS_CHUNKS, None);
                // A group per struck structure, all its sweeps in the one dispatch.
                self.indirect(&mut p, if self.params.gi_mode != 0 { "fr_gi_solve" } else { "fr_cs_solve" }, ARG_CS_BODIES, None);
            } else if analytic {
                self.indirect(&mut p, "fr_csl_begin", ARG_CS_SLOTS, None);
                self.indirect(&mut p, "fr_csl_tube_count", ARG_CS_CHUNKS, None);
                self.indirect(&mut p, "fr_csl_tube_base", ARG_CS_SLOTS, None);
                self.indirect(&mut p, "fr_csl_tube_collect", ARG_CS_CHUNKS, None);
                // A group per struck structure.
                self.indirect(&mut p, "fr_csl_run", ARG_CS_BODIES, None);
                self.indirect(&mut p, "fr_csl_strike", ARG_CS_SLOTS, None);
                self.indirect(&mut p, "fr_csl_mark", ARG_CS_CHUNKS, None);
                self.indirect(&mut p, "fr_csl_breaks", ARG_CS_BONDS, None);
            } else {
                self.indirect(&mut p, "fr_cs_hertz", ARG_CS_BONDS, None);
            }
            self.direct(&mut p, "fr_cs_gate2", 1);
        }
        encoder.copy_buffer_to_buffer(&self.sizes, 0, &self.args, 0, 12 * ARGS);
        {
            let mut p = cs_pass(encoder, stamp(3, true));
            self.indirect(&mut p, "fr_cs_save", ARG_CS_SAVE, None);
            self.direct(&mut p, "fr_gate", 1);
        }
        self.record_split(encoder);
        {
            let mut p = cs_pass(encoder, stamp(4, false));
            self.indirect(&mut p, "fr_cs_fix", ARG_CS_SAVE, None);
            if analytic {
                self.indirect(&mut p, "fr_csl_carry", ARG_CS_CHUNKS, None);
            }
            if load_path && self.params.gi_mode == 7 {
                // The striker leaves with its plug (`gp_*`, pulse_plug).
                for stage in ["fr_gp_pieces", "fr_gp_mass", "fr_gp_carry"] {
                    self.indirect(&mut p, stage, ARG_CS_CHUNKS, None);
                }
                self.indirect(&mut p, "fr_gp_striker", ARG_CS_LIST, None);
                self.indirect(&mut p, "fr_gp_clean", ARG_CS_CHUNKS, None);
            }
            self.indirect(&mut p, "fr_cs_clean", ARG_CS_LIST, None);
        }
        drop(cs_pass(encoder, stamp(5, true)));
        if let Some(t) = &self.cs_timing {
            encoder.resolve_query_set(&t.queries, 0..CS_STAMPS, &t.resolve, 0);
            encoder.copy_buffer_to_buffer(&t.resolve, 0, &t.read, 0, 8 * CS_STAMPS as u64);
        }
    }

    /// `STRESS_CS_TIMING=1` (a diagnostic, where the device has timestamp queries): the
    /// in-step contact fracture's GPU time by stage in its last step (µs): the detection,
    /// the verdict, the save and gate, the split, the fix and clean. Waits for the GPU.
    pub fn contact_timing(&self, gpu: &Gpu) -> Option<[f64; 5]> {
        let t = self.cs_timing.as_ref()?;
        let w: Vec<u64> = gpu.read_range(&t.read, 0, CS_STAMPS as usize);
        let period = gpu.queue.get_timestamp_period() as f64 * 1e-3;
        let d = |a: usize, b: usize| w[b].saturating_sub(w[a]) as f64 * period;
        Some([d(0, 1), d(1, 2), d(2, 3), d(3, 4), d(4, 5)])
    }

    /// `STRESS_CS_TIMING=1`: the load path's frame stages in the last frame (µs): the
    /// loads, the sums and relief, the blocks, the sweeps, the breaks.
    pub fn load_path_timing(&self, gpu: &Gpu) -> Option<[f64; 5]> {
        let t = self.cs_timing.as_ref()?;
        let w: Vec<u64> = gpu.read_range(&t.read, CS_STAMPS as usize, LP_STAMPS as usize);
        let period = gpu.queue.get_timestamp_period() as f64 * 1e-3;
        let d = |a: usize, b: usize| w[b].saturating_sub(w[a]) as f64 * period;
        Some([d(0, 1), d(1, 2), d(2, 3), d(3, 4), d(4, 5)])
    }

    /// Where the coming step's contact rows start in the engine's contact buffer
    /// (`WgpuSim::next_contact_offset`), for the in-step contact fracture.
    pub fn set_contact_rows(&mut self, gpu: &Gpu, offset: u32) {
        if let Some(w) = writes::contact_rows(&mut self.params, offset) {
            self.apply(gpu, &w);
        }
    }

    /// Diagnostic read (waits on the GPU): the last strike window's record, `None` without the
    /// window. It stays until the next strike: `Counters::contact_strikes` grew in the steps
    /// that had one.
    pub fn strike_window(&self, gpu: &Gpu) -> Option<StrikeWindow> {
        self.has_strike_window().then_some(())?;
        Some(StrikeWindow::read(&gpu.read_range(&self.window, 0, stress_layout::fracture::SW_HEAD as usize)))
    }

    /// Diagnostic read: each body slot's in-step contact strike record (meaningful for a
    /// body struck in the last step that had a strike).
    pub fn contact_strikes(&self, gpu: &Gpu) -> Vec<ContactStrike> {
        let w: Vec<[f32; 4]> = gpu.read_range(&self.lp, (LP_CHUNK * self.layout.n) as usize, (LP_BODY * self.layout.b) as usize);
        w.chunks_exact(LP_BODY as usize)
            .map(|c| ContactStrike {
                contact: [c[2][0], c[2][1], c[2][2]],
                peak: c[2][3],
                direction: [c[3][0], c[3][1], c[3][2]],
                speed: c[3][3],
                m_eff: c[4][0],
                face: c[4][1],
                modulus: c[4][2],
                body: c[4][3].to_bits(),
                chunk: c[5][0].to_bits(),
                hertz: c[5][1],
                mass: c[5][2],
                t_in: c[5][3],
            })
            .collect()
    }

    /// Diagnostic read: each chunk's in-step contact increment (translation, rotation;
    /// structure frame) and its load (force with its fixed flag, moment), as the last
    /// strike left them.
    pub fn contact_increments(&self, gpu: &Gpu) -> Vec<[[f32; 4]; 4]> {
        let w: Vec<[f32; 4]> = gpu.read_range(&self.lp, 0, (LP_CHUNK * self.layout.n) as usize);
        w.chunks_exact(LP_CHUNK as usize).map(|c| [c[CS_STATE], c[CS_STATE + 1], c[CS_STATE + 6], c[CS_STATE + 7]]).collect()
    }

    /// The shots strike prediction checks (in order: the first that reaches a body is its
    /// strike), at most [`MAX_SHOTS`]. None until set. Needs the tables' `geometry`.
    pub fn set_shots(&mut self, gpu: &Gpu, shots: &[Shot]) -> Result<(), String> {
        let ws = writes::shots(&self.layout, &mut self.params, self.geometry.size(), shots)?;
        self.apply_all(gpu, &ws);
        Ok(())
    }

    /// Only the split (the gate, then every split kernel): the bonds already marked broken
    /// and their bodies dirty (the tests' entry, and a frame's second half).
    pub fn encode_split(&mut self, gpu: &Gpu, encoder: &mut wgpu::CommandEncoder, step: u32) {
        if legacy_recorder() {
            return self.split_recorded(gpu, encoder, step);
        }
        self.set_step(gpu, step);
        let host_breaks = self.upload_host_breaks(gpu) as u64;
        let cmds = plan::split_only(false, host_breaks, None, self.layout.n as u64, self.layout.e as u64, split_on());
        self.replay(encoder, &cmds, None);
    }

    fn split_recorded(&mut self, gpu: &Gpu, encoder: &mut wgpu::CommandEncoder, step: u32) {
        self.set_step(gpu, step);
        let host_breaks = self.upload_host_breaks(gpu);
        {
            let mut pass = encoder.begin_compute_pass(&Default::default());
            if host_breaks > 0 {
                self.direct(&mut pass, "fr_host_breaks", host_breaks);
            }
            self.direct(&mut pass, "fr_gate", 1);
        }
        self.record_split(encoder);
        self.record_log(gpu, encoder, step);
    }

    fn set_step(&mut self, gpu: &Gpu, step: u32) {
        self.sync_frame(gpu, step, false);
    }

    /// The frame's state (`w_frame`: parity, step, log stamp) for a frame at `step`, the pool's
    /// halves swapped when `advance` (`fr_frame_begin` then advances it on the GPU). The host
    /// mirrors it and writes it only when the GPU's own advance would not land there: the first
    /// frame, or a step off the sequence. In steady state nothing is written.
    fn sync_frame(&mut self, gpu: &Gpu, step: u32, advance: bool) {
        if let Some(w) = self.state.sync_frame(&self.layout, step, self.log_stamp, advance) {
            self.apply(gpu, &w);
        }
    }

    /// `groups` workgroups of kernel `name` in rows of `row` (x), as many rows as they take
    /// (y): the kernel numbers its group `y * row + x` and leaves past `groups`.
    #[allow(dead_code)]
    fn direct_rows(&self, pass: &mut wgpu::ComputePass<'_>, name: &str, groups: usize, row: u32) {
        let (i, k) = self.kernel(name);
        let groups = groups.max(1) as u32;
        pass.set_pipeline(&k.pipeline);
        pass.set_bind_group(0, self.binds[i].as_ref().expect("bound kernel"), &[]);
        pass.dispatch_workgroups(groups.min(row), groups.div_ceil(row), 1);
    }

    fn direct(&self, pass: &mut wgpu::ComputePass<'_>, name: &str, n: usize) {
        let (i, k) = self.kernel(name);
        k.dispatch(pass, self.binds[i].as_ref().expect("bound kernel"), n);
    }

    fn indirect(
        &self,
        pass: &mut wgpu::ComputePass<'_>,
        name: &str,
        arg: u64,
        scan: Option<usize>,
    ) {
        let (i, k) = self.kernel(name);
        pass.set_pipeline(&k.pipeline);
        let bind = match scan {
            Some(s) => &self.scan_binds[s],
            None => self.binds[i].as_ref().expect("bound kernel"),
        };
        pass.set_bind_group(0, bind, &[]);
        pass.dispatch_workgroups_indirect(&self.args, 12 * arg);
    }

    /// The split kernels, sized by the gate (`fr_gate`, in the pass before).
    fn record_split(&self, encoder: &mut wgpu::CommandEncoder) {
        // `STRESS_FRACTURE_SPLIT=0` (a diagnostic): bonds break, bodies never split.
        if std::env::var("STRESS_FRACTURE_SPLIT").is_ok_and(|v| v == "0") {
            return;
        }
        encoder.copy_buffer_to_buffer(&self.sizes, 0, &self.args, 0, 12 * ARGS);
        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor { label: Some("fracture split"), timestamp_writes: None });
        let pass = &mut pass;
        self.indirect(pass, "fr_uf_init", ARG_CHUNKS, None);
        self.indirect(pass, "fr_body_init", ARG_BODIES, None);
        self.indirect(pass, "fr_uf_union", ARG_BONDS, None);
        self.indirect(pass, "fr_uf_flatten", ARG_CHUNKS, None);
        self.indirect(pass, "fr_best_count", ARG_CHUNKS, None);
        self.indirect(pass, "fr_best_root", ARG_CHUNKS, None);
        self.indirect(pass, "fr_mark", ARG_CHUNKS, None);
        // The new pieces ranked, then the free slots listed (ascending).
        self.indirect(pass, "fr_scan_blocks", ARG_SCAN_CHUNKS, None);
        self.indirect(pass, "fr_scan_top", ARG_ONE, None);
        self.indirect(pass, "fr_scan_add", ARG_CHUNKS, None);
        self.indirect(pass, "fr_scan_blocks", ARG_SCAN_BODIES, Some(0));
        self.indirect(pass, "fr_scan_top", ARG_ONE, Some(1));
        self.indirect(pass, "fr_scan_add", ARG_BODIES, Some(2));
        self.indirect(pass, "fr_freelist", ARG_BODIES, None);
        self.indirect(pass, "fr_assign", ARG_CHUNKS, None);
        self.indirect(pass, "fr_piece", ARG_CHUNKS, None);
        self.indirect(pass, "fr_commit", ARG_CHUNKS, None);
        self.indirect(pass, "fr_reparent", ARG_CHUNKS, None);
        self.indirect(pass, "fr_body_clear", ARG_BODIES, None);
    }

    /// Diagnostic read (waits for the GPU).
    pub fn counters(&self, gpu: &Gpu) -> Counters {
        let c: Vec<u32> = gpu.read_range(&self.atom, self.layout.a_counters() as usize, COUNTER_WORDS);
        Counters::from_words(&c)
    }

    /// Diagnostic read: each chunk's load-path displacement (translation, rotation;
    /// structure frame), as the last frame's sweeps left it.
    pub fn lp_displacements(&self, gpu: &Gpu) -> Vec<[[f32; 4]; 2]> {
        let w: Vec<[f32; 4]> = gpu.read_range(&self.lp, 0, (LP_CHUNK * self.layout.n) as usize);
        w.chunks_exact(LP_CHUNK as usize).map(stress_layout::fracture::lp_settled).collect()
    }

    /// Diagnostic read: each chunk's relieved load-path load (force with its fixed flag,
    /// moment; structure frame), as the last frame left it.
    pub fn lp_loads(&self, gpu: &Gpu) -> Vec<[[f32; 4]; 2]> {
        let w: Vec<[f32; 4]> = gpu.read_range(&self.lp, 0, (LP_CHUNK * self.layout.n) as usize);
        w.chunks_exact(LP_CHUNK as usize).map(|c| [c[6], c[7]]).collect()
    }

    /// Diagnostic read: each body slot's last structural strike (`fr_gi_solve`): the pulse's
    /// peak force (N), its duration (s) and the structure's frequency as the solve found it
    /// (rad/s; 0: none, or the static pulse model).
    pub fn impact_responses(&self, gpu: &Gpu) -> Vec<[f32; 3]> {
        let w: Vec<[f32; 4]> = gpu.read_range(&self.lp, (LP_CHUNK * self.layout.n) as usize, (LP_BODY * self.layout.b) as usize);
        w.chunks_exact(LP_BODY as usize).map(|c| [c[2][3], c[6][2], c[6][3]]).collect()
    }

    /// Diagnostic read: each body slot's analytic strike record (meaningful for a body
    /// struck in the last frame).
    pub fn strike_records(&self, gpu: &Gpu) -> Vec<StrikeRecord> {
        let w: Vec<[f32; 4]> = gpu.read_range(&self.lp, (LP_CHUNK * self.layout.n) as usize, (LP_BODY * self.layout.b) as usize);
        w.chunks_exact(LP_BODY as usize)
            .map(|c| StrikeRecord {
                thickness: c[0][0],
                ballistic_speed: c[0][1],
                residual_speed: c[0][2],
                outcome: c[0][3].to_bits(),
                crater_depth: c[1][0],
                spall_depth: c[1][1],
                contact_radius: c[1][2],
                ballistic_energy: c[1][3],
            })
            .collect()
    }

    /// The load and strike models it runs.
    pub fn models(&self) -> (u32, u32) {
        (self.params.load_model, self.params.strike_model)
    }

    /// Diagnostic read: each chunk's engine body.
    pub fn chunk_bodies(&self, gpu: &Gpu) -> Vec<u32> {
        gpu.read_range(&self.work, 0, self.layout.n as usize)
    }

    /// Diagnostic read: whether each bond is intact.
    pub fn bonds_intact(&self, gpu: &Gpu) -> Vec<bool> {
        let w: Vec<u32> = gpu.read_range(
            &self.work,
            self.layout.w_alive() as usize,
            self.layout.e as usize,
        );
        w.into_iter().map(|x| x != 0).collect()
    }

    /// Diagnostic read: each body slot's strike of the last frame (`fracture.slang`
    /// `strike_at`: the shot's centre and its number + 1, 0 for none; its velocity relative
    /// to the body and its entry time; the contact point and force) and its strike words
    /// (`a_strike`: bounds, entry time, distance, entry chunk).
    pub fn strike_frames(&self, gpu: &Gpu) -> (Vec<[[f32; 4]; 3]>, Vec<[u32; 9]>) {
        let at = 2 * self.layout.b as usize + 9 * self.layout.n as usize;
        let f: Vec<[f32; 4]> = gpu.read_range(&self.frames, at, 3 * self.layout.b as usize);
        let w: Vec<u32> = gpu.read_range(&self.atom, self.layout.a_strike() as usize, 9 * self.layout.b as usize);
        (f.chunks_exact(3).map(|p| [p[0], p[1], p[2]]).collect(), w.chunks_exact(9).map(|p| std::array::from_fn(|i| p[i])).collect())
    }

    /// Diagnostic read: each engine body slot's frame (centre of mass and principal
    /// rotation in its structure's frame).
    pub fn body_frames(&self, gpu: &Gpu) -> Vec<FrameRecord> {
        let f: Vec<[f32; 4]> = gpu.read_range(&self.frames, 0, 2 * self.layout.b as usize);
        f.chunks_exact(2).map(|p| [p[0], p[1]]).collect()
    }

    /// Break `bonds` and mark their bodies dirty, as `fr_breaks` would (the tests' and the
    /// predictors' host entry): `intact` is every bond's state before, `chunk_body` every
    /// chunk's body. Two uploads, written before the next submission.
    pub fn break_bonds(
        &self,
        gpu: &Gpu,
        bonds: &[u32],
        intact: &[bool],
        chunk_body: &[u32],
        bond_table: &[[u32; 4]],
    ) {
        self.state.reset_quiet();
        self.apply_all(gpu, &writes::break_bonds(&self.layout, bonds, intact, chunk_body, bond_table));
    }

    /// Break `bonds` with the next recorded frame (or split), touching only their own
    /// words, so a step still in flight keeps every other bond's state: a host pass's
    /// breaks between frames. The GPU marks each bond's body dirty from its own chunk to
    /// body map as it is then (`fr_host_breaks`), not the host's last read, which a step in
    /// flight may have changed by splitting; a bond already broken there is skipped, so the
    /// counters count each bond once.
    pub fn break_bonds_sparse(&mut self, bonds: &[u32]) {
        self.state.break_bonds_sparse(&self.layout, bonds);
    }

    /// The host's breaks since the last recorded frame, written for this one's
    /// `fr_host_breaks` (queue order: before this submission, after every earlier one).
    /// Their count (0: nothing to dispatch).
    fn upload_host_breaks(&mut self, gpu: &Gpu) -> usize {
        let (w, count) = self.state.host_breaks(&self.layout);
        if let Some(w) = w {
            self.apply(gpu, &w);
        }
        count
    }

    /// Remove `chunks` (table indices) with the next frame (stress-layout `host_events`):
    /// every bond touching them breaks, the split leaves each on a body of its own, and that
    /// body is parked static out of every pair. **Their mass leaves the simulation** (the
    /// reference's removal); the returned [`Removal`] says what left, and the GPU counts the
    /// chunks it parked ([`Self::host_counts`]). Forward only: nothing is re-solved. An error
    /// without `FractureTables::host`.
    pub fn remove_chunks(&mut self, chunks: &[u32]) -> Result<Removal, String> {
        self.state.remove_chunks(chunks)
    }

    /// Each `(chunk, supported)` with the next frame: the chunk's support bit written now,
    /// its body re-decided by the frame's split (a body left with no supported chunk falls
    /// free, keeping its pose; one given a support becomes static). An error without
    /// `FractureTables::host`.
    pub fn set_supports(&mut self, gpu: &Gpu, changes: &[(u32, bool)]) -> Result<(), String> {
        if self.blast.is_some() {
            return Err(SOLVER_SUPPORTS.into());
        }
        let ws = self.state.set_supports(changes)?;
        self.apply_all(gpu, &ws);
        Ok(())
    }

    /// The per-chunk loads (the stress frame, world; the moment about the chunk's centre),
    /// persistent until set again (empty: none): the frame's chunk loads take them, and the
    /// rigid step as a force on each dynamic body (the engine's `add_force`). Not with the
    /// quiet gate. An error without `FractureTables::host`.
    pub fn set_chunk_loads(&mut self, gpu: &Gpu, loads: &[ChunkLoad]) -> Result<(), String> {
        let ws = self.state.chunk_loads(&self.layout, loads)?;
        self.apply_all(gpu, &ws);
        Ok(())
    }

    /// Diagnostic read: the chunks the host's removals parked in all, the host events' error
    /// bits (1: a load term past the sums' range), and the bonds the removals cut in all
    /// (also counted in the broken bonds, as the host's breaks are).
    pub fn host_counts(&self, gpu: &Gpu) -> (u32, u32, u32) {
        use stress_layout::host_events as h;
        if self.state.host.is_none() {
            return (0, 0, 0);
        }
        let w: Vec<u32> = gpu.read_range(&self.atom, h::h_base(&self.layout) as usize, h::H_HEAD as usize);
        (w[h::H_PARKED as usize], w[h::H_ERROR as usize], w[h::H_CUT_DONE as usize])
    }

    /// Whether the fracture takes the host's events.
    pub fn takes_host_events(&self) -> bool {
        self.state.host.is_some()
    }

    pub fn body_words() -> u32 {
        BODY_WORDS
    }

    pub fn groups(n: u32) -> u32 {
        groups(n as usize, 64)
    }
}

/// The split on the host (f64): which engine body each chunk ends on, every new piece's
/// slot, and each body's mass, centre of mass and inertia about it (structure frame),
/// after `broken` bonds break. The same rules as `fracture.slang`: pieces are the connected
/// components of each body over its intact bonds, rooted at their lowest chunk; a body's
/// largest piece (ties: the lowest root) keeps it; the k-th other piece by root takes the
/// k-th free slot.
fn groups_of(n: u32) -> u32 {
    n.div_ceil(64).max(1)
}

pub fn reference_split(
    t: &FractureTables,
    intact: &mut [bool],
    broken: &[u32],
    chunk_body: &mut [u32],
    free: &mut [u32],
) -> Vec<(u32, f64, [f64; 3], [[f64; 3]; 3])> {
    let n = t.chunks.len();
    let mut dirty = vec![false; t.frames.len()];
    for &i in broken {
        if intact[i as usize] {
            intact[i as usize] = false;
            dirty[chunk_body[t.bonds[i as usize][0] as usize] as usize] = true;
        }
    }
    // Union-find over the dirty bodies' intact bonds, roots the lowest chunk.
    let mut parent: Vec<usize> = (0..n).collect();
    fn find(p: &mut [usize], mut x: usize) -> usize {
        while p[x] != x {
            p[x] = p[p[x]];
            x = p[x];
        }
        x
    }
    for (i, b) in t.bonds.iter().enumerate() {
        if !intact[i] || !dirty[chunk_body[b[0] as usize] as usize] {
            continue;
        }
        let (ra, rb) = (
            find(&mut parent, b[0] as usize),
            find(&mut parent, b[1] as usize),
        );
        if ra != rb {
            parent[ra.max(rb)] = ra.min(rb);
        }
    }
    let label: Vec<usize> = (0..n).map(|c| find(&mut parent, c)).collect();
    let mut count = vec![0u32; n];
    for c in 0..n {
        if dirty[chunk_body[c] as usize] {
            count[label[c]] += 1;
        }
    }
    let roots: Vec<usize> = (0..n)
        .filter(|&c| dirty[chunk_body[c] as usize] && label[c] == c)
        .collect();
    let mut best: std::collections::HashMap<u32, (u32, usize)> = std::collections::HashMap::new();
    for &r in &roots {
        let e = best.entry(chunk_body[r]).or_insert((0, usize::MAX));
        if count[r] > e.0 || (count[r] == e.0 && r < e.1) {
            *e = (count[r], r);
        }
    }
    let free_list: Vec<u32> = (0..free.len() as u32)
        .filter(|&s| free[s as usize] != 0)
        .collect();
    let mut slot = vec![u32::MAX; n];
    let mut k = 0;
    for &r in &roots {
        let s = chunk_body[r];
        slot[r] = if best[&s].1 == r {
            s
        } else {
            let f = free_list[k];
            k += 1;
            free[f as usize] = 0;
            f
        };
    }
    for c in 0..n {
        if dirty[chunk_body[c] as usize] {
            chunk_body[c] = slot[label[c]];
        }
    }
    // Every piece's mass properties (structure frame), by root.
    roots
        .iter()
        .map(|&r| {
            let mut m = 0.0;
            let mut s = [0.0f64; 3];
            for c in (0..n).filter(|&c| label[c] == r && chunk_body[c] == slot[r]) {
                let k = &t.chunks[c];
                m += k[0][3] as f64;
                for a in 0..3 {
                    s[a] += k[0][3] as f64 * k[0][a] as f64;
                }
            }
            let com = s.map(|x| x / m);
            let mut i = [[0.0f64; 3]; 3];
            for c in (0..n).filter(|&c| label[c] == r && chunk_body[c] == slot[r]) {
                let k = &t.chunks[c];
                let mc = k[0][3] as f64;
                let d = [
                    k[0][0] as f64 - com[0],
                    k[0][1] as f64 - com[1],
                    k[0][2] as f64 - com[2],
                ];
                let dd = d[0] * d[0] + d[1] * d[1] + d[2] * d[2];
                let own = [
                    [k[1][0], k[1][3], k[2][0]],
                    [k[1][3], k[1][1], k[2][1]],
                    [k[2][0], k[2][1], k[1][2]],
                ];
                for a in 0..3 {
                    for b in 0..3 {
                        i[a][b] +=
                            own[a][b] as f64 + mc * (if a == b { dd } else { 0.0 } - d[a] * d[b]);
                    }
                }
            }
            (slot[r], m, com, i)
        })
        .collect()
}
