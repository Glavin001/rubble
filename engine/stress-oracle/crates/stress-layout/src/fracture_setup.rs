//! The fracture's buffers as data (engine/docs/world-on-cuda.md C6): for a fracture's
//! tables and room, every buffer it owns, by a stable id, with its byte size, its kind and
//! its first contents, and the order its kernels bind them in ([`BINDINGS`]). A host
//! allocates what [`setup`] lists, fills each from its [`Init`], and binds each kernel's
//! slots from [`BINDINGS`]: the wgpu host (stress-gpu `GpuFracture::with_capacity`) does
//! that today, a CUDA host fills its parameter bank from the same table.

use crate::fracture::{self as fr, Capacity, CrushParams, FractureParams, FractureTables, Layout, ScanParams, CRUSH_POOL_SPAN, LP_CHUNK, LP_SCALE, MAX_SHOTS};
use crate::plan::arg;
use stress_ref::capability::{LoadModel, PulseModel, StrikeModel};
use stress_ref::load_path::Momentum;

/// A chunk's body before it is placed, and a free slot's (`ingest.rs` `NONE`).
pub const NONE: u32 = u32::MAX;

/// A buffer the fracture owns.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum Buffer {
    Params,
    Chunks,
    Bonds,
    Parts,
    Work,
    Atom,
    /// Body frames, then staging, the strikes and the frame events.
    Frames,
    Loads,
    /// The gates' workgroup counts (storage), and their copy the indirect dispatches read.
    Sizes,
    Args,
    /// The scan's parameters: the new pieces' (every kernel's), the free slots' (the
    /// second scan's three dispatches).
    ScanNew,
    ScanFree,
    Info,
    /// What the core kernels bind in the view's slots until a view is set (one each: a
    /// buffer bound read-only and read-write in one dispatch is invalid).
    ViewParamsPlaceholder,
    ViewChunksPlaceholder,
    ObjectsPlaceholder,
    LinesPlaceholder,
    ShotBodiesPlaceholder,
    Geometry,
    Shots,
    Ext,
    Lp,
    CrushTab,
    CrushRw,
    CrushParams,
    /// The strike window's records (`fr_sw_*`), and its substeps' numbers modulo
    /// `WINDOW_ROUND`, in the scan's slot.
    Window,
    WindowStep0,
    WindowStep1,
    WindowStep2,
    WindowStep3,
    WindowStep4,
    WindowStep5,
}

impl Buffer {
    /// The window's substep numbers, in order.
    pub const WINDOW_STEPS: [Buffer; fr::WINDOW_ROUND as usize] = [Buffer::WindowStep0, Buffer::WindowStep1, Buffer::WindowStep2, Buffer::WindowStep3, Buffer::WindowStep4, Buffer::WindowStep5];

    pub const ALL: [Buffer; 32] = [
        Buffer::Params,
        Buffer::Chunks,
        Buffer::Bonds,
        Buffer::Parts,
        Buffer::Work,
        Buffer::Atom,
        Buffer::Frames,
        Buffer::Loads,
        Buffer::Sizes,
        Buffer::Args,
        Buffer::ScanNew,
        Buffer::ScanFree,
        Buffer::Info,
        Buffer::ViewParamsPlaceholder,
        Buffer::ViewChunksPlaceholder,
        Buffer::ObjectsPlaceholder,
        Buffer::LinesPlaceholder,
        Buffer::ShotBodiesPlaceholder,
        Buffer::Geometry,
        Buffer::Shots,
        Buffer::Ext,
        Buffer::Lp,
        Buffer::CrushTab,
        Buffer::CrushRw,
        Buffer::CrushParams,
        Buffer::Window,
        Buffer::WindowStep0,
        Buffer::WindowStep1,
        Buffer::WindowStep2,
        Buffer::WindowStep3,
        Buffer::WindowStep4,
        Buffer::WindowStep5,
    ];

    /// The plan's buffers the fracture owns (`plan::Buf`).
    pub fn of_plan(b: crate::plan::Buf) -> Option<Buffer> {
        use crate::plan::Buf;
        match b {
            Buf::Sizes => Some(Buffer::Sizes),
            Buf::Args => Some(Buffer::Args),
            Buf::Work => Some(Buffer::Work),
            _ => None,
        }
    }
}

/// How a buffer is used.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kind {
    Uniform,
    /// Storage the host also copies to and from.
    Storage,
    /// Indirect dispatch arguments (copied into, never bound).
    Indirect,
    /// Indirect dispatch arguments a kernel also writes (bound as storage).
    IndirectStorage,
}

/// A buffer's first contents.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Init {
    Zeroed,
    /// These bytes from offset 0, the rest zero. As long as the buffer, its contents at
    /// creation; shorter, written after a zeroed creation (an empty write is none).
    Bytes(Vec<u8>),
}

/// A buffer to make: `B` names it (the fracture's [`Buffer`], the ingest's
/// `ingest_setup::Buffer`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BufferSpec<B = Buffer> {
    pub buf: B,
    pub label: &'static str,
    pub size: u64,
    pub kind: Kind,
    pub init: Init,
}

impl<B> BufferSpec<B> {
    /// Its whole first contents.
    pub fn contents(&self) -> Vec<u8> {
        let mut out = match &self.init {
            Init::Zeroed => Vec::new(),
            Init::Bytes(b) => b.clone(),
        };
        out.resize(self.size as usize, 0);
        out
    }
}

/// A binding slot of the fracture's kernels (`fracture.slang`), in [`BINDINGS`] order.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Bind {
    Params,
    Chunks,
    Bonds,
    Parts,
    Work,
    Atom,
    /// Frames (+ staging).
    Frames,
    EngineBodies,
    EngineColliders,
    /// The ingest's collider table, manifolds and sort.
    IngestColliderInfo,
    IngestManifolds,
    IngestSort,
    /// Loads and pulses.
    Loads,
    /// The gates' sizes.
    Sizes,
    /// The scan's parameters ([`Buffer::ScanNew`], or [`Buffer::ScanFree`] for the second
    /// scan's dispatches).
    Scan,
    Info,
    /// The view's (`fr_view_*`): params, chunks, the renderer's objects and bond lines, the
    /// shots' bodies; their placeholders until a view is set.
    ViewParams,
    ViewChunks,
    Objects,
    Lines,
    ShotBodies,
    /// Strike geometry and shots.
    Geometry,
    Shots,
    /// The load path's and analytic strike's tables.
    Ext,
    Lp,
    /// The engine's contact rows (the in-step contact fracture).
    EngineContacts,
    CrushTab,
    /// Crush state, bills, events.
    CrushRw,
    CrushParams,
    Window,
    /// The engine's scratch words (the strike window reads its sweep list).
    EngineScratch,
}

/// How a slot is bound.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Access {
    Uniform,
    Read,
    ReadWrite,
}

/// The fracture module's binding slots, in order (`fracture.slang`'s parameter block).
pub const BINDINGS: [Bind; 31] = [
    Bind::Params,
    Bind::Chunks,
    Bind::Bonds,
    Bind::Parts,
    Bind::Work,
    Bind::Atom,
    Bind::Frames,
    Bind::EngineBodies,
    Bind::EngineColliders,
    Bind::IngestColliderInfo,
    Bind::IngestManifolds,
    Bind::IngestSort,
    Bind::Loads,
    Bind::Sizes,
    Bind::Scan,
    Bind::Info,
    Bind::ViewParams,
    Bind::ViewChunks,
    Bind::Objects,
    Bind::Lines,
    Bind::ShotBodies,
    Bind::Geometry,
    Bind::Shots,
    Bind::Ext,
    Bind::Lp,
    Bind::EngineContacts,
    Bind::CrushTab,
    Bind::CrushRw,
    Bind::CrushParams,
    Bind::Window,
    Bind::EngineScratch,
];

impl Bind {
    pub const fn access(self) -> Access {
        match self {
            Bind::Params | Bind::Scan | Bind::ViewParams | Bind::CrushParams => Access::Uniform,
            Bind::Chunks | Bind::Bonds | Bind::Parts | Bind::IngestManifolds | Bind::IngestSort | Bind::Info | Bind::ViewChunks | Bind::ShotBodies | Bind::Geometry | Bind::Shots | Bind::Ext | Bind::CrushTab | Bind::EngineScratch => Access::Read,
            Bind::Work | Bind::Atom | Bind::Frames | Bind::EngineBodies | Bind::EngineColliders | Bind::IngestColliderInfo | Bind::Loads | Bind::Sizes | Bind::Objects | Bind::Lines | Bind::Lp | Bind::EngineContacts | Bind::CrushRw | Bind::Window => Access::ReadWrite,
        }
    }

    /// The fracture's own buffer in the slot (the new pieces' scan, the view's
    /// placeholders); `None`: the engine's or the ingest's.
    pub const fn own(self) -> Option<Buffer> {
        Some(match self {
            Bind::Params => Buffer::Params,
            Bind::Chunks => Buffer::Chunks,
            Bind::Bonds => Buffer::Bonds,
            Bind::Parts => Buffer::Parts,
            Bind::Work => Buffer::Work,
            Bind::Atom => Buffer::Atom,
            Bind::Frames => Buffer::Frames,
            Bind::Loads => Buffer::Loads,
            Bind::Sizes => Buffer::Sizes,
            Bind::Scan => Buffer::ScanNew,
            Bind::Info => Buffer::Info,
            Bind::ViewParams => Buffer::ViewParamsPlaceholder,
            Bind::ViewChunks => Buffer::ViewChunksPlaceholder,
            Bind::Objects => Buffer::ObjectsPlaceholder,
            Bind::Lines => Buffer::LinesPlaceholder,
            Bind::ShotBodies => Buffer::ShotBodiesPlaceholder,
            Bind::Geometry => Buffer::Geometry,
            Bind::Shots => Buffer::Shots,
            Bind::Ext => Buffer::Ext,
            Bind::Lp => Buffer::Lp,
            Bind::CrushTab => Buffer::CrushTab,
            Bind::CrushRw => Buffer::CrushRw,
            Bind::CrushParams => Buffer::CrushParams,
            Bind::Window => Buffer::Window,
            Bind::EngineBodies | Bind::EngineColliders | Bind::IngestColliderInfo | Bind::IngestManifolds | Bind::IngestSort | Bind::EngineContacts | Bind::EngineScratch => return None,
        })
    }
}

/// The view params' record (`fracture.slang` `ViewParams`): its placeholder is zero.
pub const VIEW_PARAMS_BYTES: u64 = 32;

/// A fracture's set-up: its layout, its uniforms' records as the host keeps them, which
/// optional kernels it builds, and its buffers.
#[derive(Clone, Debug)]
pub struct Setup {
    pub layout: Layout,
    pub params: FractureParams,
    pub crush: CrushParams,
    /// The crush kernels are built (`FractureTables::crush`).
    pub crush_on: bool,
    /// The load path's, analytic strike's and in-step contact fracture's kernels are built.
    pub models_on: bool,
    /// The strike window's kernels are built.
    pub window_on: bool,
    /// The host's events' kernels are built, and `atom` holds their words
    /// (`FractureTables::host`; `crate::host_events`).
    pub host_on: bool,
    /// Every buffer the fracture owns, in [`Buffer::ALL`] order.
    pub buffers: Vec<BufferSpec>,
}

impl Setup {
    pub fn buffer(&self, b: Buffer) -> &BufferSpec {
        self.buffers.iter().find(|s| s.buf == b).expect("every buffer is set up")
    }
}

fn bytes<T: bytemuck::Pod>(v: &[T]) -> Vec<u8> {
    bytemuck::cast_slice(v).to_vec()
}

/// A storage buffer made from `contents` (stress-gpu `Gpu::storage`): at least 16 bytes,
/// zero padded.
fn storage(buf: Buffer, label: &'static str, contents: Vec<u8>) -> BufferSpec {
    let mut contents = contents;
    if contents.len() < 16 {
        contents.resize(16, 0);
    }
    BufferSpec { buf, label, size: contents.len() as u64, kind: Kind::Storage, init: Init::Bytes(contents) }
}

/// A zeroed storage buffer of `bytes` (stress-gpu `storage_bytes`): at least 16, a
/// multiple of 16; `prefix` written into it.
fn storage_sized(buf: Buffer, label: &'static str, bytes: u64, prefix: Vec<u8>) -> BufferSpec {
    let init = if prefix.is_empty() { Init::Zeroed } else { Init::Bytes(prefix) };
    BufferSpec { buf, label, size: bytes.max(16).next_multiple_of(16), kind: Kind::Storage, init }
}

/// A uniform holding `value`, padded to 16 bytes (stress-gpu `Gpu::uniform`).
fn uniform(buf: Buffer, label: &'static str, value: &[u8]) -> BufferSpec {
    let mut contents = value.to_vec();
    contents.resize(value.len().next_multiple_of(16), 0);
    BufferSpec { buf, label, size: contents.len() as u64, kind: Kind::Uniform, init: Init::Bytes(contents) }
}

/// The fracture of `t` with room for `room` chunks, bonds and parts (stress-gpu
/// `GpuFracture::with_capacity`): `t`'s records first, the rest free (a free chunk's body
/// is NONE, a free bond is broken). `t.frames` and `t.free` cover every body slot. The
/// errors are the host's: a table that does not fit, or does not match the models.
pub fn setup(t: &FractureTables, room: Capacity) -> Result<Setup, String> {
    let (used_n, used_e, b) = (t.chunk_count(), t.bond_count(), t.body_count());
    if used_n > room.chunks || used_e > room.bonds || t.parts.len() as u32 > room.parts {
        return Err(format!("fracture: {used_n} chunks, {used_e} bonds and {} parts; room for {:?}", t.parts.len(), room));
    }
    let (n, e) = (room.chunks, room.bonds);
    // The scans' two levels hold 2^20 words (`fr_scan_top`: one group of 1024 blocks).
    if n > 1 << 20 || b > 1 << 20 {
        return Err(format!("fracture: {n} chunks and {b} body slots; the scans hold at most 2^20 of each"));
    }
    if t.info.len() != used_n as usize || t.chunk_body.len() != used_n as usize || t.free.len() != b as usize {
        return Err("fracture: tables of mismatched lengths".into());
    }
    let layout = Layout { n, e, b, events: room.events };
    let needs_ext = t.load_model != LoadModel::Threshold || matches!(t.strike_model, StrikeModel::Analytic { .. });
    let params = params(t, room, &layout, needs_ext)?;
    let buffers = buffers(t, room, &layout, &params, needs_ext);
    let (crush_tab, crush_rw, crush) = crush_setup(t)?;
    let mut buffers = buffers;
    buffers.extend([crush_tab, crush_rw, uniform(Buffer::CrushParams, "fracture crush params", bytemuck::bytes_of(&crush))]);
    buffers.sort_by_key(|s| Buffer::ALL.iter().position(|&b| b == s.buf));
    Ok(Setup { layout, params, crush, crush_on: t.crush.is_some(), models_on: needs_ext || t.contact_sweeps > 0, window_on: t.window.is_some(), host_on: t.host.is_some(), buffers })
}

/// `atom`'s words before the strike window's.
fn base_atom_words(t: &FractureTables, layout: &Layout) -> u32 {
    match &t.host {
        None => layout.atom_words() + if t.crush.is_some() { layout.cover_words() } else { 0 },
        Some(h) => crate::host_events::host_init(layout, h).0,
    }
}

/// The fracture's uniform at set-up, after the models' checks.
fn params(t: &FractureTables, room: Capacity, layout: &Layout, needs_ext: bool) -> Result<FractureParams, String> {
    let (n, e) = (layout.n, layout.e);
    let [scale_m, scale_s, scale_j] = t.scales();
    let (ext_words, ext_chunks, ext_adj, ext_mat, ext_near) = t.ext.words();
    if needs_ext && (t.ext.bonds.len() != e as usize || t.ext.chunks.len() != n as usize) {
        return Err("fracture: the load path's and analytic strike's tables do not match the bonds and chunks".into());
    }
    if !t.lp_init.is_empty() && t.lp_init.len() != n as usize {
        return Err("fracture: the load path's warm start does not match the chunks".into());
    }
    if t.impact_response.is_some() && !matches!(t.load_model, LoadModel::LoadPath { .. }) {
        return Err("fracture: a strike's structural response is solved by the load path; this fracture runs the threshold rule".into());
    }
    if t.impact_response.is_some() && t.geometry.len() != n as usize {
        return Err("fracture: a strike's structural response needs the strike geometry".into());
    }
    if (t.impact_response.map(|r| r.pulse) == Some(PulseModel::Window)) != t.window.is_some() {
        return Err("fracture: the strike window's response and its tables go together".into());
    }
    if let Some(w) = &t.window {
        if t.contact_sweeps == 0 {
            return Err("fracture: the strike window runs in the step's contact fracture, which is off".into());
        }
        if w.steps == 0 || w.steps % fr::WINDOW_ROUND != 0 {
            return Err(format!("fracture: {} strike-window substeps; a multiple of {}", w.steps, fr::WINDOW_ROUND));
        }
    }
    if t.contact_sweeps % 2 != 0 {
        return Err(format!("fracture: {} contact-fracture sweeps; an even count", t.contact_sweeps));
    }
    if t.contact_sweeps > 0 && t.geometry.len() != n as usize {
        return Err("fracture: the in-step contact fracture needs the strike geometry".into());
    }
    let (cs_c1, cs_c2) = stress_ref::load_path::momentum_coefficients(stress_ref::load_path::IMPACT_LOWER);
    let (sweeps, lp_c1, lp_c2) = match t.load_model {
        LoadModel::LoadPath { sweeps } => {
            if sweeps == 0 || sweeps % 2 != 0 {
                return Err(format!("fracture: {sweeps} load-path sweeps; an even count of at least 2"));
            }
            let (c1, c2) = stress_ref::load_path::momentum_coefficients(stress_ref::load_path::LOWER);
            let c1 = if Momentum::from_env()? == Momentum::Constant { -c1 } else { c1 };
            (sweeps, c1 as f32, c2 as f32)
        }
        LoadModel::Threshold => (0, 0.0, 0.0),
    };
    let params = FractureParams {
        chunk_count: n,
        bond_count: e,
        chunk_used: t.chunk_count(),
        bond_used: t.bond_count(),
        ev_broken_cap: room.events.broken,
        ev_moved_cap: room.events.moved,
        ev_frames_cap: room.events.frames,
        body_count: layout.b,
        max_bodies: t.max_bodies,
        step: 0,
        pool_cap: t.pool_cap,
        impact_peak: t.impact_peak as u32,
        dt: t.dt,
        band: t.band,
        scale_m,
        scale_s,
        scale_j,
        strike_speed: t.strike_speed,
        load_model: matches!(t.load_model, LoadModel::LoadPath { .. }) as u32,
        strike_model: match t.strike_model {
            StrikeModel::Hertz => 0,
            StrikeModel::Analytic { .. } => 1,
            StrikeModel::Radial { .. } => 2,
        },
        strike_radius: match t.strike_model {
            StrikeModel::Radial { radius_mm } => radius_mm as f32 * 1e-3,
            _ => 0.0,
        },
        fracture_work: matches!(t.strike_model, StrikeModel::Analytic { fracture_work: true }) as u32,
        sweeps,
        gx: t.gravity[0],
        gy: t.gravity[1],
        gz: t.gravity[2],
        lp_c1,
        lp_c2,
        ext_chunks,
        ext_adj,
        ext_mat,
        ext_near,
        ext_sides: ext_words.len() as u32,
        lp_scale: LP_SCALE,
        cs_sweeps: t.contact_sweeps,
        cs_row_cap: t.max_contacts,
        cs_c1: cs_c1 as f32,
        cs_c2: cs_c2 as f32,
        gi_mode: match t.impact_response.map(|r| r.pulse) {
            None => 0,
            Some(PulseModel::Static) => 1,
            Some(PulseModel::Dynamic) => 2,
            Some(PulseModel::Split) => 3,
            Some(PulseModel::Pulse) => 4,
            Some(PulseModel::Energy) => 5,
            Some(PulseModel::PulseLine) => 6,
            Some(PulseModel::PulsePlug) => 7,
            // The strike window's own kernels.
            Some(PulseModel::Window) => 0,
        },
        gi_scale: t.impact_response.map_or(1.0, |r| r.scale_pct as f32 * 0.01),
        gi_sweeps: stress_ref::capability::RESPONSE_SWEEPS_MAX,
        sw_steps: t.window.map_or(0, |w| w.steps),
        sw_atom: t.window.map_or(0, |_| base_atom_words(t, layout)),
        sw_pieces: t.window.map_or(0, |w| w.pieces),
        sw_sides: t.window.map_or(0, |w| w.sides),
        sw_colliders: t.window.map_or(0, |w| w.colliders),
        sw_span: t.window.map_or(0.0, |w| w.span),
        sw_h: t.window.map_or(0.0, |w| w.substep),
        sw_loose: t.window.map_or(0.0, |w| w.loose),
        ..Default::default()
    };
    if !t.geometry.is_empty() && t.geometry.len() != t.chunk_count() as usize {
        return Err("fracture: strike geometry of mismatched length".into());
    }
    Ok(params)
}

/// Every buffer but the crush's.
fn buffers(t: &FractureTables, room: Capacity, layout: &Layout, params: &FractureParams, needs_ext: bool) -> Vec<BufferSpec> {
    let (n, e, b) = (layout.n, layout.e, layout.b);
    let used_n = t.chunk_count();
    let mut out = vec![uniform(Buffer::Params, "fracture params", bytemuck::bytes_of(params))];
    out.push(uniform(Buffer::ScanNew, "fracture scan new", bytemuck::bytes_of(&ScanParams { n: used_n, in_base: layout.w_new(), out_base: layout.w_rank(), block_base: layout.scan_new_blocks() })));
    out.push(uniform(Buffer::ScanFree, "fracture scan free", bytemuck::bytes_of(&ScanParams { n: b, in_base: layout.w_free(), out_base: layout.w_free_rank(), block_base: layout.scan_free_blocks() })));
    let padded = |records: Vec<[f32; 4]>, len: usize| {
        let mut r = records;
        r.resize(len.max(1), [0.0; 4]);
        bytes(&r)
    };
    out.push(storage(Buffer::Chunks, "fracture chunks", padded(t.chunks.iter().flatten().copied().collect(), 4 * n as usize)));
    let mut info = t.info.clone();
    info.resize(n.max(1) as usize, 0);
    out.push(storage(Buffer::Info, "fracture chunk info", bytes(&info)));
    let mut bond_records = t.bonds.clone();
    bond_records.resize(e.max(1) as usize, [0; 4]);
    out.push(storage(Buffer::Bonds, "fracture bonds", bytes(&bond_records)));
    out.push(storage(Buffer::Parts, "fracture parts", padded(t.parts.iter().flatten().copied().collect(), 2 * room.parts as usize)));
    // work: each chunk's body (NONE: free), every bond in use intact, the free slots; the
    // rest the kernels write.
    let mut words = vec![0u32; layout.work_words() as usize];
    words[..n as usize].fill(NONE);
    words[..used_n as usize].copy_from_slice(&t.chunk_body);
    words[layout.w_alive() as usize..(layout.w_alive() + t.bond_count()) as usize].fill(1);
    words[layout.w_free() as usize..(layout.w_free() + b) as usize].copy_from_slice(&t.free);
    out.push(storage(Buffer::Work, "fracture work", bytes(&words)));
    // The strike window's words are its last.
    let window = t.window.map_or(0, |w| w.atom_words(b, t.max_bodies));
    // With the host's events their words follow the contact patches' room (crushing's or
    // not), their header written at set-up.
    let atom = match &t.host {
        None => storage_sized(Buffer::Atom, "fracture atom", 4 * (base_atom_words(t, layout) + window) as u64, Vec::new()),
        Some(h) => {
            let (_, head) = crate::host_events::host_init(layout, h);
            storage_sized(Buffer::Atom, "fracture atom", 4 * (base_atom_words(t, layout) + window) as u64, head)
        }
    };
    out.push(atom);
    let mut frames: Vec<[f32; 4]> = t.frames.iter().flatten().copied().collect();
    // + staging (9 per chunk) + the strikes (3 per body slot) + the frame events.
    frames.resize((2 * b + 9 * n + 3 * b + 3 * room.events.frames) as usize, [0.0; 4]);
    out.push(storage(Buffer::Frames, "fracture frames", bytes(&frames)));
    // Per chunk its load, the pulse pool's two halves, per chunk its force and moment.
    out.push(storage_sized(Buffer::Loads, "fracture loads", 16 * (n as u64 + 2 * 3 * t.pool_cap as u64 + 2 * n as u64), Vec::new()));
    out.push(storage_sized(Buffer::Sizes, "fracture sizes", 12 * arg::COUNT, Vec::new()));
    out.push(BufferSpec { buf: Buffer::Args, label: "fracture args", size: 12 * arg::COUNT, kind: Kind::Indirect, init: Init::Zeroed });
    let geometry_records = if t.geometry.is_empty() && used_n > 0 { 0 } else { 3 * n as u64 };
    let g: Vec<[f32; 4]> = t.geometry.iter().flatten().copied().collect();
    out.push(storage_sized(Buffer::Geometry, "fracture strike geometry", 16 * geometry_records, bytes(&g)));
    out.push(storage_sized(Buffer::Shots, "fracture strike shots", 16 * fr::SHOT_WORDS as u64 * MAX_SHOTS as u64, Vec::new()));
    // + per contact row 2 (`fracture.slang` `lp_anchor`).
    let mut lp_words = vec![[0.0f32; 4]; (layout.lp_words() + 2 * t.max_contacts) as usize];
    // (Its third copy: at rest, whichever way its body is swept.)
    for (k, x) in t.lp_init.iter().enumerate() {
        for copy in 0..3 {
            lp_words[LP_CHUNK as usize * k + 2 * copy] = x[0];
            lp_words[LP_CHUNK as usize * k + 2 * copy + 1] = x[1];
        }
    }
    out.push(storage(Buffer::Lp, "fracture lp", bytes(&lp_words)));
    // The load path's bond sides after the tables (`fracture.slang` `lp_side`).
    let (mut ext_words, ..) = t.ext.words();
    if needs_ext || t.contact_sweeps > 0 && !t.ext.bonds.is_empty() {
        ext_words.extend_from_slice(&fr::sides(&t.ext, &t.chunks, &t.bonds));
    }
    out.push(storage_sized(Buffer::Ext, "fracture ext", 16 * ext_words.len() as u64, bytes(&ext_words)));
    for (buf, label) in [(Buffer::ViewChunksPlaceholder, "fracture view placeholder"), (Buffer::ObjectsPlaceholder, "fracture view placeholder"), (Buffer::LinesPlaceholder, "fracture view placeholder"), (Buffer::ShotBodiesPlaceholder, "fracture view placeholder")] {
        out.push(storage_sized(buf, label, 16, Vec::new()));
    }
    out.push(storage_sized(Buffer::Window, "fracture strike window", 16 * t.window.map_or(1, |w| w.words()), Vec::new()));
    for (i, buf) in Buffer::WINDOW_STEPS.into_iter().enumerate() {
        out.push(uniform(buf, "fracture strike window step", bytemuck::bytes_of(&ScanParams { n: i as u32, ..Default::default() })));
    }
    out.push(uniform(Buffer::ViewParamsPlaceholder, "fracture view placeholder", &[0u8; VIEW_PARAMS_BYTES as usize]));
    out
}

/// The crush tables and state (`fracture.slang` `crush_tab`, `crush_rw`) and the crush
/// params; placeholders and zero params without crushing.
fn crush_setup(t: &FractureTables) -> Result<(BufferSpec, BufferSpec, CrushParams), String> {
    let (n, e, b) = (t.chunk_count() as usize, t.bond_count() as usize, t.body_count() as usize);
    let Some(c) = &t.crush else {
        return Ok((storage_sized(Buffer::CrushTab, "fracture crush tables (none)", 16, Vec::new()), storage_sized(Buffer::CrushRw, "fracture crush state (none)", 16, Vec::new()), CrushParams::default()));
    };
    if c.chunks.len() != n || c.bonds.len() != e {
        return Err(format!("fracture crush: {} chunk and {} bond records for {n} chunks and {e} bonds", c.chunks.len(), c.bonds.len()));
    }
    if t.geometry.len() != n {
        return Err("fracture crush: needs the chunks' box geometry (FractureTables::geometry)".into());
    }
    if c.conserve && !c.particles && !(c.fragments.is_power_of_two() && c.fragments <= 64) {
        return Err(format!("fracture crush: {} fragments per chunk; a power of two up to 64", c.fragments));
    }
    if c.max_events == 0 {
        return Err("fracture crush: max_events must be at least 1".into());
    }
    // The crush scan packs a frame's events over its pool entries (`CRUSH_EVENT_ONE`).
    if c.max_events >= 4096 || c.pool.len() >= CRUSH_POOL_SPAN as usize {
        return Err(format!("fracture crush: {} events a frame (under 4096) and a pool of {} (under {CRUSH_POOL_SPAN})", c.max_events, c.pool.len()));
    }
    if c.conserve && c.particles {
        if let Some(k) = c.chunks.iter().position(|r| r[1][2].to_bits() == 1 && !(r[1][3] >= 1.0 && r[1][3] <= 4096.0 && r[1][3].fract() == 0.0)) {
            return Err(format!("fracture crush: chunk {k} crushes into {} particles (a whole number from 1 to 4096)", c.chunks[k][1][3]));
        }
    }
    if c.flow && c.normals.len() != e {
        return Err(format!("fracture crush: the flow needs {e} bond normals, got {}", c.normals.len()));
    }
    // Each chunk's bonds (adjacency), 4 indices a float4.
    let mut adj: Vec<Vec<u32>> = vec![Vec::new(); n];
    for (i, bond) in t.bonds.iter().enumerate() {
        adj[bond[0] as usize].push(i as u32);
        adj[bond[1] as usize].push(i as u32);
    }
    let mut tab: Vec<[f32; 4]> = c.chunks.iter().flatten().copied().collect();
    let t_bonds = tab.len() as u32;
    tab.extend_from_slice(&c.bonds);
    let t_adj = tab.len() as u32;
    let mut list = Vec::new();
    for a in &adj {
        tab.push([f32::from_bits(list.len() as u32), f32::from_bits(a.len() as u32), 0.0, 0.0]);
        list.extend_from_slice(a);
    }
    let t_list = tab.len() as u32;
    for q in list.chunks(4) {
        let mut w = [0.0f32; 4];
        for (i, x) in q.iter().enumerate() {
            w[i] = f32::from_bits(*x);
        }
        tab.push(w);
    }
    let t_pool = tab.len() as u32;
    let pool: &[[u32; 2]] = if c.conserve { &c.pool } else { &[] };
    for p in pool {
        tab.push([f32::from_bits(p[0]), f32::from_bits(p[1]), 0.0, 0.0]);
    }
    let t_normal = tab.len() as u32;
    if c.flow {
        tab.extend_from_slice(&c.normals);
    }
    let r_bill = n as u32;
    // Per body slot 4 float4: the bill (energy, shot + 1), (contact, -), and the strike's
    // contact patch (`fr_strike_patch`).
    let r_shot = r_bill + 4 * b as u32;
    let r_events = r_shot + MAX_SHOTS as u32;
    // After the events: per chunk a blast window's damage, then (with the flow) the bonds'
    // flow loads, 4 a float4.
    let r_blast = r_events + 6 * c.max_events;
    let r_flow = r_blast + n as u32;
    let flow_words = if c.flow { e.div_ceil(4) as u32 } else { 0 };
    // Then per chunk 2 float4: its bond virial from the stress solver's forces
    // (`blast_virial.slang`).
    let r_virial = r_flow + flow_words;
    let rw_words = (r_virial + 2 * n as u32) as u64;
    let params = CrushParams {
        enabled: 1,
        mode: match (c.conserve, c.particles) {
            (false, _) => 0,
            (true, false) => 1,
            (true, true) => 2,
        },
        fragments: if c.conserve && !c.particles { c.fragments } else { 0 },
        pool_size: pool.len() as u32,
        max_events: c.max_events,
        t_bonds,
        t_adj,
        t_list,
        t_pool,
        r_bill,
        r_shot,
        r_events,
        park_y: c.park_y,
        park_step: c.park_step,
        flow: c.flow as u32,
        t_normal,
        r_flow,
        r_blast,
        particle_ccd: (c.particles && c.particle_ccd) as u32,
        r_virial,
        ..Default::default()
    };
    Ok((storage(Buffer::CrushTab, "fracture crush tables", bytes(&tab)), storage_sized(Buffer::CrushRw, "fracture crush state", 16 * rw_words, Vec::new()), params))
}
