//! The fracture host's writes as data (engine/docs/world-on-cuda.md C6): each thing a host
//! changes between frames (the frame's state when off its sequence, the quiet gate's
//! streak, the host's breaks, the shots, the contact rows, placed and retired tables, the
//! crush flow and blast loads) as the bytes it writes where, in order. A host applies them
//! as its queue writes (the wgpu host: `Gpu::write_buffer` before the next submission),
//! so every target writes the same bytes in the same frame.

use crate::fracture::{Base, CrushParams, Events, FractureParams, FractureTables, FrameRecord, Layout, ScanParams, Shot, MAX_SHOTS};
use crate::fracture_setup::{Buffer, NONE};
use crate::plan::{self, arg};
use std::sync::atomic::{AtomicBool, Ordering};

/// `bytes` written into `buf` at byte `offset`: `B` names the buffer (the fracture's
/// [`Buffer`], the stress solver's `blast_setup::Buffer`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Write<B = Buffer> {
    pub buf: B,
    pub offset: u64,
    pub bytes: Vec<u8>,
}

impl<B> Write<B> {
    pub fn of<T: bytemuck::Pod>(buf: B, offset: u64, v: &[T]) -> Write<B> {
        Write { buf, offset, bytes: bytemuck::cast_slice(v).to_vec() }
    }
}

/// The host's state between frames that decides its writes: its mirror of the GPU's frame
/// state, whether the quiet gate's streak starts over, the host's breaks not yet written.
#[derive(Debug)]
pub struct FrameState {
    /// The GPU's frame state as the host expects it (parity, step, log stamp).
    frame: Option<(u32, u32, u32)>,
    /// The quiet gate's streak starts over at the next gated frame: the host changed what
    /// the skipped passes read (chunks or bonds placed or retired, a rebind, a break), or a
    /// frame ran without the gate.
    quiet_reset: AtomicBool,
    /// Bonds the host broke since the last frame was recorded, broken by the next one.
    host_breaks: Vec<u32>,
    /// This step's event lists were opened by the in-step contact fracture (which records
    /// its breaks and splits into them before the frame's own): the frame keeps them.
    events_opened: bool,
    /// The host's events (`crate::host_events`), when the fracture takes them.
    pub host: Option<crate::host_events::HostState>,
}

impl Default for FrameState {
    fn default() -> Self {
        FrameState { frame: None, quiet_reset: AtomicBool::new(true), host_breaks: Vec::new(), events_opened: false, host: None }
    }
}

impl FrameState {
    /// The frame's state (`w_frame`: parity, step, log stamp) for a frame at `step` (its log
    /// stamp `stamp`, else the step), the pool's halves swapped when `advance`
    /// (`fr_frame_begin` then advances it on the GPU). Written only when the GPU's own
    /// advance would not land there: the first frame, or a step off the sequence. In
    /// steady state nothing is written.
    pub fn sync_frame(&mut self, l: &Layout, step: u32, stamp: Option<u32>, advance: bool) -> Option<Write> {
        let stamp = stamp.unwrap_or(step);
        let (parity, last_step, last_stamp) = self.frame.unwrap_or((0, step.wrapping_sub(1), stamp.wrapping_sub(1)));
        let want = (if advance { parity ^ 1 } else { parity }, step, stamp);
        let predicted = if advance { (parity ^ 1, last_step.wrapping_add(1), last_stamp.wrapping_add(1)) } else { (parity, last_step, last_stamp) };
        let write = (self.frame.is_none() || predicted != want).then(|| {
            // The words before the advance, or the state itself without one.
            let words = if advance { [want.0 ^ 1, step.wrapping_sub(1), stamp.wrapping_sub(1)] } else { [want.0, step, stamp] };
            Write::of(Buffer::Work, 4 * l.w_frame() as u64, &words)
        });
        self.frame = Some(want);
        write
    }

    /// The quiet gate's streak starts over at the next gated frame.
    pub fn reset_quiet(&self) {
        self.quiet_reset.store(true, Ordering::Relaxed);
    }

    /// A frame's quiet-gate write: on a `gated` frame after a reset, the streak
    /// (`arg::Q_STATE`'s second word) zeroed before the frame's submission; a frame without
    /// the gate resets the streak for the next.
    pub fn quiet(&self, gated: bool) -> Option<Write> {
        let write = (gated && self.quiet_reset.swap(false, Ordering::Relaxed)).then(|| Write::of(Buffer::Sizes, 12 * arg::Q_STATE + 4, &[0u32]));
        if !gated {
            // A frame the gate does not see: its streak no longer describes the state.
            self.reset_quiet();
        }
        write
    }

    /// The in-step contact fracture's event lists: they start there (the step's first breaks
    /// and splits) when the fracture keeps any, and the frame then keeps them.
    pub fn contact_events(&mut self, l: &Layout) -> bool {
        let events = l.events != Events::default();
        self.events_opened |= events;
        events
    }

    /// Whether a frame opens its event lists (not already opened by the step's in-step
    /// contact fracture).
    pub fn frame_events(&mut self, l: &Layout) -> bool {
        l.events != Events::default() && !std::mem::take(&mut self.events_opened)
    }

    /// The state of a fracture of set-up `s`: with its host's events' mirror when on.
    pub fn of_setup(s: &crate::fracture_setup::Setup) -> FrameState {
        FrameState { host: crate::host_events::HostState::from_setup(s), ..FrameState::default() }
    }

    fn host_mut(&mut self) -> Result<&mut crate::host_events::HostState, String> {
        self.host.as_mut().ok_or_else(|| "fracture: the host's events (chunk removal, supports, per-chunk loads) need FractureTables::host, set when the fracture is made".to_string())
    }

    /// Remove `chunks` with the next frame (`crate::host_events`): their bonds cut after the
    /// frame's verdicts, their bodies parked after its split. Their mass leaves the
    /// simulation.
    pub fn remove_chunks(&mut self, chunks: &[u32]) -> Result<crate::host_events::Removal, String> {
        let r = self.host_mut()?.remove_chunks(chunks)?;
        self.reset_quiet();
        Ok(r)
    }

    /// Each `(chunk, supported)` with the next frame: the writes (now), the bodies
    /// re-decided by the frame's split.
    pub fn set_supports(&mut self, changes: &[(u32, bool)]) -> Result<Vec<Write>, String> {
        let w = self.host_mut()?.set_supports(changes)?;
        self.reset_quiet();
        Ok(w)
    }

    /// The per-chunk loads, persistent until set again (an empty list: none).
    pub fn chunk_loads(&mut self, l: &Layout, loads: &[crate::host_events::ChunkLoad]) -> Result<Vec<Write>, String> {
        self.host_mut()?.chunk_loads(l, loads)
    }

    /// The host's events of this frame: their writes and dispatches (none without them).
    pub fn host_frame(&mut self, l: &Layout) -> (Vec<Write>, crate::host_events::HostOpts) {
        match self.host.as_mut() {
            Some(h) => h.frame(l),
            None => (Vec::new(), Default::default()),
        }
    }

    /// Break `bonds` with the next recorded frame (or split).
    pub fn break_bonds_sparse(&mut self, l: &Layout, bonds: &[u32]) {
        for &i in bonds {
            assert!(i < l.e, "fracture: bond {i} of {}", l.e);
        }
        self.host_breaks.extend_from_slice(bonds);
    }

    /// The host's breaks since the last recorded frame, for this one's `fr_host_breaks`
    /// (their count, then the bonds, each once: the kernel's threads would race on a
    /// repeated one), and their count (0: nothing written, nothing to dispatch).
    pub fn host_breaks(&mut self, l: &Layout) -> (Option<Write>, usize) {
        if self.host_breaks.is_empty() {
            return (None, 0);
        }
        self.host_breaks.sort_unstable();
        self.host_breaks.dedup();
        let mut words = Vec::with_capacity(1 + self.host_breaks.len());
        words.push(self.host_breaks.len() as u32);
        words.append(&mut self.host_breaks);
        (Some(Write::of(Buffer::Work, 4 * l.w_host_breaks() as u64, &words)), words.len() - 1)
    }
}

/// The fracture's uniform, whole.
pub fn params(p: &FractureParams) -> Write {
    Write::of(Buffer::Params, 0, std::slice::from_ref(p))
}

/// The crush params, whole.
pub fn crush_params(c: &CrushParams) -> Write {
    Write::of(Buffer::CrushParams, 0, std::slice::from_ref(c))
}

/// Where the coming step's contact rows start in the engine's contact buffer, for the
/// in-step contact fracture: the params when it moved.
pub fn contact_rows(p: &mut FractureParams, offset: u32) -> Option<Write> {
    (p.cs_row_offset != offset).then(|| {
        p.cs_row_offset = offset;
        params(p)
    })
}

/// The shots strike prediction checks, at most [`MAX_SHOTS`], and their count in the
/// params. `geometry_bytes`: the strike geometry buffer's size (shots need it).
pub fn shots(l: &Layout, p: &mut FractureParams, geometry_bytes: u64, shots: &[Shot]) -> Result<Vec<Write>, String> {
    if shots.len() > MAX_SHOTS {
        return Err(format!("fracture: {} shots; strike prediction holds at most {MAX_SHOTS}", shots.len()));
    }
    if !shots.is_empty() && l.n > 0 && geometry_bytes < 48 * l.n as u64 {
        return Err("fracture: shots set without strike geometry".into());
    }
    // `fracture.slang` `shots`: SHOT_WORDS float4 a shot.
    let words: Vec<[f32; 4]> = shots
        .iter()
        .flat_map(|s| {
            let (half, at, rotation) = match (s.at, s.body_part) {
                (_, Some(b)) => (b.half.unwrap_or([0.0; 3]), [b.centre[0], b.centre[1], b.centre[2], if b.half.is_some() { 2.0 } else { 3.0 }], b.rotation),
                (Some(p), None) => ([0.0; 3], [p[0], p[1], p[2], 1.0], [0.0, 0.0, 0.0, 1.0]),
                (None, None) => ([0.0; 3], [0.0; 4], [0.0, 0.0, 0.0, 1.0]),
            };
            [[f32::from_bits(s.body), s.bound, s.face, s.mass], [s.modulus, f32::from_bits(s.launch), 0.0, 0.0], at, rotation, [half[0], half[1], half[2], 0.0]]
        })
        .collect();
    let mut out = Vec::new();
    if !words.is_empty() {
        out.push(Write::of(Buffer::Shots, 0, &words));
    }
    p.shot_count = shots.len() as u32;
    out.push(params(p));
    Ok(out)
}

/// Every bond's compressive flow load (N) for the crush estimate (`CrushTables::flow`).
pub fn crush_flow(l: &Layout, c: &CrushParams, loads: &[f32]) -> Result<Write, String> {
    if c.enabled == 0 || c.flow == 0 {
        return Err("fracture crush: set_crush_flow without CrushTables::flow".into());
    }
    if loads.len() != l.e as usize {
        return Err(format!("fracture crush: {} flow loads for {} bonds", loads.len(), l.e));
    }
    let mut words = loads.to_vec();
    words.resize(4 * (l.e as usize).div_ceil(4), 0.0);
    Ok(Write::of(Buffer::CrushRw, 16 * c.r_flow as u64, &words))
}

/// Per chunk a blast window's crush damage and its peak (p, q) (`fr_crush_blast`).
pub fn crush_blast(l: &Layout, c: &CrushParams, words: &[[f32; 4]]) -> Result<Write, String> {
    if c.enabled == 0 {
        return Err("fracture crush: set_crush_blast without crushing".into());
    }
    if words.len() != l.n as usize {
        return Err(format!("fracture crush: {} blast records for {} chunks", words.len(), l.n));
    }
    Ok(Write::of(Buffer::CrushRw, 16 * c.r_blast as u64, words))
}

/// What placing `t` at `at` writes (stress-gpu `GpuFracture::append`), in order, and its
/// error, if any: the writes before an error are the host's to apply all the same (the
/// free slots are checked as they are written). `parts_room` and `geometry_bytes`: the
/// parts' room and the strike geometry buffer's size. The params' high-water marks and
/// scales move on only without an error.
#[allow(clippy::too_many_arguments)]
pub fn append(l: &Layout, p: &mut FractureParams, parts_room: u64, geometry_bytes: u64, at: Base, t: &FractureTables, frames: &[(u32, FrameRecord)], free: &[u32], scales: Option<[f32; 3]>) -> (Vec<Write>, Result<(), String>) {
    let mut out = Vec::new();
    let (n, e, parts) = (t.chunk_count(), t.bond_count(), t.parts.len() as u32);
    if at.chunk + n > l.n || at.bond + e > l.e || u64::from(at.part + parts) > parts_room {
        return (out, Err(format!("fracture: placing {n} chunks at {}, {e} bonds at {}, {parts} parts at {}; room for {} chunks, {} bonds, {} parts", at.chunk, at.bond, at.part, l.n, l.e, parts_room)));
    }
    if t.info.len() != n as usize || t.chunk_body.len() != n as usize || (!t.geometry.is_empty() && t.geometry.len() != n as usize) {
        return (out, Err("fracture: appended tables of mismatched lengths".into()));
    }
    if let Some(&(slot, _)) = frames.iter().find(|(slot, _)| *slot >= l.b) {
        return (out, Err(format!("fracture: body slot {slot}; the tables cover {}", l.b)));
    }
    if n > 0 {
        let flat: Vec<[f32; 4]> = t.chunks.iter().flatten().copied().collect();
        out.push(Write::of(Buffer::Chunks, 64 * at.chunk as u64, &flat));
        out.push(Write::of(Buffer::Info, 4 * at.chunk as u64, &t.info));
        out.push(Write::of(Buffer::Work, 4 * (l.w_body() + at.chunk) as u64, &t.chunk_body));
        if !t.geometry.is_empty() {
            if geometry_bytes < 48 * l.n as u64 {
                return (out, Err("fracture: strike geometry appended to tables made without it".into()));
            }
            let g: Vec<[f32; 4]> = t.geometry.iter().flatten().copied().collect();
            out.push(Write::of(Buffer::Geometry, 48 * at.chunk as u64, &g));
        }
    }
    if e > 0 {
        out.push(Write::of(Buffer::Bonds, 16 * at.bond as u64, &t.bonds));
        out.push(Write::of(Buffer::Work, 4 * (l.w_alive() + at.bond) as u64, &vec![1u32; e as usize]));
    }
    if parts > 0 {
        let flat: Vec<[f32; 4]> = t.parts.iter().flatten().copied().collect();
        out.push(Write::of(Buffer::Parts, 32 * at.part as u64, &flat));
    }
    for (slot, frame) in frames {
        out.push(Write::of(Buffer::Frames, 32 * *slot as u64, frame));
    }
    let mut sorted = free.to_vec();
    sorted.sort_unstable();
    let mut k = 0;
    while k < sorted.len() {
        let first = sorted[k];
        if first >= l.b {
            return (out, Err(format!("fracture: free body slot {first}; the tables cover {}", l.b)));
        }
        let mut end = k + 1;
        while end < sorted.len() && sorted[end] == first + (end - k) as u32 && sorted[end] < l.b {
            end += 1;
        }
        // One write per run of consecutive slots.
        out.push(Write::of(Buffer::Work, 4 * (l.w_free() + first) as u64, &vec![1u32; end - k]));
        k = end;
    }
    p.chunk_used = p.chunk_used.max(at.chunk + n);
    p.bond_used = p.bond_used.max(at.bond + e);
    if let Some(scales) = scales {
        [p.scale_m, p.scale_s, p.scale_j] = scales;
    }
    out.push(params(p));
    out.push(scan_new(l, p.chunk_used));
    (out, Ok(()))
}

/// The new pieces' scan over the `chunks` in use.
pub fn scan_new(l: &Layout, chunks: u32) -> Write {
    let scan = ScanParams { n: chunks, in_base: l.w_new(), out_base: l.w_rank(), block_base: l.scan_new_blocks() };
    Write::of(Buffer::ScanNew, 0, std::slice::from_ref(&scan))
}

/// Free `chunks` chunks and `bonds` bonds placed at `at` (a free chunk's body is NONE, a
/// free bond broken) and take `slots` out of the body slots a split may use.
pub fn retire(l: &Layout, at: Base, chunks: u32, bonds: u32, slots: &[u32]) -> Vec<Write> {
    let mut out = Vec::new();
    if chunks > 0 {
        out.push(Write::of(Buffer::Work, 4 * (l.w_body() + at.chunk) as u64, &vec![NONE; chunks as usize]));
    }
    if bonds > 0 {
        out.push(Write::of(Buffer::Work, 4 * (l.w_alive() + at.bond) as u64, &vec![0u32; bonds as usize]));
    }
    for &s in slots {
        out.push(Write::of(Buffer::Work, 4 * (l.w_free() + s) as u64, &[0u32]));
    }
    out
}

/// Break `bonds` and mark their bodies dirty, as `fr_breaks` would: `intact` is every
/// bond's state before, `chunk_body` every chunk's body. Each bond's state, the dirty
/// bodies and the frame's broken count (`C_FRAME_BROKEN`: the gate runs the split).
pub fn break_bonds(l: &Layout, bonds: &[u32], intact: &[bool], chunk_body: &[u32], bond_table: &[[u32; 4]]) -> Vec<Write> {
    let mut alive: Vec<u32> = intact.iter().map(|&b| b as u32).collect();
    let mut dirty = vec![0u32; l.b as usize];
    let mut count = 0u32;
    for &i in bonds {
        if alive[i as usize] != 0 {
            alive[i as usize] = 0;
            dirty[chunk_body[bond_table[i as usize][0] as usize] as usize] = 1;
            count += 1;
        }
    }
    vec![
        Write::of(Buffer::Work, 4 * l.w_alive() as u64, &alive),
        Write::of(Buffer::Atom, 4 * l.a_dirty() as u64, &dirty),
        Write::of(Buffer::Atom, 4 * l.a_counters() as u64, &[count]),
    ]
}

/// What a frame's list depends on that the host decides, beside its uniforms' records.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FrameHost {
    /// Behind the quiet gate (the ingest's merge in the frame).
    pub gated: bool,
    /// The stress solver decides the bonds.
    pub solver: bool,
    pub stress_view: bool,
    /// What each joint carries (`fr_lp_view_force`): the load path with the strike window only.
    pub force_view: bool,
    /// The frame opens its event lists ([`FrameState::frame_events`]).
    pub events: bool,
    /// The host's breaks this frame ([`FrameState::host_breaks`]).
    pub host_breaks: u64,
    pub timed: bool,
    pub split: bool,
    /// The host's events this frame ([`FrameState::host_frame`]).
    pub host: crate::host_events::HostOpts,
}

/// A frame's list's options (`plan::frame`) from the host's records of its uniforms.
pub fn frame_opts(p: &FractureParams, l: &Layout, c: &CrushParams, h: FrameHost) -> plan::FrameOpts {
    plan::FrameOpts {
        gated: h.gated,
        // The chunks and bonds in use (a shared fracture's tables are sized for its room).
        chunks: p.chunk_used as u64,
        bonds: p.bond_used as u64,
        bodies: l.b as u64,
        table_chunks: l.n as u64,
        crush: c.enabled != 0,
        crush_loads_quiet: c.flow == 0 && c.bond_virial == 0,
        solver: h.solver,
        load_path: (p.load_model == 1).then_some(p.sweeps),
        strike: match p.strike_model {
            0 => plan::Strike::Hertz,
            2 => plan::Strike::Radial,
            _ => plan::Strike::Analytic,
        },
        response: p.gi_mode != 0,
        shots: p.shot_count,
        stress_view: h.stress_view,
        force_view: h.force_view,
        events: h.events,
        host_breaks: h.host_breaks,
        timed: h.timed,
        split: h.split,
        host: h.host,
    }
}

/// The in-step contact fracture's list's options (`plan::contact_fracture`); `None` when the
/// fracture has none (`cs_sweeps` 0). `events`: [`FrameState::contact_events`].
pub fn contact_opts(p: &FractureParams, l: &Layout, events: bool, timed: bool, split: bool) -> Option<plan::ContactOpts> {
    if p.cs_sweeps == 0 {
        return None;
    }
    let load_path = p.load_model == 1;
    Some(plan::ContactOpts { events, rows_word: l.w_cs_rows() as u64, load_path, analytic: !load_path && p.strike_model == 1, response: p.gi_mode != 0, plug: p.gi_mode == 7, window: p.sw_steps, timed, split })
}
