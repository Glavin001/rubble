//! The fracture world's frame as a command list, without a GPU: what stress-gpu's
//! `GpuFracture` dispatches each step, in order, as data. A host (wgpu today; CUDA and
//! native Metal by the same list) allocates the buffers, binds them and replays the
//! commands; none of them decides an order of its own.
//!
//! The list for a frame does not depend on what breaks in it: every dispatch whose size
//! the frame decides is indirect, sized on the GPU by a gate kernel (`fr_gate`,
//! `fr_quiet`, `fr_cs_gate`, `fr_crush_gate`) that writes [`Buf::Sizes`]; a copy to
//! [`Buf::Args`] then precedes the dispatches that read them (WebGPU does not let one
//! buffer be written as storage and read as indirect arguments in one pass).

/// The shader an entry is in (its file in stress-gpu `shaders/`, and the module name of
/// each backend's build of it).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Module {
    Fracture,
    FractureLog,
    /// The contact ingest (`coupling.slang`).
    Coupling,
    /// The stress solver's frame: the fracture's breaks in, its loads, its breaks out.
    BlastFracture,
    BlastTopology,
    BlastMotion,
    /// The solve: an island a group (`blast_native`), or the host-path CGLS (`blast_cgls`).
    BlastNative,
    BlastCgls,
    /// The solve of the large islands, over many groups.
    BlastNativeWide,
    BlastWideGate,
    BlastVirial,
    BlastMaterial,
    BlastView,
}

impl Module {
    pub fn name(self) -> &'static str {
        match self {
            Module::Fracture => "fracture",
            Module::FractureLog => "fracture_log",
            Module::Coupling => "coupling",
            Module::BlastFracture => "blast_fracture",
            Module::BlastTopology => "blast_topology",
            Module::BlastMotion => "blast_motion",
            Module::BlastNative => "blast_native",
            Module::BlastCgls => "blast_cgls",
            Module::BlastNativeWide => "blast_native_wide",
            Module::BlastWideGate => "blast_wide_gate",
            Module::BlastVirial => "blast_virial",
            Module::BlastMaterial => "blast_material",
            Module::BlastView => "blast_view",
        }
    }
}

/// The triples of [`Buf::Sizes`] / [`Buf::Args`] (12 bytes each: an indirect dispatch's
/// workgroup counts), by index.
pub mod arg {
    /// Triples in all.
    pub const COUNT: u64 = 41;
    pub const CHUNKS: u64 = 0;
    pub const BONDS: u64 = 1;
    pub const BODIES: u64 = 2;
    pub const SCAN_CHUNKS: u64 = 3;
    pub const SCAN_BODIES: u64 = 4;
    pub const ONE: u64 = 5;
    pub const CS_BODIES: u64 = 6;
    pub const CS_ROWS: u64 = 7;
    pub const CS_PICK: u64 = 8;
    pub const CS_LIST: u64 = 9;
    pub const CS_CHUNKS: u64 = 10;
    pub const CS_BONDS: u64 = 11;
    pub const CS_SLOTS: u64 = 12;
    pub const CS_SAVE: u64 = 13;
    pub const CRUSH_CHUNKS: u64 = 14;
    pub const CRUSH_SCAN: u64 = 15;
    pub const CRUSH_ONE: u64 = 16;
    /// The quiet gate's: the chunks and bonds of a frame that is not quiet (0 groups when
    /// it is), then the ingest's five from `Q_CHUNKS + 2`.
    pub const Q_CHUNKS: u64 = 17;
    pub const Q_BONDS: u64 = 18;
    /// The quiet gate's state (its streak in the second word).
    pub const Q_STATE: u64 = 24;
    /// A frame's predicted strikes (`fr_strike_gate`): no group on a frame no shot strikes
    /// in. The chunks, bonds, body slots and shots, one group, `fr_il_run`'s rows and
    /// `fr_gi_solve`'s groups.
    pub const STRIKE_CHUNKS: u64 = 25;
    pub const STRIKE_BONDS: u64 = 26;
    pub const STRIKE_BODIES: u64 = 27;
    pub const STRIKE_SHOTS: u64 = 28;
    pub const STRIKE_ONE: u64 = 29;
    pub const STRIKE_IL_RUN: u64 = 30;
    pub const STRIKE_GI_SOLVE: u64 = 31;
    /// A frame's crushes (`fr_crush_bonds_gate`): no group on a frame nothing crushes in.
    pub const CRUSH_BONDS: u64 = 32;
    pub const CRUSH_MARK: u64 = 33;
    /// The strike window's (`fr_cs_gate`, `fr_sw_gate`): its fixed words, its strikers' lists,
    /// its pieces, the step's contact rows.
    pub const SW_FIXED: u64 = 34;
    pub const SW_LIST: u64 = 35;
    /// A group for each of its pieces (`fr_sw_index`).
    pub const SW_EACH: u64 = 36;
    pub const SW_PIECES: u64 = 37;
    pub const SW_ROWS: u64 = 38;
    /// The pairs of the engine's sweep list (`fr_sw_strikers`).
    pub const SW_PAIRS: u64 = 39;
    /// Its joints, contacts and near pairs, on each of their pieces.
    pub const SW_SIDES: u64 = 40;
    /// Bytes of the triples.
    pub const BYTES: u64 = 12 * COUNT;
}

/// The shots strike prediction checks, at most: the shot table's capacity. Its kernels
/// loop over the shots set, never over this, so room costs nothing; a vehicle's chassis is
/// a few dozen shots (each of its boxes and rim and shell spheres), so this holds a
/// street's traffic.
pub const MAX_SHOTS: u32 = 1024;

/// A row of `fr_il_run` / `fr_gi_solve` groups (WebGPU's largest dispatch dimension).
pub const RUN_ROW: u32 = 65_535;

/// The in-step contact fracture's timestamps (a diagnostic), and the load path's frame
/// stages' after them.
pub const CS_STAMPS: u32 = 6;
pub const LP_STAMPS: u32 = 6;

/// A buffer a command copies between (the dispatches' own buffers are their module's
/// bindings).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Buf {
    /// The gates' workgroup counts (storage).
    Sizes,
    /// The same, as indirect arguments.
    Args,
    /// The fracture's `work` words.
    Work,
    /// The rigid engine's step counters (engine-schema `StepCounters`).
    EngineCounters,
    /// The rigid engine's bodies (engine-schema `BodyState`).
    EngineBodies,
    /// The ingest's copy of them at the frame's start.
    StartBodies,
    /// The ingest's row counts, whose words from 512 its prep kernels write as workgroup
    /// counts ([`ingest::ROWS_WORD`]...), and their copy as indirect arguments.
    RowCounts,
    IngestIndirect,
    /// The stress solver's workgroup counts (storage; [`solver::slot`]) and their copy as
    /// indirect arguments.
    SolverArgs,
    SolverDispatch,
    /// The wide solve's row table (its node, bond and row grids from byte 16) and its
    /// indirect arguments: the iterations' (bytes 0..48, which the gate zeroes once no row
    /// is active), then the set-up's and the end's (48..96).
    WideMeta,
    WideDispatch,
}

/// A timestamp a pass writes, where the host times the stage (a diagnostic; hosts that
/// do not time ignore it): query `index`, at the pass's end or its beginning.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Stamp {
    pub index: u32,
    pub end: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Cmd {
    /// The dispatches up to the next command that is not one run together (a compute pass
    /// on WebGPU). A pass may hold none (a timing mark).
    Pass { label: Option<&'static str>, stamp: Option<Stamp> },
    Copy { src: Buf, src_offset: u64, dst: Buf, dst_offset: u64, size: u64 },
    /// `entry` over `items` items: `ceil(items / workgroup size)` workgroups, one at least.
    Dispatch { module: Module, entry: &'static str, items: u64 },
    /// `entry` over `groups` workgroups (one at least) in rows of `row` along x, as many
    /// rows as they take along y: the kernel numbers its group `y * row + x`.
    DispatchRows { module: Module, entry: &'static str, groups: u32, row: u32 },
    /// `entry` over the workgroups of triple `arg` of [`Buf::Args`]. `scan`: the free-slot
    /// scan's bind group of that index in place of the entry's own (the scan kernels run
    /// over the chunks and again over the body slots).
    Indirect { module: Module, entry: &'static str, arg: u64, scan: Option<u8> },
    /// `entry` over the workgroups at byte `offset` of `args`.
    IndirectAt { module: Module, entry: &'static str, args: Buf, offset: u64 },
    /// `entry` over `groups` workgroups.
    Groups { module: Module, entry: &'static str, groups: u32 },
    /// The parameter block (`coupling.slang` `IngestParams`, as words) of the module's
    /// dispatches from here to its next one.
    Params { module: Module, words: [u32; 8] },
    /// The contact ingest's gated merge goes here ([`ingest::merge`]).
    IngestMerge,
    /// The stress solver's frame goes here (stress-gpu `BlastFrame::record`).
    Solver,
}

/// How a predicted strike's breaks are decided (`FractureParams::strike_model`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Strike {
    Hertz,
    Analytic,
    Radial,
}

/// What a frame's list depends on.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FrameOpts {
    /// Behind the quiet gate, with the ingest's merge in the frame.
    pub gated: bool,
    /// The chunks and bonds in use, and the body slots.
    pub chunks: u64,
    pub bonds: u64,
    pub bodies: u64,
    /// The chunks the tables hold (the crush mark runs over them all).
    pub table_chunks: u64,
    pub crush: bool,
    /// Its loads come from the frame's contacts alone (no support-loss flow, no bond
    /// virial): behind the quiet gate they are skipped with the frame's.
    pub crush_loads_quiet: bool,
    /// The stress solver decides the bonds (in place of the contact-force threshold).
    pub solver: bool,
    /// The load path decides them: its sweeps a frame.
    pub load_path: Option<u32>,
    pub strike: Strike,
    /// A strike's structural response (`gi_mode`).
    pub response: bool,
    pub shots: u32,
    pub stress_view: bool,
    pub force_view: bool,
    /// Open the frame's event lists (not already opened by the in-step contact fracture).
    pub events: bool,
    /// Bonds the host breaks this frame.
    pub host_breaks: u64,
    /// The load path's stages timed, a pass each (`STRESS_CS_TIMING=1`).
    pub timed: bool,
    /// Bodies split (off: bonds break and nothing splits, a diagnostic).
    pub split: bool,
    /// The host's events this frame (`crate::host_events`; default: none).
    pub host: crate::host_events::HostOpts,
}

const F: Module = Module::Fracture;

fn pass(out: &mut Vec<Cmd>) {
    out.push(Cmd::Pass { label: None, stamp: None });
}

fn labelled(out: &mut Vec<Cmd>, label: &'static str) {
    out.push(Cmd::Pass { label: Some(label), stamp: None });
}

fn direct(out: &mut Vec<Cmd>, entry: &'static str, items: u64) {
    out.push(Cmd::Dispatch { module: F, entry, items });
}

fn indirect(out: &mut Vec<Cmd>, entry: &'static str, arg: u64) {
    out.push(Cmd::Indirect { module: F, entry, arg, scan: None });
}

fn copy_args(out: &mut Vec<Cmd>) {
    out.push(Cmd::Copy { src: Buf::Sizes, src_offset: 0, dst: Buf::Args, dst_offset: 0, size: arg::BYTES });
}

fn sweep(s: u32) -> &'static str {
    if s % 2 == 0 {
        "fr_lp_sweep_even"
    } else {
        "fr_lp_sweep_odd"
    }
}

/// A frame: its loads and breaks, its predicted strikes, then its splits, crushes and
/// log (each gated on the GPU).
pub fn frame(o: &FrameOpts) -> Vec<Cmd> {
    let mut out = Vec::new();
    let (n, e, b) = (o.chunks, o.bonds, o.bodies);
    let out = &mut out;
    pass(out);
    direct(out, "fr_frame_begin", 1);
    if o.gated {
        direct(out, "fr_quiet", 1);
        out.push(Cmd::IngestMerge);
    }
    assert!(!(o.gated && o.host.loads), "fracture: the host's per-chunk loads with the quiet gate (a quiet frame skips the loads they add to): run the frame without the gate");
    if o.events || o.host_breaks > 0 || o.host.dirty > 0 {
        pass(out);
        if o.events {
            // Before the host's breaks, which it records.
            direct(out, "fr_events_reset", 1);
        }
        if o.host_breaks > 0 {
            direct(out, "fr_host_breaks", o.host_breaks);
        }
        if o.host.dirty > 0 {
            // Bodies whose supports the host changed: the split re-decides them.
            direct(out, "fr_host_dirty", o.host.dirty);
        }
    }
    let timed = o.timed && o.load_path.is_some();
    if let (true, Some(sweeps)) = (timed, o.load_path) {
        // The load path's stages, a pass each.
        let at = |i: u32| Some(Stamp { index: CS_STAMPS + i, end: true });
        out.push(Cmd::Pass { label: None, stamp: at(0) });
        let loads: &[&'static str] = match (o.crush, o.host.loads) {
            (true, true) => &["fr_loads", "fr_host_loads", "fr_crush_loads"],
            (true, false) => &["fr_loads", "fr_crush_loads"],
            (false, true) => &["fr_loads", "fr_host_loads"],
            (false, false) => &["fr_loads"],
        };
        let stages: [&[&'static str]; 5] = [loads, &["fr_lp_clear", "fr_lp_sum", "fr_lp_relief"], &["fr_lp_block", "fr_lp_along", "fr_lp_restart"], &[], &["fr_lp_breaks"]];
        for (i, names) in stages.iter().enumerate() {
            out.push(Cmd::Pass { label: None, stamp: at(i as u32 + 1) });
            for &name in names.iter() {
                let size = match name {
                    "fr_lp_clear" => b,
                    "fr_lp_breaks" => e,
                    _ => n,
                };
                direct(out, name, size);
            }
            if i == 3 {
                for s in 0..sweeps {
                    direct(out, sweep(s), n);
                }
            }
        }
    }
    labelled(out, "fracture loads");
    if !timed {
        if o.gated {
            indirect(out, "fr_loads", arg::Q_CHUNKS);
        } else {
            direct(out, "fr_loads", n);
        }
        if o.host.loads {
            // The host's per-chunk loads added to the frame's.
            direct(out, "fr_host_loads", n);
        }
        if o.crush && !o.solver {
            // Before the breaks: the chunk's bonds as the frame's loads met them.
            if o.gated && o.crush_loads_quiet {
                indirect(out, "fr_crush_loads", arg::Q_CHUNKS);
            } else {
                direct(out, "fr_crush_loads", n);
            }
        }
        if o.solver {
            // The stress solver decides the bonds, between the passes.
        } else if let Some(sweeps) = o.load_path {
            direct(out, "fr_lp_clear", b);
            direct(out, "fr_lp_sum", n);
            direct(out, "fr_lp_relief", n);
            direct(out, "fr_lp_block", n);
            direct(out, "fr_lp_along", n);
            direct(out, "fr_lp_restart", n);
            for s in 0..sweeps {
                direct(out, sweep(s), n);
            }
            if o.stress_view {
                direct(out, "fr_lp_view", n);
            }
            if o.force_view {
                direct(out, "fr_lp_view_force", n);
            }
            direct(out, "fr_lp_breaks", e);
        } else {
            if o.stress_view {
                direct(out, "fr_stress_clear", n);
                direct(out, "fr_stress_breaks", e);
            }
            if o.gated {
                indirect(out, "fr_breaks", arg::Q_BONDS);
            } else {
                direct(out, "fr_breaks", e);
            }
        }
    }
    if o.solver {
        out.push(Cmd::Solver);
    }
    // The predicted strikes, sized by whether a shot strikes this frame (`fr_strike_gate`);
    // the crushed chunks' bonds, by whether a chunk crushed (`fr_crush_bonds_gate`).
    let crush_loads_after = |out: &mut Vec<Cmd>| {
        if o.crush && o.solver {
            // After the solve: its bond forces as the solve met them.
            direct(out, "fr_crush_loads", n);
        }
    };
    if o.shots > 0 {
        pass(out);
        crush_loads_after(out);
        direct(out, "fr_strike_reset", b);
        direct(out, "fr_strike_bounds", n);
        direct(out, "fr_strike_find", b);
        direct(out, "fr_strike_gate", 1);
        out.push(Cmd::Copy { src: Buf::Sizes, src_offset: 12 * arg::STRIKE_CHUNKS, dst: Buf::Args, dst_offset: 12 * arg::STRIKE_CHUNKS, size: 12 * 7 });
        pass(out);
        indirect(out, "fr_strike_entry", arg::STRIKE_CHUNKS);
        indirect(out, "fr_strike_nearest", arg::STRIKE_CHUNKS);
        if o.crush {
            // Before fr_strike_force, which drops a strike it finds no entry for: the
            // contact patch, the chunks on it, their crush from each shot's kinetic energy.
            indirect(out, "fr_strike_patch", arg::STRIKE_BODIES);
            indirect(out, "fr_strike_cover", arg::STRIKE_CHUNKS);
            indirect(out, "fr_strike_claim", arg::STRIKE_CHUNKS);
            indirect(out, "fr_strike_crush", arg::STRIKE_SHOTS);
        }
        indirect(out, "fr_strike_force", arg::STRIKE_BODIES);
        match o.strike {
            Strike::Hertz => indirect(out, "fr_strike_breaks", arg::STRIKE_BONDS),
            Strike::Radial => indirect(out, "fr_strike_radial", arg::STRIKE_BONDS),
            Strike::Analytic => {
                if o.response {
                    indirect(out, "fr_gi_begin", arg::STRIKE_ONE);
                }
                indirect(out, "fr_il_first_reset", arg::STRIKE_ONE);
                indirect(out, "fr_il_first", arg::STRIKE_BODIES);
                indirect(out, "fr_il_begin", arg::STRIKE_BODIES);
                indirect(out, "fr_il_tube_count", arg::STRIKE_CHUNKS);
                indirect(out, "fr_il_tube_base", arg::STRIKE_BODIES);
                indirect(out, "fr_il_tube_collect", arg::STRIKE_CHUNKS);
                // A group per body slot, in rows of `RUN_ROW` (the gate's triple).
                indirect(out, "fr_il_run", arg::STRIKE_IL_RUN);
                indirect(out, "fr_il_strike", arg::STRIKE_BODIES);
                if o.response {
                    // The structural response of what the strikes left in their
                    // structures (a shot strikes one body a frame: a group per shot, those
                    // past the struck ones leave at once), before the local outcome's
                    // breaks.
                    indirect(out, "fr_cs_count", arg::STRIKE_CHUNKS);
                    indirect(out, "fr_cs_base", arg::STRIKE_ONE);
                    indirect(out, "fr_cs_collect", arg::STRIKE_CHUNKS);
                    indirect(out, "fr_gi_solve", arg::STRIKE_GI_SOLVE);
                    indirect(out, "fr_cs_clean", arg::STRIKE_ONE);
                }
                indirect(out, "fr_il_mark", arg::STRIKE_CHUNKS);
                indirect(out, "fr_il_breaks", arg::STRIKE_BONDS);
            }
        }
        if o.crush {
            indirect(out, "fr_crush_bill", arg::STRIKE_SHOTS);
            indirect(out, "fr_crush_push", arg::STRIKE_BODIES);
            direct(out, "fr_crush_bonds_gate", 1);
        }
    } else if o.crush {
        pass(out);
        crush_loads_after(out);
        direct(out, "fr_crush_bonds_gate", 1);
    }
    if o.crush {
        out.push(Cmd::Copy { src: Buf::Sizes, src_offset: 12 * arg::CRUSH_BONDS, dst: Buf::Args, dst_offset: 12 * arg::CRUSH_BONDS, size: 24 });
    }
    pass(out);
    if o.crush {
        indirect(out, "fr_crush_bonds", arg::CRUSH_BONDS);
    }
    if o.host.cut > 0 {
        // The removed chunks' bonds, after the frame's verdicts on the structure the step had.
        direct(out, "fr_host_cut", o.host.cut);
    }
    direct(out, "fr_gate", 1);
    split(out, o.split);
    if o.strike == Strike::Analytic && o.shots > 0 {
        pass(out);
        indirect(out, "fr_il_carry", arg::STRIKE_CHUNKS);
    }
    if o.crush {
        crush(out, None);
    }
    host_after_split(out, &o.host, n, b);
    log(out);
    std::mem::take(out)
}

/// After the split: the removed chunks' bodies parked, then the host's per-chunk loads on
/// the dynamic bodies, for the next step.
fn host_after_split(out: &mut Vec<Cmd>, h: &crate::host_events::HostOpts, n: u64, b: u64) {
    if h.removed == 0 && !h.loads {
        return;
    }
    pass(out);
    if h.removed > 0 {
        direct(out, "fr_host_park", h.removed);
    }
    if h.loads {
        direct(out, "fr_host_sum", n);
        direct(out, "fr_host_apply", b);
    }
}

/// The split kernels, sized by the gate (`fr_gate`, in the pass before).
pub fn split(out: &mut Vec<Cmd>, on: bool) {
    if !on {
        return;
    }
    copy_args(out);
    labelled(out, "fracture split");
    indirect(out, "fr_uf_init", arg::CHUNKS);
    indirect(out, "fr_body_init", arg::BODIES);
    indirect(out, "fr_uf_union", arg::BONDS);
    indirect(out, "fr_uf_flatten", arg::CHUNKS);
    indirect(out, "fr_best_count", arg::CHUNKS);
    indirect(out, "fr_best_root", arg::CHUNKS);
    indirect(out, "fr_mark", arg::CHUNKS);
    // The new pieces ranked, then the free slots listed (ascending).
    indirect(out, "fr_scan_blocks", arg::SCAN_CHUNKS);
    indirect(out, "fr_scan_top", arg::ONE);
    indirect(out, "fr_scan_add", arg::CHUNKS);
    out.push(Cmd::Indirect { module: F, entry: "fr_scan_blocks", arg: arg::SCAN_BODIES, scan: Some(0) });
    out.push(Cmd::Indirect { module: F, entry: "fr_scan_top", arg: arg::ONE, scan: Some(1) });
    out.push(Cmd::Indirect { module: F, entry: "fr_scan_add", arg: arg::BODIES, scan: Some(2) });
    indirect(out, "fr_freelist", arg::BODIES);
    indirect(out, "fr_assign", arg::CHUNKS);
    indirect(out, "fr_piece", arg::CHUNKS);
    indirect(out, "fr_commit", arg::CHUNKS);
    indirect(out, "fr_reparent", arg::CHUNKS);
    indirect(out, "fr_body_clear", arg::BODIES);
}

/// After the split: each chunk crushed this frame ranked (chunk order), its event and
/// fragments written and its body parked (gated: nothing on a frame with no crush).
///
/// `table_chunks`: the mark over every chunk the tables hold; `None`: sized by the frame's
/// crush gate (`fr_crush_bonds_gate`, a frame's).
pub fn crush(out: &mut Vec<Cmd>, table_chunks: Option<u64>) {
    pass(out);
    match table_chunks {
        Some(n) => direct(out, "fr_crush_mark", n),
        None => indirect(out, "fr_crush_mark", arg::CRUSH_MARK),
    }
    direct(out, "fr_crush_gate", 1);
    copy_args(out);
    labelled(out, "fracture crush");
    indirect(out, "fr_scan_blocks", arg::CRUSH_SCAN);
    indirect(out, "fr_scan_top", arg::CRUSH_ONE);
    indirect(out, "fr_scan_add", arg::CRUSH_CHUNKS);
    indirect(out, "fr_crush_apply", arg::CRUSH_CHUNKS);
    indirect(out, "fr_crush_end", arg::CRUSH_ONE);
}

/// The frame's change log after its split (`fracture_log.slang`), sized by the same gate.
pub fn log(out: &mut Vec<Cmd>) {
    copy_args(out);
    pass(out);
    for (entry, arg) in [("log_bonds", arg::BONDS), ("log_chunks", arg::CHUNKS), ("log_frames", arg::BODIES)] {
        out.push(Cmd::Indirect { module: Module::FractureLog, entry, arg, scan: None });
    }
}

/// Only the split (the gate, then every split kernel) and the log: the bonds already
/// marked broken and their bodies dirty, with the host's own breaks first. `crush`: with
/// crushing, the crushed chunks' events and fragments after the split (as a frame's);
/// `Some(true)`: a blast window's crush damage recorded first, and the crushed chunks'
/// bonds broken (`table_chunks`, `table_bonds`: the tables' sizes).
/// `events`: open the event lists first (a split with crushing does; not already opened).
pub fn split_only(events: bool, host_breaks: u64, crush_blast: Option<bool>, table_chunks: u64, table_bonds: u64, on: bool) -> Vec<Cmd> {
    let mut out = Vec::new();
    let out = &mut out;
    pass(out);
    if events {
        direct(out, "fr_events_reset", 1);
    }
    if host_breaks > 0 {
        direct(out, "fr_host_breaks", host_breaks);
    }
    if crush_blast == Some(true) {
        direct(out, "fr_crush_blast", table_chunks);
        direct(out, "fr_crush_bonds", table_bonds);
    }
    direct(out, "fr_gate", 1);
    split(out, on);
    if crush_blast.is_some() {
        crush(out, Some(table_chunks));
    }
    log(out);
    std::mem::take(out)
}

/// What the in-step contact fracture's list depends on.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ContactOpts {
    /// The step's event lists start here.
    pub events: bool,
    /// Where `work` holds the step's contact rows' count (a word index).
    pub rows_word: u64,
    /// The profile's verdict: the load path, the analytic strike, or the threshold rule.
    pub load_path: bool,
    pub analytic: bool,
    /// The load path's verdict with the strike's structural response (`gi_mode`).
    pub response: bool,
    /// The striker leaves with its plug (`gi_mode` 7, pulse_plug: fracture.slang `fr_gp_*`).
    pub plug: bool,
    /// The strike window decides, in this many groups side by side (0: off; fracture.slang `fr_sw_*`).
    pub window: u32,
    /// Its stages timed (`STRESS_CS_TIMING=1`).
    pub timed: bool,
    pub split: bool,
}

/// Launches of the strike window's groups side by side, before the one that ends it alone
/// (strike_tiles.slangh): one does the window where they do run side by side, the others are for
/// a device that has yet to show how many do (`fr_sw_beside`).
pub const WINDOW_LAUNCHES: u32 = 4;

const CONTACT: &str = "contact fracture";

/// The in-step contact fracture, replayed within the engine's step where its contacts are
/// made and kept: this step's contacts closing fast on a structure are its strikes, each
/// struck structure's largest judged by the profile's stress solver, what breaks split,
/// and the rows of the moved colliders re-anchored to their pieces, before the step
/// solves. Nothing is read back; without a strike the solve and the split dispatch
/// nothing.
pub fn contact_fracture(o: &ContactOpts) -> Vec<Cmd> {
    let mut out = Vec::new();
    let out = &mut out;
    if o.events {
        // The contact fracture's breaks and splits are the step's first.
        pass(out);
        direct(out, "fr_events_reset", 1);
    }
    // The step's contact rows' count (`StepCounters` word 2) where the kernels read it.
    out.push(Cmd::Copy { src: Buf::EngineCounters, src_offset: 8, dst: Buf::Work, dst_offset: 4 * o.rows_word, size: 4 });
    let stage = |out: &mut Vec<Cmd>, index: u32, end: bool| {
        out.push(Cmd::Pass { label: Some(CONTACT), stamp: o.timed.then_some(Stamp { index, end }) });
    };
    // The detection, sized by the step's contact rows; then everything after it sized by
    // what it found (`fr_cs_gate`): a step without a strike dispatches no group past here.
    stage(out, 0, false);
    direct(out, "fr_cs_begin", 1);
    copy_args(out);
    stage(out, 1, true);
    indirect(out, "fr_cs_contacts", arg::CS_ROWS);
    direct(out, "fr_cs_gate", 1);
    copy_args(out);
    // The profile's verdict.
    stage(out, 2, true);
    if o.window > 0 {
        window(out, o, stage);
        return std::mem::take(out);
    }
    for pick in ["fr_cs_pick_a", "fr_cs_pick_b", "fr_cs_pick_c", "fr_cs_pick_d"] {
        indirect(out, pick, arg::CS_PICK);
    }
    indirect(out, "fr_cs_record", arg::CS_LIST);
    if o.load_path {
        indirect(out, "fr_cs_count", arg::CS_CHUNKS);
        indirect(out, "fr_cs_base", arg::CS_LIST);
        indirect(out, "fr_cs_collect", arg::CS_CHUNKS);
        // A group per struck structure, all its sweeps in the one dispatch.
        indirect(out, if o.response { "fr_gi_solve" } else { "fr_cs_solve" }, arg::CS_BODIES);
    } else if o.analytic {
        indirect(out, "fr_csl_begin", arg::CS_SLOTS);
        indirect(out, "fr_csl_tube_count", arg::CS_CHUNKS);
        indirect(out, "fr_csl_tube_base", arg::CS_SLOTS);
        indirect(out, "fr_csl_tube_collect", arg::CS_CHUNKS);
        // A group per struck structure.
        indirect(out, "fr_csl_run", arg::CS_BODIES);
        indirect(out, "fr_csl_strike", arg::CS_SLOTS);
        indirect(out, "fr_csl_mark", arg::CS_CHUNKS);
        indirect(out, "fr_csl_breaks", arg::CS_BONDS);
    } else {
        indirect(out, "fr_cs_hertz", arg::CS_BONDS);
    }
    direct(out, "fr_cs_gate2", 1);
    copy_args(out);
    stage(out, 3, true);
    indirect(out, "fr_cs_save", arg::CS_SAVE);
    direct(out, "fr_gate", 1);
    split(out, o.split);
    stage(out, 4, false);
    indirect(out, "fr_cs_fix", arg::CS_SAVE);
    if o.analytic {
        indirect(out, "fr_csl_carry", arg::CS_CHUNKS);
    }
    if o.load_path && o.plug {
        // The striker leaves with its plug (`fr_gp_*`).
        for stage in ["fr_gp_pieces", "fr_gp_mass", "fr_gp_carry"] {
            indirect(out, stage, arg::CS_CHUNKS);
        }
        indirect(out, "fr_gp_striker", arg::CS_LIST);
        indirect(out, "fr_gp_clean", arg::CS_CHUNKS);
    }
    indirect(out, "fr_cs_clean", arg::CS_LIST);
    stage(out, 5, true);
    std::mem::take(out)
}

/// The strike window (strike_window.slangh), after the detection and its gate: the struck
/// structures and their strikers packed, their motion through the hit, what let go, and the
/// bodies as it leaves them.
fn window(out: &mut Vec<Cmd>, o: &ContactOpts, stage: impl Fn(&mut Vec<Cmd>, u32, bool)) {
    indirect(out, "fr_sw_clear", arg::SW_FIXED);
    indirect(out, "fr_sw_find", arg::CS_PICK);
    indirect(out, "fr_sw_strikers", arg::SW_LIST);
    indirect(out, "fr_sw_mask", arg::CS_PICK);
    copy_args(out);
    labelled(out, "strike window");
    // What lies in the strikers' path and what the struck lean on; then the lists' sizes with it.
    indirect(out, "fr_sw_path", arg::SW_PAIRS);
    indirect(out, "fr_sw_reach", arg::CS_PICK);
    direct(out, "fr_cs_gate", 1);
    copy_args(out);
    labelled(out, "strike window");
    indirect(out, "fr_cs_count", arg::CS_CHUNKS);
    indirect(out, "fr_cs_base", arg::CS_LIST);
    indirect(out, "fr_cs_collect", arg::CS_CHUNKS);
    indirect(out, "fr_sw_key", arg::CS_CHUNKS);
    indirect(out, "fr_sw_index", arg::CS_CHUNKS);
    indirect(out, "fr_sw_touches", arg::CS_PICK);
    indirect(out, "fr_sw_near", arg::CS_CHUNKS);
    copy_args(out);
    labelled(out, "strike window");
    indirect(out, "fr_sw_count", arg::SW_EACH);
    indirect(out, "fr_sw_pack", arg::CS_CHUNKS);
    indirect(out, "fr_sw_tie", arg::CS_CHUNKS);
    indirect(out, "fr_sw_touch", arg::CS_PICK);
    indirect(out, "fr_sw_meets", arg::SW_EACH);
    indirect(out, "fr_sw_sort", arg::SW_EACH);
    direct(out, "fr_sw_gate", 1);
    copy_args(out);
    labelled(out, "strike window");
    direct(out, "fr_sw_tiles", 1);
    indirect(out, "fr_sw_twin", arg::SW_SIDES);
    for _ in 0..WINDOW_LAUNCHES {
        direct(out, "fr_sw_run", (o.window * crate::fracture::SW_LANES) as u64);
        direct(out, "fr_sw_beside", 1);
    }
    direct(out, "fr_sw_run", 1);
    indirect(out, "fr_sw_breaks", arg::SW_PIECES);
    direct(out, "fr_cs_gate2", 1);
    copy_args(out);
    stage(out, 3, true);
    indirect(out, "fr_cs_save", arg::CS_SAVE);
    direct(out, "fr_gate", 1);
    split(out, o.split);
    stage(out, 4, false);
    indirect(out, "fr_cs_fix", arg::CS_SAVE);
    indirect(out, "fr_sw_rows_a", arg::SW_ROWS);
    for entry in ["fr_sw_rep", "fr_sw_sum", "fr_sw_apply"] {
        indirect(out, entry, arg::SW_PIECES);
    }
    indirect(out, "fr_sw_leave", arg::SW_LIST);
    indirect(out, "fr_sw_rows_b", arg::SW_ROWS);
    indirect(out, "fr_sw_clean", arg::CS_CHUNKS);
    indirect(out, "fr_cs_clean", arg::CS_LIST);
    stage(out, 5, true);
}

/// The contact ingest (`coupling.slang`): the rigid engine's contact rows as each
/// chunk's manifolds, which the fracture's loads read.
pub mod ingest {
    use super::{arg, Buf, Cmd, Module};

    const M: Module = Module::Coupling;

    /// Bytes of an engine body (engine-schema `BodyState`).
    pub const BODY_BYTES: u64 = 112;

    /// The gate's triples of each merge pass, after the gate's first (`coupling.slang`
    /// `GATE_IG_*`): clear, count, scan, scan blocks, scan add, scatter, merge.
    pub const GATE_SLOTS: [u64; 7] = [2, 3, 4, 5, 6, 3, 6];

    /// The merge's entry in the lists (`merge`): one thread a chunk.
    pub const MERGE: &str = "ingest_merge";
    /// The merge a host may run in its place, on the same grid with the same bindings: a
    /// group per 64 chunks, each chunk merged by the whole group (`coupling.slang`
    /// `ingest_merge_tile`; on a T4 0.05-0.10 ms against 0.25-0.51 ms). Off unless asked
    /// for: its manifolds can differ from `MERGE`'s in a float's last digits (wgpu on
    /// Metal: the load path's peak utilization in its 7th digit on the perforating wall
    /// shot; bond states, bodies and shot speeds equal).
    pub const MERGE_TILE: &str = "ingest_merge_tile";

    /// The kernel a host runs for `MERGE`: `MERGE_TILE` with `STRESS_INGEST_MERGE=tile`
    /// in the environment, else `MERGE`.
    pub fn merge_kernel() -> &'static str {
        match std::env::var("STRESS_INGEST_MERGE").as_deref() {
            Ok("tile") => MERGE_TILE,
            Ok("") | Ok("chunk") | Err(_) => MERGE,
            Ok(other) => panic!("STRESS_INGEST_MERGE={other}: chunk or tile"),
        }
    }

    /// What an ingest was made for.
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub struct Dims {
        pub max_rows: u32,
        pub max_substeps: u32,
        pub max_bodies: u32,
        pub chunk_count: u32,
    }

    fn groups(n: u64, size: u64) -> u32 {
        n.div_ceil(size).max(1) as u32
    }

    /// `coupling.slang` `IngestParams`: row_offset, max_rows, substep, chunk_count,
    /// record_count, max_bodies, h, gate.
    fn params(d: &Dims, row_offset: u32, substep: u32, record_count: u32, h: f32, gate: u32) -> Cmd {
        Cmd::Params { module: M, words: [row_offset, d.max_rows, substep, d.chunk_count, record_count, d.max_bodies, h.to_bits(), gate] }
    }

    /// Words of [`Buf::RowCounts`] the prep kernels write as workgroup counts (three each;
    /// `coupling.slang`): the substep's rows, the merge's live records, the awake bodies.
    pub const ROWS_WORD: u64 = 512;
    pub const RECORDS_WORD: u64 = 516;
    pub const AWAKE_WORD: u64 = 520;
    /// Their copies in [`Buf::IngestIndirect`] (bytes), and its size.
    pub const IND_ROWS: u64 = 0;
    pub const IND_RECORDS: u64 = 12;
    pub const IND_AWAKE: u64 = 24;
    pub const INDIRECT_BYTES: u64 = 48;

    fn counts(word: u64, at: u64) -> Cmd {
        Cmd::Copy { src: Buf::RowCounts, src_offset: 4 * word, dst: Buf::IngestIndirect, dst_offset: at, size: 12 }
    }

    /// The frame's start: the engine's bodies as they are now (closing speeds use them).
    pub fn begin_frame(d: &Dims) -> Vec<Cmd> {
        begin_frame_live(d, d.max_bodies)
    }

    /// [`begin_frame`] of the first `live_bodies` body slots only (none past them is used).
    pub fn begin_frame_live(d: &Dims, live_bodies: u32) -> Vec<Cmd> {
        let count = live_bodies.min(d.max_bodies);
        if count == 0 {
            return Vec::new();
        }
        vec![Cmd::Copy { src: Buf::EngineBodies, src_offset: 0, dst: Buf::StartBodies, dst_offset: 0, size: BODY_BYTES * count as u64 }]
    }

    /// [`begin_frame`] of the engine's awake bodies only (its awake list bound, its count
    /// the step counters' first word): a sleeping body's start is already there.
    pub fn begin_frame_active(d: &Dims) -> Vec<Cmd> {
        vec![
            params(d, 0, 0, 2 * d.max_rows * d.max_substeps, 0.0, 0),
            Cmd::Pass { label: Some("ingest prep awake"), stamp: None },
            Cmd::Groups { module: M, entry: "ingest_prep_awake", groups: 1 },
            counts(AWAKE_WORD, IND_AWAKE),
            Cmd::Pass { label: Some("ingest copy awake"), stamp: None },
            Cmd::IndirectAt { module: M, entry: "ingest_copy_awake", args: Buf::IngestIndirect, offset: IND_AWAKE },
        ]
    }

    /// One engine substep's rows (the step just before this in the list), from
    /// `row_offset` of the engine's contacts: its records, at slot `substep`, over the
    /// rows the step has (`ingest_prep_rows`). `persistent`: the engine keeps its contacts
    /// as meta and solver points (`ingest_rows_persistent`).
    pub fn substep(d: &Dims, row_offset: u32, substep: u32, h: f32, persistent: bool) -> Vec<Cmd> {
        assert!(substep < d.max_substeps, "ingest: {substep} substeps, room for {}", d.max_substeps);
        vec![
            params(d, row_offset, substep, 2 * d.max_rows * d.max_substeps, h, 0),
            Cmd::Pass { label: Some("ingest prep rows"), stamp: None },
            Cmd::Groups { module: M, entry: "ingest_prep_rows", groups: 1 },
            counts(ROWS_WORD, IND_ROWS),
            Cmd::Pass { label: Some("ingest rows"), stamp: None },
            Cmd::IndirectAt { module: M, entry: if persistent { "ingest_rows_persistent" } else { "ingest_rows" }, args: Buf::IngestIndirect, offset: IND_ROWS },
        ]
    }

    /// The engine's raycast wheels' loads over its step of `h` s (W5, `ingest_wheels`), as
    /// substep slot `slot`'s records (a row a wheel): `max_wheels` threads, the engine's
    /// vehicle pool bound. A merge then counts `slot` as one more substep.
    pub fn wheels(d: &Dims, slot: u32, h: f32, max_wheels: u32) -> Vec<Cmd> {
        assert!(slot < d.max_substeps, "ingest: wheel slot {slot}, room for {} substeps", d.max_substeps);
        assert!(max_wheels <= d.max_rows, "ingest: {max_wheels} wheels, {} rows a slot", d.max_rows);
        vec![
            params(d, 0, slot, 2 * d.max_rows * d.max_substeps, h, 0),
            Cmd::Pass { label: Some("ingest wheels"), stamp: None },
            Cmd::Groups { module: M, entry: "ingest_wheels", groups: groups(max_wheels as u64, 64) },
        ]
    }

    /// The records a merge of `substeps` substeps reads; with `rows`, substep 0 and the
    /// first `rows` rows of substep 1 (a host's own records there).
    pub fn record_count(d: &Dims, substeps: u32, rows: Option<u32>) -> u32 {
        match rows {
            Some(rows) => {
                assert!(d.max_substeps >= 2, "ingest: no second substep slot");
                2 * d.max_rows + 2 * rows.min(d.max_rows)
            }
            None if substeps == 0 => 0,
            None => 2 * d.max_rows * substeps,
        }
    }

    /// The frame's manifolds from its first `record_count` records. `gate`: behind the
    /// quiet gate (`ingest_gate`), whose triples start at that triple of the fracture's
    /// sizes; on a quiet frame the merge then dispatches no group (what it would write is
    /// already there).
    pub fn merge(d: &Dims, record_count: u32, gate: Option<u32>) -> Vec<Cmd> {
        let n = d.chunk_count as u64;
        let live = |entry| Cmd::IndirectAt { module: M, entry, args: Buf::IngestIndirect, offset: IND_RECORDS };
        // The records the substeps' rows reach (`ingest_prep_merge`): the passes over the
        // records cover only those.
        let mut out = vec![
            params(d, 0, 0, record_count, 0.0, gate.unwrap_or(0)),
            Cmd::Pass { label: Some("ingest prep merge"), stamp: None },
            Cmd::Groups { module: M, entry: "ingest_prep_merge", groups: 1 },
            counts(RECORDS_WORD, IND_RECORDS),
        ];
        if gate.is_some() {
            out.push(Cmd::Pass { label: Some("ingest gate"), stamp: None });
            out.push(live("ingest_any"));
            out.push(Cmd::Groups { module: M, entry: "ingest_gate", groups: 1 });
            out.push(Cmd::Copy { src: Buf::Sizes, src_offset: 0, dst: Buf::Args, dst_offset: 0, size: arg::BYTES });
        }
        let passes: [(&'static str, Option<u32>); 7] = [
            ("ingest_clear", Some(groups(2 * n, 64))),
            ("ingest_count", None),
            ("ingest_scan", Some(groups(n, 1024))),
            ("ingest_scan_blocks", Some(1)),
            ("ingest_scan_add", Some(groups(n, 64))),
            ("ingest_scatter", None),
            (MERGE, Some(groups(n, 64))),
        ];
        // One pass (a barrier between two dispatches).
        out.push(Cmd::Pass { label: Some("ingest merge"), stamp: None });
        for ((entry, size), slot) in passes.into_iter().zip(GATE_SLOTS) {
            out.push(match (gate, size) {
                (Some(first), _) => Cmd::Indirect { module: M, entry, arg: first as u64 + slot, scan: None },
                (None, Some(groups)) => Cmd::Groups { module: M, entry, groups },
                (None, None) => live(entry),
            });
        }
        out
    }
}

/// The stress solver's frame (vibe-land's GPU stress solver, `blast_*.slang`): the bond
/// impulses that carry the frame's loads, solved per island, and the bonds they break,
/// in place of the fracture's contact-force threshold.
pub mod solver {
    use super::{Buf, Cmd, Module};

    /// Word indices of [`Buf::SolverArgs`] (three words a grid).
    pub mod slot {
        pub const SOLVE: u64 = 0;
        pub const NODES: u64 = 4;
        pub const BONDS: u64 = 7;
        pub const SCAN: u64 = 10;
        pub const ONE: u64 = 13;
        pub const SORT: u64 = 16;
        /// Bytes of the counts.
        pub const BYTES: u64 = 80;
    }

    /// What a wide kernel runs over.
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub enum Grid {
        One,
        Islands,
        Nodes,
        Bonds,
        Rows,
    }

    /// The islands' rebuild from the bonds' health, after its gate (`bt_gate`): each
    /// entry and the grid it runs over.
    pub const TOPOLOGY: [(&str, u64); 12] = [
        ("bt_reset", slot::NODES),
        ("bt_union", slot::BONDS),
        ("bt_flatten", slot::NODES),
        ("bt_count_nodes", slot::NODES),
        ("bt_count_bonds", slot::BONDS),
        ("bt_scan_blocks", slot::SCAN),
        ("bt_scan_top", slot::ONE),
        ("bt_scan_add", slot::SCAN),
        ("bt_islands", slot::NODES),
        ("bt_scatter_nodes", slot::NODES),
        ("bt_scatter_bonds", slot::BONDS),
        ("bt_sort", slot::SORT),
    ];

    /// The wide solve: its set-up, one iteration, its end.
    pub const WIDE_SETUP: &[(&str, Grid)] = &[
    ("w_reset", Grid::One),
    ("w_classify", Grid::Islands),
    ("w_args", Grid::One),
    ("w_init_nodes", Grid::Nodes),
    ("w_init_bonds", Grid::Bonds),
    ("w_setup", Grid::Rows),
    ("w_warm", Grid::Nodes),
    ];
    pub const WIDE_ITERATION: &[(&str, Grid)] = &[
        ("w_proj_part_r", Grid::Nodes),
        ("w_proj_solve", Grid::Rows),
        ("w_proj_apply_r", Grid::Nodes),
        ("w_bond_r", Grid::Bonds),
        ("w_node_rn", Grid::Nodes),
        ("w_test", Grid::Rows),
        ("w_rebuild", Grid::Nodes),
        ("w_proj_part_rb", Grid::Nodes),
        ("w_proj_solve_rb", Grid::Rows),
        ("w_proj_apply_rb", Grid::Nodes),
        ("w_bond_rb", Grid::Bonds),
        ("w_node_rnb", Grid::Nodes),
        ("w_decide", Grid::Rows),
        ("w_pre1", Grid::Nodes),
        ("w_bond_loc", Grid::Bonds),
        ("w_pre2", Grid::Nodes),
        ("w_proj_part_g", Grid::Nodes),
        ("w_proj_solve", Grid::Rows),
        ("w_proj_apply_g", Grid::Nodes),
        ("w_max", Grid::Nodes),
        ("w_mag", Grid::Rows),
        ("w_scale", Grid::Nodes),
        ("w_gamma", Grid::Rows),
        ("w_dir", Grid::Nodes),
        ("w_bond_p", Grid::Bonds),
        ("w_node_q", Grid::Nodes),
        ("w_den", Grid::Rows),
        ("w_update", Grid::Nodes),
    ];
    pub const WIDE_END: &[(&str, Grid)] = &[("w_final", Grid::Bonds), ("w_report", Grid::Rows)];

    /// What the solver's list depends on.
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub struct Opts {
        /// The graph's nodes (the fracture's chunks) and bonds.
        pub nodes: u64,
        pub bonds: u64,
        /// The native solve (projected PCG; with the islands' rigid-mode frames and the
        /// wide path), or the host-path CGLS.
        pub native: bool,
        /// The solve's iterations at most (each wide iteration is in the list).
        pub iterations: u32,
        /// The bonds' virial, for crushing.
        pub virial: bool,
        pub stress_view: bool,
        /// Whether any island can ever be wide (`blast_islands::wide_reachable` of the
        /// graph's largest island bound and `wide_min`): false leaves the wide path out of
        /// the list, whose launches would then dispatch nothing a later kernel reads.
        pub wide: bool,
    }

    fn pass(out: &mut Vec<Cmd>) {
        out.push(Cmd::Pass { label: None, stamp: None });
    }

    /// The islands' rebuild. It runs only when a bond broke since the last one (gated on
    /// the GPU: nothing is read back).
    pub fn topology(out: &mut Vec<Cmd>, native: bool) {
        pass(out);
        out.push(Cmd::Groups { module: Module::BlastTopology, entry: "bt_gate", groups: 1 });
        for (i, &(entry, at)) in TOPOLOGY.iter().enumerate() {
            // The gate sized the rebuild; bt_scan_top then sizes the sort (and the solve).
            if i == 0 || at == slot::SORT {
                out.push(Cmd::Copy { src: Buf::SolverArgs, src_offset: 0, dst: Buf::SolverDispatch, dst_offset: 0, size: slot::BYTES });
            }
            pass(out);
            out.push(Cmd::IndirectAt { module: Module::BlastTopology, entry, args: Buf::SolverDispatch, offset: 4 * at });
        }
        if native {
            // The rebuilt islands' rigid-mode frames, one group each (the sort's size: zero
            // on a frame without a break).
            pass(out);
            out.push(Cmd::IndirectAt { module: Module::BlastMotion, entry: "blast_motion", args: Buf::SolverDispatch, offset: 4 * slot::SORT });
        }
    }

    /// The solve of every island (one group each, sized on the GPU), then the large
    /// islands' over many groups.
    pub fn solve(out: &mut Vec<Cmd>, o: &Opts) {
        pass(out);
        let (module, entry) = if o.native { (Module::BlastNative, "blast_native") } else { (Module::BlastCgls, "blast_solve") };
        out.push(Cmd::IndirectAt { module, entry, args: Buf::SolverDispatch, offset: 4 * slot::SOLVE });
        if o.native && o.wide {
            wide(out, o);
        }
    }

    /// The large islands' solve: set-up (their rows listed, then the sizes copied for the
    /// indirect dispatches), every iteration behind its gate, the end.
    pub fn wide(out: &mut Vec<Cmd>, o: &Opts) {
        const W: Module = Module::BlastNativeWide;
        // `sizes`: the byte offset of the copy of the sizes a kernel takes (0: the
        // iterations').
        let run = |out: &mut Vec<Cmd>, &(entry, grid): &(&'static str, Grid), sizes: u64| {
            out.push(match grid {
                Grid::One => Cmd::Groups { module: W, entry, groups: 1 },
                Grid::Islands => Cmd::Dispatch { module: W, entry, items: o.nodes.max(1) },
                Grid::Nodes => Cmd::IndirectAt { module: W, entry, args: Buf::WideDispatch, offset: sizes },
                Grid::Bonds => Cmd::IndirectAt { module: W, entry, args: Buf::WideDispatch, offset: sizes + 16 },
                Grid::Rows => Cmd::IndirectAt { module: W, entry, args: Buf::WideDispatch, offset: sizes + 32 },
            });
        };
        pass(out);
        for k in &WIDE_SETUP[..3] {
            run(out, k, 48);
        }
        // The node, bond and row grids, once for the iterations and once for the set-up
        // and the end.
        out.push(Cmd::Copy { src: Buf::WideMeta, src_offset: 16, dst: Buf::WideDispatch, dst_offset: 0, size: 48 });
        out.push(Cmd::Copy { src: Buf::WideMeta, src_offset: 16, dst: Buf::WideDispatch, dst_offset: 48, size: 48 });
        pass(out);
        for k in &WIDE_SETUP[3..] {
            run(out, k, 48);
        }
        for _ in 0..o.iterations {
            out.push(Cmd::Groups { module: Module::BlastWideGate, entry: "w_gate", groups: 1 });
            for k in WIDE_ITERATION {
                run(out, k, 0);
            }
        }
        for k in WIDE_END {
            run(out, k, 48);
        }
    }

    /// The frame's solver work after the fracture's loads, before its gate and split.
    pub fn frame(o: &Opts) -> Vec<Cmd> {
        let mut out = Vec::new();
        let out = &mut out;
        let (n, m) = (o.nodes.max(1), o.bonds.max(1));
        const F: Module = Module::BlastFracture;
        pass(out);
        // The fracture's own breaks (strikes, crushes) into the solver first: one bond state.
        out.push(Cmd::Dispatch { module: F, entry: "blast_sync", items: m });
        out.push(Cmd::Dispatch { module: F, entry: "blast_loads", items: n });
        topology(out, o.native);
        solve(out, o);
        if o.virial {
            // The bonds' virial for crushing, before the frame's damage.
            pass(out);
            out.push(Cmd::Dispatch { module: Module::BlastVirial, entry: "blast_virial", items: n });
        }
        // Every bond's stresses and damage.
        pass(out);
        out.push(Cmd::Dispatch { module: Module::BlastMaterial, entry: "blast_bond_stress", items: m });
        if o.stress_view {
            pass(out);
            out.push(Cmd::Dispatch { module: Module::BlastView, entry: "blast_view_clear", items: n });
            out.push(Cmd::Dispatch { module: Module::BlastView, entry: "blast_view", items: m });
        }
        pass(out);
        out.push(Cmd::Dispatch { module: F, entry: "blast_breaks", items: m });
        std::mem::take(out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn dispatches(cmds: &[Cmd]) -> usize {
        cmds.iter().filter(|c| matches!(c, Cmd::Dispatch { .. } | Cmd::DispatchRows { .. } | Cmd::Indirect { .. })).count()
    }

    fn copies(cmds: &[Cmd]) -> usize {
        cmds.iter().filter(|c| matches!(c, Cmd::Copy { .. })).count()
    }

    fn threshold() -> FrameOpts {
        FrameOpts {
            gated: true,
            chunks: 1000,
            bonds: 3000,
            bodies: 1000,
            table_chunks: 1000,
            crush: false,
            crush_loads_quiet: true,
            solver: false,
            load_path: None,
            strike: Strike::Hertz,
            response: false,
            shots: 0,
            stress_view: false,
            force_view: false,
            events: true,
            host_breaks: 0,
            timed: false,
            split: true,
            host: Default::default(),
        }
    }

    /// The fixed counts (the fracture's own
    /// dispatches: without the ingest's ten and the solver's).
    #[test]
    fn a_frame_s_dispatch_counts() {
        // begin, quiet, events reset, loads, breaks, gate, 19 split, 3 log.
        let f = frame(&threshold());
        assert_eq!(dispatches(&f), 28);
        assert_eq!(copies(&f), 2);
        // Predicted shots under the Hertz rule: reset, bounds, find, their gate, entry,
        // nearest, force, breaks.
        let shots = FrameOpts { shots: 4, ..threshold() };
        assert_eq!(dispatches(&frame(&shots)), 28 + 8);
        assert_eq!(copies(&frame(&shots)), 3);
        // The analytic strike: 7 shared, 8 of its own, its breaks' mark and breaks, the carry.
        let analytic = FrameOpts { strike: Strike::Analytic, ..shots };
        assert_eq!(dispatches(&frame(&analytic)), 28 + 7 + 10 + 1);
        // The load path with 16 sweeps: loads, 6 (the free bodies' momentum has 2 of them), the
        // sweeps, its breaks, in place of loads and breaks.
        let load_path = FrameOpts { load_path: Some(16), ..threshold() };
        assert_eq!(dispatches(&frame(&load_path)), 28 - 2 + 1 + 6 + 16 + 1);
        // Crushing: its loads, its bonds' gate, its bonds, then mark, gate and 5 gated.
        let crush = FrameOpts { crush: true, ..threshold() };
        let f = frame(&crush);
        assert_eq!(dispatches(&f), 28 + 3 + 7);
        assert_eq!(copies(&f), 4);
    }

    /// The host's events: off, the list is the one before them; on, the dirty marks after
    /// the host's breaks, the loads after `fr_loads`, the park and the loads' sums after the
    /// split and before the log.
    #[test]
    fn the_host_s_events() {
        use crate::host_events::HostOpts;
        let plain = FrameOpts { gated: false, ..threshold() };
        assert_eq!(frame(&plain), frame(&FrameOpts { host: HostOpts::default(), ..plain }));
        let f = frame(&FrameOpts { host: HostOpts { dirty: 2, removed: 3, cut: 5, loads: true }, host_breaks: 4, ..plain });
        let at = |name: &str| f.iter().position(|c| matches!(c, Cmd::Dispatch { entry, .. } if *entry == name)).unwrap_or_else(|| panic!("no {name}"));
        assert!(at("fr_host_breaks") < at("fr_host_dirty") && at("fr_host_dirty") < at("fr_loads"));
        assert_eq!(at("fr_host_loads"), at("fr_loads") + 1);
        let log = f.iter().position(|c| matches!(c, Cmd::Indirect { module: Module::FractureLog, .. })).expect("log");
        let clear = f.iter().position(|c| matches!(c, Cmd::Indirect { entry: "fr_body_clear", .. })).expect("split");
        assert!(clear < at("fr_host_park") && at("fr_host_park") < at("fr_host_sum") && at("fr_host_sum") < at("fr_host_apply") && at("fr_host_apply") < log);
        assert!(f.contains(&Cmd::Dispatch { module: Module::Fracture, entry: "fr_host_park", items: 3 }));
        assert!(f.contains(&Cmd::Dispatch { module: Module::Fracture, entry: "fr_host_dirty", items: 2 }));
        assert!(at("fr_breaks") < at("fr_host_cut") && at("fr_host_cut") + 1 == at("fr_gate"));
        assert_eq!(dispatches(&f), dispatches(&frame(&FrameOpts { host_breaks: 4, ..plain })) + 6);
        let lp = frame(&FrameOpts { load_path: Some(16), host: HostOpts { loads: true, ..HostOpts::default() }, ..plain });
        let at = |name: &str| lp.iter().position(|c| matches!(c, Cmd::Dispatch { entry, .. } if *entry == name)).unwrap_or_else(|| panic!("no {name}"));
        assert!(at("fr_host_loads") < at("fr_lp_sum"));
    }

    /// The per-chunk loads refuse the quiet gate.
    #[test]
    #[should_panic(expected = "quiet gate")]
    fn the_host_s_loads_refuse_the_gate() {
        frame(&FrameOpts { host: crate::host_events::HostOpts { loads: true, ..Default::default() }, ..threshold() });
    }

    /// A list never changes with what a frame breaks: every size the frame decides is an
    /// indirect dispatch's. Only the host's own inputs change it.
    #[test]
    fn the_split_is_all_indirect() {
        let mut out = Vec::new();
        split(&mut out, true);
        assert_eq!(out.len(), 2 + 19);
        assert!(matches!(out[0], Cmd::Copy { src: Buf::Sizes, dst: Buf::Args, size: arg::BYTES, .. }));
        assert!(out[2..].iter().all(|c| matches!(c, Cmd::Indirect { module: Module::Fracture, .. })));
        let mut off = Vec::new();
        split(&mut off, false);
        assert!(off.is_empty());
    }

    /// No pass reads indirect arguments the same pass's gate wrote: after a gate
    /// (`fr_gate`, `fr_cs_begin`, `fr_cs_gate`, `fr_cs_gate2`, `fr_crush_gate`, `fr_quiet`)
    /// a copy to the arguments comes before the next indirect dispatch.
    #[test]
    fn a_copy_follows_every_gate() {
        let lists = [
            frame(&FrameOpts { crush: true, shots: 2, strike: Strike::Analytic, response: true, ..threshold() }),
            frame(&FrameOpts { gated: false, ..threshold() }),
            contact_fracture(&ContactOpts { events: true, rows_word: 7, load_path: true, analytic: false, response: true, plug: false, window: 0, timed: false, split: true }),
            contact_fracture(&ContactOpts { events: false, rows_word: 7, load_path: false, analytic: true, response: false, plug: false, window: 0, timed: true, split: true }),
            contact_fracture(&ContactOpts { events: true, rows_word: 7, load_path: true, analytic: false, response: false, plug: false, window: 312, timed: false, split: true }),
            split_only(false, 3, Some(true), 100, 200, true),
        ];
        const GATES: [&str; 7] = ["fr_gate", "fr_cs_begin", "fr_cs_gate", "fr_cs_gate2", "fr_sw_gate", "fr_crush_gate", "fr_quiet"];
        for list in &lists {
            let mut stale = false;
            for c in list {
                match c {
                    Cmd::Dispatch { entry, .. } if GATES.contains(entry) => stale = true,
                    // The ingest's merge copies the sizes itself.
                    Cmd::Copy { src: Buf::Sizes, dst: Buf::Args, .. } | Cmd::IngestMerge => stale = false,
                    Cmd::Indirect { entry, .. } => assert!(!stale, "{entry} reads arguments a gate has rewritten"),
                    _ => {}
                }
            }
        }
    }

    /// The count of the solver's frame at 16 iterations: the
    /// sync and loads, the topology's gate and 12, the islands' frames, the solve, the wide
    /// path's 3 + 4 + 16 x (its gate + 28) + 2, the stress, the breaks.
    #[test]
    fn the_solver_s_frame() {
        let o = solver::Opts { nodes: 3711, bonds: 9000, native: true, iterations: 16, virial: false, stress_view: false, wide: true };
        let f = solver::frame(&o);
        let launches = f.iter().filter(|c| matches!(c, Cmd::Dispatch { .. } | Cmd::Groups { .. } | Cmd::IndirectAt { .. })).count();
        assert_eq!(solver::WIDE_ITERATION.len(), 28);
        assert_eq!(launches, 2 + 13 + 1 + 1 + (3 + 4 + 16 * 29 + 2) + 1 + 1);
        assert_eq!(launches, 492);
        // The arguments are copied twice for the topology, twice for the wide path.
        assert_eq!(copies(&f), 4);
        // The host path: no frames, no wide path.
        let host = solver::frame(&solver::Opts { native: false, ..o });
        assert_eq!(host.iter().filter(|c| matches!(c, Cmd::Dispatch { .. } | Cmd::Groups { .. } | Cmd::IndirectAt { .. })).count(), 2 + 13 + 1 + 1 + 1);
        assert!(host.iter().any(|c| matches!(c, Cmd::IndirectAt { module: Module::BlastCgls, entry: "blast_solve", .. })));
    }

    #[test]
    fn the_ingest_s_merge() {
        let d = ingest::Dims { max_rows: 4096, max_substeps: 2, max_bodies: 1000, chunk_count: 5000 };
        // The live records' count, the gate's two, then seven dispatches in one pass, all
        // indirect behind the gate.
        let gated = ingest::merge(&d, ingest::record_count(&d, 1, None), Some(arg::Q_CHUNKS as u32));
        let groups = |c: &[Cmd]| c.iter().filter(|c| matches!(c, Cmd::Groups { .. })).count();
        let live = |c: &[Cmd]| c.iter().filter(|c| matches!(c, Cmd::IndirectAt { args: Buf::IngestIndirect, offset: ingest::IND_RECORDS, .. })).count();
        assert_eq!((groups(&gated), live(&gated)), (2, 1));
        assert_eq!(gated.iter().filter(|c| matches!(c, Cmd::Indirect { .. })).count(), 7);
        assert!(gated.iter().all(|c| !matches!(c, Cmd::Indirect { arg, .. } if *arg < arg::Q_CHUNKS + 2 || *arg >= arg::Q_STATE)));
        // Without the gate: the passes over the records sized by the live records.
        let plain = ingest::merge(&d, ingest::record_count(&d, 1, None), None);
        assert_eq!((groups(&plain), live(&plain)), (1 + 5, 2));
        assert_eq!(copies(&plain), 1);
        // 2 * 5000 chunk words over 64, 5000 chunks over 1024.
        assert!(plain.contains(&Cmd::Groups { module: Module::Coupling, entry: "ingest_clear", groups: 157 }));
        assert!(plain.contains(&Cmd::Groups { module: Module::Coupling, entry: "ingest_scan", groups: 5 }));
        // A substep's rows over the rows the step has; the frame's start over the live bodies.
        let rows = ingest::substep(&d, 0, 1, 1.0 / 60.0, false);
        assert!(rows.contains(&Cmd::IndirectAt { module: Module::Coupling, entry: "ingest_rows", args: Buf::IngestIndirect, offset: ingest::IND_ROWS }));
        assert!(ingest::begin_frame_live(&d, 0).is_empty());
        assert_eq!(ingest::begin_frame_live(&d, 5000), ingest::begin_frame(&d));
        assert_eq!(ingest::record_count(&d, 0, None), 0);
        assert_eq!(ingest::record_count(&d, 1, Some(10)), 2 * 4096 + 20);
    }

    #[test]
    fn the_contact_fracture_s_counts() {
        let o = ContactOpts { events: true, rows_word: 0, load_path: false, analytic: false, response: false, plug: false, window: 0, timed: false, split: true };
        // events reset, begin, contacts, gate, 4 picks, record, hertz, gate2, save, gate,
        // 19 split, fix, clean.
        assert_eq!(dispatches(&contact_fracture(&o)), 34);
        assert_eq!(dispatches(&contact_fracture(&ContactOpts { load_path: true, ..o })), 37);
        assert_eq!(dispatches(&contact_fracture(&ContactOpts { analytic: true, ..o })), 42);
        assert_eq!(dispatches(&contact_fracture(&ContactOpts { load_path: true, plug: true, ..o })), 42);
        // Four copies of the sizes and the rows' count.
        assert_eq!(copies(&contact_fracture(&o)), 5);
        // The strike window: every pass of it but its gates is sized on the GPU (nothing runs on
        // a step nothing is struck in), and its substeps are a few launches of the same groups.
        let list = |window| contact_fracture(&ContactOpts { load_path: true, window, ..o });
        let runs = |c: &[Cmd]| c.iter().filter_map(|c| if let Cmd::Dispatch { entry: "fr_sw_run", items, .. } = c { Some(*items) } else { None }).collect::<Vec<_>>();
        assert_eq!(runs(&list(40)), [40 * 256, 40 * 256, 40 * 256, 40 * 256, 1]);
        for c in list(6) {
            if let Cmd::Dispatch { entry, .. } | Cmd::DispatchRows { entry, .. } = c {
                assert!(matches!(entry, "fr_events_reset" | "fr_cs_begin" | "fr_cs_gate" | "fr_cs_gate2" | "fr_sw_gate" | "fr_sw_tiles" | "fr_sw_run" | "fr_sw_beside" | "fr_gate" | "fr_cs_rows") || !entry.starts_with("fr_sw"), "{entry} runs whether or not anything is struck");
            }
        }
    }
}
