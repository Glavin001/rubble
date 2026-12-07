//! The perf flags' bit layout: a compile-time check that no two `PERF_*` switches share a
//! bit (the switches kept in the word after the beam order are `carried.rs`'s table); the
//! switches a host starts with ([`perf_flags_default`], [`perf_flags2_default`], [`wide_list_default`]).

#[allow(clippy::wildcard_imports)]
use super::*;

/// Every single-bit `PERF_*` switch of the host's perf flags: no two share a bit (checked at
/// compile time; `perf_consts_listed` holds the list complete against the sources).
pub const PERF_ALL: [u32; 31] = [
    PERF_HIT_FB, PERF_DRIVE_AHEAD, PERF_LEVELS_ONCE, PERF_KEEP_TRACK_REST, PERF_WIDE_LIST, PERF_WIDE_FUSED,
    PERF_VV_STREAM, PERF_VV_BIG_GRID, PERF_MEMBER_LIST, PERF_VV_BEAM_SUM, PERF_HIT_ROLES, PERF_WIDE_GEO,
    PERF_FLEET_STATE, PERF_FLEET_FRONT, PERF_FLEET_ANY, PERF_FLEET_KEEP, PERF_FLEET_POST, PERF_AHEAD_APART,
    PERF_TYRE_AHEAD, PERF_FLEET_LEVELS, PERF_HITS_LOCAL, PERF_TYRE_EARLY, PERF_WHEELS_APART, PERF_FLEET_HITLAT,
    PERF_FLEET_FUSE, PERF_SELF_HITS_LOCAL, PERF_SPLIT_WHEELS_AHEAD, PERF_HIT_SLOT_MAP, PERF_LEVELS_ONCE_OFFSETS,
    PERF_FLEET_WALK_BOX, PERF_OFFSETS_BY_TRI,
];
const _: () = {
    let mut i = 0;
    while i < PERF_ALL.len() {
        assert!(PERF_ALL[i].count_ones() == 1, "a PERF_ switch is not one bit");
        let mut j = i + 1;
        while j < PERF_ALL.len() {
            assert!(PERF_ALL[i] & PERF_ALL[j] == 0, "two PERF_ switches share a bit");
            j += 1;
        }
        i += 1;
    }
    // (The word after the beam order: its carried bits clear of the ablation mask and the tests' bit 31.)
    assert!(CARRIED_WORD & (0x3FFF | 0x8000_0000) == 0 && CARRIED_WORD.count_ones() == CARRIED_FLAGS.count_ones());
};

/// The switches a host starts with: [`PERF_HIT_FB`] (bit for bit and faster natively and
/// in Chrome: vehicle-perf-first-principles.md §7), [`PERF_VV_STREAM`] (§8.13),
/// [`PERF_VV_BIG_GRID`] (§8.14), [`PERF_MEMBER_LIST`] (§8.19), [`PERF_VV_BEAM_SUM`] (§8.21),
/// [`PERF_HIT_ROLES`] and [`PERF_WIDE_GEO`] (§8.22), [`PERF_FLEET_STATE`] and
/// [`PERF_FLEET_FRONT`] (§8.25), [`PERF_FLEET_ANY`] and [`PERF_FLEET_POST`] (§8.29),
/// [`PERF_AHEAD_APART`], [`PERF_TYRE_AHEAD`] (§8.31), [`PERF_FLEET_HITLAT`] and
/// [`PERF_FLEET_FUSE`] (§8.32), [`PERF_LEVELS_ONCE`] (§8.37), [`PERF_HITS_LOCAL`] (§8.33), [`PERF_WHEELS_APART`] (§8.35);
/// [`PERF_FLEET_KEEP`] (§8.39: bit for bit natively and in Chrome, faster at the median
/// with 8 cars, a tie at 32; on by the owner's decision, 2026-11-19); and
/// [`PERF_HIT_SLOT_MAP`] (§8.46); [`PERF_FLEET_WALK_BOX`] (§8.56, §8.64); [`PERF_LEVELS_ONCE_OFFSETS`] (§8.65);
/// [`PERF_OFFSETS_BY_TRI`] (car-step-depth.md §7);
/// `RUBBLE_PERF_FLAGS=<mask>` overrides (a measurement; 0: every switch off).

pub fn perf_flags_default() -> u32 {
    std::env::var("RUBBLE_PERF_FLAGS").ok().and_then(|v| v.parse::<u32>().ok()).map(|f| f & !PERF_KEEP_TRACK_REST).unwrap_or(
        PERF_HIT_FB
            | PERF_VV_STREAM
            | PERF_VV_BIG_GRID
            | PERF_MEMBER_LIST
            | PERF_VV_BEAM_SUM
            | PERF_HIT_ROLES
            | PERF_WIDE_GEO
            | PERF_FLEET_STATE
            | PERF_FLEET_FRONT
            | PERF_FLEET_ANY
            | PERF_FLEET_POST
            | PERF_FLEET_HITLAT
            | PERF_LEVELS_ONCE
            | PERF_FLEET_FUSE
            | PERF_AHEAD_APART
            | PERF_TYRE_AHEAD
            | PERF_HITS_LOCAL
            | PERF_WHEELS_APART
            | PERF_FLEET_KEEP
            | PERF_HIT_SLOT_MAP
            | PERF_FLEET_WALK_BOX
            | PERF_LEVELS_ONCE_OFFSETS
            | PERF_OFFSETS_BY_TRI,
    )
}

/// The callers' second word a host starts with: [`PERF2_FLEET_HOIST`] (hoisted-detection.md §8.2: every
/// CUDA matrix row bit for bit with its invariant check, -10 % on the 20-car derby and mountain, no row
/// slower past the gate's noise; the GPU suites pass with it). `RUBBLE_PERF_FLAGS2=<mask>` replaces it
/// (0: none); `RUBBLE_FLEET_HOIST=0` turns the hoist off (the opt-out), `=1` on; `RUBBLE_FLEET_KEEP_PILE=1`
/// adds the kept candidates on piles. And [`PERF2_FLEET_GIANT_LIST`] (hoisted-detection.md §8.3: 32 CUDA rows
/// bit for bit with the invariant check, the lab's torn 8-car mountain -12 %, no row slower);
/// `RUBBLE_FLEET_GIANT_LIST=0` off. And [`PERF2_FLEET_GIANT_ANY`] (no length limit on the giant list;
/// engine/docs/hoisted-detection.md §8.4: the CUDA matrix bit for bit with the invariant check, no row slower);
/// `RUBBLE_FLEET_GIANT_ANY=0` off. And [`PERF2_WIDE_RAYS_BESIDE`] and [`PERF2_WIDE_HUB_SUMS`]
/// (measurements/wide-floor.md: every CUDA matrix row bit for bit, none slower), and
/// [`PERF2_CPL_LIST_SHRINK`] (measurements/ring-impact-wide.md: the ring's impact -8 % and -10 % on
/// CUDA, -5 % to -10 % on Metal, every row bit for bit, none slower past the gate's noise).
pub fn perf_flags2_default() -> u32 {
    let var = |k: &str| std::env::var(k).ok();
    let on = PERF2_FLEET_HOIST | PERF2_FLEET_GIANT_LIST | PERF2_FLEET_GIANT_ANY | PERF2_WIDE_RAYS_BESIDE | PERF2_WIDE_HUB_SUMS | PERF2_CPL_LIST_SHRINK;
    let base = var("RUBBLE_PERF_FLAGS2").and_then(|v| v.parse::<u32>().ok()).unwrap_or(on);
    let hoist = match var("RUBBLE_FLEET_HOIST").as_deref() {
        Some("0") => 0,
        Some("1") => PERF2_FLEET_HOIST,
        _ => base & PERF2_FLEET_HOIST,
    };
    let pile = if var("RUBBLE_FLEET_KEEP_PILE").as_deref() == Some("1") { PERF2_FLEET_KEEP_PILE } else { 0 };
    let giant = match var("RUBBLE_FLEET_GIANT_LIST").as_deref() {
        Some("0") => 0,
        Some("1") => PERF2_FLEET_GIANT_LIST,
        _ => base & PERF2_FLEET_GIANT_LIST,
    };
    let any = match var("RUBBLE_FLEET_GIANT_ANY").as_deref() {
        Some("0") => 0,
        Some("1") => PERF2_FLEET_GIANT_ANY,
        _ => base & PERF2_FLEET_GIANT_ANY,
    };
    (base & PERF2_ALL & !(PERF2_FLEET_HOIST | PERF2_FLEET_GIANT_LIST | PERF2_FLEET_GIANT_ANY)) | hoist | pile | giant | any
}

/// [`schedule::Switches::wide_list`]'s default on every host: on (car-step-floor.md §8: the
/// same results bit for bit, -11 % at 8 and -23 % at 20 parked sedans on the Mac, the CUDA
/// matrix's wall, bricks and rocks rows 41-51 % faster; the coupled rows' CUDA mismatch was
/// Slang's unsigned `asint` on CUDA, fixed in `cuda_layout::fix_prelude`);
/// `RUBBLE_WIDE_LIST=0` off.
pub fn wide_list_default() -> bool {
    std::env::var("RUBBLE_WIDE_LIST").as_deref() != Ok("0")
}

/// [`schedule::Switches::wide_fused`]'s default on every host: on, as the vehicle lab's
/// (car-step-floor.md §8.4: bit for bit on the CUDA matrix; [`schedule::Switches::wide_fused_on`]
/// still leaves it out while wheels see bodies or with surface contact); `RUBBLE_WIDE_FUSED=0` off.
pub fn wide_fused_default() -> bool {
    std::env::var("RUBBLE_WIDE_FUSED").as_deref() != Ok("0")
}

/// Whether a coupled car keeps the wide passes ([`FramePlanner::set_coupling`]): on (every
/// host). The wide passes run the rigid coupling as the frame kernel does: the aux pass's
/// coupleStep and driveStep before each step's node phase, the proxies' contacts in
/// wide_nodes, the coupling's end after the last step (coupled-wide.md: bit for bit on
/// CUDA against the frame kernel). Off (`RUBBLE_COUPLED_WIDE=0`): turning the coupling on
/// sends the frames to a workgroup a vehicle, as before 2026-12-02.
pub fn coupled_wide_default() -> bool {
    std::env::var("RUBBLE_COUPLED_WIDE").as_deref() != Ok("0")
}

/// [`schedule::Switches::self_split`]'s default on every host: on (`RUBBLE_SELF_SPLIT=0`
/// off). Lossless and far faster for cars in contact (car-step-floor.md §8.4: bit for bit on
/// the CUDA matrix, the 8-car pile 445 -> 21.9 ms against the unsplit default). It was off
/// for one commit (4060a92af) after two Chrome device losses on the ring; those came from
/// another job's killed kernels still running on the GPU, not from the split
/// (first-load-peaks.md, "Device loss on the ring with the self split on"): its modules
/// are compiled in the background on a browser host and frames take it only once they are
/// (`pipeline_ready`; a cold creation after the first step is an error,
/// `engine_webgpu::note_pipeline_creation`).
pub fn self_split_default() -> bool {
    std::env::var("RUBBLE_SELF_SPLIT").as_deref() != Ok("0")
}

#[cfg(test)]
mod tests {
    /// Turning the coupling on keeps the planner's wide choice with coupled wide on, and
    /// takes the frames off the wide passes with it off (as before 2026-12-02).
    #[test]
    fn coupling_keeps_the_wide_passes_unless_coupled_wide_is_off() {
        use super::super::{CouplingCapacity, ExplicitUpload, FramePlanner};
        use engine_softbody::explicit_beams::{ExplicitBeams, ExplicitBeamsSettings};
        // The generated sedan: more than WIDE_BEAMS beams, wide by default.
        use engine_softbody_authoring::authoring::{build, style, BuildParams, Resolution};
        let truck = build(&style("sedan").unwrap(), &BuildParams { resolution: Resolution::Low, ..Default::default() }).unwrap().truck;
        let car = ExplicitBeams::from_truck_config(&truck, None, glam::Vec3::ZERO, glam::Vec3::ZERO, ExplicitBeamsSettings::default()).expect("spawn");
        let up = ExplicitUpload::new(std::slice::from_ref(&car), Some(CouplingCapacity { bodies: 2, shapes: 4, planes: 16 }));
        assert!(up.layout.wide_default);
        let mut p = FramePlanner::new(&up.layout);
        p.set_coupled_wide(true);
        assert!(p.is_wide());
        assert!(p.set_coupling(true), "coupled wide on: the wide passes stay");
        p.set_coupled_wide(false);
        assert!(!p.set_coupling(true), "coupled wide off: a workgroup a vehicle");
        assert!(!p.set_coupling(false) && p.set_wide(true), "the host may still choose wide");
        // The reused pair list needs the modules it launches compiled (a page's warm-up:
        // ExplicitBeamsGpu::ahead_wide_list), not the self split's step module.
        p.set_coupled_wide(true);
        p.set_coupling(true);
        let lanes = up.layout.lanes;
        let step = super::super::self_split_module_names(false, lanes, false)[0].0.clone();
        let ready = |m: &str| m != step;
        let sw = super::super::schedule::Switches {
            group_split: false,
            group_split_tests: true,
            self_split: false,
            wide_list: true,
            wide_fused: true,
            wheels_bodies: false,
            vv_grid: true,
            group_apart: true,
            current: true,
            ablate: false,
            debug: false,
            wide_allowed: true,
            aero: false,
            lanes,
            vehicles: 1,
            level_want: 0,
            self_split_skip: 0,
            ready: &ready,
        };
        let f = super::super::schedule::frame(&mut p, &sw, 34);
        assert_eq!(f.kind.wide_list, 34, "a coupled lone car: wide with the list, its step module not compiled");
    }

    /// [`super::PERF_ALL`] lists every single-bit `PERF_*` switch the sources define.
    #[test]
    fn perf_consts_listed() {
        let src = [include_str!("../explicit_plan.rs"), include_str!("edge.rs"), include_str!("perf_bits.rs"), include_str!("carried.rs")];
        let names: Vec<&str> = src
            .iter()
            .flat_map(|s| s.lines())
            .filter_map(|l| l.trim_start().strip_prefix("pub const PERF_"))
            .filter_map(|l| l.split_once(':').map(|x| x.0))
            .filter(|n| !["ALL", "FLEET_FAMILY", "PAD_FLAGS"].contains(n))
            .collect();
        assert_eq!(names.len(), super::PERF_ALL.len(), "PERF_ALL misses a switch: {names:?}");
    }
}
