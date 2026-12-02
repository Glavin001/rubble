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
/// adds the kept candidates on piles.
pub fn perf_flags2_default() -> u32 {
    let var = |k: &str| std::env::var(k).ok();
    let base = var("RUBBLE_PERF_FLAGS2").and_then(|v| v.parse::<u32>().ok()).unwrap_or(PERF2_FLEET_HOIST);
    let hoist = match var("RUBBLE_FLEET_HOIST").as_deref() {
        Some("0") => 0,
        Some("1") => PERF2_FLEET_HOIST,
        _ => base & PERF2_FLEET_HOIST,
    };
    let pile = if var("RUBBLE_FLEET_KEEP_PILE").as_deref() == Some("1") { PERF2_FLEET_KEEP_PILE } else { 0 };
    (base & PERF2_ALL & !PERF2_FLEET_HOIST) | hoist | pile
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

/// [`schedule::Switches::self_split`]'s default on every host: OFF again for now
/// (`RUBBLE_SELF_SPLIT=1` on; the vehicle lab turns it on itself). It is lossless and far
/// faster for cars in contact (car-step-floor.md §8.4: bit for bit on the CUDA matrix, the
/// 8-car pile 445 -> 21.9 ms against the unsplit default), and was on by default for one
/// commit (f1d300e01). Turned back off because the first Chrome runs of the ring page on
/// that commit lost the GPU device in 2 of 4 runs, with `explicit_beams_selfsplit_step_wide`
/// created synchronously after the first step: creating a large pipeline synchronously
/// mid-run is what Chrome's GPU watchdog kills. On again once a browser host can never do
/// that (the split modules compiled ahead or the frames kept off them until they are ready).
pub fn self_split_default() -> bool {
    std::env::var("RUBBLE_SELF_SPLIT").as_deref() == Ok("1")
}

#[cfg(test)]
mod tests {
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
