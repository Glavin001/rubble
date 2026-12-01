//! The perf flags' bit layout: the switches kept in the word after the beam order
//! ([`pad_of`]) and a compile-time check that no two `PERF_*` switches share a bit.

#[allow(clippy::wildcard_imports)]
use super::*;

/// For [`FramePlanner::set_perf_flags`]'s callers (host bit 31); kept as bit 29 of the word after
/// [`W_BEAM_ORDER`] (two bits down; [`pad_of`]): self-collision's listed pairs take the anti-clip rule's cheap tests first (the
/// kernel's `pairCheapKeep`: tryContact's box, over the triangle near its plane, or crossed over the step,
/// from the triangle's step records), and only the pairs they keep run the full tests. The same pairs tested
/// and the same hits, so the same results bit for bit (car-step-floor.md §6). On by default (§8.3:
/// the CUDA matrix 0.5-2.5 % faster on every vehicle row); `RUBBLE_SELF_BY_TRIANGLE=0` turns it off.
pub const PERF_SELF_BY_TRIANGLE: u32 = 2147483648;
/// The switches kept in the word after [`W_BEAM_ORDER`], not in the perf word (whose bits the
/// split copies use up): [`PERF_FLEET_WALK_BOX`] one bit up (bit 30 there),
/// [`PERF_SELF_BY_TRIANGLE`] two bits down (bit 29 there). That word's bits 0..13 are the
/// second ablation mask (`EB_A2`), its bit 31 the tests' small-groups bit (`fleet_contact_gpu`).
pub(super) const PERF_PAD_FLAGS: u32 = PERF_FLEET_WALK_BOX | PERF_SELF_BY_TRIANGLE;
pub(super) const PAD_MASK: u32 = pad_of(PERF_PAD_FLAGS);
/// `flags`' [`PERF_PAD_FLAGS`] as the word after the beam order holds them.
pub const fn pad_of(flags: u32) -> u32 {
    (flags & PERF_FLEET_WALK_BOX) << 1 | (flags & PERF_SELF_BY_TRIANGLE) >> 2
}
/// The [`PERF_PAD_FLAGS`] the word after the beam order `pad` holds.
pub const fn flags_of_pad(pad: u32) -> u32 {
    (pad >> 1) & PERF_FLEET_WALK_BOX | (pad << 2) & PERF_SELF_BY_TRIANGLE
}
/// Every single-bit `PERF_*` switch of the host's perf flags: no two share a bit (checked at
/// compile time; `perf_consts_listed` holds the list complete against the sources).
pub const PERF_ALL: [u32; 31] = [
    PERF_HIT_FB, PERF_DRIVE_AHEAD, PERF_LEVELS_ONCE, PERF_KEEP_TRACK_REST, PERF_WIDE_LIST, PERF_WIDE_FUSED,
    PERF_VV_STREAM, PERF_VV_BIG_GRID, PERF_MEMBER_LIST, PERF_VV_BEAM_SUM, PERF_HIT_ROLES, PERF_WIDE_GEO,
    PERF_FLEET_STATE, PERF_FLEET_FRONT, PERF_FLEET_ANY, PERF_FLEET_KEEP, PERF_FLEET_POST, PERF_AHEAD_APART,
    PERF_TYRE_AHEAD, PERF_FLEET_LEVELS, PERF_HITS_LOCAL, PERF_TYRE_EARLY, PERF_WHEELS_APART, PERF_FLEET_HITLAT,
    PERF_FLEET_FUSE, PERF_SELF_HITS_LOCAL, PERF_SPLIT_WHEELS_AHEAD, PERF_HIT_SLOT_MAP, PERF_LEVELS_ONCE_OFFSETS,
    PERF_FLEET_WALK_BOX, PERF_SELF_BY_TRIANGLE,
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
    // (The word after the beam order: its pad bits clear of the ablation mask and the tests' bit 31.)
    assert!(PAD_MASK & (0x3FFF | 0x8000_0000) == 0 && PAD_MASK.count_ones() == 2);
};

#[cfg(test)]
mod tests {
    /// [`super::PERF_ALL`] lists every single-bit `PERF_*` switch the sources define.
    #[test]
    fn perf_consts_listed() {
        let src = [include_str!("../explicit_plan.rs"), include_str!("edge.rs"), include_str!("perf_bits.rs")];
        let names: Vec<&str> = src
            .iter()
            .flat_map(|s| s.lines())
            .filter_map(|l| l.trim_start().strip_prefix("pub const PERF_"))
            .filter_map(|l| l.split_once(':').map(|x| x.0))
            .filter(|n| !["ALL", "FLEET_FAMILY"].contains(n))
            .collect();
        assert_eq!(names.len(), super::PERF_ALL.len(), "PERF_ALL misses a switch: {names:?}");
    }
}
