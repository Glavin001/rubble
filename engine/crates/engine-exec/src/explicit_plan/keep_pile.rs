//! The kept candidates on piles ([`PERF_FLEET_KEEP_PILE`]; engine/docs/measurements/fleet-tests-scale.md,
//! the kernels' fkPile in explicit_beams_fleet.slang) and car-against-car detection hoisted out of the
//! substep loop ([`PERF_FLEET_HOIST`]; engine/docs/hoisted-detection.md, explicit_beams_fleet_hoist.slang).
//!
//! # The word after the beam order (`W_BEAM_ORDER + 1`, the kernels' `gP.beamOrderPad0`)
//!
//! The split copies' perf word ([`super::W_PERF_FLAGS`]) has no free bit (27..31 are the level slots), so
//! switches the kernels read live here. One table for every branch that carries bits in this word
//! (audited 2026-12-01 on `origin/main`, `claude/vehicle-architecture`, `claude/self-collision-at-rest`,
//! `claude/levels-once-offsets-ship`, `claude/members-on-wide` and this branch). A new bit takes one free
//! on all of them and is added here:
//!
//! | bit(s) | meaning | branch |
//! |---|---|---|
//! | 0..13 | `EB_A2` second ablation mask (`set_ablation2`; measurement builds) | all |
//! | 14..22 | free | |
//! | 23..24 | [`PERF_FLEET_HOIST`]'s margin: 0 15 cm, 1 5 cm, 2 10 cm (`RUBBLE_FLEET_HOIST_MARGIN`) | this |
//! | 25 | [`PERF_FLEET_HOIST`]'s invariant check (`RUBBLE_FLEET_HOIST_CHECK=1`; tests) | this |
//! | 26 | [`PERF_FLEET_HOIST`] (callers' bit 31) | this |
//! | 27 | [`PERF_FLEET_KEEP_PILE`] (callers' bit 30; was bit 28 until 2026-12-01) | this |
//! | 28 | `PERF_SELF_NEAR` (callers' bit 30) | self-collision-at-rest |
//! | 29 | `PERF_SELF_BY_TRIANGLE` (callers' 28) / `mwOn` (`PERF_MEMBERS_WIDE`, callers' 30): **collide** | self-collision-at-rest / members-on-wide |
//! | 30 | [`PERF_FLEET_WALK_BOX`] (callers' bit 29) | all |
//! | 31 | the tests' "levels for any size for the small groups too" (`fleet_contact_gpu`) | all |
//!
//! The callers' perf mask ([`FramePlanner::set_perf_flags`]) is full but for bit 31: 28 is
//! `PERF_LEVELS_ONCE_OFFSETS` (host only) here and `PERF_SELF_BY_TRIANGLE` on self-collision-at-rest, 30 is
//! [`PERF_FLEET_KEEP_PILE`] here, `PERF_SELF_NEAR` on self-collision-at-rest and `PERF_MEMBERS_WIDE` on
//! members-on-wide (both collisions predate this table; whoever merges two of them moves one). Bit 31 is
//! [`PERF_FLEET_HOIST`]'s. The hoist's margin and check bits have no callers' bit: set them with
//! [`FramePlanner::set_fleet_hoist_margin`] and [`FramePlanner::set_fleet_hoist_check`] (or the environment).

#[allow(unused_imports)] // (FLEET_KEEP_COVER, PERF_FLEET_KEEP, VV_PART, VV_ROOM_MAX: for the docs)
use super::{vv_room, FramePlanner, FLEET_KEEP_COVER, PERF_FLEET_KEEP, PERF_FLEET_WALK_BOX, VV_PART, VV_ROOM_MAX};

/// For [`FramePlanner::set_perf_flags`]'s callers; kept as bit 27 of the word after the beam order
/// ([`PERF_PAD_FLAGS`]): with [`PERF_FLEET_KEEP`], a build of the kept candidates covers every partner the
/// plan gives a vehicle, up to the partners' room ([`vv_room`]: every other vehicle of a fleet of at most
/// [`VV_ROOM_MAX`] + 1), in place of [`FLEET_KEEP_COVER`] (8), so a pile where a car has more than eight
/// partners keeps its list (the build's partners in a region of their own after the levels',
/// [`fleet_pile_words`]); and the build's candidate run takes the fleet's room as the front's own run does
/// (`vvRoomCp`), not [`VV_PART`] times the contact points. The same pairs tested by the same tests
/// (contact-groups-design.md §8.10), so the same results bit for bit; which passes reuse a list is a choice of
/// path. Off by default; `RUBBLE_FLEET_KEEP_PILE=1`, [`FramePlanner::set_fleet_keep_pile`], `--ab-switch
/// perf=1073741824` or `keeppile`. ([`PERF_FLEET_HOIST`] covers the same way.)
pub const PERF_FLEET_KEEP_PILE: u32 = 1073741824;

/// For [`FramePlanner::set_perf_flags`]'s callers (bit 31); kept as bit 26 of the word after the beam order.
/// Car-against-car contact detection hoisted out of the substep loop (engine/docs/hoisted-detection.md
/// steps 1-2): with [`PERF_FLEET_KEEP`] and the kept candidates' tracking in the members' rest (the host's
/// `PERF_KEEP_TRACK_REST`), the kept (triangle, contact point) list is built with a fixed margin (15 cm by
/// default, [`FramePlanner::set_fleet_hoist_margin`]), each node records its slack (a third of its smallest
/// room to a pair left off the list), each substep's members' rest marks a vehicle stale when one of its
/// nodes moved past its slack relative to its contact group's reference motion, and the stale groups alone
/// are built again, on the GPU, before that substep's tests. Covers as [`PERF_FLEET_KEEP_PILE`]. The same
/// pairs tested by the same tests, so the same results bit for bit. `RUBBLE_FLEET_HOIST=1`,
/// [`FramePlanner::set_fleet_hoist`], `--ab-switch hoist` or `perf=2147483648`.
pub const PERF_FLEET_HOIST: u32 = 1 << 31;

/// The switches kept in the word after the beam order, not in the perf word (whose bits the split
/// copies use up): [`PERF_FLEET_WALK_BOX`] one bit up (bit 30 there), [`PERF_FLEET_KEEP_PILE`] three bits
/// down (bit 27), [`PERF_FLEET_HOIST`] five bits down (bit 26). The module's table says who else uses the word.
pub const PERF_PAD_FLAGS: u32 = PERF_FLEET_WALK_BOX | PERF_FLEET_KEEP_PILE | PERF_FLEET_HOIST;
/// The word after the beam order's bits of [`PERF_PAD_FLAGS`].
pub const PAD_MASK: u32 = PERF_FLEET_WALK_BOX << 1 | PERF_FLEET_KEEP_PILE >> 3 | PERF_FLEET_HOIST >> 5;
/// [`PERF_FLEET_HOIST`]'s settings in the same word, which no perf flag carries: the margin (bits 23..24)
/// and the invariant check (bit 25). Kept by [`FramePlanner::set_perf_flags`] and `set_ablation2`.
pub const HOIST_PAD_SETTINGS: u32 = 7 << 23;
/// `flags`' [`PERF_PAD_FLAGS`] as the word after the beam order holds them.
pub const fn pad_of(flags: u32) -> u32 {
    (flags & PERF_FLEET_WALK_BOX) << 1 | (flags & PERF_FLEET_KEEP_PILE) >> 3 | (flags & PERF_FLEET_HOIST) >> 5
}
/// The [`PERF_PAD_FLAGS`] the word after the beam order `pad` holds.
pub const fn flags_of_pad(pad: u32) -> u32 {
    (pad >> 1) & PERF_FLEET_WALK_BOX | (pad << 3) & PERF_FLEET_KEEP_PILE | (pad << 5) & PERF_FLEET_HOIST
}

/// [`PERF_FLEET_KEEP_PILE`] and [`PERF_FLEET_HOIST`] from the environment (`RUBBLE_FLEET_KEEP_PILE=1`,
/// `RUBBLE_FLEET_HOIST=1`) for the default flags.
pub(super) fn keep_pile_env() -> u32 {
    let on = |k: &str| std::env::var(k).as_deref() == Ok("1");
    (if on("RUBBLE_FLEET_KEEP_PILE") { PERF_FLEET_KEEP_PILE } else { 0 }) | (if on("RUBBLE_FLEET_HOIST") { PERF_FLEET_HOIST } else { 0 })
}

/// [`HOIST_PAD_SETTINGS`] from the environment: `RUBBLE_FLEET_HOIST_MARGIN` = 5, 10 or 15 (default) (cm),
/// `RUBBLE_FLEET_HOIST_CHECK=1`.
pub(super) fn hoist_settings_env() -> u32 {
    let margin = match std::env::var("RUBBLE_FLEET_HOIST_MARGIN").ok().and_then(|v| v.parse::<u32>().ok()) {
        Some(5) => 1,
        Some(10) => 2,
        _ => 0,
    };
    let check = u32::from(std::env::var("RUBBLE_FLEET_HOIST_CHECK").as_deref() == Ok("1"));
    margin << 23 | check << 25
}

/// Words of the fleet's gNext region after the levels' ([`PERF_FLEET_KEEP_PILE`], the kernel's fkCoverAt):
/// the epoch of the pile build that wrote it, then per vehicle a build's covered partners, a count and
/// [`vv_room`] entries. (At the region's end: a state saved before them reads zeros there, a stale epoch, so its
/// first pass with the switch builds.)
pub const fn fleet_pile_words(nv: usize) -> usize {
    1 + nv * (vv_room(nv) + 1)
}

/// Words of gAcc after the fleet's ([`super::fleet_acc_words`]) and before the loop-cap word that
/// [`PERF_FLEET_HOIST`] takes (the kernel's fhSlack, fhGroup, fhCheck): one unused (a layout saved
/// before them has its loop-cap word there), per node its slack (float bits), per contact group 8
/// accumulators, 4 counters. Only with vehicle contact's kept candidates' regions (two vehicles or more
/// and a pair list).
pub const fn hoist_acc_words(nodes: usize, nv: usize) -> usize {
    1 + nodes + 8 * nv + 4
}

/// [`hoist_acc_words`] when the kept candidates' regions exist (`pairs`: the upload has a pair list), else 0:
/// after the fleet's own gAcc words.
pub const fn hoist_words_if(pairs: bool, nodes: usize, nv: usize) -> usize {
    if pairs {
        hoist_acc_words(nodes, nv)
    } else {
        0
    }
}

/// [`super::state_words`]' row of [`PERF_FLEET_HOIST`]'s invariant check (on with
/// [`FramePlanner::set_fleet_hoist_check`]): the pairs inside today's box test, counted the same way by
/// today's walk and by the kept list's tests (the kernels' fhCheckAt(0)). Empty without it.
pub fn hoist_check_words(layout: &super::ExplicitLayout, w: &[u32], acc: &[u32]) -> Vec<u32> {
    let at = w[super::W_VV_FLEET] as usize;
    if at == 0 || w[super::W_VV_TRI_PAIRS] == 0 || w[super::W_BEAM_ORDER + 1] & (1 << 25) == 0 {
        return Vec::new();
    }
    let nv = layout.spans.len();
    let c = at + super::fleet_acc_words(nv) + 1 + layout.total[0] as usize + 8 * nv;
    acc.get(c..c + 1).map(<[u32]>::to_vec).unwrap_or_default()
}

/// A fixture's gAcc for this build where [`hoist_acc_words`] were added since it was saved (CUDA's
/// portable fixtures keep their own layout): padded with zeros past the region's end. (Its loop-cap
/// word is the region's first, unused word.)
pub fn pad_hoist_acc(layout: &super::ExplicitLayout, bindings: &mut [Vec<u8>]) {
    let at = layout.words[super::W_VV_FLEET] as usize;
    if at != 0 && layout.words[super::W_VV_TRI_PAIRS] != 0 {
        let nv = layout.spans.len();
        let nodes = layout.total[0] as usize;
        let end = 4 * (at + super::fleet_acc_words(nv) + hoist_acc_words(nodes, nv));
        let acc = &mut bindings[super::BIND_ACC as usize];
        if acc.len() < end {
            acc.resize(end, 0);
        }
    }
}

// Every caller's perf bit once, and every use of the word after the beam order once (the module's table):
// a merge that brings a second user of a bit fails to compile here.
const _: () = {
    use super::*;
    let perf = [
        PERF_HIT_FB, PERF_DRIVE_AHEAD, PERF_LEVELS_ONCE, PERF_KEEP_TRACK_REST, PERF_WIDE_LIST, PERF_WIDE_FUSED,
        PERF_VV_STREAM, PERF_VV_BIG_GRID, PERF_MEMBER_LIST, PERF_VV_BEAM_SUM, PERF_HIT_ROLES, PERF_WIDE_GEO,
        PERF_FLEET_STATE, PERF_FLEET_FRONT, PERF_FLEET_ANY, PERF_FLEET_KEEP, PERF_FLEET_POST, PERF_AHEAD_APART,
        PERF_TYRE_AHEAD, PERF_FLEET_LEVELS, PERF_HITS_LOCAL, PERF_TYRE_EARLY, PERF_WHEELS_APART, PERF_FLEET_HITLAT,
        PERF_FLEET_FUSE, PERF_SELF_HITS_LOCAL, PERF_SPLIT_WHEELS_AHEAD, PERF_HIT_SLOT_MAP, super::edge::PERF_LEVELS_ONCE_OFFSETS,
        PERF_FLEET_WALK_BOX, PERF_FLEET_KEEP_PILE, PERF_FLEET_HOIST,
    ];
    let mut seen = 0u32;
    let mut i = 0;
    while i < perf.len() {
        assert!(perf[i].count_ones() == 1 && seen & perf[i] == 0, "two PERF_ flags share a bit");
        seen |= perf[i];
        i += 1;
    }
    // The word after the beam order: the ablation mask, the hoist's settings, the pad flags, the
    // tests' small-groups bit (bit 31), and bits 28 and 29, which other branches hold.
    let pad = [0x3FFFu32, HOIST_PAD_SETTINGS, PERF_FLEET_HOIST >> 5, PERF_FLEET_KEEP_PILE >> 3, PERF_FLEET_WALK_BOX << 1, 1 << 31, 3 << 28];
    let mut used = 0u32;
    let mut j = 0;
    while j < pad.len() {
        assert!(used & pad[j] == 0, "two uses of the word after the beam order share a bit");
        used |= pad[j];
        j += 1;
    }
    assert!(PAD_MASK == PERF_FLEET_HOIST >> 5 | PERF_FLEET_KEEP_PILE >> 3 | PERF_FLEET_WALK_BOX << 1);
};

impl FramePlanner {
    /// [`PERF_FLEET_KEEP_PILE`] on or off, the other switches kept.
    pub fn set_fleet_keep_pile(&mut self, on: bool) {
        let f = self.perf_flags();
        self.set_perf_flags(if on { f | PERF_FLEET_KEEP_PILE } else { f & !PERF_FLEET_KEEP_PILE });
    }
    /// [`PERF_FLEET_HOIST`] on or off, the other switches kept.
    pub fn set_fleet_hoist(&mut self, on: bool) {
        let f = self.perf_flags();
        self.set_perf_flags(if on { f | PERF_FLEET_HOIST } else { f & !PERF_FLEET_HOIST });
    }
    /// [`PERF_FLEET_HOIST`]'s margin: 5, 10 or 15 cm (another value: 15, the default; measured faster than 10
    /// on every matrix row, CUDA T4, fewer builds for a few more pairs). Which pairs a build keeps; the
    /// results are the same bit for bit.
    pub fn set_fleet_hoist_margin(&mut self, cm: u32) {
        let m = match cm {
            5 => 1,
            10 => 2,
            _ => 0,
        };
        let w = &mut self.words[super::W_BEAM_ORDER + 1];
        *w = (*w & !(3 << 23)) | m << 23;
    }
    /// [`PERF_FLEET_HOIST`]'s invariant check (tests): every pass counts the pairs its tests pass the box
    /// test for, today's walk (its listed pairs) and the kept list (its pairs inside), into a word both
    /// paths write the same way, so a comparison of every state word with the switch on and off proves
    /// the kept list held every pair today's walk lists.
    pub fn set_fleet_hoist_check(&mut self, on: bool) {
        let w = &mut self.words[super::W_BEAM_ORDER + 1];
        *w = (*w & !(1 << 25)) | u32::from(on) << 25;
    }
}
