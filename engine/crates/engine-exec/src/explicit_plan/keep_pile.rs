//! The kept candidates on piles ([`PERF_FLEET_KEEP_PILE`]; engine/docs/measurements/fleet-tests-scale.md,
//! the kernels' fkPile in explicit_beams_fleet.slang).

#[allow(unused_imports)] // (FLEET_KEEP_COVER, PERF_FLEET_KEEP, VV_PART, VV_ROOM_MAX: for the docs)
use super::{vv_room, FramePlanner, FLEET_KEEP_COVER, PERF_FLEET_KEEP, PERF_FLEET_WALK_BOX, VV_PART, VV_ROOM_MAX};

/// For [`FramePlanner::set_perf_flags`]'s callers; kept as bit 31 of the word after the beam order (as
/// [`PERF_FLEET_WALK_BOX`]): with [`PERF_FLEET_KEEP`], a build of the kept candidates covers every partner the
/// plan gives a vehicle, up to the partners' room ([`vv_room`]: every other vehicle of a fleet of at most
/// [`VV_ROOM_MAX`] + 1), in place of [`FLEET_KEEP_COVER`] (8), so a pile where a car has more than eight
/// partners keeps its list (the build's partners in a region of their own after the levels',
/// [`fleet_pile_words`]); and the build's candidate run takes the fleet's room as the front's own run does
/// (`vvRoomCp`), not [`VV_PART`] times the contact points. The same pairs tested by the same tests
/// (contact-groups-design.md §8.10), so the same results bit for bit; which passes reuse a list is a choice of
/// path. Off by default; `RUBBLE_FLEET_KEEP_PILE=1`, [`FramePlanner::set_fleet_keep_pile`], `--ab-switch
/// perf=1073741824` or `keeppile`.
pub const PERF_FLEET_KEEP_PILE: u32 = 1073741824;

/// The switches kept in the word after the beam order, one bit up, not in the perf word (whose bits the
/// split copies use up).
pub const PERF_PAD_FLAGS: u32 = PERF_FLEET_WALK_BOX | PERF_FLEET_KEEP_PILE;

/// [`PERF_FLEET_KEEP_PILE`] from the environment (`RUBBLE_FLEET_KEEP_PILE=1`) for the default flags.
pub(super) fn keep_pile_env() -> u32 {
    if std::env::var("RUBBLE_FLEET_KEEP_PILE").as_deref() == Ok("1") {
        PERF_FLEET_KEEP_PILE
    } else {
        0
    }
}

/// Words of the fleet's gNext region after the levels' ([`PERF_FLEET_KEEP_PILE`], the kernel's fkCoverAt):
/// the epoch of the pile build that wrote it, then per vehicle a build's covered partners, a count and
/// [`vv_room`] entries. (At the region's end: a state
/// saved before them reads zeros there, a stale epoch, so its first pass with the switch builds.)
pub const fn fleet_pile_words(nv: usize) -> usize {
    1 + nv * (vv_room(nv) + 1)
}

impl FramePlanner {
    /// [`PERF_FLEET_KEEP_PILE`] on or off, the other switches kept.
    pub fn set_fleet_keep_pile(&mut self, on: bool) {
        let f = self.perf_flags();
        self.set_perf_flags(if on { f | PERF_FLEET_KEEP_PILE } else { f & !PERF_FLEET_KEEP_PILE });
    }
}
