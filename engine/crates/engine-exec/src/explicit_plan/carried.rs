//! The perf switches carried outside the perf word, in the word after `W_BEAM_ORDER`
//! (the fleet copies' perf word has no free bit).

use super::PERF_FLEET_WALK_BOX;

/// For [`super::FramePlanner::set_perf_flags`]'s callers; kept as bit 27 of the word after [`super::W_BEAM_ORDER`] (as
/// [`super::PERF_FLEET_WALK_BOX`]): a member's contact offsets at its step's end with each collision triangle's unit
/// normal computed once, a lane a triangle, and each node summing its triangles' normals in its list's order
/// (the kernel's contactOffsetsByTri): the same arithmetic in the same order, so the same bits.
/// docs/measurements/car-step-depth.md §7.
pub const PERF_OFFSETS_BY_TRI: u32 = 2147483648;
/// The perf bits kept in the word after [`super::W_BEAM_ORDER`], and where: (bit, its place there).
const PERF_CARRIED: [(u32, u32); 2] = [
    (PERF_FLEET_WALK_BOX, 1 << 30),
    (PERF_OFFSETS_BY_TRI, 1 << 27),
];
#[doc(hidden)]
pub fn carried_in(flags: u32) -> u32 {
    PERF_CARRIED
        .iter()
        .filter(|(f, _)| flags & f != 0)
        .fold(0, |a, (_, w)| a | w)
}
#[doc(hidden)]
pub fn carried_out(word: u32) -> u32 {
    PERF_CARRIED
        .iter()
        .filter(|(_, w)| word & w != 0)
        .fold(0, |a, (f, _)| a | f)
}
#[doc(hidden)]
pub const CARRIED_FLAGS: u32 = PERF_FLEET_WALK_BOX | PERF_OFFSETS_BY_TRI;
#[doc(hidden)]
pub const CARRIED_WORD: u32 = (1 << 30) | (1 << 27);
