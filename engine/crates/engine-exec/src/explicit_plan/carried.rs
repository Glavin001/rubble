//! The perf switches carried outside the perf word, in the word after `W_BEAM_ORDER` (the kernels'
//! `gP.beamOrderPad0`), and the callers' second perf word ([`FramePlanner::set_perf_flags2`]).
//!
//! The split copies' perf word ([`super::W_PERF_FLAGS`]) has no free bit (27..31 are the level slots), and
//! the callers' perf mask ([`FramePlanner::set_perf_flags`]) is full (bit 31 is [`PERF_OFFSETS_BY_TRI`]).
//! New switches take a bit of the callers' second word ([`FramePlanner::set_perf_flags2`], `RUBBLE_PERF_FLAGS2`,
//! `--ab-switch perf2=MASK`, the lab page's second number) and a bit of the word after the beam order here.
//! This is the one table for that word: a new use takes a free bit and is added to the table and to the
//! compile-time check below (a merge that brings a second user of a bit then fails to compile).
//!
//! | bit(s) | meaning | callers' bit |
//! |---|---|---|
//! | 0..13 | `EB_A2` second ablation mask (`set_ablation2`; measurement builds) | |
//! | 14 | [`PERF2_REST_PLAN`] (read by the host alone: which dispatches run) | second word, bit 8 |
//! | 15 | [`PERF2_WIDE_RAYS_BESIDE`] | second word, bit 5 |
//! | 16 | [`PERF2_WIDE_HUB_SUMS`] | second word, bit 6 |
//! | 17 | [`PERF2_CPL_LIST_SHRINK`] | second word, bit 7 |
//! | 18 | [`PERF2_FLEET_GIANT_LIST`] | second word, bit 2 |
//! | 19 | [`PERF2_FLEET_GIANT_ANY`] | second word, bit 3 |
//! | 20 | [`LEVELS_ONE_LANE_PAD`]: a hit's two stagings in the levels on one lane (measurement) | |
//! | 21 | [`LEVELS_FULL_PAD`]: a substep with no hit in a group runs the whole levels pass (measurement) | |
//! | 22 | [`PERF2_FLEET_KEEP_PILE`] | second word, bit 1 |
//! | 23..24 | [`PERF2_FLEET_HOIST`]'s margin: 0 15 cm, 1 5 cm, 2 10 cm (`RUBBLE_FLEET_HOIST_MARGIN`) | |
//! | 25 | [`PERF2_FLEET_HOIST`]'s invariant check (`RUBBLE_FLEET_HOIST_CHECK=1`; tests) | |
//! | 26 | [`PERF2_FLEET_HOIST`] | second word, bit 0 |
//! | 27 | [`PERF_OFFSETS_BY_TRI`] | 31 |
//! | 28 | `PERF_SELF_NEAR` (branch self-collision-at-rest) | |
//! | 29 | `PERF_SELF_BY_TRIANGLE` / `mwOn` (branches self-collision-at-rest / members-on-wide): **collide** | |
//! | 30 | [`PERF_FLEET_WALK_BOX`] | 29 |
//! | 31 | the tests' "levels for any size for the small groups too" (`fleet_contact_gpu`) | |

use super::{FramePlanner, PERF_FLEET_WALK_BOX};

/// For [`super::FramePlanner::set_perf_flags`]'s callers; kept as bit 27 of the word after [`super::W_BEAM_ORDER`] (as
/// [`super::PERF_FLEET_WALK_BOX`]): a member's contact offsets at its step's end with each collision triangle's unit
/// normal computed once, a lane a triangle, and each node summing its triangles' normals in its list's order
/// (the kernel's contactOffsetsByTri): the same arithmetic in the same order, so the same bits.
/// docs/measurements/car-step-depth.md §7.
pub const PERF_OFFSETS_BY_TRI: u32 = 2147483648;

/// The callers' second word ([`FramePlanner::set_perf_flags2`]), bit 0; bit 26 of the word after the beam
/// order. Car-against-car contact detection hoisted out of the substep loop (engine/docs/hoisted-detection.md
/// §8): with [`super::PERF_FLEET_KEEP`] and the kept candidates' tracking in the members' rest, the kept
/// (triangle, contact point) list is built with a fixed margin (15 cm by default,
/// [`FramePlanner::set_fleet_hoist_margin`]), each node records its slack, each substep marks a group stale
/// once its slack may be spent, and the stale groups alone are built again, on the GPU, before that substep's
/// tests. Covers as [`PERF2_FLEET_KEEP_PILE`]. The same pairs tested by the same tests, so the same results
/// bit for bit. `RUBBLE_FLEET_HOIST=1`, [`FramePlanner::set_fleet_hoist`], `--ab-switch hoist` or `perf2=1`.
pub const PERF2_FLEET_HOIST: u32 = 1;
/// The callers' second word, bit 1; bit 22 of the word after the beam order. With [`super::PERF_FLEET_KEEP`],
/// a build of the kept candidates covers every partner the plan gives a vehicle, up to the partners' room
/// ([`super::vv_room`]), in place of [`super::FLEET_KEEP_COVER`] (8), so a pile where a car has more than eight
/// partners keeps its list (fleet-tests-scale.md). The same pairs tested by the same tests, so the same
/// results bit for bit. `RUBBLE_FLEET_KEEP_PILE=1`, [`FramePlanner::set_fleet_keep_pile`], `--ab-switch
/// keeppile` or `perf2=2`.
pub const PERF2_FLEET_KEEP_PILE: u32 = 2;
/// The callers' second word, bit 2; bit 18 of the word after the beam order. With [`PERF2_FLEET_HOIST`], a
/// live triangle up to 64 m across (a torn part's, stretched) is listed by a build's every-candidate walk
/// instead of sending its stale group to today's front every pass (the kernel's `fhGiantList`); a dead one
/// (a kill beam broken) lists nothing and marks nothing. Past 64 m, or once a build has ended past a room
/// (until a build keeps its lists), today's 16 m mark. The pairs kept stay capped by the owner's share of
/// the room. The same pairs tested by the same tests, so the same results bit for bit.
/// `RUBBLE_FLEET_GIANT_LIST=1`, `--ab-switch perf2=4`.
pub const PERF2_FLEET_GIANT_LIST: u32 = 4;
/// The callers' second word, bit 3; bit 19 of the word after the beam order. With [`PERF2_FLEET_GIANT_LIST`],
/// no length limit: a live triangle of any length is listed by a build's every-candidate walk, and the pairs
/// kept, capped by the owner's share of the room, are the only bound (engine/docs/measurements/lab8-late.md:
/// a torn part's triangles pass 64 m at t 19.3 on the lab page and its list fell back). A build past a room is
/// void and tested exactly (`FK_OVER`), then the hoist's streak sends giants back to the 16 m mark. The same
/// pairs tested by the same tests, so the same results bit for bit. `RUBBLE_FLEET_GIANT_ANY=1`,
/// `--ab-switch perf2=8`.
pub const PERF2_FLEET_GIANT_ANY: u32 = 8;
/// The callers' second word, bit 5; bit 15 of the word after the beam order. In the wide passes' wheels
/// workgroup on the list dispatch ([`super::PERF_WIDE_FUSED`], [`super::PERF_AHEAD_APART`],
/// [`super::PERF_WHEELS_APART`]; that workgroup's chain is the list dispatch's longest), the next step's
/// rays run on idle low lanes (wheel w on lane w) beside the full context on the wheel lanes: those lanes
/// compute only the context's first part the rays read (the frame: `drvCtx` with `frameOnly`, which
/// stops there), and the wheel lanes go on to the bars after the barrier as before. Wheels that see bodies keep
/// their rays on the wheel lanes. The same calls on the same values: the same results bit for bit.
/// engine/docs/measurements/wide-floor.md §2.
pub const PERF2_WIDE_RAYS_BESIDE: u32 = 32;
/// The callers' second word, bit 6; bit 16 of the word after the beam order. With the wheels' own workgroup
/// on the list dispatch and the tyres split at their hubs' forces ([`super::PERF_TYRE_AHEAD`], not
/// [`super::PERF_TYRE_EARLY`]), that workgroup sums the next step's hub nodes' beam forces on idle
/// lanes into the wheels' tyre records 8..9 ([`super::drive::TYRE_PRE_RECS`]) when the vehicle has no
/// pending beam (the hits kernel then changes no beam), and the hits kernel's tyres (`drvTyrePost`) add
/// the contact accumulators to them instead of summing there, on the hits dispatch's longest chain. The
/// same sums of the same values in the same order, so the same results bit for bit.
/// engine/docs/measurements/wide-floor.md §3.
pub const PERF2_WIDE_HUB_SUMS: u32 = 64;
/// The callers' second word, bit 8 (256); bit 14 of the word after the beam order, which no kernel reads
/// (the host chooses the dispatches). Off by default. The fleet plan's first part as one more workgroup of the
/// self split's rest dispatch (module `explicit_beams_split_restplan`, explicit_beams_rest_plan.slang) instead
/// of a dispatch of its own after it, on the frames where both run every substep ([`super::schedule`]'s
/// `rest_plan_on`): that workgroup tracks the kept candidates' nodes the rest's workgroups would have, then
/// plans. The same values read in the same order, so the same results bit for bit (perf-burn-down.md, "A plan
/// beside the rest"). `--ab-switch perf2=256`, `RUBBLE_PERF_FLAGS2`. The CUDA host leaves it off (no module).
pub const PERF2_REST_PLAN: u32 = 256;
/// The callers' second word, bit 7; bit 17 of the word after the beam order; on by default. The coupling's candidate
/// list (rigid shapes a node may touch): a node whose shapes within its skin pass the list's cap (16) kept
/// no list (every shape, rebuilt each substep); with this switch it keeps the list from the largest of
/// the skin's halvings (1/2 .. 1/64) that fits the cap and outlasts this substep, valid while the node
/// and the shapes stay within that smaller skin. The list holds every shape the node is inside, in shape
/// order, as every shape's walk finds them: the same tests' hits in the same order, the same results bit
/// for bit. engine/docs/measurements/ring-impact-wide.md.
pub const PERF2_CPL_LIST_SHRINK: u32 = 128;

/// The callers' perf bits kept in the word after [`super::W_BEAM_ORDER`], and where: (bit, its place there).
const PERF_CARRIED: [(u32, u32); 2] = [(PERF_FLEET_WALK_BOX, 1 << 30), (PERF_OFFSETS_BY_TRI, 1 << 27)];
/// The callers' second word's bits, and where the word after the beam order holds them.
const PERF2_CARRIED: [(u32, u32); 8] = [
    (PERF2_FLEET_HOIST, 1 << 26),
    (PERF2_FLEET_KEEP_PILE, 1 << 22),
    (PERF2_FLEET_GIANT_LIST, 1 << 18),
    (PERF2_FLEET_GIANT_ANY, 1 << 19),
    (PERF2_WIDE_RAYS_BESIDE, 1 << 15),
    (PERF2_WIDE_HUB_SUMS, 1 << 16),
    (PERF2_CPL_LIST_SHRINK, 1 << 17),
    (PERF2_REST_PLAN, 1 << 14),
];

const fn fold(table: &[(u32, u32)], v: u32, out: bool) -> u32 {
    let mut a = 0;
    let mut i = 0;
    while i < table.len() {
        let (f, w) = table[i];
        if out && v & w != 0 {
            a |= f;
        }
        if !out && v & f != 0 {
            a |= w;
        }
        i += 1;
    }
    a
}

#[doc(hidden)]
pub const fn carried_in(flags: u32) -> u32 {
    fold(&PERF_CARRIED, flags, false)
}
#[doc(hidden)]
pub const fn carried_out(word: u32) -> u32 {
    fold(&PERF_CARRIED, word, true)
}
/// The callers' second word as the word after the beam order holds it.
pub const fn carried2_in(flags2: u32) -> u32 {
    fold(&PERF2_CARRIED, flags2, false)
}
/// The callers' second word the word after the beam order holds.
pub const fn carried2_out(word: u32) -> u32 {
    fold(&PERF2_CARRIED, word, true)
}
#[doc(hidden)]
pub const CARRIED_FLAGS: u32 = PERF_FLEET_WALK_BOX | PERF_OFFSETS_BY_TRI;
#[doc(hidden)]
pub const CARRIED_WORD: u32 = carried_in(CARRIED_FLAGS);
/// Every bit of the callers' second word.
pub const PERF2_ALL: u32 =
    PERF2_FLEET_HOIST
        | PERF2_FLEET_KEEP_PILE
        | PERF2_FLEET_GIANT_LIST
        | PERF2_FLEET_GIANT_ANY
        | PERF2_WIDE_RAYS_BESIDE
        | PERF2_WIDE_HUB_SUMS
        | PERF2_CPL_LIST_SHRINK
        | PERF2_REST_PLAN;
/// The word after the beam order's bits of the callers' second word.
pub const CARRIED2_WORD: u32 = carried2_in(PERF2_ALL);
/// [`PERF2_FLEET_HOIST`]'s settings in the same word, which no perf flag carries: the margin (bits 23..24)
/// and the invariant check (bit 25).
pub const HOIST_PAD_SETTINGS: u32 = 7 << 23;
/// Bit 21 (measurement only, off by default): the levels-once pass (`fleetLevelsOnceTry`) runs whole in a
/// substep whose group has no hit, as before its early end ([`FramePlanner::set_levels_empty`]). The end
/// writes what that substep's pass writes and anything later reads: the same results bit for bit
/// (perf-burn-down.md, "Levels' barriers": the levels with no hit).
pub const LEVELS_FULL_PAD: u32 = 1 << 21;
/// Bit 20 (measurement only, off by default): the levels-once pass stages a hit's owner-frame application
/// and its World-frame residual staging on one lane, as before ([`FramePlanner::set_levels_two_lanes`]).
/// By default, with at most half a lane a hit, they run side by side on two lanes: the same leaf calls on
/// the same words, ordered by the same barrier, so the same results bit for bit (perf-burn-down.md,
/// "Levels' barriers": the levels with few hits).
pub const LEVELS_ONE_LANE_PAD: u32 = 1 << 20;
/// What [`FramePlanner::set_ablation2`] keeps: every switch and setting in the word.
pub const PAD_KEPT: u32 = CARRIED_WORD | CARRIED2_WORD | HOIST_PAD_SETTINGS | LEVELS_FULL_PAD | LEVELS_ONE_LANE_PAD;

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

/// The word after the beam order an upload starts with: the callers' flags' carried bits, the second
/// word's (none with edge contact, which runs none of the fleet family), the hoist's settings.
pub(super) fn pad_start(flags: u32, edge: bool) -> u32 {
    let flags2 = if edge { 0 } else { super::perf_bits::perf_flags2_default() };
    carried_in(flags) | carried2_in(flags2) | hoist_settings_env()
}

// Every use of the word after the beam order once (the module's table): a merge that brings a second
// user of a bit fails to compile here. (The callers' perf word's own check is perf_bits.rs's.)
const _: () = {
    // The word after the beam order: the ablation mask, the hoist's settings, each carried flag, the
    // tests' small-groups bit (bit 31), and bits 28 and 29, which other branches hold.
    let pad = [
        0x3FFFu32,
        HOIST_PAD_SETTINGS,
        PERF_CARRIED[0].1,
        PERF_CARRIED[1].1,
        PERF2_CARRIED[0].1,
        PERF2_CARRIED[1].1,
        PERF2_CARRIED[2].1,
        PERF2_CARRIED[3].1,
        PERF2_CARRIED[4].1,
        PERF2_CARRIED[5].1,
        PERF2_CARRIED[6].1,
        PERF2_CARRIED[7].1,
        1 << 31,
        3 << 28,
        LEVELS_FULL_PAD,
        LEVELS_ONE_LANE_PAD,
    ];
    let mut used = 0u32;
    let mut j = 0;
    while j < pad.len() {
        assert!(pad[j] != 0 && used & pad[j] == 0, "two uses of the word after the beam order share a bit");
        used |= pad[j];
        j += 1;
    }
    assert!(PERF2_FLEET_HOIST & PERF2_FLEET_KEEP_PILE == 0 && PERF2_ALL.count_ones() == 8);
    assert!(carried2_out(CARRIED2_WORD) == PERF2_ALL && carried_out(CARRIED_WORD) == CARRIED_FLAGS);
};

impl FramePlanner {
    /// The callers' second word of lossless schedule switches (`PERF2_*`; the module's table): the same
    /// results bit for bit on or off. None runs on an upload with edge contact (as the fleet family,
    /// [`super::PERF_FLEET_FAMILY`]).
    pub fn set_perf_flags2(&mut self, flags2: u32) {
        let flags2 = if self.words[super::W_EDGE] != 0 { 0 } else { flags2 & PERF2_ALL };
        let w = &mut self.words[super::W_BEAM_ORDER + 1];
        *w = (*w & !CARRIED2_WORD) | carried2_in(flags2);
    }
    /// The callers' second word now ([`Self::set_perf_flags2`]).
    pub fn perf_flags2(&self) -> u32 {
        carried2_out(self.words[super::W_BEAM_ORDER + 1])
    }
    /// [`PERF2_FLEET_KEEP_PILE`] on or off, the other switches kept.
    pub fn set_fleet_keep_pile(&mut self, on: bool) {
        let f = self.perf_flags2();
        self.set_perf_flags2(if on { f | PERF2_FLEET_KEEP_PILE } else { f & !PERF2_FLEET_KEEP_PILE });
    }
    /// [`PERF2_FLEET_HOIST`] on or off, the other switches kept.
    pub fn set_fleet_hoist(&mut self, on: bool) {
        let f = self.perf_flags2();
        self.set_perf_flags2(if on { f | PERF2_FLEET_HOIST } else { f & !PERF2_FLEET_HOIST });
    }
    /// [`PERF2_FLEET_HOIST`]'s margin: 5, 10 or 15 cm (another value: 15, the default; measured faster than 10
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
    /// [`PERF2_FLEET_HOIST`]'s invariant check (tests): every pass counts the pairs its tests pass the box
    /// test for, today's walk (its listed pairs) and the kept list (its pairs inside), into a word both
    /// paths write the same way, so a comparison of every state word with the switch on and off proves
    /// the kept list held every pair today's walk lists.
    pub fn set_fleet_hoist_check(&mut self, on: bool) {
        let w = &mut self.words[super::W_BEAM_ORDER + 1];
        *w = (*w & !(1 << 25)) | u32::from(on) << 25;
    }
    /// The levels-once pass's early end in a substep whose group has no hit: on (the default), or off
    /// ([`LEVELS_FULL_PAD`]: the whole pass, as before; measurement and `--ab-switch levelsempty`).
    pub fn set_levels_empty(&mut self, on: bool) {
        let w = &mut self.words[super::W_BEAM_ORDER + 1];
        *w = (*w & !LEVELS_FULL_PAD) | if on { 0 } else { LEVELS_FULL_PAD };
    }
    /// A hit's two stagings in the levels-once pass on two lanes side by side: on (the default), or off
    /// ([`LEVELS_ONE_LANE_PAD`]: one lane, as before; measurement and `--ab-switch levelstwolanes`).
    pub fn set_levels_two_lanes(&mut self, on: bool) {
        let w = &mut self.words[super::W_BEAM_ORDER + 1];
        *w = (*w & !LEVELS_ONE_LANE_PAD) | if on { 0 } else { LEVELS_ONE_LANE_PAD };
    }
}
