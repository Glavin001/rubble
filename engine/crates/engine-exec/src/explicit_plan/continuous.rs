//! Continuous contact's place in the split group path (`docs/continuous-contact-design.md`,
//! "The GPU port"): each step's members' dispatch cut in two at the node update (the kernel's
//! `SPLIT_CC_NODES` and `SPLIT_CC_REST`, `explicit_beams_split.slang`), the continuous passes
//! between. The two halves read parameter copies of their own after every other copy of the
//! frame: step s's copy, its step word with the half's bit.

use super::schedule::{member_rest_on, FrameKind, GroupOp, Switches};
use super::{FramePlanner, PARAM_STRIDE};

/// The step word's bit for the node update's half, and the rest's; both: the continuous
/// pass between them (in the edge pass's module and entry, a workgroup a group).
pub const SPLIT_CC_NODES: u32 = 0x0800_0000;
pub const SPLIT_CC_REST: u32 = 0x0400_0000;
/// With both: the pass's part in bits 20..23 (the kernel's SPLIT_CC_PART_SHIFT): 0 its
/// response, 1 its prep, 2 and 4 its grids' count and fill, 3 their prefix, 5 its listing.
pub const SPLIT_CC_PART_SHIFT: u32 = 20;
/// The listing's workgroups a vehicle (each a slice of its points and edges).
pub const CC_SLICES: u32 = 32;
/// Parameter copies a step: the node update's half, the pass's prep, grids (count, prefix,
/// fill), listing and response, the rest's half.
const PER_STEP: u32 = 8;
/// The parameter buffer's room for them, past its other copies ([`super::params_bytes`]).
pub const PARAM_CC_COPIES: u32 = PER_STEP * (super::PARAM_COPIES - 1);

/// Continuous contact on the split group path (the planner's): off by default.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct CcMode {
    pub on: bool,
    /// Its response: velocity contact (`engine_softbody::explicit_contact::Dat::velocity`) in
    /// place of the position response; the hosts write it into the tables' statics
    /// ([`cc_mode_words`]).
    pub velocity: bool,
}

impl FramePlanner {
    /// The host checks the upload's clearance refusal before calling this.
    pub fn set_continuous(&mut self, on: bool) -> Result<(), String> {
        if on && (self.words[W_CC] == 0 || self.words[super::W_EDGE] == 0) {
            return Err("continuous contact requires an upload with edge contact enabled".into());
        }
        if self.nv == 1 && on != self.continuous.on {
            // An ordinary solo frame does not maintain the contact plan.
            self.contact.fresh = true;
            self.contact.left = 0;
        }
        self.continuous.on = on;
        Ok(())
    }
}

/// Whether this frame's members run in two halves.
pub fn on(planner: &FramePlanner, kind: &FrameKind) -> bool {
    planner.continuous.on && kind.group_split && !kind.self_split_vv
}

/// The first of the halves' copies ([`PER_STEP`] a step): after the frame's others
/// ([`super::schedule::frame`]'s copies: steps + 1 + its extra and level copies).
pub fn first_copy(planner: &FramePlanner, sw: &Switches, kind: &FrameKind, steps: u32) -> u32 {
    let extra = if sw.group_split_tests {
        2 * steps + 1
    } else if member_rest_on(planner, kind.self_split_vv) {
        steps + 1
    } else {
        1
    };
    let slots = kind.level_slots;
    steps + 1 + extra + if slots > 0 { 4 * slots + 3 } else { 0 }
}

/// Step s's members: the whole step, or with continuous contact its two halves.
pub fn member_ops(planner: &FramePlanner, sw: &Switches, kind: &FrameKind, steps: u32, s: u32, out: &mut Vec<GroupOp>) {
    if !on(planner, kind) {
        out.push(GroupOp::Member(s));
        return;
    }
    let c = first_copy(planner, sw, kind, steps) + PER_STEP * s;
    out.push(GroupOp::Member(c));
    let (wide, nv) = (CC_SLICES * planner.vehicles(), planner.vehicles());
    for (k, w) in [(1, 0), (2, wide), (3, nv), (4, wide), (5, wide), (6, 0)] {
        // (The response, part 0, in velocity contact's module when it is on.)
        out.push(GroupOp::Edge { copy: c + k, wide: w, vel: k == 6 && planner.continuous.velocity });
    }
    out.push(GroupOp::Member(c + 7));
}

/// The halves' parameter copies, appended: step s's copy with its step word's half bit.
pub fn copies(planner: &FramePlanner, sw: &Switches, kind: &FrameKind, steps: u32, bytes: &mut Vec<u8>) {
    if !on(planner, kind) {
        return;
    }
    let stride = PARAM_STRIDE as usize;
    let first = first_copy(planner, sw, kind, steps) as usize;
    let per = PER_STEP as usize;
    bytes.resize(stride * (first + per * steps as usize), 0);
    for s in 0..steps as usize {
        let (both, sh) = (SPLIT_CC_NODES | SPLIT_CC_REST, SPLIT_CC_PART_SHIFT);
        let parts = [1, 2, 3, 4, 5, 0].map(|p| both | p << sh);
        for (h, bit) in [SPLIT_CC_NODES].into_iter().chain(parts).chain([SPLIT_CC_REST]).enumerate() {
            let (from, to) = (stride * s, stride * (first + per * s + h));
            bytes.copy_within(from..from + stride, to);
            let at = to + 4 * 11;
            let w = u32::from_le_bytes(bytes[at..at + 4].try_into().unwrap()) | bit;
            bytes[at..at + 4].copy_from_slice(&w.to_le_bytes());
        }
    }
}

/// Continuous contact's tables (the kernels' `gP.cc`; 0: none; explicit_beams_split_cc.slang).
/// gStatic at the base: (the per-node scratch's first float4 in gBeams, [`CC_BEAMS_NODE`] a
/// node: the step's start position (the member's snapshot, relative), then world x1, its
/// value before the pass, the velocity, its value before; the per-node words' first in gAcc;
/// the counters' first in gAcc; vehicles); (the surface edges' first record in gStatic,
/// their count, r_q's bits, the own clearance's bits); per vehicle three records: (its first
/// edge, its edges, its pair list's first word in gNext, its capacity in pairs), (its grid's
/// entries' first word in gNext, their capacity, 0, 0) and (its grid's bucket counts and cursors' first word in gAcc, 0, 0, 0); per edge
/// (global i, global j, its triangles' first entry in gLists, their count), the entries the
/// global triangles. No own pair is left out: a vehicle whose own pairs are closer than
/// [`CC_SELF_GAP`] at spawn cannot turn it on ([`cc_tables`]'s third value). gAcc per node
/// [`CC_ACC_NODE`] words (velocity sums xyz, position sums xyz, active pairs, zone label, surface mark), then per vehicle [`CC_VEH_WORDS`], then
/// [`CC_COUNTERS`]. A grid: in gAcc [`CC_GRID_BUCKETS`] starts and as many cursors; in gNext
/// two words an entry (primitive | kind << 31, packed cell).
/// (Word W_CC + 1: the per-vehicle pair counts' first word in gAcc, then the counters.)
pub const W_CC: usize = 109;
pub const CC_BEAMS_NODE: usize = 6;
pub const CC_ACC_NODE: usize = 17;
/// Words a vehicle in gAcc at word W_CC + 1: its listed pairs, its reach's bits, its largest
/// offset's bits, its box as six keys, its two compact lists' counts, its touched nodes', its
/// group's round flag (a group's first member), velocity contact's fresh-row and unsettled
/// flags (a group's first member), its own pairs' listing reach's bits.
pub const CC_VEH_WORDS: usize = 16;
pub const CC_COUNTERS: usize = 16;
pub const CC_PAIR_WORDS: usize = 32;
pub const CC_GRID_BUCKETS: usize = 4096;
/// Pairs a surface node or edge may list on average (the list's capacity; past it the frame
/// fails with an error, never drops a pair).
pub const CC_PAIRS_PER_ITEM: usize = 32;
/// The own clearance (m): `engine_softbody::explicit_contact::Dat::self_gap`'s default.
pub const CC_SELF_GAP: f32 = 0.002;

/// The continuous response's mode in the tables' statics, per vehicle: (its statics record's
/// index, its words y and z) = (the restitution's bits, 1 for velocity contact). Velocity
/// contact: the response's rows (`explicit_beams_split_cc_vel.slang`), no speculative pass, its
/// own restitution, and the members' self-collision position steps off (the CPU's
/// `no_position_steps`). Empty without the tables.
pub fn cc_mode_words(planner: &FramePlanner, layout: &super::ExplicitLayout) -> Vec<(usize, [u32; 2])> {
    let base = layout.words[W_CC] as usize;
    if base == 0 {
        return Vec::new();
    }
    let vel = planner.continuous.on && planner.continuous.velocity;
    let e = if vel { engine_softbody::explicit_contact::VELOCITY_RESTITUTION } else { engine_softbody::explicit_contact::CONTACT_RESTITUTION };
    (0..layout.spans.len()).map(|v| (base + 2 + 3 * v + 2, [e.to_bits(), u32::from(vel)])).collect()
}

pub(super) fn cc_tables(
    vehicles: &[engine_softbody::explicit_beams::ExplicitBeams],
    statics: &mut Vec<[u32; 4]>,
    lists: &mut Vec<u32>,
    beams: &mut Vec<[f32; 4]>,
    next_init: &mut Vec<u32>,
    acc_init: &mut Vec<i32>,
) -> (u32, u32, Option<String>) {
    let nv = vehicles.len();
    let mut refused = None;
    let total: usize = vehicles.iter().map(|v| v.nodes.len()).sum();
    // Each vehicle's collision triangles' edges, each once with its triangles (global).
    let (mut node_at, mut tri_at) = (0u32, 0u32);
    let mut per: Vec<Vec<([u32; 2], Vec<u32>)>> = Vec::new();
    for v in vehicles {
        let mut m: std::collections::BTreeMap<[u32; 2], Vec<u32>> = Default::default();
        for (t, tri) in v.triangles.iter().enumerate() {
            for k in 0..3 {
                let (a, b) = (tri.nodes[k], tri.nodes[(k + 1) % 3]);
                m.entry([node_at + a.min(b), node_at + a.max(b)]).or_default().push(tri_at + t as u32);
            }
        }
        per.push(m.into_iter().collect());
        node_at += v.nodes.len() as u32;
        tri_at += v.triangles.len() as u32;
    }
    let edges: usize = per.iter().map(Vec::len).sum();
    let base = statics.len() as u32;
    let scratch_at = beams.len() as u32;
    beams.extend(std::iter::repeat_n([0.0f32; 4], CC_BEAMS_NODE * total));
    let acc_at = acc_init.len() as u32;
    acc_init.extend(std::iter::repeat_n(0, CC_ACC_NODE * total + CC_VEH_WORDS * nv + CC_COUNTERS));
    let edges_at = base + 2 + 3 * nv as u32;
    statics.push([scratch_at, acc_at, acc_at + (CC_ACC_NODE * total + CC_VEH_WORDS * nv) as u32, nv as u32]);
    statics.push([edges_at, edges as u32, 0.08f32.to_bits(), CC_SELF_GAP.to_bits()]);
    let mut first = 0u32;
    for (k, (v, p)) in vehicles.iter().zip(&per).enumerate() {
        let cap = CC_PAIRS_PER_ITEM * (v.nodes.len() + p.len());
        let list_at = next_init.len() as u32;
        // (Then its two pair lists and its touched nodes.)
        next_init.extend(std::iter::repeat_n(0, (CC_PAIR_WORDS + 2) * cap + 2 * v.nodes.len()));
        let grid_cap = 64 * (v.triangles.len() + p.len());
        let grid_at = next_init.len() as u32;
        next_init.extend(std::iter::repeat_n(0, 2 * grid_cap + 2 * CC_GRID_BUCKETS));
        let buckets_at = acc_init.len() as u32;
        acc_init.extend(std::iter::repeat_n(0, 2 * CC_GRID_BUCKETS));
        // No own pair is left out: own pairs under the clearance at spawn refuse the mode.
        let x: Vec<glam::Vec3> = v.nodes.iter().map(|n| v.origin + n.pos).collect();
        if let Err(e) = engine_softbody::explicit_contact::own_clearance(&x, v, CC_SELF_GAP) {
            refused.get_or_insert(format!("vehicle {k}: {e}"));
        }
        statics.push([first, p.len() as u32, list_at, cap as u32]);
        statics.push([grid_at, grid_cap as u32, 0, 0]);
        statics.push([buckets_at, engine_softbody::explicit_contact::CONTACT_RESTITUTION.to_bits(), 0, 0]);
        first += p.len() as u32;
    }
    for p in &per {
        for (e, tris) in p {
            statics.push([e[0], e[1], lists.len() as u32, tris.len() as u32]);
            lists.extend(tris);
        }
    }
    (base, acc_at + (CC_ACC_NODE * total) as u32, refused)
}

#[cfg(test)]
mod tests {
    use super::super::schedule::{frame, tests::{surface_cars, switches}, GroupOp, Op};
    use super::super::{ExplicitUpload, FramePlanner};

    #[test]
    fn solo_cc_requires_edge_tables_and_leaves_the_ordinary_schedule_alone() {
        let mut vehicles = surface_cars(1);
        let mut plain = FramePlanner::new(&ExplicitUpload::new(&vehicles, None).layout);
        assert!(plain.set_continuous(true).unwrap_err().contains("edge contact"));
        assert!(!plain.contact_active() && !plain.continuous.on);

        vehicles[0].two_body_contact = true;
        vehicles[0].dissipative_contact = true;
        vehicles[0].edge_contact = true;
        let layout = ExplicitUpload::new(&vehicles, None).layout;
        for split in [false, true] {
            let mut plan = FramePlanner::new(&layout);
            let mut sw = switches(&|_| true, 1, layout.lanes);
            sw.group_split_tests = split;
            assert!(!plan.contact_active());
            for _ in 0..2 {
                plan.set_continuous(true).unwrap();
                let f = frame(&mut plan, &sw, 3);
                assert!(plan.planning(), "must build a fresh group on activation");
                assert!(super::on(&plan, &f.kind) && !f.kind.vv_wide);
                let mut members = 0;
                let mut edges = 0;
                let mut begins = 0;
                for launch in f.launches {
                    match launch.op {
                        Op::Group(GroupOp::Member(_)) => members += 1,
                        Op::Group(GroupOp::Edge { .. }) => edges += 1,
                        Op::Group(GroupOp::Group { part: 0, .. }) => begins += 1,
                        Op::Group(_) => panic!("unexpected pair pass for a singleton"),
                        _ => {}
                    }
                }
                // Two halves, six continuous stages and one group end each step.
                assert_eq!((begins, members, edges), (1, 6, 21));
                plan.set_continuous(false).unwrap();
                assert!(!frame(&mut plan, &sw, 3).kind.group_split);
            }
        }
    }
}
