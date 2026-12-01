//! Vehicle contact with every vehicle's own step on the wide passes, in every frame
//! (a part of `explicit_plan.rs`; vehicle-perf-first-principles.md §8.67, the kernels'
//! `mwOn`).
//!
//! With vehicle contact and self-collision split every vehicle is a contact group's
//! member (one without partners a group of its own), and each step runs every vehicle's
//! own step a workgroup a vehicle ([`GroupOp::SelfMember`]), its walk and pairs, the
//! members' rest, then the groups' contact pass. [`super::vv_wide`] runs a frame on the
//! wide passes only while the plan holds no group of two or more, which a host learns
//! by reading the plan back; a browser never takes it (§8.64). This schedule runs the
//! members' own steps on the wide passes in every such frame, groups or not: the groups'
//! dispatches stay today's (sized by the plan), and what a member's step runs that a
//! wide step does not runs beside them with the member's own functions:
//! - the coupling's and the wheels' part of a step: the vehicles' dispatch of the step
//!   (the members' module, `splitMembersWide`), in place of the wide aux pass;
//! - the member's contact box by step parity and its frame-bounds check: the node pass
//!   (`explicit_beams_wide_nodes_vv`, `mwNodes`), and with centred damping a pass after
//!   the centred nodes (`explicit_beams_wide_close_vv`, `mwCentredBox`);
//! - a pending reset of its triangles' throttles: the list kernel;
//! - its contact offsets at the step's end: the wide hits kernel's end;
//! - its frame's start (the rebase) and end (the last throttle update, the group breaks,
//!   the step count): the groups' start and end, as before (no wide begin, end or close).
//!
//! Not taken (today's frame instead, the same results): surface contact, vehicle sleep,
//! wheels on each other, edge contact, continuous contact, a frame without
//! [`PERF_MEMBER_LIST`]. Off by default ([`PERF_MEMBERS_WIDE`], host only); the same
//! results bit for bit as the frame it replaces.

use super::schedule::{group_split_ops, FrameKind, GroupOp, Op, Switches};
use super::vv_wide::{WideOp, WideSlot};
use super::{
    wide_list_module_name, Cmd, FramePlanner, BIND_MISC, BIND_TABLE, PERF_MEMBER_LIST, PERF_SPLIT_WHEELS_AHEAD,
    PERF_WIDE_FUSED, PERF_WIDE_GEO, PERF_WIDE_LIST, VV_GATE, VV_WIDE_CLOSE, VV_WIDE_NODES, WIDE_AUX, WIDE_BEAMS_PASS, WIDE_BEGIN,
    WIDE_CENTRED_BEAMS, WIDE_CENTRED_NODES, WIDE_CLOSE, WIDE_END, WIDE_HITS, WIDE_MAX_VEHICLES, WIDE_NODES, WIDE_PASSES,
    WIDE_REBASE, WIDE_TRIS, VV_WIDE_MEMBERS, W_BEAM_ORDER,
};

/// Host only, never in [`super::W_PERF_FLAGS`] (bits 27.. of the split group path's copies
/// are the level slots'): every vehicle's own step on the wide passes under vehicle
/// contact ([`FramePlanner::members_wide`]). Off by default (the merge rule);
/// `RUBBLE_PERF_FLAGS` or the A/B's `perf=1073741824` turn it on. §8.67.
pub const PERF_MEMBERS_WIDE: u32 = 1 << 30;

/// The kernels' mark of such a frame (`mwOn`): bit 29 of the word after
/// [`W_BEAM_ORDER`] in every parameter copy of the frame.
pub const MW_MARK: u32 = 0x2000_0000;

impl FramePlanner {
    /// [`PERF_MEMBERS_WIDE`] is on and can act: vehicle contact active, the wide passes
    /// possible and chosen ([`Self::set_wide`]: one step parity for the fleet, the host's
    /// to say, as for [`Self::vv_wide`]), no surface contact, no vehicle sleep.
    pub fn members_wide(&self) -> bool {
        self.members_wide && self.contact_active() && self.wide_ok() && self.wide_on && !self.sleep_on() && !self.has_surface()
    }
}

/// The modules this schedule launches beside the split group path's own.
fn modules(sw: &Switches) -> Vec<String> {
    let mut out: Vec<String> = [VV_GATE.0, VV_WIDE_NODES.0, VV_WIDE_CLOSE.0, VV_WIDE_MEMBERS.0, wide_list_module_name(sw.lanes)].map(String::from).to_vec();
    out.extend(WIDE_PASSES.iter().map(|m| m.to_string()));
    out
}

/// Whether a frame on the split group path with self-collision split and vehicle contact
/// (`vv`) runs this schedule: [`FramePlanner::members_wide`], the members' kept pair
/// lists ([`PERF_MEMBER_LIST`]: a member's tests are then the list kernel's), the host's
/// wide passes with the reused pair list and the tests split, no wheels on each other,
/// no edge contact, at least four parameter copies of steps (the gate reads copy 3), and
/// every module compiled.
pub(super) fn on(planner: &FramePlanner, sw: &Switches, steps: u32, vv: bool) -> bool {
    vv && planner.members_wide()
        && planner.perf_flags() & PERF_MEMBER_LIST != 0
        && !super::edge::edge_pass_on(planner)
        && sw.wide_allowed
        && sw.wide_list
        && sw.group_split_tests
        && sw.current
        && !sw.debug
        && !sw.wheels_bodies
        && steps >= 3
        && modules(sw).iter().all(|m| (sw.ready)(m))
}

/// The perf flags of a step's parameter copy (copies 0 ..= steps) in such a frame: the
/// reused pair list's flag (the wide hits record a walk's list); not the tested
/// triangles' geometry in the beams pass ([`PERF_WIDE_GEO`]: its peek of the throttles
/// does not see a pending reset; the list kernel fills them), nor a member's wheels ahead
/// in the rest dispatch ([`PERF_SPLIT_WHEELS_AHEAD`]: the vehicles' dispatch runs them
/// whole), nor the fused aux work.
pub(super) fn step_flags(flags: u32) -> u32 {
    (flags | PERF_WIDE_LIST) & !(PERF_WIDE_GEO | PERF_SPLIT_WHEELS_AHEAD | PERF_WIDE_FUSED)
}

/// [`MW_MARK`] into every parameter copy of `bytes` (the copies the frame writes; the
/// others are not read).
pub(super) fn mark(bytes: &mut [u8]) {
    let stride = super::PARAM_STRIDE as usize;
    let at = 4 * (W_BEAM_ORDER + 1);
    for k in 0..bytes.len() / stride {
        let o = stride * k + at;
        let w = u32::from_le_bytes(bytes[o..o + 4].try_into().unwrap()) | MW_MARK;
        bytes[o..o + 4].copy_from_slice(&w.to_le_bytes());
    }
}

/// The split group path's launches of such a frame: the gate (copy 3: the wide passes'
/// counts), the groups' start, the vehicles' origins and steps into the wide table, then
/// per step the vehicles' dispatch (their coupling and wheels), the wide node, centred,
/// beam and list passes, the walk, the pairs, the wide hits (their contact offsets at its
/// end) and the groups' contact pass; the list's end in
/// place of the vehicles' last dispatch.
pub(super) fn ops(planner: &FramePlanner, sw: &Switches, kind: &FrameKind, steps: u32) -> Vec<Op> {
    let w = |o: WideOp| Op::Group(GroupOp::Wide(o));
    let pass = |kind: usize, copy: u32, slot: WideSlot| w(WideOp::Pass { kind: kind as u8, copy, slot });
    let mut pre: Vec<Vec<Op>> = vec![Vec::new(); steps as usize];
    let mut hits: Vec<Vec<Op>> = vec![Vec::new(); steps as usize];
    for (k, p, _) in planner.wide_plan(steps) {
        let at = k as usize;
        match p {
            WIDE_BEGIN | WIDE_REBASE | WIDE_AUX | WIDE_TRIS | WIDE_END | WIDE_CLOSE => {}
            // (The module with the members' box: VV_WIDE_NODES.)
            WIDE_NODES => pre[at].push(pass(p, k, WideSlot::NodesAll)),
            WIDE_CENTRED_BEAMS => pre[at].push(pass(p, k, WideSlot::Beams)),
            WIDE_CENTRED_NODES => {
                pre[at].push(pass(p, k, WideSlot::Nodes));
                // (The close module's members' entry: the centred vehicles' box again.)
                pre[at].push(pass(WIDE_CLOSE, k, WideSlot::Nodes));
            }
            WIDE_BEAMS_PASS => {
                pre[at].push(pass(p, k, WideSlot::BeamsAll));
                pre[at].push(w(WideOp::List { copy: k, slot: WideSlot::Nv }));
            }
            WIDE_HITS => hits[at].push(pass(p, k, WideSlot::Nv)),
            _ => unreachable!("wide pass {p} in a members' frame"),
        }
    }
    let mut out = vec![w(WideOp::Gate { mode: 3 })];
    for g in group_split_ops(planner, sw, kind, steps) {
        match g {
            GroupOp::Group { part: 0, .. } => {
                // (After the groups' start, which rebases the members: the wide passes'
                // table of origins and steps, as a wide frame's after its rebase.)
                out.push(Op::Group(g));
                out.push(Op::Cmd(Cmd::Copy {
                    src: BIND_MISC,
                    src_offset: 0,
                    dst: BIND_TABLE,
                    dst_offset: (WIDE_MAX_VEHICLES * 4 * 16) as u64,
                    size: u64::from(planner.vehicles()) * 16,
                }));
            }
            // (The vehicles' step: their coupling and wheels on the members' wide module.)
            GroupOp::SelfMember(s) if s < steps => {
                out.push(w(WideOp::Members { copy: s }));
                out.append(&mut pre[s as usize]);
            }
            GroupOp::SelfMember(_) => out.push(w(WideOp::List { copy: steps, slot: WideSlot::Nv })),
            GroupOp::SelfPairs { copy, .. } => {
                out.push(Op::Group(g));
                out.append(&mut hits[copy as usize]);
            }
            // (The members' rest: their hits are the wide hits', their contact offsets at
            // that kernel's end.)
            GroupOp::SelfRest { .. } => {}
            other => out.push(Op::Group(other)),
        }
    }
    debug_assert!(pre.iter().chain(&hits).all(Vec::is_empty), "a wide step without its place in the members' frame");
    out
}

#[cfg(test)]
mod tests {
    use super::super::schedule::{frame, split_launch, Grid};
    use super::super::{ExplicitUpload, W_PERF_FLAGS};
    use super::*;

    fn cars(n: usize) -> Vec<engine_softbody::explicit_beams::ExplicitBeams> {
        use engine_softbody::explicit_beams::{ExplicitBeams, ExplicitBeamsSettings};
        let text = "nodes\n0, 0.0, 0.0, 0.0\n1, 0.3, 0.0, 0.0\n2, 0.0, 0.3, 0.0\nbeams\n0, 1\n1, 2\n2, 0\nend\n";
        (0..n)
            .map(|k| ExplicitBeams::from_truck(text, glam::Vec3::new(5.0 * k as f32, 1.0, 0.0), glam::Vec3::ZERO, ExplicitBeamsSettings::default()).expect("the truck parses"))
            .collect()
    }

    fn switches(ready: &dyn Fn(&str) -> bool, vehicles: usize, lanes: u32) -> Switches<'_> {
        Switches {
            group_split: true,
            group_split_tests: true,
            self_split: true,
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
            vehicles,
            level_want: 0,
            self_split_skip: 0,
            ready,
        }
    }

    /// Off: today's frame. On: the gate (copy 3) first; the groups' start, then the
    /// table's copy; per step the vehicles' dispatch, the wide node, beam and list passes,
    /// the walk, the pairs, the wide hits, then the groups' passes as before; no wide
    /// begin, rebase, aux, end or close; every launch of today's frame but the members'
    /// rest (no offsets here) still there, in order, sized as before; every copy marked,
    /// the steps' copies with the list's flag and without the beams pass's geometry.
    #[test]
    fn contact_cars_run_their_own_steps_on_the_wide_passes_with_todays_group_launches() {
        let up = ExplicitUpload::new(&cars(3), None);
        let ready = |_: &str| true;
        let sw = switches(&ready, 3, up.layout.lanes);
        let steps = 4;
        let mut planner = FramePlanner::new(&up.layout);
        planner.set_wide(true);
        let off = frame(&mut planner, &sw, steps);
        assert!(off.kind.self_split_vv && !off.kind.members_wide);
        let f = planner.perf_flags();
        planner.set_perf_flags(f | PERF_MEMBERS_WIDE);
        assert_eq!(planner.perf_flags() & PERF_MEMBERS_WIDE, PERF_MEMBERS_WIDE);
        assert_eq!(planner.words[W_PERF_FLAGS] & PERF_MEMBERS_WIDE, 0, "host only");
        // (Whatever the plan's last read: no hint.)
        planner.set_vv_wide(true);
        planner.set_vv_wide_seen(Some(3));
        let on = frame(&mut planner, &sw, steps);
        assert!(on.kind.self_split_vv && on.kind.members_wide && !on.kind.vv_wide);
        let ops: Vec<Op> = on.ops().copied().collect();
        let wide = |o: &Op| if let Op::Group(GroupOp::Wide(x)) = o { Some(*x) } else { None };
        let at = |want: WideOp| ops.iter().position(|o| wide(o) == Some(want)).unwrap_or_else(|| panic!("no {want:?}"));
        let gate = at(WideOp::Gate { mode: 3 });
        let begin = ops.iter().position(|o| matches!(o, Op::Group(GroupOp::Group { part: 0, .. }))).expect("the groups' start");
        let copy = ops.iter().position(|o| matches!(o, Op::Cmd(Cmd::Copy { dst: BIND_TABLE, .. }))).expect("the table's copy");
        assert!(gate < begin && begin + 1 == copy);
        for o in &ops {
            if let Some(WideOp::Pass { kind, .. }) = wide(o) {
                assert!(![WIDE_BEGIN, WIDE_REBASE, WIDE_AUX, WIDE_END, WIDE_TRIS].contains(&(kind as usize)), "{o:?}");
            }
        }
        for s in 0..steps {
            let member = at(WideOp::Members { copy: s });
            let nodes = at(WideOp::Pass { kind: WIDE_NODES as u8, copy: s, slot: WideSlot::NodesAll });
            let beams = at(WideOp::Pass { kind: WIDE_BEAMS_PASS as u8, copy: s, slot: WideSlot::BeamsAll });
            let list = at(WideOp::List { copy: s, slot: WideSlot::Nv });
            let pairs = ops.iter().position(|o| matches!(o, Op::Group(GroupOp::SelfPairs { copy, .. }) if *copy == s)).expect("the pairs");
            let hit = at(WideOp::Pass { kind: WIDE_HITS as u8, copy: s, slot: WideSlot::Nv });
            let levels = ops.iter().position(|o| matches!(o, Op::Group(GroupOp::Group { copy, part: 4, .. }) if *copy == steps + 2 + s)).expect("the levels");
            assert!(copy < member && member + 1 == nodes && nodes < beams && beams + 1 == list && list < pairs && pairs + 1 == hit && hit < levels, "step {s}");
        }
        assert_eq!(wide(ops.last().unwrap()), Some(WideOp::List { copy: steps, slot: WideSlot::Nv }), "the list's end last");
        // Today's launches, in order, the members' rest and the last vehicles' dispatch out.
        let old: Vec<GroupOp> = off
            .ops()
            .filter_map(|o| match o {
                Op::Group(GroupOp::SelfRest { .. }) | Op::Group(GroupOp::SelfMember(_)) => None,
                Op::Group(g) => Some(*g),
                _ => None,
            })
            .collect();
        let kept: Vec<GroupOp> = ops
            .iter()
            .filter_map(|o| match o {
                Op::Group(GroupOp::Wide(_)) => None,
                Op::Group(g) => Some(*g),
                _ => None,
            })
            .collect();
        assert_eq!(kept, old);
        // The split group path's dispatches sized as today (from the plan, not the gate).
        for o in &ops {
            if let (Op::Group(GroupOp::Group { args, .. }), Some(l)) = (o, split_launch(o, false, up.layout.lanes, &on.kind)) {
                if !matches!(o, Op::Group(GroupOp::Group { tests: true, .. })) {
                    assert_eq!(l.grid, Grid::Indirect(super::super::schedule::ArgBuf::Plan, *args), "{o:?}");
                }
            }
        }
        let word = |k: usize, w: usize| u32::from_le_bytes(on.params[512 * k + 4 * w..512 * k + 4 * w + 4].try_into().unwrap());
        for k in 0..on.params.len() / 512 {
            if word(k, W_BEAM_ORDER + 1) != 0 || k <= steps as usize {
                assert_ne!(word(k, W_BEAM_ORDER + 1) & MW_MARK, 0, "copy {k}");
            }
        }
        for k in 0..=steps as usize {
            assert_ne!(word(k, W_PERF_FLAGS) & PERF_WIDE_LIST, 0, "copy {k}");
            assert_eq!(word(k, W_PERF_FLAGS) & (PERF_WIDE_GEO | PERF_WIDE_FUSED | PERF_MEMBERS_WIDE), 0, "copy {k}");
        }
        for k in steps as usize + 1..on.params.len() / 512 {
            assert_eq!(word(k, W_PERF_FLAGS) & PERF_MEMBERS_WIDE, 0, "copy {k}: the level slots' bits");
        }
        assert!(off.params.chunks(512).all(|c| u32::from_le_bytes(c[4 * (W_BEAM_ORDER + 1)..4 * (W_BEAM_ORDER + 1) + 4].try_into().unwrap()) & MW_MARK == 0));
        // Until its modules are compiled, and with fewer than three steps: today's frame.
        let late = |m: &str| m != VV_WIDE_CLOSE.0;
        assert!(!frame(&mut planner, &switches(&late, 3, up.layout.lanes), steps).kind.members_wide);
        assert!(!frame(&mut planner, &sw, 2).kind.members_wide);
    }
}
