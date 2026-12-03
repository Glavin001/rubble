//! Vehicle contact with every vehicle's own step on the wide passes, in every frame
//! (a part of `explicit_plan.rs`; vehicle-perf-first-principles.md §8.67 and §8.68, the
//! kernels' `mwOn`, `slang/kernels/explicit_beams_members_wide.slang`).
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
//! - the coupling's step and the wheels' tyres, and a pending reset of the triangles'
//!   throttles: the members' module at a step's start ([`WideOp::Members`],
//!   [`MEMBERS_WIDE_ENTRY`], built with the self split members' module's defines);
//! - the wheels' rays and bars of the next step: the wide hits' second row of workgroups
//!   (as the members' rest dispatch's second row runs them, [`PERF_SPLIT_WHEELS_AHEAD`]);
//! - the member's contact box by step parity and its frame-bounds check: the node pass
//!   (`explicit_beams_wide_nodes_vv`), and with centred damping a pass after the centred
//!   nodes (`explicit_beams_wide_close_vv`);
//! - its contact offsets and the kept candidates' tracking of its nodes
//!   ([`PERF_KEEP_TRACK_REST`], set as in the frame this one replaces): the wide hits'
//!   end (`EB_MW_HITS`);
//! - its frame's start (the rebase) and end (the last throttle update, the group breaks,
//!   the step count): the groups' start and end, as before (no wide begin, end or close).
//!
//! Not taken (today's frame instead, the same results): surface contact, vehicle sleep,
//! wings, wheels on each other, edge contact, a frame without [`PERF_MEMBER_LIST`]. On by
//! default ([`PERF2_MEMBERS_WIDE`], the callers' second word; host only); the same results
//! bit for bit as the frame it replaces.

use super::schedule::{group_split_ops, FrameKind, GroupOp, Op, Switches};
use super::vv_wide::{WideOp, WideSlot};
use super::{
    members_first_module_name, members_wide_module_name, wide_list_module_name, Cmd, FramePlanner, BIND_MISC, BIND_TABLE, PERF2_MEMBERS_WIDE,
    PERF_MEMBER_LIST, PERF_SPLIT_WHEELS_AHEAD, PERF_WIDE_FUSED, PERF_WIDE_GEO, PERF_WIDE_LIST, VV_GATE, VV_WIDE_CLOSE,
    VV_WIDE_NODES, WIDE_AUX, WIDE_BEAMS_PASS, WIDE_BEGIN, WIDE_CENTRED_BEAMS, WIDE_CENTRED_NODES, WIDE_CLOSE, WIDE_END,
    WIDE_HITS, WIDE_MAX_VEHICLES, WIDE_NODES, WIDE_PASSES, WIDE_REBASE, WIDE_TRIS, W_SLEEP,
};
#[cfg(doc)]
use super::{MEMBERS_WIDE_ENTRY, PERF_KEEP_TRACK_REST};

/// The kernels' mark of such a frame (`mwOn`): bit 2 of the word after the sleep record
/// (`gP.sleepPad0`, whose values 0..2 are vehicle sleep's listed dispatch; such a frame has
/// no vehicle sleep) in every parameter copy of the frame, and in no other frame's.
pub const MW_MARK: u32 = 4;

impl FramePlanner {
    /// [`PERF2_MEMBERS_WIDE`] is on and can act: vehicle contact active, the wide passes
    /// possible and chosen ([`Self::set_wide`]: one step parity for the fleet, the host's
    /// to say, as for [`Self::vv_wide`]), no surface contact, no vehicle sleep, no wings.
    pub fn members_wide(&self) -> bool {
        self.perf_flags2() & PERF2_MEMBERS_WIDE != 0
            && self.contact_active()
            && self.wide_ok()
            && self.wide_on
            && !self.sleep_on()
            && !self.has_surface()
            && !self.aero
    }
}

/// The modules this schedule launches beside the split group path's own.
pub fn modules(lanes: u32) -> Vec<String> {
    let mut out: Vec<String> =
        [VV_GATE.0, VV_WIDE_NODES.0, VV_WIDE_CLOSE.0, members_wide_module_name(lanes), members_first_module_name(lanes), wide_list_module_name(lanes)]
            .map(String::from)
            .to_vec();
    out.extend(WIDE_PASSES.iter().map(|m| m.to_string()));
    out
}

/// Whether a frame on the split group path with self-collision split and vehicle contact
/// (`vv`) runs this schedule: [`FramePlanner::members_wide`], the members' kept pair
/// lists ([`PERF_MEMBER_LIST`]: a member's tests are then the list kernel's), the host's
/// wide passes with the reused pair list and the tests split, no wheels on each other,
/// no edge contact, at least three steps, and every module compiled.
pub(super) fn on(planner: &FramePlanner, sw: &Switches, steps: u32, vv: bool) -> bool {
    vv && planner.members_wide()
        && planner.perf_flags() & PERF_MEMBER_LIST != 0
        && !super::edge::edge_pass_on(planner)
        && sw.wide_allowed
        && sw.wide_list
        && sw.group_split_tests
        && sw.current
        && !sw.debug
        && !sw.aero
        && !sw.wheels_bodies
        && steps >= 3
        && modules(sw.lanes).iter().all(|m| (sw.ready)(m))
}

/// A frame's choice between this schedule and [`super::vv_wide`]'s (on the split group
/// path, `group`; `vv`: self split with vehicle contact): the wide frame for a plan
/// without a group first where the host takes it (every vehicle on the wide passes
/// alone, cheaper still), else this one.
pub(super) fn set_kind(kind: &mut FrameKind, planner: &FramePlanner, sw: &Switches, steps: u32, vv: bool, group: bool) {
    kind.vv_wide = super::vv_wide::taken(planner, sw, steps, vv, group);
    kind.members_wide = !kind.vv_wide && group && on(planner, sw, steps, vv);
}

/// The split group path's launches of a frame: this schedule's, or [`super::vv_wide`]'s.
pub(super) fn frame_ops(planner: &FramePlanner, sw: &Switches, kind: &FrameKind, steps: u32) -> Vec<Op> {
    if kind.members_wide { ops(planner, sw, kind, steps) } else { super::vv_wide::ops(planner, sw, kind, steps) }
}

/// The perf flags of a step's parameter copy (copies 0 ..= steps) in such a frame: the
/// reused pair list's flag (the wide hits record a walk's list); not the tested
/// triangles' geometry in the beams pass ([`PERF_WIDE_GEO`]: its peek of the throttles
/// would not see a pending reset), nor a member's wheels ahead in the rest dispatch
/// ([`PERF_SPLIT_WHEELS_AHEAD`]: no rest dispatch here, the wide hits run them), nor the
/// fused aux work.
pub(super) fn step_flags(flags: u32) -> u32 {
    (flags | PERF_WIDE_LIST) & !(PERF_WIDE_GEO | PERF_SPLIT_WHEELS_AHEAD | PERF_WIDE_FUSED)
}

/// [`MW_MARK`] set (`on`) or cleared in every parameter copy of `bytes`.
pub(super) fn mark(bytes: &mut [u8], on: bool) {
    let stride = super::PARAM_STRIDE as usize;
    let at = 4 * (W_SLEEP + 1);
    for k in 0..bytes.len() / stride {
        let o = stride * k + at;
        let w = u32::from_le_bytes(bytes[o..o + 4].try_into().unwrap());
        let w = if on { w | MW_MARK } else { w & !MW_MARK };
        bytes[o..o + 4].copy_from_slice(&w.to_le_bytes());
    }
}

/// The split group path's launches of such a frame: the gate (copy 3: the wide passes'
/// counts), the groups' start, the vehicles' origins and steps into the wide table, then
/// per step the members' module (their coupling and tyres), the wide node, centred, beam
/// and list passes, the walk, the pairs, the wide hits (with the next step's rays and
/// bars on a second row of workgroups, their offsets and tracking at the end) and the
/// groups' contact pass; the list's end in place of the vehicles' last dispatch.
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
            // (A second row of workgroups with the next step's rays and bars.)
            WIDE_HITS => hits[at].push(pass(p, k, if k + 1 < steps { WideSlot::Nv2 } else { WideSlot::Nv })),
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
                // (The first step's rays and bars, after the rebase.)
                out.push(w(WideOp::Members { copy: 0, first: true }));
            }
            // (The vehicles' step: their coupling and tyres on the members' module.)
            GroupOp::SelfMember(s) if s < steps => {
                out.push(w(WideOp::Members { copy: s, first: false }));
                out.append(&mut pre[s as usize]);
            }
            GroupOp::SelfMember(_) => out.push(w(WideOp::List { copy: steps, slot: WideSlot::Nv })),
            GroupOp::SelfPairs { copy, .. } => {
                out.push(Op::Group(g));
                out.append(&mut hits[copy as usize]);
            }
            // (The members' rest: their hits are the wide hits', their contact offsets
            // and tracking at that kernel's end, their next rays and bars its second row.)
            GroupOp::SelfRest { .. } => {}
            other => out.push(Op::Group(other)),
        }
    }
    debug_assert!(pre.iter().chain(&hits).all(Vec::is_empty), "a wide step without its place in the members' frame");
    out
}

#[cfg(test)]
mod tests {
    use super::super::schedule::{frame, split_launch, ArgBuf, Grid};
    use super::super::vv_wide::tests::{cars, switches};
    use super::super::{ExplicitUpload, PARAM_STRIDE, W_BEAM_ORDER, W_PERF_FLAGS};
    use super::*;

    /// Off: today's frame. On: the gate (mode 3) first; the groups' start, the table's
    /// copy, the first step's rays and bars; per step the members' module, then the wide
    /// node, beam and list passes, the walk, the pairs, the wide hits (a second row but
    /// the last step's), then the groups' passes as before; no wide begin, rebase, aux,
    /// end or close; every launch of today's frame but the members' rest and their last
    /// dispatch still there, in order, sized as before; every copy marked, the steps'
    /// copies with the list's flag and without the beams pass's geometry, the fused aux
    /// work or the rest dispatch's wheels ahead; the switch host only.
    #[test]
    fn contact_cars_run_their_own_steps_on_the_wide_passes_with_todays_group_launches() {
        let up = ExplicitUpload::new(&cars(3, false), None);
        let ready = |_: &str| true;
        let sw = switches(&ready, 3, up.layout.lanes);
        let steps = 4;
        let mut planner = FramePlanner::new(&up.layout);
        planner.set_wide(true);
        let f2 = planner.perf_flags2();
        planner.set_perf_flags2(f2 & !PERF2_MEMBERS_WIDE);
        let carried = planner.words[W_BEAM_ORDER + 1];
        let off = frame(&mut planner, &sw, steps);
        assert!(off.kind.self_split_vv && !off.kind.members_wide);
        planner.set_perf_flags2(f2 | PERF2_MEMBERS_WIDE);
        assert_ne!(planner.perf_flags2() & PERF2_MEMBERS_WIDE, 0);
        assert_eq!(planner.words[W_BEAM_ORDER + 1], carried, "host only");
        // (The host's read of a plan with groups; with none seen the wide frame first.)
        planner.set_vv_wide(true);
        planner.set_vv_wide_seen(Some(0));
        let k = frame(&mut planner, &sw, steps).kind;
        assert!(k.vv_wide && !k.members_wide);
        planner.set_vv_wide_seen(Some(3));
        let on = frame(&mut planner, &sw, steps);
        assert!(on.kind.self_split_vv && on.kind.members_wide && !on.kind.vv_wide);
        let ops: Vec<Op> = on.ops().copied().collect();
        let wide = |o: &Op| if let Op::Group(GroupOp::Wide(x)) = o { Some(*x) } else { None };
        let at = |want: WideOp| ops.iter().position(|o| wide(o) == Some(want)).unwrap_or_else(|| panic!("no {want:?}"));
        let gate = at(WideOp::Gate { mode: 3 });
        let begin = ops.iter().position(|o| matches!(o, Op::Group(GroupOp::Group { part: 0, .. }))).expect("the groups' start");
        let copy = ops.iter().position(|o| matches!(o, Op::Cmd(Cmd::Copy { dst: BIND_TABLE, .. }))).expect("the table's copy");
        assert!(gate < begin && begin + 1 == copy && copy + 1 == at(WideOp::Members { copy: 0, first: true }));
        for o in &ops {
            if let Some(WideOp::Pass { kind, .. }) = wide(o) {
                assert!(![WIDE_BEGIN, WIDE_REBASE, WIDE_AUX, WIDE_END, WIDE_TRIS].contains(&(kind as usize)), "{o:?}");
            }
        }
        for s in 0..steps {
            let member = at(WideOp::Members { copy: s, first: false });
            let nodes = at(WideOp::Pass { kind: WIDE_NODES as u8, copy: s, slot: WideSlot::NodesAll });
            let beams = at(WideOp::Pass { kind: WIDE_BEAMS_PASS as u8, copy: s, slot: WideSlot::BeamsAll });
            let list = at(WideOp::List { copy: s, slot: WideSlot::Nv });
            let pairs = ops.iter().position(|o| matches!(o, Op::Group(GroupOp::SelfPairs { copy, .. }) if *copy == s)).expect("the pairs");
            let slot = if s + 1 < steps { WideSlot::Nv2 } else { WideSlot::Nv };
            let hit = at(WideOp::Pass { kind: WIDE_HITS as u8, copy: s, slot });
            let levels = ops.iter().position(|o| matches!(o, Op::Group(GroupOp::Group { copy, part: 4, .. }) if *copy == steps + 2 + s)).expect("the levels");
            assert!(copy < member && member + 1 == nodes && nodes < beams && beams + 1 == list && list < pairs && pairs + 1 == hit && hit < levels, "step {s}");
        }
        assert_eq!(wide(ops.last().unwrap()), Some(WideOp::List { copy: steps, slot: WideSlot::Nv }), "the list's end last");
        // Today's launches, in order, the members' rest and the vehicles' dispatches out.
        let group = |o: &Op| match o {
            Op::Group(GroupOp::SelfRest { .. } | GroupOp::SelfMember(_) | GroupOp::Wide(_)) => None,
            Op::Group(g) => Some(*g),
            _ => None,
        };
        assert_eq!(ops.iter().filter_map(group).collect::<Vec<_>>(), off.ops().filter_map(group).collect::<Vec<_>>());
        // The split group path's dispatches sized as today (from the plan, not the gate).
        for o in &ops {
            if let (Op::Group(GroupOp::Group { args, tests: false, .. }), Some(l)) = (o, split_launch(o, false, up.layout.lanes, &on.kind)) {
                assert_eq!(l.grid, Grid::Indirect(ArgBuf::Plan, *args), "{o:?}");
            }
        }
        let stride = PARAM_STRIDE as usize;
        let word = |p: &[u8], k: usize, w: usize| u32::from_le_bytes(p[stride * k + 4 * w..stride * k + 4 * w + 4].try_into().unwrap());
        for k in 0..on.params.len() / stride {
            assert_ne!(word(&on.params, k, W_SLEEP + 1) & MW_MARK, 0, "copy {k}");
        }
        for k in 0..=steps as usize {
            assert_ne!(word(&on.params, k, W_PERF_FLAGS) & PERF_WIDE_LIST, 0, "copy {k}");
            assert_eq!(word(&on.params, k, W_PERF_FLAGS) & (PERF_WIDE_GEO | PERF_WIDE_FUSED | PERF_SPLIT_WHEELS_AHEAD), 0, "copy {k}");
        }
        assert!((0..off.params.len() / stride).all(|k| word(&off.params, k, W_SLEEP + 1) & MW_MARK == 0));
        // Until its modules are compiled, and with fewer than three steps: today's frame.
        let late = |m: &str| m != VV_WIDE_CLOSE.0;
        assert!(!frame(&mut planner, &switches(&late, 3, up.layout.lanes), steps).kind.members_wide);
        assert!(!frame(&mut planner, &sw, 2).kind.members_wide);
    }
}
