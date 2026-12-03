//! The split group path's parameter copies of a frame ([`super::frame`]; split out of
//! schedule.rs, its size rule).

use super::*;

/// A frame on the split group path: the planner's copies `bytes` with the steps' perf
/// flags, then the groups' copies (the frame start, each step's phases, the levels across
/// the GPU's), with the flags that hold this frame; sets `kind`'s group split and level
/// slots.
pub(super) fn copies(
    planner: &FramePlanner,
    sw: &Switches,
    kind: &mut FrameKind,
    vv: bool,
    steps: u32,
    mut bytes: Vec<u8>,
) -> Vec<u8> {
    kind.group_split = true;
    // (The steps' copies without PERF_HIT_SLOT_MAP too: on this path bit 27 is the
    // level slots' (lvSlots, read by the groups' pass at copy s without the tests
    // split); the map is the wide hits kernel's alone, the same results either way.)
    {
        let stride = PARAM_STRIDE as usize;
        let at = 4 * W_PERF_FLAGS;
        for k in 0..=steps as usize {
            let w = u32::from_le_bytes(
                bytes[stride * k + at..stride * k + at + 4]
                    .try_into()
                    .unwrap(),
            );
            let w = super::super::vv_wide::step_flags(planner, sw, kind, w);
            bytes[stride * k + at..stride * k + at + 4].copy_from_slice(&w.to_le_bytes());
        }
    }
    // Copy steps + 1: the groups' frame start (the kernel's SPLIT_BEGIN); with the
    // tests split, copy steps + 2 + s step s's second phase (SPLIT_LEVELS) and copy
    // 2 steps + 2 + s its first group dispatch and walk (SPLIT_TESTS). The
    // vehicles' steps read copy s (the step alone; the members' rest, SPLIT_LEVELS's).
    let rest = member_rest_on(planner, vv);
    let extra = if sw.group_split_tests {
        2 * steps + 1
    } else if rest {
        steps + 1
    } else {
        1
    };
    // (The levels across the GPU: after those, four copies a level slot, then the
    // snapshot's, the plan's and the end's, whatever the step.)
    let slots = if sw.group_split_tests {
        fleet_level_slots(planner, sw, steps)
    } else {
        0
    };
    kind.level_slots = slots;
    let lv = if slots > 0 { 4 * slots + 3 } else { 0 };
    bytes.resize(
        (PARAM_STRIDE * u64::from(steps + 1 + extra + lv)) as usize,
        0,
    );
    // The owners' state by vehicle only where its dispatches and regions are (the
    // groups' dispatches' copies carry the flags that hold this frame).
    let flags = fleet_flags_for(planner, sw, vv, slots);
    // (The kept candidates' tracking in the members' rest: the steps' copies, which
    // the scans and the first plan read, say so too.)
    if flags & PERF_KEEP_TRACK_REST != 0 {
        let stride = PARAM_STRIDE as usize;
        let at = 4 * W_PERF_FLAGS;
        for k in 0..=steps as usize {
            let w = u32::from_le_bytes(
                bytes[stride * k + at..stride * k + at + 4]
                    .try_into()
                    .unwrap(),
            );
            bytes[stride * k + at..stride * k + at + 4]
                .copy_from_slice(&(w | PERF_KEEP_TRACK_REST).to_le_bytes());
        }
    }
    let mut put = |k: u32, word: u32| {
        let mut w = planner.words;
        w[W_PERF_FLAGS] = flags;
        w[11] = word;
        let at = (PARAM_STRIDE * u64::from(k)) as usize;
        bytes[at..at + 4 * w.len()].copy_from_slice(bytemuck::cast_slice(&w));
    };
    put(steps + 1, SPLIT_BEGIN);
    for s in 0..steps {
        if sw.group_split_tests || rest {
            put(steps + 2 + s, s | SPLIT_LEVELS);
        }
        if sw.group_split_tests {
            put(2 * steps + 2 + s, s | SPLIT_TESTS);
        }
    }
    if slots > 0 {
        let base = 3 * steps + 2;
        for l in 1..=slots {
            for phase in 0..4 {
                put(base + 4 * (l - 1) + phase, SPLIT_LV | phase << 8 | l);
            }
        }
        put(base + 4 * slots, SPLIT_LV | LV_SNAP << 8);
        put(base + 4 * slots + 1, SPLIT_LV | LV_PLAN << 8 | slots);
        put(base + 4 * slots + 2, SPLIT_LV | LV_END << 8 | slots);
    }
    super::super::continuous::copies(planner, sw, kind, steps, &mut bytes);
    kind.rest_plan = rest_plan_on(planner, sw, kind, vv, rest, flags, steps, &bytes);
    bytes
}

/// Whether this frame's members' rest dispatches run the fleet plan's first part beside them
/// ([`super::super::PERF2_REST_PLAN`], explicit_beams_rest_plan.slang): the switch, the tracking
/// in the rest with the scans fused into the plan, at most `VV_MAX_GROUP` (64) vehicles (the
/// kernel's gate reads the groups' records), no aero (the slide nodes), not the wide frame, the
/// module compiled, and each step's rest copy (steps + 2 + s) the plan's copy s but for the step
/// word (the kernel plans from the rest's copy with its step).
#[allow(clippy::too_many_arguments)]
fn rest_plan_on(planner: &FramePlanner, sw: &Switches, kind: &FrameKind, vv: bool, rest: bool, flags: u32, steps: u32, bytes: &[u8]) -> bool {
    let want = planner.perf_flags2() & super::super::PERF2_REST_PLAN != 0
        && vv
        && rest
        && sw.group_split_tests
        && sw.current
        && !sw.ablate
        && !sw.aero
        && !kind.vv_wide
        && sw.vehicles <= 64
        && flags & (PERF_KEEP_TRACK_REST | PERF_FLEET_FRONT) == PERF_KEEP_TRACK_REST | PERF_FLEET_FRONT
        && (sw.ready)(&format!("explicit_beams_split_restplan{}", if sw.lanes == 512 { "_wide" } else { "" }));
    let words = |k: u32| -> &[u8] {
        let at = (PARAM_STRIDE * u64::from(k)) as usize;
        &bytes[at..at + 4 * super::super::PARAM_WORDS]
    };
    want && (0..steps).all(|s| {
        let (a, b) = (words(s), words(steps + 2 + s));
        (0..super::super::PARAM_WORDS).all(|i| i == 11 || a[4 * i..4 * i + 4] == b[4 * i..4 * i + 4])
    })
}

/// A frame's split group ops with each step's rest and plan's first part as one dispatch where
/// [`FrameKind::rest_plan`] holds and the plan's dispatch is the next after the rest's in every
/// step (else unchanged): the rest's op becomes the fused module's (`Fleet` kernel 5, from the
/// rest's arguments), the plan's goes.
pub(super) fn rest_plan_ops(kind: &FrameKind, ops: Vec<GroupOp>) -> Vec<GroupOp> {
    let plan = |op: Option<&GroupOp>| matches!(op, Some(GroupOp::Fleet { kernel: 1, part: 1, from: 0, .. }));
    let rests: Vec<usize> = (0..ops.len()).filter(|&i| matches!(ops[i], GroupOp::SelfRest { .. })).collect();
    if !kind.rest_plan || rests.is_empty() || !rests.iter().all(|&i| plan(ops.get(i + 1))) {
        return ops;
    }
    let mut out = Vec::with_capacity(ops.len());
    for (i, op) in ops.iter().enumerate() {
        match *op {
            GroupOp::SelfRest { copy } => out.push(GroupOp::Fleet { copy, kernel: 5, args: SPLIT_MEMBER_ARGS, from: 0, part: 14 }),
            _ if i > 0 && rests.contains(&(i - 1)) => {}
            o => out.push(o),
        }
    }
    out
}
