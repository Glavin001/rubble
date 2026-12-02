//! The surface pass's launches on the fast schedules (a part of `schedule.rs`): which
//! pipelines a step launches ([`surf_launches`]: the vehicle cull's prep in place of the
//! first) and a wide frame's surface dispatches as those pipelines.

use super::{Cmd, Fine, FramePlanner, GroupOp, Kernel, Launch, Op, Switches};
use crate::explicit_plan::SURF_PREP_CULL;
#[allow(unused_imports)]
use crate::explicit_plan::{surf_pass, SURF_FAST_PASSES};

/// A step's surface launches on the fast schedules by number ([`surf_pass`]): the eleven
/// of [`SURF_FAST_PASSES`], the prep with the vehicle cull in place of the first with
/// [`FramePlanner::set_surface_cull`] once its module is compiled (a browser compiles
/// it asynchronously).
pub fn surf_launches(planner: &FramePlanner, sw: &Switches) -> [u8; 11] {
    let mut out = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10];
    if planner.surface_cull() && (sw.ready)(SURF_PREP_CULL.0) {
        out[0] = 11;
    }
    out
}

/// A wide frame's surface pass (the planner's [`Kernel::Surf`] dispatches, a workgroup a
/// vehicle each) as the fast schedules' pipelines, sized on the GPU: in place of the
/// step's first, every one of `passes` ([`surf_launches`]); the others dropped. Whether
/// `cmd` was one of them.
pub(super) fn wide_surf_launches(cmd: &Cmd, unit: u32, passes: [u8; 11], launches: &mut Vec<Launch>) -> bool {
    let Cmd::Dispatch { kernel: Kernel::Surf(i), groups, param_copy } = *cmd else { return false };
    if i == 0 {
        for pass in passes {
            let op = Op::Group(GroupOp::Surf { copy: param_copy, pass, groups });
            // (Fine::Split: each timed apart under the hosts' split dispatch timing; the
            // unit is labelled by its first launch otherwise.)
            launches.push(Launch { op, unit, fine: Fine::Split, unit_label: None });
        }
    }
    true
}
