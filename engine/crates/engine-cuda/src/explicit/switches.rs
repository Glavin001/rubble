//! The CUDA host's schedule switches for the wide passes and the self split, and each
//! frame's report of what it ran (a replay's `half on|off:` line).

use super::CudaExplicitBeams;
use engine_exec::explicit_plan::{continuous, schedule::Frame};

impl CudaExplicitBeams {
    pub fn set_self_split(&mut self, on: bool) {
        self.self_split = on;
    }
    pub fn set_wide_list(&mut self, on: bool) {
        self.wide_list = on;
    }
    pub fn set_wide_fused(&mut self, on: bool) {
        self.wide_fused = on;
    }
    /// The `wnl` / `wl` A/B (car-step-floor.md §8): the wide passes without (`list` false) or
    /// with the kept pair list, unfused, self split off (`on`), against a workgroup a vehicle
    /// (the frame kernel; off). The same results bit for bit with strict floats.
    pub fn set_wide_against_frame(&mut self, list: bool, on: bool) {
        self.set_self_split(false);
        self.set_wide_fused(false);
        self.set_wide_list(list);
        self.set_wide(on);
    }
    /// What `frame` ran, for a replay's report: its switches, kind and launch kinds.
    pub(super) fn note_frame(&mut self, frame: &Frame, steps: u32) {
        self.split_frames += u64::from(frame.kind.split());
        if self.planner.continuous.on {
            self.continuous_steps[0] += u64::from(steps);
            if continuous::on(&self.planner, &frame.kind) {
                self.continuous_steps[1] += u64::from(steps);
            }
        }
        let mut kinds: Vec<String> =
            frame.ops().map(|op| format!("{op:?}").split(['(', ' ', '{']).next().unwrap_or("").to_string()).collect();
        kinds.sort();
        kinds.dedup();
        self.last_frame = format!(
            "switches self_split {} wide_list {} wide_fused {} group_split {} wheels_bodies {}, perf {:#x}, kind {:?}, {} launches ({})",
            self.self_split,
            self.wide_list,
            self.wide_fused,
            self.group_split,
            self.wheels_bodies,
            self.planner.perf_flags(),
            frame.kind,
            frame.launches.len(),
            kinds.join(" ")
        );
    }
}
