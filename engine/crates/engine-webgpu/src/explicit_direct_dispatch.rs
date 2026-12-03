//! The split group path's launches whose workgroups the host knows, launched directly
//! (a part of `explicit_beams_gpu.rs`; [`ExplicitBeamsGpu::set_direct_dispatch`]).
//!
//! A browser validates each indirect launch with a pass of its own, empty or not: in Dawn
//! an empty indirect launch costs about 3.6 µs (2.1 µs the launch, 1.5 µs its validation)
//! and a direct launch of one workgroup 0.35 µs (perf-burn-down.md, "Direct dispatch").
//! Two kinds of launch have a size this host knows or can bound by one workgroup:
//! - every vehicle's step with self-collision split ([`GroupOp::SelfMember`]): the plan's
//!   count is the fleet's vehicles whenever vehicle sleep is off (explicit_beams_vv.slang
//!   vvArgs, word 28; only the awake list's pass rewrites it), so that many workgroups;
//! - the fleet-wide front's later plans (parts 5 and 7, [`FLEET_ONE_ARGS`]): one workgroup
//!   or none, none whenever the kept candidates are reused (most substeps). Launched as one
//!   workgroup with the first arguments bound, which returns at once where the count is
//!   none (explicit_beams_fleet_plan.slang `fleetPlanDirectIdle`).
//!
//! The same work in the same order, so the same results bit for bit
//! (`--ab-switch directdispatch`).

use super::{ExplicitBeamsGpu, GroupSplit};
use engine_exec::explicit_plan::schedule::{FLEET_ARGS_BYTES, FLEET_ONE_ARGS, SPLIT_ALL_ARGS};
use wgpu::util::DeviceExt;

/// The byte of the first arguments' mark: the word after the one-workgroup slot's three
/// (the kernel's FL_ARGS_ONE + 3), which no kernel writes. Set in this host's first
/// arguments; a spare's is 0, so a launch that binds the spare never returns early.
const FLEET_ONE_MARK: u64 = FLEET_ONE_ARGS + 12;

/// [`ExplicitBeamsGpu::set_direct_dispatch`]'s default: on unless `RUBBLE_DIRECT_DISPATCH=0`.
pub(super) fn default_on() -> bool {
    std::env::var("RUBBLE_DIRECT_DISPATCH").as_deref() != Ok("0")
}

/// The fleet-wide front's first arguments, zero but the mark ([`FLEET_ONE_MARK`]).
pub(super) fn fleet_first_args(device: &wgpu::Device) -> wgpu::Buffer {
    let mut bytes = vec![0u8; FLEET_ARGS_BYTES as usize];
    let at = FLEET_ONE_MARK as usize;
    bytes[at..at + 4].copy_from_slice(&1u32.to_le_bytes());
    device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("explicit-beams-fleet-args"),
        contents: &bytes,
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::INDIRECT,
    })
}

impl ExplicitBeamsGpu {
    /// The split group path's launches whose workgroups this host knows launched directly
    /// (on, the default; `RUBBLE_DIRECT_DISPATCH=0` off: every one indirect as the
    /// schedule sizes it), [the module](self). The same results bit for bit.
    pub fn set_direct_dispatch(&mut self, on: bool) {
        self.direct_dispatch = on;
    }

    pub fn direct_dispatch(&self) -> bool {
        self.direct_dispatch
    }

    /// [`GroupOp::SelfMember`]'s launch, its pipeline and bind group set: directly over
    /// every vehicle without vehicle sleep, else from the plan's arguments (`args`).
    ///
    /// [`GroupOp::SelfMember`]: engine_exec::explicit_plan::schedule::GroupOp::SelfMember
    pub(super) fn dispatch_self_member(&self, pass: &mut wgpu::ComputePass, args: &wgpu::Buffer) {
        if self.direct_dispatch && !self.planner.sleep_on() {
            pass.dispatch_workgroups(self.planner.vehicles(), 1, 1);
        } else {
            pass.dispatch_workgroups_indirect(args, SPLIT_ALL_ARGS);
        }
    }

    /// A fleet-wide front launch (`kernel`, `from`, its arguments' byte `off`) with its
    /// pipeline set: the later plans' launched directly, one workgroup with both argument
    /// buffers bound at parameter offset `at` (true); any other, or with the switch off,
    /// left to the caller (false).
    pub(super) fn fleet_plan_direct(&self, pass: &mut wgpu::ComputePass, g: &GroupSplit, (kernel, from, off): (u8, u8, u64), at: &[u32]) -> bool {
        if !(self.direct_dispatch && kernel == 1 && from == 1 && off == FLEET_ONE_ARGS) {
            return false;
        }
        pass.set_bind_group(0, &g.bind_args, at);
        pass.dispatch_workgroups(1, 1, 1);
        true
    }
}
