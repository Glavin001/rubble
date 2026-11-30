// Pose export and the opt-in moved-pose readback, split out of lib.rs so that file stays
// within its build-time size allowance.

use super::PoseExports;

impl super::World {
    /// Enable or disable per-step `pose_pack` + `moved_buffer` readback.
    /// Hosts rendering directly from `WgpuSim::body_buffer()` can pass `false` to skip
    /// the `pose_pack` pass and `body_count * 32 B` staging copy each step.
    pub fn set_readback_poses(&mut self, on: bool) {
        self.readback_poses = on;
        self.sim
            .set_pose_output(on || self.kill_bounds.is_some());
    }

    /// The simulation underneath, for reads this API does not cover yet.
    /// Copy the latest step's render poses into host-owned GPU buffers on the same device:
    /// `current` gets that step's poses and `previous` the poses before it, at the given byte
    /// offsets, `bytes` long (32-byte [`engine_webgpu::PoseRecord`]s in Rubble's frame, indexed
    /// by [`World::body_pose_index`]). Renderers read them in place to draw and interpolate
    /// within the latest step, with no readback.
    ///
    /// The copies are submitted now. The result is a ticket: the host reads the buffers only
    /// once [`World::completed_pose_export`] reaches it, and must not reuse them for an export
    /// while its own GPU work still reads them (host buffers need not be hazard-tracked).
    /// Lossless: the step computes the same either way.
    pub fn export_poses(
        &mut self,
        current: &wgpu::Buffer,
        current_offset: u64,
        previous: &wgpu::Buffer,
        previous_offset: u64,
        bytes: u64,
    ) -> anyhow::Result<u64> {
        let have = self.sim.pose_buffer().size();
        anyhow::ensure!(
            bytes > 0 && bytes <= have,
            "export of {bytes} bytes: the pose buffer holds {have}"
        );
        anyhow::ensure!(
            bytes % 4 == 0 && current_offset % 4 == 0 && previous_offset % 4 == 0,
            "pose export offsets and size must be multiples of 4"
        );
        anyhow::ensure!(
            current_offset + bytes <= current.size() && previous_offset + bytes <= previous.size(),
            "pose export range past the end of a host buffer"
        );
        let mut enc = self
            .sim
            .device()
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("pose export"),
            });
        if self.pose_exports.is_none() {
            // From now on each step keeps the poses before it. Until the next step, previous =
            // current (nothing has moved since).
            let previous = self.sim.device().create_buffer(&wgpu::BufferDescriptor {
                label: Some("poses before the latest step"),
                size: have,
                usage: wgpu::BufferUsages::COPY_SRC | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            enc.copy_buffer_to_buffer(self.sim.pose_buffer(), 0, &previous, 0, have);
            self.pose_exports = Some(PoseExports {
                previous,
                completed: Default::default(),
                next_ticket: 1,
            });
        }
        let exports = self.pose_exports.as_mut().expect("set above");
        enc.copy_buffer_to_buffer(self.sim.pose_buffer(), 0, current, current_offset, bytes);
        enc.copy_buffer_to_buffer(&exports.previous, 0, previous, previous_offset, bytes);
        let ticket = exports.next_ticket;
        exports.next_ticket += 1;
        let queue = self.sim.queue();
        queue.submit([enc.finish()]);
        let completed = exports.completed.clone();
        queue.on_submitted_work_done(move || {
            completed.fetch_max(ticket, std::sync::atomic::Ordering::AcqRel);
        });
        Ok(ticket)
    }

}
