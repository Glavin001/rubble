//! Tests only (blocking): the coupling's plan and emit passes alone from the World's
//! current state, read back, so that two ways of one pass compare word for word. A
//! child of `explicit_vehicles` (it reads the coupling's own buffers).

use super::{ExplicitVehicles, Ingest};
use crate::World;
use engine_exec::explicit_plan::coupling::world as cw;

impl ExplicitVehicles {
    /// The plan alone (bounds, plan, share) for a window of `steps` from the current
    /// state, `serial` its lane-0 walk; returns the coupling's records and the share
    /// counts as words.
    fn replan_words(&mut self, sim: &mut engine_webgpu::WgpuSim, steps: u32, ingest: Ingest, serial: bool) -> Vec<u32> {
        self.serial_plan = serial;
        self.write_params(sim, steps, ingest.map_or(0, |i| i.3), None);
        self.serial_plan = false;
        let mut enc = sim.device().create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
        let group = self.bind(sim, ingest);
        self.replay(&group, &group).run(sim, &mut enc, &cw::plan_alone(&self.work_layout, false, "plan-alone"), &mut |_, _| {});
        sim.queue().submit([enc.finish()]);
        let l = self.layout;
        let mut out = engine_webgpu::explicit_coupling::read_words(
            sim.device(),
            sim.queue(),
            self.gpu.misc_buffer(),
            u64::from(l.misc_base) * 16,
            u64::from(l.misc_words()) * 16,
        );
        out.extend(engine_webgpu::explicit_coupling::read_words(sim.device(), sim.queue(), &self.work, 0, self.work_layout.cleared));
        out
    }

    /// The last window's impulse records as `cpl_emit` writes them (`serial`: its
    /// reference walk on one lane, every shape against those before it), sorted by key;
    /// the impulse list left as it was. `test`: over the plan's records as
    /// `cw::emit_test_records` gives them (seed, moved), put back after.
    fn emit_records(&mut self, sim: &mut engine_webgpu::WgpuSim, steps: u32, ingest: Ingest, serial: bool, test: Option<(u64, bool)>) -> Vec<[u32; 8]> {
        use engine_schema::{IMPULSE_BASE, IMPULSE_COUNT};
        let read = |sim: &engine_webgpu::WgpuSim, at: u32, words: u32| {
            engine_webgpu::explicit_coupling::read_words(sim.device(), sim.queue(), sim.scratch_buffer(), u64::from(at) * 4, u64::from(words) * 4)
        };
        let l = self.layout;
        let misc_at = u64::from(l.misc_base) * 16;
        let kept = test.map(|(seed, moved)| {
            let misc = self.gpu.misc_buffer();
            let words = engine_webgpu::explicit_coupling::read_words(sim.device(), sim.queue(), misc, misc_at, u64::from(l.misc_words()) * 16);
            let mut t = words.clone();
            for v in 0..l.vehicles {
                cw::emit_test_records(&l, &mut t, v, seed, moved);
            }
            sim.queue().write_buffer(misc, misc_at, bytemuck::cast_slice(&t));
            words
        });
        let count0 = read(sim, IMPULSE_COUNT, 1)[0];
        self.serial_plan = serial;
        self.write_params(sim, steps, ingest.map_or(0, |i| i.3), None);
        self.serial_plan = false;
        let group = self.bind(sim, ingest);
        let mut enc = sim.device().create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
        self.replay(&group, &group).run(sim, &mut enc, &cw::emit_alone(), &mut |_, _| {});
        sim.queue().submit([enc.finish()]);
        let count1 = read(sim, IMPULSE_COUNT, 1)[0].min(engine_schema::IMPULSE_CAP);
        let words = read(sim, IMPULSE_BASE + 8 * count0, 8 * count1.saturating_sub(count0).max(1));
        sim.queue().write_buffer(sim.scratch_buffer(), u64::from(IMPULSE_COUNT) * 4, bytemuck::bytes_of(&count0));
        let mut recs: Vec<[u32; 8]> = words.chunks_exact(8).take(count1.saturating_sub(count0) as usize).map(|c| c.try_into().unwrap()).collect();
        recs.sort_by_key(|r| (r[1], r[0]));
        if let Some(words) = kept {
            sim.queue().write_buffer(self.gpu.misc_buffer(), misc_at, bytemuck::cast_slice(&words));
        }
        recs
    }
}

impl World {
    /// Explicit steps a window of this World.
    fn explicit_window_steps(&self) -> u32 {
        (f64::from(self.sim.params().dt) / f64::from(engine_softbody::explicit_beams::STEP)).round() as u32
    }

    /// The coupling plan alone from the current state, its lane-parallel records or
    /// (`serial`) its lane-0 walk, as words: the records and the share counts. Two calls
    /// from one state compare the two.
    #[doc(hidden)]
    pub fn explicit_replan_words(&mut self, serial: bool) -> Vec<u32> {
        let steps = self.explicit_window_steps();
        let Some(mut x) = self.explicit.take() else {
            return Vec::new();
        };
        let out = x.replan_words(&mut self.sim, steps, self.fracture.vehicle_ingest().ok().flatten(), serial);
        self.explicit = Some(x);
        out
    }

    /// The last window's impulse records from `cpl_emit` (a lane a proxy body, or
    /// `serial` its reference walk on one lane), sorted by key, the World's impulse list
    /// left as it was. `test`: over the plan's records with test impulses (seed, moved;
    /// `engine_exec`'s `coupling::world::emit_test_records`), the records put back after.
    #[doc(hidden)]
    pub fn explicit_emit_records(&mut self, serial: bool, test: Option<(u64, bool)>) -> Vec<[u32; 8]> {
        let steps = self.explicit_window_steps();
        let Some(mut x) = self.explicit.take() else {
            return Vec::new();
        };
        let out = x.emit_records(&mut self.sim, steps, self.fracture.vehicle_ingest().ok().flatten(), serial, test);
        self.explicit = Some(x);
        out
    }
}
