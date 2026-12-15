//! Continuous contact on the GPU (`docs/continuous-contact-design.md`, "The GPU port"): the
//! host's switch. The split group path's members then run each step in two halves (the node
//! update, the rest) with the continuous passes between (`engine_exec::explicit_plan::continuous`).

use super::{frame_module, module_wgsl, plan, split_pipe, Contact, ExplicitBeamsGpu, GroupSplit, Kernel};

impl GroupSplit {
    /// The edges' module, or with velocity contact the response's own (`ccvel`), created at
    /// first use.
    pub(super) fn edges(&self, vel: bool) -> &wgpu::ComputePipeline {
        let (cell, which) = if vel { (&self.ccvel, "ccvel") } else { (&self.edges, "edges") };
        cell.get_or_init(|| split_pipe(&self.device, &self.pipeline_layout, self.kind, self.bit_exact, which, plan::SPLIT_EDGE_ENTRY))
    }
}

impl ExplicitBeamsGpu {
    /// The same per-frame choice that emits the contact passes in member_ops.
    /// Scheduling a dispatch does not mean any pair actually needed an impulse.
    pub(super) fn note_continuous_steps(&mut self, steps: u32, kind: &plan::schedule::FrameKind) {
        if self.planner.continuous.on {
            self.continuous_steps[0] += u64::from(steps);
            if plan::continuous::on(&self.planner, kind) {
                self.continuous_steps[1] += u64::from(steps);
            }
        }
    }

    /// Current request and cumulative requested / scheduled substeps since reset.
    pub fn continuous_schedule(&self) -> (bool, [u64; 2]) {
        (self.planner.continuous.on, self.continuous_steps)
    }

    /// Begin a fresh measurement without changing the simulation.
    pub fn reset_continuous_schedule(&mut self) {
        self.continuous_steps = [0; 2];
    }

    pub(super) fn build_contact_pipes(&mut self) {
        let (aero, _, lanes) = self.module_kind;
        let (surface, coupled) = (self.layout.surface, self.layout.coupling.is_some());
        let big = self.contact.pipes.as_ref().is_some_and(|p| p.big.is_some());
        self.contact.pipes = Some(Contact::pipes(
            &self.device,
            (&self.contact.plan_layout, &self.contact.contact_layout),
            (
                module_wgsl(frame_module(Kernel::Contact, aero, lanes, surface, coupled)),
                module_wgsl(frame_module(Kernel::Solo, aero, lanes, surface, coupled)),
                module_wgsl(frame_module(Kernel::ContactBig, aero, lanes, surface, coupled)),
            ),
            big,
            self.bit_exact,
        ));
    }

    /// Continuous contact on or off (off, the default). It runs on the split group path
    /// ([`ExplicitBeamsGpu::set_group_split`]); without it, frames are as before. Refused for
    /// a fleet with a vehicle whose own surfaces are closer than the own clearance at spawn
    /// (no pair is left out).
    pub fn set_continuous(&mut self, on: bool) -> Result<(), String> {
        if let (true, Some(e)) = (on, &self.layout.cc_refused) {
            return Err(e.clone());
        }
        if on && self.retired_bits.iter().any(|&bits| bits != 0) {
            return Err("restart before enabling continuous contact after debris retirement".into());
        }
        if on && crate::pipeline_gated() {
            let (aero, _, lanes) = self.module_kind;
            let ready = |m| crate::pipeline_ready(super::split_module(m, aero, lanes));
            if !["edges", "member", "tests", "group"].into_iter().all(ready) {
                return Err("rebuild with continuous contact enabled to compile the required pipelines".into());
            }
        }
        self.planner.set_continuous(on)?;
        if on && self.contact.pipes.is_none() {
            self.build_contact_pipes();
        }
        self.write_cc_mode();
        Ok(())
    }

    /// Velocity contact as continuous contact's response (off: the position response; the
    /// CPU's `Dat::velocity`). Its first GPU port has no warm starts and no relisting (the CPU's
    /// `Dat::warm_starts` and `Dat::relist` off), and no rigid spheres as bodies.
    ///
    /// Refused while its module is not built (`engine_kernel_manifest`'s `SPLIT_WHICH`: the
    /// fan-out ratchet, an owner's decision).
    pub fn set_continuous_velocity(&mut self, on: bool) -> Result<(), String> {
        if on && !engine_exec::explicit_plan::SPLIT_WHICH.contains(&"ccvel") {
            return Err("velocity contact's GPU module (ccvel) is not built".into());
        }
        self.planner.continuous.velocity = on;
        self.write_cc_mode();
        Ok(())
    }

    /// The response's mode into the tables' statics ([`engine_exec::explicit_plan::continuous::cc_mode_words`]).
    pub(crate) fn write_cc_mode(&self) {
        for (rec, w) in engine_exec::explicit_plan::continuous::cc_mode_words(&self.planner, &self.layout) {
            self.queue.write_buffer(&self.bufs[1], rec as u64 * 16 + 4, bytemuck::cast_slice(&w));
        }
    }

    /// Continuous contact's counts after the last frame (None without its tables): each
    /// vehicle's listed pairs at its last pass, then the counters (overflow, impacts, zones,
    /// unresolved, zones past 1 rad, nodes past the listing's reach, velocity contact's rounds
    /// and its APGD iterations).
    pub fn continuous_counts(&self) -> Option<(Vec<u32>, [i32; 8])> {
        let at = self.layout.words[engine_exec::explicit_plan::continuous::W_CC + 1] as usize;
        if self.layout.words[engine_exec::explicit_plan::continuous::W_CC] == 0 {
            return None;
        }
        let acc: Vec<i32> = bytemuck::cast_slice(&self.read(&self.acc)).to_vec();
        let nv = self.layout.spans.len();
        let w = engine_exec::explicit_plan::continuous::CC_VEH_WORDS;
        let pairs = (0..nv).map(|v| acc[at + w * v] as u32).collect();
        let mut c = [0; 8];
        c.copy_from_slice(&acc[at + w * nv..at + w * nv + 8]);
        Some((pairs, c))
    }

    /// Every listed pair's four global node keys after the last frame (a diagnostic; empty
    /// without the tables).
    pub fn continuous_pair_keys(&self) -> Vec<[u32; 4]> {
        use engine_exec::explicit_plan::continuous::{CC_PAIR_WORDS, CC_VEH_WORDS, W_CC};
        let (base, at) = (self.layout.words[W_CC] as usize, self.layout.words[W_CC + 1] as usize);
        if base == 0 {
            return Vec::new();
        }
        let acc: Vec<i32> = bytemuck::cast_slice(&self.read(&self.acc)).to_vec();
        let next: Vec<u32> = bytemuck::cast_slice(&self.read(&self.bufs[8])).to_vec();
        let statics: Vec<[u32; 4]> = bytemuck::cast_slice(&self.read(&self.bufs[1])).to_vec();
        let mut out = Vec::new();
        for v in 0..self.layout.spans.len() {
            let rec = statics[base + 2 + 3 * v];
            let n = (acc[at + CC_VEH_WORDS * v] as u32).min(rec[3]) as usize;
            for p in 0..n {
                let w = rec[2] as usize + CC_PAIR_WORDS * p;
                out.push([next[w], next[w + 1], next[w + 2], next[w + 3]]);
            }
        }
        out
    }
}
