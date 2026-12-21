//! Node work in the opt-in CPU energy ledger. No changes to solver state.
use super::{dat, EnergyLedger, ExplicitBeams, ExplicitBeamsWorld, GRAVITY, NODE_IMMOVABLE, STEP};
use glam::Vec3;

pub(super) struct NodeWork {
    initial: Vec3,
    pub(super) force: Vec3,
    continuous: Vec3,
}

impl NodeWork {
    pub(super) fn snapshot(v: &ExplicitBeams) -> Vec<Self> {
        v.nodes
            .iter()
            .enumerate()
            .map(|(i, n)| Self {
                initial: n.vel,
                force: v.force_now(i),
                continuous: Vec3::ZERO,
            })
            .collect()
    }
}

impl ExplicitBeamsWorld {
    /// Bracket just the continuous response, after the ordinary pair work
    /// guard. Reuse one vector in each ledger record for the incoming velocity
    /// and then the correction. No need for DatStart's optional force history.
    pub(super) fn dat_truncate_accounted(
        &mut self,
        start: Option<dat::DatStart>,
        rows: &mut [Vec<NodeWork>],
    ) {
        let Some(start) = start else {
            self.dat_truncate_measured(None);
            return;
        };
        for (v, car) in self.vehicles.iter().zip(rows.iter_mut()) {
            for (n, row) in v.nodes.iter().zip(car) {
                row.continuous = n.vel;
            }
        }
        self.dat_truncate_measured(Some(start));
        for (v, car) in self.vehicles.iter().zip(rows) {
            for (n, row) in v.nodes.iter().zip(car) {
                row.continuous = n.vel - row.continuous;
            }
        }
    }
}

impl EnergyLedger {
    pub(super) fn account(&mut self, k: usize, v: &ExplicitBeams, before: &[NodeWork]) {
        self.continuous_by_vehicle.resize(self.prev.len(), 0.);
        let prev = &self.prev[k].trace.parts;
        let vc = &self.vc[k];
        for (i, (n, row)) in v.nodes.iter().zip(before).enumerate() {
            if n.has(NODE_IMMOVABLE) || i >= prev[0].len() {
                continue;
            }
            // The work over the step at its mean velocity, (v + v')/2·h: the
            // kinetic energy's change exactly (the position step v'·h would add
            // ½m|v' − v|², large for the stiff modes of a crash).
            let v0 = row.initial;
            let dx = ((n.vel + v0) * (0.5 * STEP)).as_dvec3();
            let w = |f: Vec3| f.as_dvec3().dot(dx);
            let g = Vec3::new(0.0, n.mass * GRAVITY, 0.0);
            let dv = n.vel - v0;
            let f_tot = dv * (n.mass / STEP);
            let residual = f_tot - row.force;
            // Project the continuous impulse onto the same whole-step
            // mean velocity. Subtract in f64 so splitting the existing
            // residual preserves the old work sum to rounding.
            let mean = (v0 + n.vel).as_dvec3() * 0.5;
            let cc = row.continuous.as_dvec3() * f64::from(n.mass) * mean;
            self.w_gravity += w(g);
            self.w_air += w(prev[0][i] - g);
            self.w_beams += w(prev[1][i]);
            self.w_self_contact += w(prev[2][i]);
            self.w_slides += w(prev[3][i]);
            self.w_contact_normal += w(vc[0][i]);
            self.w_contact_friction += w(vc[1][i]);
            self.w_continuous += cc.x + cc.y + cc.z;
            self.continuous_by_vehicle[k] += cc.x + cc.y + cc.z;
            self.w_ground_vertical += w(Vec3::new(0.0, residual.y, 0.0)) - cc.y;
            self.w_ground_horizontal += w(Vec3::new(residual.x, 0.0, residual.z)) - (cc.x + cc.z);
            let held = (prev[0][i] + prev[1][i] + prev[3][i]).as_dvec3();
            if let Some(&d) = v.shift_applied.get(i) {
                self.w_contact_shift -= held.dot(d.as_dvec3());
            }
            if let Some(&y) = v.ground_lift.get(i) {
                self.w_ground_shift -= held.y * f64::from(y);
            }
        }
        if let Some(t) = v.trace.as_ref() {
            self.prev[k].trace = (**t).clone();
        }
    }
}
