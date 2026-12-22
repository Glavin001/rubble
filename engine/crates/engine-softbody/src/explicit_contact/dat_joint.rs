//! Pairs, walls and road solved together in a step (strict contact's laws).
//!
//! The moving pairs and the fixed walls are solved in turn. If each turn keeps what the last one
//! gave and only adds to it, a push between two panels stays after the wall's reaction has moved
//! them apart. Contact then pushes surfaces that are parting, which adds energy (32 J in one step,
//! the legacy sedan into a quarter wall at 108 km/h). So each turn starts from the motion without
//! contact plus the other's latest reaction, and solves its own afresh. When neither changes, the
//! two hold at once: no surface closes past its gap, and none that parts is pushed.

use super::super::super::ccd::CcdStats;
use super::super::super::ccd_vel::shadow;
use super::super::walls::Walls;
use super::DatStats;
use glam::Vec3;

/// The walls' reaction is settled when it changes no node's velocity by more (m/s), nor its end
/// by more than positions' rounding a few metres from the origin (m).
const SETTLED: (f32, f32) = (1e-5, 1e-6);

type State = Vec<Vec<Vec3>>;

pub(super) struct Joint {
    /// The step without contact: its end positions and velocities.
    free: (State, State),
    /// The walls' part of the present state.
    wall: (State, State),
    /// The step's counters before any contact.
    start: DatStats,
}

fn add(to: &mut [Vec<Vec3>], d: &[Vec<Vec3>], sign: f32) {
    for (a, d) in to.iter_mut().flatten().zip(d.iter().flatten()).filter(|(_, d)| **d != Vec3::ZERO) {
        *a += sign * *d;
    }
}

fn less(a: &[Vec<Vec3>], b: &[Vec<Vec3>]) -> State {
    a.iter().zip(b).map(|(a, b)| a.iter().zip(b).map(|(a, b)| *a - *b).collect()).collect()
}

fn far(a: &[Vec<Vec3>], b: &[Vec<Vec3>]) -> f32 {
    a.iter().flatten().zip(b.iter().flatten()).map(|(a, b)| (*a - *b).length()).fold(0., f32::max)
}

impl Joint {
    pub(super) fn new(x1: &State, vs: &State, st: &DatStats) -> Self {
        let zero: State = vs.iter().map(|v| vec![Vec3::ZERO; v.len()]).collect();
        Self { free: (x1.clone(), vs.clone()), wall: (zero.clone(), zero), start: *st }
    }

    /// The walls' reaction to the pairs' impulses, in place of their last one. Whether it changed
    /// the state the pairs were solved in.
    pub(super) fn react(&mut self, walls: &Walls, x0: &[Vec<Vec3>], x1: &mut State, vs: &mut State, st: &mut DatStats) -> bool {
        let last = (x1.clone(), vs.clone());
        add(x1, &self.wall.0, -1.);
        add(vs, &self.wall.1, -1.);
        let pairs = (x1.clone(), vs.clone());
        walls.pushed.borrow_mut().clear();
        (st.wall_ke, st.wall_impulse) = (self.start.wall_ke, self.start.wall_impulse);
        (st.road_ke, st.road_impulse) = (self.start.road_ke, self.start.road_impulse);
        walls.constrain(x0, x1, vs, st);
        self.wall = (less(x1, &pairs.0), less(vs, &pairs.1));
        far(vs, &last.1) > SETTLED.0 || far(x1, &last.0) > SETTLED.1
    }

    /// The state the pairs are solved from: no contact but the walls' latest reaction.
    pub(super) fn restart(&self, x1: &mut State, vs: &mut State, st: &mut CcdStats) {
        x1.clone_from(&self.free.0);
        vs.clone_from(&self.free.1);
        add(x1, &self.wall.0, 1.);
        add(vs, &self.wall.1, 1.);
        // The impulses solved so far are dropped, and what was counted for them.
        let s = &self.start.ccd;
        (st.work_zones, st.unresolved) = (s.work_zones, s.unresolved);
        (st.largest_loss, st.largest_row_gain) = (s.largest_loss, s.largest_row_gain);
        (st.fixed_row_impulse, st.row_rounding, st.row_rounding_bound) = (s.fixed_row_impulse, s.row_rounding, s.row_rounding_bound);
    }

    /// The energy counters of the step's final state.
    pub(super) fn count(&self, vs: &[Vec<Vec3>], vpre: &[Vec<Vec3>], m: &[Vec<f32>], st: &mut CcdStats) {
        let ke = |v: &[Vec<Vec3>]| -> f64 { v.iter().flatten().zip(m.iter().flatten()).map(|(v, &m)| 0.5 * f64::from(m) * f64::from(v.length_squared())).sum() };
        st.ke = self.start.ccd.ke + ke(vs) - ke(&self.free.1);
        let work = |v: &[Vec<Vec3>]| shadow(v, vpre, m, &self.free.1);
        st.work_rows = self.start.ccd.work_rows + work(vs) - work(&self.free.1) - (st.work_zones - self.start.ccd.work_zones);
    }
}

#[cfg(test)]
mod tests {
    use crate::desc::{SoftNode, SoftTriangle, SoftVehicleDesc};
    use crate::explicit_beams::{ExplicitBeams, StaticBox};
    use crate::explicit_contact::{Dat, ExplicitBeamsWorld, STEP};
    use glam::Vec3;

    /// One step of a 1 kg node at `vel`, touching a wall whose face is +x and just over a very
    /// heavy resting panel whose face is (1, 1, 0)/√2, without restitution: the node's velocity
    /// and the wall's reaction (N s). The panel meets no wall.
    fn step(vel: Vec3, wall: bool) -> (Vec3, Vec3) {
        const HEAVY: f32 = 1e6;
        let node = |position, mass| SoftNode { position, mass, collision: true, contacter: true, ..Default::default() };
        let n = Vec3::new(1., 1., 0.).normalize();
        let (t, z) = (Vec3::new(1., -1., 0.).normalize(), Vec3::Z);
        // (At the contact gap, 0.5 mm, so that the pair may close no further.)
        let at = -0.0005 * n;
        let panel = SoftVehicleDesc {
            nodes: [at + t, at - 0.5 * t + 0.9 * z, at - 0.5 * t - 0.9 * z].map(|p| node(p.to_array(), HEAVY)).to_vec(),
            triangles: vec![SoftTriangle { nodes: [0, 1, 2], ..Default::default() }],
            ..Default::default()
        };
        let point = SoftVehicleDesc { nodes: vec![node([0.; 3], 1.)], ..Default::default() };
        let up = 10. * Vec3::Y;
        let mut a = ExplicitBeams::new(&point, up, vel, Default::default());
        if wall {
            a.boxes.push(StaticBox::centered(up - 5. * Vec3::X, Vec3::splat(5.)));
        }
        let mut cars = vec![a, ExplicitBeams::new(&panel, up, Vec3::ZERO, Default::default())];
        for v in &mut cars {
            v.surface_contact = true;
        }
        cars[0].static_guard = true;
        let mut w = ExplicitBeamsWorld::new(cars);
        let mut dat = Dat::new(0.08, 0.85);
        (dat.velocity, dat.require_deformable, dat.velocity_restitution) = (true, true, 0.);
        w.continuous = Some(dat);
        // The contact pass alone, after a drift without forces.
        let start = w.dat_start();
        for n in w.vehicles.iter_mut().flat_map(|v| &mut v.nodes) {
            n.pos += STEP * n.vel;
        }
        w.dat_truncate(start);
        let st = w.continuous.as_ref().unwrap().total;
        assert_eq!((st.ccd.unresolved, st.ccd.rigid_projections), (0, 0));
        (w.vehicles[0].nodes[0].vel, st.wall_impulse.as_vec3())
    }

    #[test]
    fn a_panel_does_not_push_what_the_wall_already_turned_away() {
        // A solve may stop 1% of the 0.5 mm gap short: 1 cm/s over the step.
        const SLACK: f32 = 1e-2;
        // (velocity in, a wall there, velocity out, the wall's impulse on the node)
        for (vel, wall, out, push) in [
            // The wall alone turns the node away from the panel, which must then do nothing.
            ([-10., 4., 0.], true, [0., 4., 0.], 10.),
            // Both must act. The panel stops it along its own normal and the wall does the rest.
            ([-10., -4., 0.], true, [0., 0., 0.], 6.),
            // The control: without the wall, the panel takes only the normal part, 6/√2.
            ([-10., 4., 0.], false, [-7., 7., 0.], 0.),
        ] {
            let (v, wall) = step(Vec3::from_array(vel), wall);
            assert!((v - Vec3::from_array(out)).length() < SLACK, "{vel:?}: left at {v}, not {out:?}");
            assert!((wall + push * Vec3::X).length() < SLACK, "{vel:?}: the wall took {wall}, not {push}");
        }
    }
}
