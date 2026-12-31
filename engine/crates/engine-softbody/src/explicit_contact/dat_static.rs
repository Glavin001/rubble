//! The guarded node pass runs before the moving contact constraints. A
//! contact impulse can give an outside node a new path into the wall. Test
//! that proposal against the original start, before DAT commits anything.
//! The stationary wall receives the opposite impulse. Moving contacts must
//! see the resulting path again, even when the pair count did not change.

#[path = "dat_ground.rs"]
mod ground;
#[path = "dat_wall_edges.rs"]
pub(super) mod edges;
use super::{DatStats, STEP};
use crate::explicit_beams::{ExplicitBeams, StaticBox, StaticShape, NODE_IMMOVABLE, NODE_NO_GROUND};
use crate::explicit_guard::{guard_with, Solids};
use glam::Vec3;

pub(super) struct Walls<'a> {
    pub(super) ground: bool,
    pub(super) vehicles: &'a [ExplicitBeams],
    pub(super) offsets: &'a [Vec<Vec3>],
    /// What the vehicles' proxy shapes were pushed with: vehicle, shape, impulse, point.
    pub(super) pushed: std::cell::RefCell<Vec<(usize, usize, Vec3, Vec3)>>,
    /// The velocities before this step's kick, where a node on its way out may return.
    pre: &'a [Vec<Vec3>],
}

impl<'a> Walls<'a> {
    pub(super) fn new(vehicles: &'a [ExplicitBeams], offsets: &'a [Vec<Vec3>], ground: bool) -> Self {
        Self { ground, vehicles, offsets, pushed: Default::default(), pre: &[] }
    }

    /// Under strict contact's laws a node that was leaving a wall and is kicked back at it returns
    /// as fast as it left (`pre`), to where it was a step ago. Stopped dead where it is, it would
    /// gain half the wall's impulse times the speed it left at.
    pub(super) fn returning(self, pre: &'a [Vec<Vec3>]) -> Self {
        Self { pre, ..self }
    }

    /// How much of the guard's change `dv` of node `i` is left once it may return.
    fn share(&self, solids: &Solids, (v, i): (usize, usize), start: Vec3, next: Vec3, dv: Vec3, shift: Vec3) -> f32 {
        let closing = dv.length();
        let left = self.pre.get(v).map_or(0., |pre| pre[i].dot(dv) / closing).min(closing);
        let share = 1. - left / closing;
        let back = next - dv * (1. - share);
        if left > 0. && solids.entry(start, start + STEP * back + shift).is_none() { share } else { 1. }
    }

    /// What vehicle `v`'s nodes may not enter (`bounds`: its shapes').
    fn solids<'b>(v: &'b ExplicitBeams, bounds: &'b [StaticBox]) -> Option<Solids<'b>> {
        let s = Solids { boxes: &v.boxes, shapes: &v.shapes, bounds, rigid: v.rigid.as_deref() };
        (v.static_guard && v.surface_contact && !s.is_empty()).then_some(s)
    }

    /// The reactions given to the vehicles' proxies, once the response is settled (their
    /// `end_step`, in the step's second part, integrates them).
    pub(super) fn react(vehicles: &mut [ExplicitBeams], pushed: Vec<(usize, usize, Vec3, Vec3)>) {
        for (v, k, j, at) in pushed {
            if let Some(r) = vehicles[v].rigid.as_mut() {
                r.add_surface_reaction(k, j / STEP, at);
            }
        }
    }

    pub(super) fn plane(&self, v: usize, i: usize) -> Option<f32> {
        let car = self.vehicles.get(v)?;
        let n = &car.nodes[i];
        if n.has(NODE_IMMOVABLE | NODE_NO_GROUND | crate::explicit_beams::NODE_TREAD)
            || car.is_retired(i)
        {
            return None;
        }
        Some(car.ground + self.offsets[v][i].y)
    }
    pub(super) fn active(&self) -> bool {
        self.ground
            || self.vehicles.iter().any(|v| Self::solids(v, &[]).is_some())
    }

    /// Project the proposed velocity and any closing part of its integration
    /// residual together. Never infer a side for a node already inside.
    pub(super) fn constrain(
        &self,
        x0: &[Vec<Vec3>],
        x1: &mut [Vec<Vec3>],
        vel: &mut [Vec<Vec3>],
        st: &mut DatStats,
    ) -> bool {
        let mut changed = false;
        for (v, vehicle) in self.vehicles.iter().enumerate() {
            if self.ground {
                changed |= ground::constrain_from(
                    self.pre.get(v).map_or(&[], |pre| &pre[..]),
                    vehicle,
                    &self.offsets[v],
                    &x0[v],
                    &mut x1[v],
                    &mut vel[v],
                    st,
                );
            }
            let bounds: Vec<StaticBox> = vehicle.shapes.iter().map(StaticShape::bounds).collect();
            let Some(solids) = Self::solids(vehicle, &bounds) else {
                continue;
            };
            for (i, node) in vehicle.nodes.iter().enumerate() {
                if node.has(NODE_NO_GROUND | NODE_IMMOVABLE) || vehicle.is_retired(i) {
                    continue;
                }
                // Paint offsets are frozen for the full step. Use the node
                // centre for the same wall constraint as the node pass.
                let start = x0[v][i] - self.offsets[v][i];
                let end = x1[v][i] - self.offsets[v][i];
                let old = vel[v][i];
                let residual = end - (start + old * STEP);
                let mut faces = Vec::new();
                let (stopped, remaining) = guard_with(&solids, start, old, residual, STEP, |k, dv| faces.push((k, dv)));
                if stopped == old && remaining == residual {
                    continue;
                }
                let share = self.share(&solids, (v, i), start, stopped, stopped - old, remaining);
                let next = if share < 1. { old + (stopped - old) * share } else { stopped };
                self.pushed.borrow_mut().extend(faces.into_iter().map(|(k, dv)| (v, k, -dv * share * node.mass, start)));
                let dv = next - old;
                vel[v][i] = next;
                // Re-form only constrained axes from the *start*. Adding
                // h·dv to the proposal alone leaves a few microns of inward
                // drift from the solver's position/velocity arithmetic, enough
                // to start the next step on the wrong side of the face.
                for axis in 0..3 {
                    if next[axis] != old[axis] || remaining[axis] != residual[axis] {
                        x1[v][i][axis] = x0[v][i][axis] + STEP * next[axis] + remaining[axis];
                    }
                }
                let impulse = dv.as_dvec3() * f64::from(node.mass);
                let work = 0.5 * impulse.dot(next.as_dvec3() + old.as_dvec3());
                st.ccd.ke += work;
                st.wall_ke += work;
                st.wall_impulse -= impulse;
                changed = true;
            }
        }
        changed
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::explicit_beams::Node;

    fn fixture() -> ExplicitBeams {
        let mut v = ExplicitBeams::empty(Default::default());
        v.static_guard = true;
        v.surface_contact = true;
        v.nodes.push(Node {
            pos: Vec3::ZERO,
            vel: Vec3::ZERO,
            force: Vec3::ZERO,
            mass: 2.0,
            friction: 0.0,
            flags: 0,
        });
        v.boxes.push(StaticBox::centered(Vec3::Z, Vec3::ONE));
        v
    }

    #[test]
    fn impact_can_press_a_second_sheet_into_a_static_box_in_one_step() {
        use crate::desc::{SoftNode, SoftTriangle, SoftVehicleDesc};
        use crate::explicit_contact::{Dat, ExplicitBeamsWorld};
        // The small triangle's free path stops short of the wall at z=0.
        // Its impulse on the stationary sheet can press that sheet through.
        let sheet = |z: f32, size: f32, mass: f32, speed: f32, guard: bool| {
            let d = SoftVehicleDesc {
                nodes: [[-size, -size, z], [size, -size, z], [0.0, size, z]]
                    .into_iter()
                    .map(|position| SoftNode {
                        position,
                        mass,
                        collision: true,
                        contacter: true,
                        ..Default::default()
                    })
                    .collect(),
                triangles: vec![SoftTriangle {
                    nodes: [0, 1, 2],
                    ..Default::default()
                }],
                ..Default::default()
            };
            let mut vehicle = ExplicitBeams::new(&d, Vec3::Y, Vec3::Z * speed, Default::default());
            vehicle
                .boxes
                .push(StaticBox::centered(Vec3::Y + Vec3::Z, Vec3::ONE));
            vehicle.static_guard = guard;
            vehicle.surface_contact = true;
            vehicle
        };
        let impact = |guard, relist, velocity, iters| {
            let mut w = ExplicitBeamsWorld::new(vec![
                sheet(-0.0051, 0.1, 3.0, 10.0, guard),
                sheet(-0.001, 0.3, 1.0, 0.0, guard),
            ]);
            let mut dat = Dat::new(0.08, 0.85);
            dat.velocity_laws = false;
            dat.velocity = velocity;
            dat.iters = iters;
            dat.restitution = 0.0;
            dat.relist = relist;
            dat.velocity_restitution = 0.0;
            w.continuous = Some(dat);
            let start = w.dat_start();
            for n in &mut w.vehicles[0].nodes {
                n.pos += STEP * n.vel;
            }
            w.dat_truncate(start);
            let max_z = w.vehicles[1]
                .positions()
                .into_iter()
                .map(|p| p.z)
                .fold(f32::NEG_INFINITY, f32::max);
            let momentum = w
                .vehicles
                .iter()
                .flat_map(|v| &v.nodes)
                .map(|n| f64::from(n.mass * n.vel.z))
                .sum::<f64>();
            let stats = w.continuous.unwrap().total;
            (max_z, momentum, stats)
        };
        // A secondary impact can be introduced either by speculative
        // velocities, by CCD alone, or by the velocity-only response.
        for (velocity, iters) in [(true, 0), (false, 0), (false, 8)] {
            let (free, _, _) = impact(false, true, velocity, iters);
            let (held, p, st) = impact(true, true, velocity, iters);
            assert!(
                free > 0.0,
                "control must exercise the secondary contact: {free}"
            );
            assert!(held <= 0.0, "wall crossing {held} ({velocity}, {iters})");
            assert!(st.wall_ke < 0.0 && st.ccd.ke <= st.wall_ke);
            assert_eq!(st.ccd.unresolved, 0);
            assert_eq!(st.wall_limit, 0);
            assert!(
                (p + st.wall_impulse.z - 90.0).abs() < 1e-4,
                "wall reaction changed momentum"
            );
            let (_, _, unchecked) = impact(true, false, velocity, iters);
            assert_eq!(unchecked.wall_limit, 1);
            assert!(unchecked.ccd.unresolved > 0);
        }
    }

    /// Reduced from the stock Kit's first wall contact at 56 km/h: a panel in the
    /// band in front of the wall with a second panel close behind it.
    #[test]
    fn a_wall_stops_a_stack_by_velocity_without_moving_it_back() {
        use crate::desc::{SoftNode, SoftTriangle, SoftVehicleDesc};
        use crate::explicit_contact::{Dat, ExplicitBeamsWorld};
        let speed = 5.0;
        let (front, rear) = (-0.012, -0.0146);
        let run = |strict: bool, mass: f32| {
            let sheet = |z: f32, size: f32, mass: f32| {
                let d = SoftVehicleDesc {
                    nodes: [[-size, -size, z], [size, -size, z], [0.0, size, z]]
                        .into_iter()
                        .map(|position| SoftNode {
                            position,
                            mass,
                            collision: true,
                            contacter: true,
                            ..Default::default()
                        })
                        .collect(),
                    triangles: vec![SoftTriangle { nodes: [0, 1, 2], ..Default::default() }],
                    ..Default::default()
                };
                let mut v = ExplicitBeams::new(&d, Vec3::Y, Vec3::Z * speed, Default::default());
                v.boxes.push(StaticBox::centered(Vec3::Y + Vec3::Z, Vec3::ONE));
                v.static_guard = true;
                v.surface_contact = true;
                v
            };
            let mut w = ExplicitBeamsWorld::new(vec![sheet(front, 0.3, 1.0), sheet(rear, 0.1, mass)]);
            let mut dat = Dat::new(0.08, 0.85);
            dat.velocity = true;
            dat.velocity_restitution = 0.0;
            dat.require_deformable = strict;
            dat.velocity_laws = strict;
            dat.measure_energy = true;
            w.continuous = Some(dat);
            let energy = |w: &ExplicitBeamsWorld| -> f64 {
                w.vehicles.iter().flat_map(|v| &v.nodes)
                    .map(|n| 0.5 * f64::from(n.mass) * f64::from(n.vel.z).powi(2)).sum()
            };
            let (mut shift, mut gap, mut depth, mut gain) = (0f32, f32::MAX, f32::MIN, 0f64);
            for _ in 0..60 {
                let before = energy(&w);
                w.step();
                gain = gain.max(energy(&w) - before);
                let z = [0, 1].map(|v: usize| w.vehicles[v].positions().into_iter().map(|p| p.z).collect::<Vec<_>>());
                let max = |z: &[f32]| z.iter().copied().fold(f32::MIN, f32::max);
                depth = depth.max(max(&z[0])).max(max(&z[1]));
                gap = gap.min(z[0].iter().copied().fold(f32::MAX, f32::min) - max(&z[1]));
                shift = w.vehicles.iter().flat_map(|v| &v.shift_applied).fold(shift, |m, d| m.max(d.length()));
            }
            let left = energy(&w);
            (shift, gap, depth, gain, left, w.continuous.unwrap().total)
        };
        for mass in [0.25, 1.0, 4.0] {
            let (shift, gap, depth, gain, left, st) = run(true, mass);
            assert_eq!(shift, 0.0, "strict wall moved a node by position");
            assert!(gap > 0.0 && depth <= 0.0, "gap {gap}, wall depth {depth}");
            assert!(gain < 1e-6, "energy gained {gain}");
            // A wall and inelastic sheets leave no motion toward the wall.
            assert!(left < 1e-3, "left {left}");
            assert_eq!((st.ccd.unresolved, st.ccd.rigid_projections, st.wall_limit), (0, 0, 0));
        }
        // The ordinary mode still takes the position step this test is about.
        assert!(run(false, 1.0).0 > 1e-4);
    }

    /// The World's fixed bodies are walls too, and take the reaction. A body under way
    /// and a loose one are left to contact.
    #[test]
    fn contact_cannot_press_a_node_into_a_fixed_world_body() {
        use crate::explicit_rigid::{ProxyGeom, ProxySet, ProxyShape, RigidProxy};
        use glam::Quat;
        let turn = Quat::from_rotation_y(0.5);
        let run = |geom: ProxyGeom, vel: Vec3, inv_mass: f32| {
            let mut v = fixture();
            v.boxes.clear();
            let pos = turn * Vec3::Z;
            let body = RigidProxy { body: 0, pos, rot: turn, vel, ang_vel: Vec3::ZERO, inv_mass, inv_inertia: Vec3::ZERO, share: 1.0, count: 0 };
            let mut set = ProxySet { bodies: vec![body], shapes: vec![ProxyShape::new(0, Vec3::ZERO, Quat::IDENTITY, geom, 0, None)], frozen: false };
            set.begin_window();
            set.begin_step(Vec3::ZERO, &v.nodes);
            v.rigid = Some(Box::new(set));
            let start = turn * Vec3::new(0.3, 0.0, -0.001);
            let velocity = turn * Vec3::new(3.0, 0.0, 5.0);
            let (mut end, mut vel) = ([vec![start + STEP * velocity]], [vec![velocity]]);
            let mut st = DatStats::default();
            let mut cars = [v];
            let offsets = [vec![Vec3::ZERO]];
            let walls = Walls::new(&cars, &offsets, false);
            let held = walls.active() && walls.constrain(&[vec![start]], &mut end, &mut vel, &mut st);
            let pushed = walls.pushed.take();
            Walls::react(&mut cars, pushed);
            cars[0].rigid.as_mut().unwrap().end_step();
            (held, turn.inverse() * end[0][0], turn.inverse() * vel[0][0], turn.inverse() * cars[0].rigid.as_ref().unwrap().shapes[0].impulse)
        };
        let planes = [Vec3::X, -Vec3::X, Vec3::Y, -Vec3::Y, Vec3::Z, -Vec3::Z].map(|n| (n, 1.0)).to_vec();
        let solid = || ProxyGeom::Box { half: Vec3::ONE };
        for geom in [solid(), ProxyGeom::Hull { planes, radius: 2.0 }] {
            let (held, end, vel, impulse) = run(geom, Vec3::ZERO, 0.0);
            assert!(held && end.z <= 1e-7, "{end}");
            assert!((vel - 3.0 * Vec3::X).length() < 1e-5, "{vel}");
            // 2 kg stopped from 5 m/s: 10 N s on the wall.
            assert!((impulse - 10.0 * Vec3::Z).length() < 1e-4, "{impulse}");
        }
        assert!(!run(solid(), Vec3::X, 0.0).0);
        assert!(!run(solid(), Vec3::ZERO, 0.01).0);
    }

    #[test]
    fn velocity_contact_cannot_press_a_guarded_node_past_the_barrier() {
        // A moving contact changed the node's velocity toward the wall after
        // its own unconstrained step stayed out. A 2 kg node, 1 mm clear.
        let v = fixture();
        let start = -0.001 * Vec3::Z;
        let velocity = Vec3::new(3.0, 0.0, 5.0);
        let mut end = [vec![start + STEP * velocity]];
        let mut vel = [vec![velocity]];
        let mut st = DatStats::default();
        let (cars, offsets) = ([v], [vec![Vec3::ZERO]]);
        let walls = Walls::new(&cars, &offsets, false);
        assert!(walls.constrain(&[vec![start]], &mut end, &mut vel, &mut st));
        assert!(end[0][0].z <= 0.0);
        assert_eq!(vel[0][0], 3.0 * Vec3::X);
        assert_eq!(end[0][0].x, STEP * velocity.x);
        assert_eq!(st.wall_impulse, 10.0 * glam::DVec3::Z);
        assert_eq!(st.wall_ke, -25.0);
        assert_eq!(st.ccd.ke, st.wall_ke);
        assert!(!walls.constrain(&[vec![start]], &mut end, &mut vel, &mut st));
        assert_eq!(st.wall_ke, -25.0);
    }

    /// A 2 kg node left the wall at 3 m/s and is 2 mm out when its beams kick it back at 5 m/s: it
    /// would end 0.5 mm inside. Returned at 3 m/s it ends where it was, 0.5 mm out, for 4 N s and
    /// no work (-4 x (3 - 3) / 2). Stopped dead it costs 10 N s, which adds 10 x 3 / 2 = 15 J.
    #[test]
    fn a_node_kicked_back_at_the_wall_it_left_returns_without_gaining_energy() {
        let start = -0.002 * Vec3::Z;
        let kicked = Vec3::new(1., 0., 5.);
        let run = |left: Option<Vec3>| {
            let (cars, offsets) = ([fixture()], [vec![Vec3::ZERO]]);
            let pre = [vec![left.unwrap_or(Vec3::ZERO)]];
            let walls = Walls::new(&cars, &offsets, false);
            let walls = if left.is_some() { walls.returning(&pre) } else { walls };
            let (mut end, mut vel) = ([vec![start + STEP * kicked]], [vec![kicked]]);
            let mut st = DatStats::default();
            assert!(walls.constrain(&[vec![start]], &mut end, &mut vel, &mut st));
            let gained = -st.wall_impulse.as_vec3().dot(left.unwrap_or(Vec3::ZERO) + vel[0][0]) / 2.;
            (vel[0][0], end[0][0].z, st.wall_impulse.z, gained)
        };
        let (vel, end, wall, gained) = run(Some(Vec3::new(1., 0., -3.)));
        assert!((vel - Vec3::new(1., 0., 3.)).length() < 1e-6 && (end + 0.0005).abs() < 1e-9, "{vel} at {end}");
        assert!((wall - 4.).abs() < 1e-5 && gained.abs() < 1e-5, "{wall} N s, {gained} J");
        // One that was not leaving, and any node without strict's laws, still stops dead.
        for left in [Some(Vec3::ZERO), Some(3. * Vec3::Z), None] {
            let (vel, end, wall, _) = run(left);
            assert_eq!((vel, end, wall), (Vec3::X, start.z, 10.), "{left:?}");
        }
    }

    #[test]
    fn closing_roundoff_cannot_move_an_outside_start_through_a_face() {
        let v = fixture();
        let (cars, offsets) = ([v], [vec![Vec3::ZERO]]);
        let walls = Walls::new(&cars, &offsets, false);
        let start = -0.7e-6 * Vec3::Z;
        let mut velocity = [vec![Vec3::Z]];
        let mut end = [vec![start + STEP * Vec3::Z + 3.3e-6 * Vec3::Z]];
        let mut st = DatStats::default();
        assert!(walls.constrain(&[vec![start]], &mut end, &mut velocity, &mut st));
        assert_eq!(end[0][0], start);
        assert_eq!(velocity[0][0], Vec3::ZERO);
    }

    #[test]
    fn velocity_wall_guard_respects_opt_out_and_never_repairs_a_crossing() {
        for (guard, flags, start) in [
            (false, 0, -0.001),
            (true, NODE_NO_GROUND, -0.001),
            (true, 0, 0.001),
        ] {
            let mut v = fixture();
            v.static_guard = guard;
            v.nodes[0].flags = flags;
            let start = start * Vec3::Z;
            let velocity = 5.0 * Vec3::Z;
            let mut end = [vec![start + STEP * velocity]];
            let mut vel = [vec![velocity]];
            let mut st = DatStats::default();
            let (cars, offsets) = ([v], [vec![Vec3::ZERO]]);
            let walls = Walls::new(&cars, &offsets, false);
            assert!(!walls.constrain(&[vec![start]], &mut end, &mut vel, &mut st));
            assert_eq!(vel[0][0], velocity);
            assert_eq!(end[0][0], start + STEP * velocity);
            assert_eq!(st.ccd.ke, 0.0);
        }
    }
}
