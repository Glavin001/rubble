//! CPU experiment for the immovable plane during the moving contact solve.
//! A moving panel can press a previously clear node through the ground after
//! the ordinary node pass. Restrict its *proposal*, never an accepted step.
//! The wall loop will re-list moving pairs against the changed velocities.
use super::{DatStats, STEP};
use crate::explicit_beams::{
    contact_friction, ContactSurface, ExplicitBeams, NODE_IMMOVABLE, NODE_NO_GROUND, NODE_TREAD,
};
use glam::Vec3;

/// `pre`: the velocities before this step's kick, under strict contact's laws, else empty.
pub(super) fn constrain_from(
    pre: &[Vec3],
    car: &ExplicitBeams,
    offsets: &[Vec3],
    x0: &[Vec3],
    x1: &mut [Vec3],
    vel: &mut [Vec3],
    stats: &mut DatStats,
) -> bool {
    let mut changed = false;
    for (i, node) in car.nodes.iter().enumerate() {
        // Tread samples have their own pressure/contact law. Hub endpoints
        // are marked NO_GROUND. Offsets locate paint, not the ground sample.
        let plane = car.ground + offsets[i].y;
        if x1[i].y >= plane
            || x0[i].y < plane
            || node.has(NODE_NO_GROUND | NODE_IMMOVABLE | NODE_TREAD)
            || car.is_retired(i)
        {
            continue;
        }
        let old = vel[i];
        // Spend a proposed downward position shift before taking any closing
        // velocity. Preserve all nonclosing movement and stop at the plane.
        let free = x0[i].y + old.y * STEP;
        let lift = (x1[i].y - free).max(0.);
        let limit = -((x0[i].y - plane) + lift) / STEP;
        let normal_dv = (limit - old.y).max(0.);
        if normal_dv > 0. {
            // Ground friction at the proposed slip. Cancel at most that slip.
            // All previous forces are already in old. contact_friction is
            // linear in the normal reaction at zero unintegrated shear.
            let surface = ContactSurface::GROUND.exact_if(car.exact_friction);
            let friction =
                contact_friction(normal_dv, Vec3::ZERO, old, Vec3::Y, &surface, node.friction);
            let slip = old.with_y(0.);
            let mut tangential = friction.with_y(0.);
            if let Some(pre) = pre.get(i) {
                let stopping = tangential.clamp_length_max(slip.length());
                let share = opposing(pre.with_y(0.), slip, stopping);
                if share < 1. {
                    tangential = stopping * share;
                }
            }
            let next_slip = if tangential.length_squared() >= slip.length_squared() {
                Vec3::ZERO
            } else {
                slip + tangential
            };
            let next = next_slip.with_y(limit);
            let dv = next - old;
            vel[i] = next;
            x1[i] += STEP * dv;
            let impulse = dv.as_dvec3() * f64::from(node.mass);
            let work = 0.5 * impulse.dot(next.as_dvec3() + old.as_dvec3());
            stats.ccd.ke += work;
            stats.road_ke += work;
            stats.road_impulse -= impulse;
        }
        // The guard allowed exactly the initial gap, including any
        // admissible part of a closing position shift. Avoid round-off
        // leaving a negative start on the next substep.
        x1[i].y = plane;
        changed = true;
    }
    changed
}

/// How much of the friction `dv` opposes the slide. A node sliding at `pre` and kicked back to
/// `slip` within the step slid both ways: stopped, it would gain half the friction's impulse times
/// the speed it had. Friction may take a reversed slide down to that speed and no further, which
/// does no work.
fn opposing(pre: Vec3, slip: Vec3, dv: Vec3) -> f32 {
    let along = (pre + slip).dot(dv);
    if along + dv.length_squared() <= 0. { 1. } else { (-along / dv.length_squared()).clamp(0., 1.) }
}

#[cfg(test)]
fn constrain(car: &ExplicitBeams, offsets: &[Vec3], x0: &[Vec3], x1: &mut [Vec3], vel: &mut [Vec3], stats: &mut DatStats) -> bool {
    constrain_from(&[], car, offsets, x0, x1, vel, stats)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::explicit_beams::Node;

    /// A 2 kg node drags along the road at 3 m/s and this step's forces turn it round, pressing it
    /// down hard enough to stop it. Friction may take none of the 1 m/s it came back at, and of
    /// 5 m/s only what it has beyond 3. Stopping it dead added 2 x 1 x (3 + 0)/2 = 3 J, and
    /// 2 x 5 x (3 + 0)/2 = 15 J.
    #[test]
    fn friction_does_not_push_a_sliding_node_the_way_it_was_going() {
        let mut car = ExplicitBeams::empty(Default::default());
        car.ground = 0.;
        car.nodes.push(Node { pos: Vec3::ZERO, vel: Vec3::ZERO, force: Vec3::ZERO, mass: 2., friction: 1., flags: 0 });
        for (pre, back, out, stopped) in [(3f32, -1f32, -1f32, 3f32), (3., -5., -3., 15.), (3., 2., 0., -6.)] {
            let v = Vec3::new(back, -50., 0.);
            for (laws, out, work) in [(true, out, stopped.min(0.)), (false, 0f32, stopped)] {
                let pre = [Vec3::X * pre];
                let (mut end, mut vel) = ([STEP * v], [v]);
                constrain_from(if laws { &pre } else { &[] }, &car, &[Vec3::ZERO], &[Vec3::ZERO], &mut end, &mut vel, &mut DatStats::default());
                assert!((vel[0] - Vec3::X * out).length() < 1e-5, "{back}: left at {}, not {out}", vel[0]);
                let done = (vel[0].x - v.x) * (vel[0].x + pre[0].x);
                assert!((done - work).abs() < 1e-4, "{back}: friction did {done} J, not {work}");
            }
        }
    }

    fn trial(flags: u32, start: f32, v: Vec3, shift: f32, friction: f32) -> (Vec3, Vec3, DatStats) {
        let mut car = ExplicitBeams::empty(Default::default());
        car.ground = 0.;
        car.nodes.push(Node {
            pos: Vec3::ZERO,
            vel: v,
            force: Vec3::ZERO,
            mass: 2.,
            friction,
            flags,
        });
        let offset = 0.007 * Vec3::Y;
        let x0 = offset + Vec3::Y * start;
        let mut end = [x0 + STEP * v + Vec3::Y * shift];
        let mut velocity = [v];
        let mut st = DatStats::default();
        constrain(&car, &[offset], &[x0], &mut end, &mut velocity, &mut st);
        assert!(!constrain(
            &car,
            &[offset],
            &[x0],
            &mut end,
            &mut velocity,
            &mut st
        ));
        (end[0] - offset, velocity[0], st)
    }

    #[test]
    fn spend_only_the_closing_part_after_position_shift() {
        let v = Vec3::new(3., -6., 1.);
        for (shift, expected, work) in [(0., -2., -32.), (-0.001, -2., -32.), (0.0005, -3., -27.)] {
            let (x, w, st) = trial(0, 0.001, v, shift, 0.);
            assert_eq!(x.y, 0.);
            assert!((w - v.with_y(expected)).length() < 1e-5);
            assert!((st.road_impulse.y - 2. * (-6. - expected as f64)).abs() < 1e-5);
            assert!((st.road_ke - work).abs() < 1e-4);
            assert_eq!(st.ccd.ke, st.road_ke);
        }
        let (x, w, st) = trial(0, 0.001, Vec3::Y, -0.002, 1.);
        assert_eq!(x.y, 0.);
        assert_eq!(w, Vec3::Y);
        assert_eq!(st.road_ke, 0.);
    }

    #[test]
    fn friction_opposes_sliding_without_reversing_it() {
        for speed in [0.01, 20.] {
            let v = Vec3::new(speed, -6., 0.);
            let (x, w, st) = trial(0, 0., v, 0., 1.);
            assert!(w.x >= 0. && w.x < speed && w.y == 0.);
            assert!((x - STEP * w).length() < 1e-6);
            assert!((st.road_impulse + 2. * (w - v).as_dvec3()).length() < 1e-5);
            assert!(
                (st.road_ke - (w.as_dvec3().length_squared() - v.as_dvec3().length_squared()))
                    .abs()
                    < 1e-4
            );
        }
    }

    #[test]
    fn skip_tyre_fixed_disabled_and_already_crossed_samples() {
        for (flags, y) in [
            (NODE_IMMOVABLE, 0.),
            (NODE_NO_GROUND, 0.),
            (NODE_TREAD, 0.),
            (0, -0.0001),
        ] {
            let (x, v, st) = trial(flags, y, -Vec3::Y, 0., 1.);
            assert!(x.y < y);
            assert_eq!(v, -Vec3::Y);
            assert_eq!(st.road_impulse, glam::DVec3::ZERO);
        }
    }
    #[test]
    fn strict_plane_reaction_distinguishes_kinetic_change_from_contact_work() {
        use crate::desc::{SoftNode, SoftTriangle, SoftVehicleDesc};
        use crate::explicit_contact::{Dat, ExplicitBeamsWorld};
        let desc = SoftVehicleDesc {
            nodes: [[-0.1, 0.001, -0.1], [0.1, 0.001, -0.1], [0., 0.001, 0.1]]
                .into_iter()
                .map(|position| SoftNode {
                    position,
                    mass: 2.,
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
        let mut sheet = ExplicitBeams::new(&desc, Vec3::ZERO, -4. * Vec3::Y, Default::default());
        sheet.ground = 0.;
        sheet.surface_contact = true;
        let mut w = ExplicitBeamsWorld::new(vec![sheet]);
        let mut d = Dat::new(0.08, 0.85);
        d.velocity = true;
        d.require_deformable = true;
        d.measure_energy = true;
        d.velocity_restitution = 0.;
        assert!(!d.ground_guard);
        w.continuous = Some(d);
        let start = w.dat_start();
        for node in &mut w.vehicles[0].nodes {
            node.vel = -6. * Vec3::Y;
            node.pos += STEP * node.vel;
        }
        w.dat_truncate_measured(start);
        // 1 mm over 0.5 ms permits -2 m/s. The reaction is 6 kg * 4 m/s.
        // Its KE change uses mean speed -4, centred work uses (-4 - 2)/2.
        for node in &w.vehicles[0].nodes {
            assert_eq!(node.vel, -2. * Vec3::Y);
            assert_eq!(node.pos.y, 0.);
        }
        let d = w.continuous.as_ref().unwrap();
        assert_eq!(d.last.road_impulse, -24. * glam::DVec3::Y);
        assert_eq!(d.last.road_ke, -96.);
        assert_eq!(d.last.ccd.work_rows, -72.);
        assert_eq!(d.total.contact_work, -72.);
        assert_eq!(d.last.ccd.rigid_projections, 0);
        assert_eq!(d.last.ccd.unresolved, 0);
    }

    #[test]
    fn impact_can_press_a_second_sheet_into_a_road_in_one_step() {
        use crate::desc::{SoftNode, SoftTriangle, SoftVehicleDesc};
        use crate::explicit_contact::{Dat, ExplicitBeamsWorld};
        // The small triangle's free path stops short of the road at y=0.
        // Its impulse on the stationary sheet can press that sheet through.
        let sheet = |y: f32, size: f32, mass: f32, speed: f32, guard: bool| {
            let d = SoftVehicleDesc {
                nodes: [[-size, -y, -size], [size, -y, -size], [0.0, -y, size]]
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
            let mut vehicle =
                ExplicitBeams::new(&d, Vec3::ZERO, -Vec3::Y * speed, Default::default());
            vehicle.ground = 0.;
            vehicle.static_guard = guard;
            vehicle.surface_contact = true;
            vehicle
        };
        let impact = |guard, relist, velocity, iters, strict| {
            let mut w = ExplicitBeamsWorld::new(vec![
                sheet(-0.0051, 0.1, 3.0, 10.0, guard),
                sheet(-0.001, 0.3, 1.0, 0.0, guard),
            ]);
            let mut dat = Dat::new(0.08, 0.85);
            dat.ground_guard = guard;
            dat.require_deformable = strict;
            dat.velocity_laws = strict;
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
            let depth = w.vehicles[1]
                .positions()
                .into_iter()
                .map(|p| -p.y)
                .fold(f32::NEG_INFINITY, f32::max);
            let momentum = w
                .vehicles
                .iter()
                .flat_map(|v| &v.nodes)
                .map(|n| f64::from(-n.mass * n.vel.y))
                .sum::<f64>();
            let stats = w.continuous.unwrap().total;
            (depth, momentum, stats)
        };
        // Strict velocity contact must catch a *secondary* impact even
        // with both optional road controls off. Include the plane reaction
        // in the original 9 kg * 10 m/s momentum balance.
        let (depth, momentum, st) = impact(false, true, true, 0, true);
        assert!(depth <= 0. && st.road_impulse.y < 0.);
        assert!((momentum - st.road_impulse.y - 90.).abs() < 1e-4);
        assert_eq!((st.ccd.unresolved, st.ccd.rigid_projections), (0, 0));
        // A secondary impact can be introduced either by speculative
        // velocities, by CCD alone, or by the velocity-only response.
        for (velocity, iters) in [(true, 0), (false, 0), (false, 8)] {
            let (free, _, _) = impact(false, true, velocity, iters, false);
            let (held, p, st) = impact(true, true, velocity, iters, false);
            assert!(
                free > 0.0,
                "control must exercise the secondary contact: {free}"
            );
            assert!(held <= 0.0, "road crossing {held} ({velocity}, {iters})");
            assert!(st.road_ke < 0.0 && st.ccd.ke <= st.road_ke);
            assert_eq!(st.ccd.unresolved, 0);
            assert_eq!(st.wall_limit, 0);
            assert!(
                (p - st.road_impulse.y - 90.0).abs() < 1e-4,
                "road reaction changed momentum"
            );
            let (_, _, unchecked) = impact(true, false, velocity, iters, false);
            assert_eq!(unchecked.wall_limit, 1);
            assert!(unchecked.ccd.unresolved > 0);
        }
    }
}
