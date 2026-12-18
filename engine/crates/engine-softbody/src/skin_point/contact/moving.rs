use super::*;
use crate::explicit_beams::{Node, Triangle};
use crate::explicit_contact::{Dat, ExplicitBeamsWorld};
use glam::Quat;

// Both endpoints are outside. A sweep which tests only the sign at
// the ends misses the entry and exit, and a sweep through the endpoints
// of the visual vertices fails because the offset normal turns.
#[test]
fn interior_crossing_and_near_miss() {
    let rest = [DVec3::ZERO, DVec3::X, DVec3::Y];
    let dt = STEP as f64;
    let v = [DVec3::ZERO, DVec3::Z / dt, DVec3::ZERO];
    // The carrier is z = s*x, s in [0,1]. Signed distance to
    // a panel at height h is (z - s*(1-s)/2)/sqrt(1+s²) - h.
    let hit = |h: f64, z: f64| {
        let skin = rest.map(|p| p + h * DVec3::Z);
        let tip = DVec3::new(0.5, 0.15, z);
        sweep::first(rest, &[skin], rest, v, tip, -0.5 * DVec3::X / dt, dt)
    };
    for h in [0., 0.1] {
        let z = 3. / 32. + h * 17_f64.sqrt() / 4.;
        assert!(z > h * 2_f64.sqrt());
        let (t, row) = hit(h, z).unwrap();
        assert!((t / dt - 0.25).abs() < 1e-11);
        assert!(row.point.distance(DVec3::new(0.375, 0.15, z)) < 1e-11);
        assert!(
            row.outward
                .distance(DVec3::new(-1., 0., 4.) / 17_f64.sqrt())
                < 1e-11
        );
        assert!(hit(h, 0.125 + h * 2_f64.sqrt() + 1e-6).is_none());
    }
    // Touching tangentially has no closing speed.
    assert!(hit(0., 0.125).is_none());
    // A zero of the squared equation behind the patch is not contact.
    assert!(hit(0.1, -0.05).is_none());
}

fn body(points: &[(Vec3, Vec3)], mass: f32) -> ExplicitBeams {
    let mut v = ExplicitBeams::empty(Default::default());
    v.ground = -1000.;
    v.surface_contact = true;
    v.nodes = points
        .iter()
        .map(|&(pos, vel)| Node {
            pos,
            vel,
            force: Vec3::ZERO,
            mass,
            friction: 0.,
            flags: NODE_CONTACTER,
        })
        .collect();
    if points.len() == 3 {
        v.triangles.push(Triangle {
            nodes: [0, 1, 2],
            wait: 0,
            idle: 0,
        });
    }
    v.finish();
    v
}

// In the frame at impact, AB=(100,0,75) mm, AC=(0,100,0) mm.
// n=(-3,0,4)/5. A stationary point at (25,40,31.25) mm is exactly
// 10 mm along n from 0.31 AB + 0.40 AC. Only the carrier moves.
// Changing the starting phase varies the tilt, stretch and normal at
// the start while preserving the same closed form impulse at impact.
#[test]
fn tilting_and_stretching_carrier() {
    for turn in [
        Quat::IDENTITY,
        Quat::from_rotation_y(0.75) * Quat::from_rotation_x(-0.3),
    ] {
        for phase in [0.2, 0.5, 0.8] {
            tilt(turn, phase)
        }
    }
}

fn tilt(turn: Quat, phase: f32) {
    let at = [Vec3::ZERO, Vec3::new(0.1, 0., 0.075), 0.1 * Vec3::Y].map(|x| turn * x);
    let d = [Vec3::ZERO, Vec3::new(0.02, 0., 0.04), -0.01 * Vec3::Y].map(|x| turn * x);
    let p = turn * Vec3::new(0.025, 0.04, 0.03125);
    let n = turn * Vec3::new(-0.6, 0., 0.8);
    let start = [0, 1, 2].map(|k| (at[k] - phase * d[k], d[k] / STEP));
    let x = start.map(|(x, _)| x.as_dvec3());
    let normal = (x[1] - x[0]).cross(x[2] - x[0]).normalize();
    let skin = x.map(|p| p + 0.01 * normal);
    let mut w = ExplicitBeamsWorld::new(vec![body(&start, 0.1), body(&[(p, Vec3::ZERO)], 0.005)]);
    let mut dat = Dat::new(0.08, 0.85);
    dat.velocity = true;
    dat.surface_impacts = true;
    dat.velocity_restitution = 1.;
    dat.curved_contact = Some(ProbeContact::new(&w.vehicles, 0, 0, vec![skin]));
    w.continuous = Some(dat);
    w.enable_ledger();
    w.step();
    let (t, j) = w
        .continuous
        .as_ref()
        .unwrap()
        .curved_contact
        .as_ref()
        .unwrap()
        .impact()
        .unwrap();
    let weights = [0.29, 0.31, 0.40];
    // At normal incidence the rotational reaction vanishes. The
    // effective inverse mass therefore contains just squared weights.
    let closing = 0.31 * (0.04 * 0.8 - 0.02 * 0.6) / STEP;
    let expected = 2. * closing / (1. / 0.005 + (0.29 * 0.29 + 0.31 * 0.31 + 0.4 * 0.4) / 0.1);
    let tip = w.vehicles[1].nodes[0];
    println!(
        "phase={phase} time={t:.9} J={j:.9} prediction={expected:.9} probe={:?}",
        tip.vel
    );
    assert!((t / STEP as f64 - phase as f64).abs() < 2e-6);
    assert!((j - expected as f64).abs() < 1e-6);
    assert!((0.005 * tip.vel - expected * n).length() < 1e-6);
    assert!(tip.pos.distance(p + (1. - phase) * STEP * tip.vel) < 1e-7);
    let mut speed = tip.vel.dot(n);
    let mut momentum = tip.vel * 0.005;
    let mut moment = p.cross(momentum);
    let mut work = 0.5 * 0.005 * tip.vel.as_dvec3().length_squared();
    for k in 0..3 {
        let v = w.vehicles[0].nodes[k].vel;
        let delta = 0.1 * (v - start[k].1);
        assert!((delta + expected * weights[k] * n).length() < 1e-6);
        speed -= weights[k] * v.dot(n);
        momentum += delta;
        moment += at[k].cross(delta);
        work += 0.05 * (v.as_dvec3().length_squared() - start[k].1.as_dvec3().length_squared());
    }
    assert!((speed - closing).abs() < 1e-4);
    assert!(momentum.length() < 1e-6 && moment.length() < 1e-7);
    assert!(work.abs() < 1e-4);
}

// Each point is an independent zero-volume particle. All forces are
// initially zero. At the centroid of three equal masses the pane stays
// parallel and the elastic impact reduces to 1-D point vs total mass.
// Gravity contributes the same velocity to both bodies on step two.
#[test]
fn successive_impacts_follow_recoil() {
    for reversed in [false, true] {
        for delayed in [false, true] {
            strikes(reversed, delayed, false);
        }
    }
    strikes(false, true, true);
}

fn strikes(reversed: bool, delayed: bool, broken: bool) {
    let support = [
        Vec3::new(-0.1, -0.1, 0.),
        Vec3::new(0.1, -0.1, 0.),
        Vec3::new(0., 0.2, 0.),
    ];
    let pane = body(&support.map(|p| (p, Vec3::ZERO)), 0.1);
    let first = 0.2 * STEP;
    let next = if delayed { 0.99 * STEP } else { 0.7 * STEP };
    let tip = |t: f32| body(&[((0.01 + 5. * t) * Vec3::Z, -5. * Vec3::Z)], 0.005);
    let mut w = ExplicitBeamsWorld::new(vec![pane, tip(first), tip(next)]);
    // The 1-D prediction assumes free drift in vacuum.
    for body in &mut w.vehicles {
        body.settings.drag = false;
    }
    let (a, b) = if reversed {
        w.vehicles.swap(1, 2);
        (2, 1)
    } else {
        (1, 2)
    };
    let skin = support.map(|x| x.as_dvec3() + DVec3::Z * 0.01);
    let mut dat = Dat::new(0.08, 0.85);
    dat.velocity = true;
    dat.surface_impacts = true;
    dat.velocity_restitution = 1.;
    dat.curved_contact = Some(ProbeContact::new(&w.vehicles, 0, 0, vec![skin]));
    w.continuous = Some(dat);
    w.enable_ledger();
    w.step();
    let reduced = 0.005 * 0.3 / (0.005 + 0.3);
    let j1 = 2. * reduced * 5.;
    let recoil = j1 / 0.3;
    let t2 = first as f64 + 5. * (next - first) as f64 / (5. - recoil);
    let j2 = 2. * reduced * (5. - recoil);
    let events = w
        .continuous
        .as_ref()
        .unwrap()
        .curved_contact
        .as_ref()
        .unwrap()
        .impacts();
    assert_eq!(events.len(), if delayed { 1 } else { 2 });
    assert_eq!(events[0].0, a);
    assert!((events[0].1 - first as f64).abs() < 1e-9 && (events[0].2 - j1).abs() < 1e-8);
    if delayed {
        // The stationary plane would have been struck already.
        assert!(t2 > STEP as f64 && next < STEP);
        assert_eq!(w.vehicles[b].nodes[0].vel.z, -5.);
        if broken {
            w.vehicles[0].tri_dead = vec![true];
        }
        w.step();
    }
    let hits = w
        .continuous
        .as_ref()
        .unwrap()
        .curved_contact
        .as_ref()
        .unwrap()
        .impacts();
    let observed = if broken {
        assert!(hits.is_empty() && w.vehicles[0].tri_torn(0));
        assert_eq!(w.vehicles[b].nodes[0].vel.z, -5.);
        0.
    } else {
        let &(id, t, j) = hits.last().unwrap();
        assert_eq!(id, b);
        let elapsed = t + if delayed { STEP as f64 } else { 0. };
        println!(
            "delayed={delayed}, elapsed={elapsed} target={t2}, J={j}, target={j2}, v={:?}",
            w.vehicles
                .iter()
                .map(|s| s.nodes[0].vel)
                .collect::<Vec<_>>()
        );
        assert!((elapsed - t2).abs() < 1e-9 && (j - j2).abs() < 1e-8);
        assert!((w.vehicles[b].nodes[0].vel.z as f64 - (-5. + j2 / 0.005)).abs() < 1e-5);
        j2
    };
    assert!((w.vehicles[a].nodes[0].vel.z as f64 - (-5. + j1 / 0.005)).abs() < 1e-5);
    for node in &w.vehicles[0].nodes {
        assert!((node.vel.z as f64 + (j1 + observed) / 0.3).abs() < 1e-6);
    }
    assert!(w.ledger.as_ref().unwrap().w_continuous.abs() < 1e-6);
}
