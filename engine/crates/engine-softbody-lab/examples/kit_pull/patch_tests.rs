use super::*;
use crate::peel::Seat;
use engine_softbody::explicit_beams::{Beam, ExplicitKind, ExplicitType, Node};

/// Skew, non-coplanar faces. Anchor off both planes and outside one face.
fn fixture() -> (Probe, ExplicitBeams) {
    let mut car = ExplicitBeams::empty(Default::default());
    let positions = [
        Vec3::ZERO,
        Vec3::X,
        Vec3::Y,
        Vec3::new(0.25, 0., 0.5),
        Vec3::new(0.25, 1., 0.5),
        Vec3::new(0.75, 0., -0.5),
    ];
    for (i, pos) in positions.into_iter().enumerate() {
        car.nodes.push(Node {
            pos,
            vel: Vec3::ZERO,
            force: Vec3::ZERO,
            mass: 1. + i as f32,
            friction: 0.,
            flags: 0,
        });
        let j = if i % 3 == 2 { i - 2 } else { i + 1 };
        car.beams.push(Beam::new(
            i as u32,
            j as u32,
            ExplicitKind::JbeamPlain,
            ExplicitType::Deformable,
            1000.,
            0.,
            pos.distance(positions[j]),
            100.,
            200.,
            0.,
        ));
    }
    let patch = |nodes| Patch {
        nodes,
        beams: nodes,
        offset: Vec3::ZERO,
        radius: 1.,
    };
    let cover = patch([0, 1, 2]);
    let receiver = patch([3, 4, 5]);
    let pivot = Vec3::new(-0.125, 0.25, 0.125);
    let seat = Seat {
        material: coordinates(&car, [&cover, &receiver], pivot).unwrap(),
        cover,
        receiver,
        links: vec![(42, Vec3::ZERO)],
        pivot: Some(pivot),
        geometry: serde_json::Value::Null,
    };
    (
        Probe {
            side: -1.,
            seats: vec![seat],
            history: vec![],
        },
        car,
    )
}

#[test]
fn common_rigid_pose_and_rebase_keep_anchor_coincident() {
    let (probe, mut car) = fixture();
    let turn = |v: Vec3| Vec3::new(-v.y, v.x, v.z);
    let shift = Vec3::new(2., -1., 4.);
    let expected = turn(probe.seats[0].pivot.unwrap()) + shift;
    car.origin = Vec3::new(128., 4., 0.);
    for n in &mut car.nodes {
        n.pos = turn(n.pos) + shift - car.origin;
        n.vel = Vec3::X + Vec3::Z.cross(n.pos);
    }
    let pair = probe.points(&car, 0).unwrap();
    assert!(pair.gap().length() < 1e-12);
    assert!(pair.relative_velocity(&car).length() < 1e-12);
    let actual = pair.triangles[0].point(pair.local[0]) + car.origin.as_dvec3();
    assert!(actual.distance(expected.as_dvec3()) < 1e-12);
    pair.apply(&mut car, 0.).unwrap();
    assert!(car.nodes.iter().all(|n| n.force == Vec3::ZERO));
}

#[test]
fn deformed_pair_preserves_force_moment_and_virtual_work() {
    let (probe, mut car) = fixture();
    car.nodes[1].pos += Vec3::new(0.1, 0.2, -0.25);
    car.nodes[4].pos += Vec3::new(-0.05, 0.1, 0.25);
    for (i, n) in car.nodes.iter_mut().enumerate() {
        let t = i as f32;
        n.vel = Vec3::new(t.sin(), 1. - t * 0.3, t.cos());
    }
    let pair = probe.points(&car, 0).unwrap();
    let gap = pair.gap();
    let k = 1500.;
    let f = -k * gap;
    let mut force = [DVec3::ZERO; 2];
    let mut moment = [DVec3::ZERO; 2];
    let mut power = 0.;
    for ((id, p), (j, w)) in pair.positions().into_iter().zip(pair.weights(f)) {
        assert_eq!(id, j);
        force[id / 3] += w;
        moment[id / 3] += p.cross(w);
        power += w.dot(car.nodes[id].vel.as_dvec3());
    }
    for (i, signed) in [f, -f].into_iter().enumerate() {
        let anchor = pair.triangles[i].point(pair.local[i]);
        assert!(force[i].distance(signed) < 1e-11);
        assert!(moment[i].distance(anchor.cross(signed)) < 1e-11);
    }
    assert!((moment[0] + moment[1]).length() < 1e-11);
    // Independent central difference, including the normal's derivative.
    let moved = |dt: f64| {
        let point = |i: usize| {
            let [a, b, c] = pair.triangles[i].ids.map(|j| {
                let n = car.nodes[j];
                n.pos.as_dvec3() + dt * n.vel.as_dvec3()
            });
            let w = pair.local[i];
            a + (b - a) * w.x + (c - a) * w.y + (b - a).cross(c - a).normalize() * w.z
        };
        point(0) - point(1)
    };
    let h = 1e-6;
    let speed = (moved(h) - moved(-h)) / (2. * h);
    assert!(speed.distance(pair.relative_velocity(&car)) < 1e-8);
    let energy = |dt| 0.5 * k * moved(dt).length_squared();
    assert!((power + (energy(h) - energy(-h)) / (2. * h)).abs() < 1e-6);
    pair.apply(&mut car, k * gap.length()).unwrap();
    let (mut net, mut torque) = (DVec3::ZERO, DVec3::ZERO);
    for (i, w) in pair.weights(f) {
        let actual = car.nodes[i].force.as_dvec3();
        assert!(w.distance(actual) < 1e-5);
        net += actual;
        torque += car.nodes[i].pos.as_dvec3().cross(actual);
    }
    assert!(net.length() < 1e-5 && torque.length() < 1e-5);
}

#[test]
fn stale_torn_or_collapsed_patches_cannot_apply_any_force() {
    let (probe, mut car) = fixture();
    assert_eq!(probe.arms(0).collect::<Vec<_>>(), vec![42]);
    assert!(coordinates(&car, [&probe.seats[0].cover; 2], Vec3::ZERO).is_err());
    for i in 0..6 {
        let pair = probe.points(&car, 0).unwrap();
        car.beams[i].broken = true;
        assert!(probe.support_broken(&car, 0));
        assert!(probe.points(&car, 0).is_err());
        assert!(pair.apply(&mut car, 2.).is_err());
        car.beams[i].broken = false;
    }
    let pair = probe.points(&car, 0).unwrap();
    assert!(pair.apply(&mut car, f64::NAN).is_err());
    assert!(pair.apply(&mut car, -2.).is_err());
    car.nodes[5].vel = Vec3::NAN;
    assert!(pair.apply(&mut car, 2.).is_err());
    car.nodes[5].vel = Vec3::ZERO;
    car.nodes[2].pos = Vec3::X * 0.5;
    assert!(!probe.support_broken(&car, 0));
    assert!(probe.points(&car, 0).is_err());
    assert!(pair.apply(&mut car, 2.).is_err());
    assert!(car.nodes.iter().all(|n| n.force == Vec3::ZERO));
}
