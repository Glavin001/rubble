//! Two independent projectiles launched once. They reach opposite sides
//! of the same curved windshield support on consecutive 2 kHz steps.
use super::*;

fn impacts(w: &ExplicitBeamsWorld) -> &[(usize, f64, f64)] {
    w.continuous
        .as_ref()
        .unwrap()
        .curved_contact
        .as_ref()
        .unwrap()
        .impacts()
}

// Separate geometric reference. Move each exported facet with the three
// nodes' observed free motion and raycast it at the tip's new coordinates.
// The second strike is bracketed by the signs at the endpoints.
fn second_witness(
    test: &Trial<'_>,
    x: [DVec3; 3],
    v: [DVec3; 3],
    start: DVec3,
    vp: DVec3,
) -> (f64, Witness) {
    let at = |t: f64| {
        let pose = [0, 1, 2].map(|k| x[k] + t * v[k]);
        let f = basis(pose) * basis(test.rest).inverse();
        let point = start + t * vp;
        let glass = test
            .mesh
            .iter()
            .filter_map(|g| {
                ray(
                    point.as_vec3(),
                    Vec3::Z,
                    g.map(|q| (pose[0] + f * (q - test.rest[0])).as_vec3()),
                )
            })
            .max_by(|a, b| a.t.total_cmp(&b.t))
            .unwrap();
        (
            -glass.t,
            Witness {
                x: pose,
                velocity: v,
                point,
                normal: glass.n.as_dvec3().normalize(),
            },
        )
    };
    let (mut lo, mut hi) = (0., STEP as f64);
    assert!(at(lo).0 > 0. && at(hi).0 < 0.);
    for _ in 0..22 {
        let mid = (lo + hi) * 0.5;
        if at(mid).0 > 0. {
            lo = mid
        } else {
            hi = mid
        }
    }
    (hi, at(hi).1)
}

pub(super) fn run(
    car: &ExplicitBeams,
    test: &Trial<'_>,
    lane: f32,
    first: Vec3,
    centre: Vec3,
) -> serde_json::Value {
    let p = centre - lane * Vec3::X;
    let target = p + crossings(p, test.mesh)[1].t * Vec3::Z;
    let sample = |w: &ExplicitBeamsWorld, tick: usize| {
        let gaps = [1, 2].map(|i| clearance_for(w, test.rest, test.ids, test.mesh, i)[0]);
        assert!(gaps.into_iter().all(|v| v > 0.) && !w.vehicles[0].tri_torn(test.face));
        assert!(total_contact_work(w).abs() < 1e-4);
        assert_eq!(w.continuous.as_ref().unwrap().total.ccd.unresolved, 0);
        json!({"ms":tick as f32*STEP*1e3,"gaps":gaps})
    };
    let launch_pair = |speed| {
        let mut w = launch_points(
            car,
            &[
                (first + 0.001 * Vec3::Z, -5. * Vec3::Z),
                (target + 0.0045 * Vec3::Z, speed * Vec3::Z),
            ],
        );
        w.continuous.as_mut().unwrap().curved_contact = Some(test.patch.clone());
        w
    };
    let mut actual = launch_pair(-5.);
    let mut control = launch_pair(5.);
    let mut path = vec![sample(&actual, 0)];
    actual.step();
    control.step();
    path.push(sample(&actual, 1));
    assert!(matches!(impacts(&actual), [(1, _, _)]));
    assert_eq!(impacts(&actual), impacts(&control));
    let (_, time1, j1) = impacts(&actual)[0];
    let ids = test.ids;
    let pose = |w: &ExplicitBeamsWorld| {
        ids.map(|i| (w.vehicles[0].origin + w.vehicles[0].nodes[i].pos).as_dvec3())
    };
    let position = |w: &ExplicitBeamsWorld, i: usize| {
        (w.vehicles[i].origin + w.vehicles[i].nodes[0].pos).as_dvec3()
    };
    let x = pose(&actual);
    let start = position(&actual, 2);
    assert_eq!(x, pose(&control));
    control.step();
    assert!(impacts(&control).is_empty());
    let v = ids.map(|i| control.vehicles[0].nodes[i].vel.as_dvec3());
    let vp = control.vehicles[2].nodes[0].vel.as_dvec3() - 10. * DVec3::Z;
    let (expected_time, witness) = second_witness(test, x, v, start, vp);
    let n = witness.normal;
    let r = pullback(witness.x, witness.point, n);
    let closing = -vp.dot(n) - (0..3).map(|i| r[i].dot(v[i])).sum::<f64>();
    let mass = actual.vehicles[2].nodes[0].mass as f64;
    let m = ids.map(|i| car.nodes[i].mass as f64);
    let inv = 1. / mass + (0..3).map(|i| r[i].length_squared() / m[i]).sum::<f64>();
    let expected = 2. * closing / inv;
    actual.step();
    assert!(matches!(impacts(&actual), [(2, _, _)]));
    let (_, time, j) = impacts(&actual)[0];
    let delta = actual.vehicles[2].nodes[0].vel.as_dvec3() - vp;
    let impulse = mass * delta;
    let forces = [0, 1, 2].map(|i| m[i] * (actual.vehicles[0].nodes[ids[i]].vel.as_dvec3() - v[i]));
    let error = (0..3)
        .map(|i| forces[i].distance(expected * r[i]))
        .fold(impulse.distance(expected * n), f64::max);
    let dp = impulse + forces.into_iter().sum::<DVec3>();
    let dl =
        witness.point.cross(impulse) + (0..3).map(|i| witness.x[i].cross(forces[i])).sum::<DVec3>();
    println!("Second strike from lane {lane}: t={time:.9}/{expected_time:.9}, J={j:.9}/{expected:.9}, error={error:.2e}, work={}",total_contact_work(&actual));
    assert!(closing > 0. && (time - expected_time).abs() < 2e-7);
    assert!((j - expected).abs() < 1e-6 && error < 1e-6);
    assert!(dp.length() < 1e-6 && dl.length() < 1e-6);
    assert_eq!(position(&actual, 1), position(&control, 1));
    assert!(!actual.vehicles[0].tri_torn(test.face));
    assert!(total_contact_work(&actual).abs() < 1e-4 && total_contact_work(&control).abs() < 1e-4);
    assert_eq!(actual.continuous.as_ref().unwrap().total.ccd.unresolved, 0);
    path.push(sample(&actual, 2));
    for tick in 3..=test.count {
        actual.step();
        assert!(impacts(&actual).is_empty());
        path.push(sample(&actual, tick));
    }
    json!({"path":path,"firstMs":time1*1e3,"first":j1,"secondMs":(time+STEP as f64)*1e3,"second":j,"expected":expected,"error":error,"work":total_contact_work(&actual)})
}
