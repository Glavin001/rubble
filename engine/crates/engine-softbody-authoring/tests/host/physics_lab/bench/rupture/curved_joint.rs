//! Shoot the old unowned wedge on each side of the real central windshield
//! support. The origin of each ray depends only on the structural edge.
use super::*;
use engine_softbody::skin_point::SkinPoint;
use glam::DMat3;

type Quad = [DVec3; 4];
fn basis4([a, b, c, d]: Quad, left: bool) -> DMat3 {
    // Compute the two normals individually, independently of the
    // solver's crossed diagonals. Orient the edge A→B on both sides.
    let axis = ((b - a).cross(c - a) + (a - b).cross(d - b)).normalize();
    DMat3::from_cols(b - a, if left { c - a } else { d - a }, axis)
}
fn reactions(x: Quad, p: DVec3, n: DVec3) -> [DVec3; 4] {
    let left = (basis4(x, true).inverse() * (p - x[0])).y >= 0.;
    let local = basis4(x, left).inverse() * (p - x[0]);
    [0, 1, 2, 3].map(|i| {
        let mut r = DVec3::ZERO;
        for j in 0..3 {
            let f = |h: f64| {
                let mut pose = x;
                pose[i][j] += h;
                (pose[0] + basis4(pose, left) * local).dot(n)
            };
            r[j] = (f(-1e-6) - f(1e-6)) / 2e-6;
        }
        r
    })
}

pub(super) fn run(
    car: &ExplicitBeams,
    mesh: &[[DVec3; 3]],
    face: usize,
    ids: [usize; 3],
    side: f32,
) -> serde_json::Value {
    let apex = (0..3)
        .max_by(|&i, &j| car.nodes[ids[i]].pos.y.total_cmp(&car.nodes[ids[j]].pos.y))
        .unwrap();
    let mut tri = ids;
    tri.rotate_left(apex);
    assert!(
        tri[1..]
            .iter()
            .any(|&i| car.nodes[i].pos.x.signum() == side),
        "missing mirrored support"
    );
    if car.nodes[tri[1]].pos.x.signum() != side {
        tri.rotate_right(1);
    }
    let [a, b, c] = tri;
    let neighbors: Vec<_> = car
        .triangles
        .iter()
        .enumerate()
        .filter_map(|(i, t)| {
            if i == face || car.tri_torn(i) || car.tri_anti_only(i) {
                return None;
            }
            let nodes = t.nodes.map(|j| j as usize);
            let k = nodes.iter().position(|&j| j == b)?;
            (nodes[(k + 1) % 3] == a).then_some((i, nodes[(k + 2) % 3]))
        })
        .collect();
    let [(neighbor, d)] = neighbors[..] else {
        panic!("expected a single adjacent face {neighbors:?}")
    };
    let ids = [a, b, c, d];
    let surface = engine_softbody::explicit_contact::contact_surface_positions(car);
    assert!(ids.iter().all(|&i| surface[i] == car.nodes[i].pos));
    let x = ids.map(|i| (car.nodes[i].pos + car.origin).as_dvec3());
    let dir = basis4(x, true).z_axis;
    let across = dir.cross(x[1] - x[0]).normalize();
    let build = |a, b| {
        ProbeContact::new(std::slice::from_ref(car), 0, a, mesh.to_vec())
            .with_neighbor(std::slice::from_ref(car), b)
    };
    let patch = build(face, neighbor);
    let mut strikes = vec![];
    for offset in [-0.005, -0.001, 0., 0.001, 0.005] {
        let p = ((x[0] + x[1]) * 0.5 + across * offset).as_vec3();
        let glass = mesh
            .iter()
            .filter_map(|f| ray(p, dir.as_vec3(), f.map(|v| v.as_vec3())))
            .max_by(|a, b| a.t.total_cmp(&b.t))
            .unwrap();
        let q = p + glass.t * dir.as_vec3();
        let n = glass.n.as_dvec3().normalize();
        let tip = q.as_dvec3();
        let old = [[x[0], x[1], x[2]], [x[1], x[0], x[3]]]
            .into_iter()
            .filter(|t| SkinPoint::bind(*t, tip).is_some())
            .count();
        let trial = |patch: ProbeContact, speed: f32| {
            let mut w = launch(car, q, dir.as_vec3(), speed);
            w.continuous.as_mut().unwrap().curved_contact = Some(patch);
            w.step();
            w
        };
        let control = trial(patch.clone(), 5.);
        let mut active = trial(patch.clone(), -5.);
        let hits = |w: &ExplicitBeamsWorld| {
            w.continuous
                .as_ref()
                .unwrap()
                .curved_contact
                .as_ref()
                .unwrap()
                .impacts()
                .to_vec()
        };
        let observed = hits(&active);
        println!(
            "seam={ids:?} offset={offset} old={old} h={} hit={observed:?}",
            glass.t
        );
        assert!(hits(&control).is_empty());
        assert_eq!(observed.len(), 1);
        let (_, time, j) = observed[0];
        let r = reactions(x, tip, n);
        let masses = ids.map(|i| car.nodes[i].mass as f64);
        let mp = active.vehicles[1].nodes[0].mass as f64;
        let inv = 1. / mp
            + (0..4)
                .map(|i| r[i].length_squared() / masses[i])
                .sum::<f64>();
        let expected = 10. * n.dot(dir) / inv;
        let impulse = (active.vehicles[1].nodes[0].vel.as_dvec3() + 5. * dir) * mp;
        let forces = [0, 1, 2, 3].map(|i| {
            (active.vehicles[0].nodes[ids[i]].vel - control.vehicles[0].nodes[ids[i]].vel)
                .as_dvec3()
                * masses[i]
        });
        let err = (0..4)
            .map(|i| forces[i].distance(expected * r[i]))
            .fold(impulse.distance(expected * n), f64::max);
        let dp = impulse + forces.into_iter().sum::<DVec3>();
        let dl = tip.cross(impulse) + (0..4).map(|i| x[i].cross(forces[i])).sum::<DVec3>();
        assert!(
            err < 1e-6 && (expected - j).abs() < 1e-6 && (time - 0.0002).abs() < 2e-7,
            "{err} {expected} {j}"
        );
        assert!(dp.length() < 1e-6 && dl.length() < 1e-6);
        if offset == 0. {
            let reverse = trial(build(neighbor, face), -5.);
            assert_eq!(hits(&reverse).len(), 1);
            assert!((hits(&reverse)[0].2 - j).abs() < 1e-10);
            for i in ids {
                assert!(
                    reverse.vehicles[0].nodes[i]
                        .vel
                        .distance(active.vehicles[0].nodes[i].vel)
                        < 1e-6
                );
            }
        }
        let work = total_contact_work(&active);
        assert!(work.abs() < 1e-4 && total_contact_work(&control).abs() < 1e-4);
        active.step();
        assert!(hits(&active).is_empty());
        assert_eq!(active.continuous.as_ref().unwrap().total.ccd.unresolved, 0);
        strikes.push(json!({"offset":offset,"oldOwners":old,"time":time,"impulse":j,"expected":expected,"error":err,"work":work,"height":glass.t}));
    }
    json!({"ids":ids,"strikes":strikes})
}
