//! Reuse the stock launch and evaluate an independent finite-difference
//! prediction for each reaction. Keep the unmodified car as the control.
use super::*;
use engine_softbody::skin_point::ProbeContact;

#[test]
#[ignore = "stock midsize windshield with an experimental contact patch"]
fn first_impact() {
    assert!(
        std::env::var_os("KIT_CORNER_RIG").is_some(),
        "Use intact_openings for fresh generation or set KIT_CORNER_RIG for this standalone check"
    );
    let (car, vis) = load();
    let dir = std::env::var_os("RUBBLE_LAB_OUT").map(std::path::PathBuf::from);
    measure(&car, &vis, dir.as_deref());
}

pub(super) fn measure(car: &ExplicitBeams, vis: &ShowcaseVisual, dir: Option<&std::path::Path>) {
    let unit = vis
        .units
        .iter()
        .position(|u| u.name == "glass_windshield_c")
        .unwrap() as u32;
    let mesh: Vec<_> = vis
        .indices
        .chunks_exact(3)
        .filter(|f| f.iter().all(|&i| vis.unit[i as usize] == unit))
        .map(|f| [0, 1, 2].map(|i| Vec3::from(vis.positions[f[i] as usize]).as_dvec3()))
        .collect();
    let cloud: Vec<_> = vis
        .positions
        .iter()
        .zip(&vis.unit)
        .filter(|(_, u)| **u == unit)
        .map(|(p, _)| Vec3::from(*p))
        .collect();
    let centre = cloud.iter().copied().sum::<Vec3>() / (cloud.len() as f32);
    let surface = engine_softbody::explicit_contact::contact_surface_positions(car);
    let (_, face, ids) = car
        .triangles
        .iter()
        .enumerate()
        .filter(|(j, t)| {
            !car.tri_torn(*j)
                && !car.tri_anti_only(*j)
                && t.nodes.iter().all(|&v| !car.is_retired(v as usize))
        })
        .filter_map(|(j, t)| {
            let ids = t.nodes.map(|i| i as usize);
            ray(centre, Vec3::Z, ids.map(|i| surface[i] + car.origin)).map(|r| (r.t, j, ids))
        })
        .max_by(|a, b| a.0.total_cmp(&b.0))
        .unwrap();
    let patch = ProbeContact::new(std::slice::from_ref(car), 0, face, mesh.clone());
    let mut records = vec![];
    let x = ids.map(|i| (car.origin + car.nodes[i].pos).as_dvec3());
    assert!(ids.iter().all(|&i| surface[i] == car.nodes[i].pos));
    for lane in [-0.075, 0.075] {
        let p = centre + Vec3::X * lane;
        let [inner, outer] = crossings(p, &mesh);
        let point = p + outer.t * Vec3::Z;
        let trial = |speed| {
            let mut w = launch(car, point, Vec3::Z, speed);
            w.continuous.as_mut().unwrap().curved_contact = Some(patch.clone());
            w.step();
            w
        };
        let control = trial(5.);
        assert!(control
            .continuous
            .as_ref()
            .unwrap()
            .curved_contact
            .as_ref()
            .unwrap()
            .impact()
            .is_none());
        assert_eq!(control.vehicles[1].nodes[0].vel, 5. * Vec3::Z);
        assert!(total_contact_work(&control).abs() < 1e-4);

        let mut actual = trial(-5.);
        let mut stock = hit(car, point, Vec3::Z, -5.);
        let impulse = verify_transfer(car, ids, point, outer.n, &actual, &control);
        let fresh = launch(car, point, Vec3::Z, -5.);
        let start = clearance(&fresh, x, ids, &mesh);
        let mut path = vec![json!({"ms":0.,"skin":start,"stock":start})];
        let (toi, _) = actual
            .continuous
            .as_ref()
            .unwrap()
            .curved_contact
            .as_ref()
            .unwrap()
            .impact()
            .unwrap();
        let count = (((outer.t - inner.t) + 0.002) / (STEP * 5.)).ceil() as usize;
        for tick in 1..=count {
            if tick > 1 {
                actual.step();
                stock.step();
            }
            let g = clearance(&actual, x, ids, &mesh);
            let flat = clearance(&stock, x, ids, &mesh);
            // At every recorded endpoint, the point is outside the moving
            // outer skin and the glass carrier remains live and intact.
            assert!(g[0] > 0. && g[1] > 0. && !actual.vehicles[0].tri_torn(face));
            assert!(total_contact_work(&actual).abs() < 1e-4);
            assert_eq!(actual.continuous.as_ref().unwrap().total.ccd.unresolved, 0);
            path.push(json!({"ms":tick as f32*STEP*1e3, "skin":g, "stock":flat}));
        }
        let final_stock = clearance(&stock, x, ids, &mesh);
        println!(
            "lane={lane}, curved vs stock outer/inner signed clearance (m): {:?} / {:?}, work={} J",
            clearance(&actual, x, ids, &mesh),
            final_stock,
            total_contact_work(&actual)
        );
        records.push(json!({"lane":lane,"impactMs":toi*1e3,"path":path,"impulse":impulse,"ids":ids,"work":total_contact_work(&actual)}));
    }
    if let Some(dir) = dir {
        std::fs::create_dir_all(dir).unwrap();
        let raw = serde_json::to_string_pretty(&records).unwrap();
        std::fs::write(dir.join("curved.json"), &raw).unwrap();
        std::fs::write(
            dir.join("curved.html"),
            include_str!("curved.html").replace("__DATA__", &raw),
        )
        .unwrap();
    }
}

fn crossings(p: Vec3, mesh: &[[DVec3; 3]]) -> [Ray; 2] {
    let mut hits: Vec<_> = mesh
        .iter()
        .filter_map(|&f| ray(p, Vec3::Z, f.map(|q| q.as_vec3())))
        .collect();
    hits.sort_by(|a, b| a.t.total_cmp(&b.t));
    hits.try_into().expect("two glass surfaces")
}

// Cast along the launch axis at the current point, using the actual
// carrier motion. The closest outer facet can change during glancing exit.
fn clearance(
    w: &ExplicitBeamsWorld,
    x: [DVec3; 3],
    ids: [usize; 3],
    mesh: &[[DVec3; 3]],
) -> [f32; 2] {
    let car = &w.vehicles[0];
    let y = ids.map(|i| (car.origin + car.nodes[i].pos).as_dvec3());
    let transform = basis(y) * basis(x).inverse();
    let moved: Vec<_> = mesh
        .iter()
        .map(|f| f.map(|p| y[0] + transform * (p - x[0])))
        .collect();
    let p = w.vehicles[1].origin + w.vehicles[1].nodes[0].pos;
    let [inside, outside] = crossings(p, &moved);
    let local = basis(y).inverse() * ((p + outside.t * Vec3::Z).as_dvec3() - y[0]);
    assert!(local.x > 0. && local.y > 0. && local.x + local.y < 1.);
    [-outside.t * outside.n.z, -inside.t * inside.n.z]
}

// Geometric oracle, independent of SkinPoint and its analytic Jacobian.
// Express the rest witness in the basis [edge,edge,unit normal]. Transport
// those coordinates with the three nodes and differentiate numerically.
fn basis([a, b, c]: [DVec3; 3]) -> glam::DMat3 {
    glam::DMat3::from_cols(b - a, c - a, (b - a).cross(c - a).normalize())
}
fn pullback(x: [DVec3; 3], p: DVec3, n: DVec3) -> [DVec3; 3] {
    let local = basis(x).inverse() * (p - x[0]);
    [0, 1, 2].map(|i| {
        let mut r = DVec3::ZERO;
        for k in 0..3 {
            let f = |h: f64| {
                let mut q = x;
                q[i][k] += h;
                (q[0] + basis(q) * local).dot(n)
            };
            let eps = 1e-6;
            r[k] = (f(-eps) - f(eps)) / (2. * eps);
        }
        r
    })
}

fn verify_transfer(
    car: &ExplicitBeams,
    ids: [usize; 3],
    point: Vec3,
    normal: Vec3,
    actual: &ExplicitBeamsWorld,
    withdrawal: &ExplicitBeamsWorld,
) -> f64 {
    let x = ids.map(|i| (car.origin + car.nodes[i].pos).as_dvec3());
    let p = point.as_dvec3();
    let n = normal.as_dvec3().normalize();
    let r = pullback(x, p, n);
    let mass = actual.vehicles[1].nodes[0].mass as f64;
    let m = ids.map(|i| car.nodes[i].mass as f64);
    let inv = 1. / mass + (0..3).map(|k| r[k].length_squared() / m[k]).sum::<f64>();
    let expected = 10. * n.z / inv;
    let (time, j) = actual
        .continuous
        .as_ref()
        .unwrap()
        .curved_contact
        .as_ref()
        .unwrap()
        .impact()
        .unwrap();
    // The withdrawal control subtracts the free kick without requiring
    // stock contact to keep missing the windshield in future builds.
    let impulse = |v: usize, i: usize| {
        let a = actual.vehicles[v].nodes[i];
        let b = withdrawal.vehicles[v].nodes[i];
        (a.vel - b.vel).as_dvec3() * a.mass as f64
    };
    let hit = impulse(1, 0) + 10. * DVec3::Z * mass;
    let forces = ids.map(|i| impulse(0, i));
    let dp = hit + forces.into_iter().sum::<DVec3>();
    let dl = p.cross(hit) + (0..3).map(|k| x[k].cross(forces[k])).sum::<DVec3>();
    let error = (0..3)
        .map(|k| forces[k].distance(expected * r[k]))
        .fold(hit.distance(expected * n), f64::max);
    println!("Impact time {time:.9} s, expected {expected:.9} N s, measured {:.9} N s, max reaction error {error:.2e} N s, Δp {dp}, ΔL {dl}",hit.length());
    // A micrometre of intersection roundoff at 5 m/s. The f32
    // velocity subtraction permits 1 µN s on these mobile masses.
    assert!((time - 0.001 / 5.).abs() < 2e-7);
    assert!((j - expected).abs() < 1e-6 && error < 1e-6);
    assert!(dp.length() < 1e-6 && dl.length() < 1e-6);
    // The post-impact impulse contributes only to the remaining drift.
    let drift = (actual.vehicles[1].nodes[0].pos - withdrawal.vehicles[1].nodes[0].pos).as_dvec3()
        + 10. * STEP as f64 * DVec3::Z;
    assert!(drift.distance(hit / mass * (STEP as f64 - time)) < 1e-6);
    hit.length()
}
