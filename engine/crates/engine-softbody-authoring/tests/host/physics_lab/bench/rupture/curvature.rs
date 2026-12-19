//! Project the two actual surfaces into the prism of a single carrier.
//! A lower bound on unavoidable registration error is independent of
//! where a fitter might try to put that carrier's corners.
use super::*;
use engine_softbody::skin_point::SkinPoint;
type Face = [DVec3; 3];

fn cross([a, b, c]: Face) -> DVec3 {
    (b - a).cross(c - a)
}

// Sutherland-Hodgman in the prism of the support triangle. All heights
// vary affinely within a rendered facet, so extrema occur at clipped vertices.
fn clip(face: Face, support: Face) -> Vec<DVec3> {
    let n = cross(support).normalize();
    let mut poly = face.to_vec();
    for i in 0..3 {
        let a = support[i];
        let inward = n.cross(support[(i + 1) % 3] - a);
        let Some(mut p) = poly.last().copied() else {
            break;
        };
        let mut next = Vec::new();
        for q in poly {
            let (u, v) = ((p - a).dot(inward), (q - a).dot(inward));
            if (u >= 0.) != (v >= 0.) {
                next.push(p.lerp(q, u / (u - v)))
            }
            if v >= 0. {
                next.push(q)
            }
            p = q;
        }
        poly = next;
    }
    poly
}

fn section(mesh: &[Face], point: DVec3, n: DVec3) -> [f64; 2] {
    let mut heights = vec![];
    for &f in mesh {
        let [a, b, c] = f;
        let det = cross(f).dot(n);
        if det.abs() < 1e-14 {
            continue;
        }
        if [a, b, c]
            .into_iter()
            .zip([b, c, a])
            .all(|(p, q)| (p - point).cross(q - point).dot(n) / det >= -1e-10)
        {
            heights.push((a - point).dot(cross(f)) / det);
        }
    }
    heights.sort_by(f64::total_cmp);
    heights.dedup_by(|a, b| (*a - *b).abs() < 1e-8);
    heights
        .try_into()
        .expect("sample must intersect both skins")
}

// A plane's height at an interior point equals the weighted sum of its
// heights at the corners. If the admissible intervals miss by d, even
// expanding all four intervals by epsilon requires 2 epsilon >= d.
fn bound(corners: [[f64; 2]; 3], w: [f64; 3], inside: [f64; 2]) -> f64 {
    let h = [0, 1].map(|k| (0..3).map(|i| corners[i][k] * w[i]).sum::<f64>());
    0.5 * (inside[0] - h[1]).max(h[0] - inside[1]).max(0.)
}

#[test]
fn affine_and_bowed_controls() {
    let f = [DVec3::ZERO, DVec3::X, DVec3::Y];
    let p = clip([DVec3::X * 2., DVec3::Y * 2., DVec3::ZERO], f);
    let area = p
        .iter()
        .zip(p.iter().cycle().skip(1))
        .map(|(x, y)| x.cross(*y).z)
        .sum::<f64>()
        * 0.5;
    assert_eq!(area, 0.5);
    let w = [0.5, 0.25, 0.25];
    let corners = [[0., 1.], [1., 2.], [3., 4.]];
    assert_eq!(bound(corners, w, [1., 2.]), 0.);
    assert_eq!(bound(corners, w, [5., 6.]), 1.5);
    assert_eq!(bound(corners, w, [-3., -2.]), 1.5);
}

fn trial(x: Face, m: [f64; 3], p: DVec3, n: DVec3) -> serde_json::Value {
    // Reference row for a 5 g probe arriving along the vehicle axis.
    // This is a single witness at touch, not a world step or CCD proof.
    let carrier = SkinPoint::bind(x, p).unwrap();
    let row = carrier.normal_row(x, n).unwrap();
    assert!(p.distance(row.point) < 1e-10);
    let probe = -5. * DVec3::Z;
    let mass = 0.005;
    let before = row.speed(probe, [DVec3::ZERO; 3]);
    assert!(before < 0.);
    let j = row.elastic_impulse(before, mass, m).unwrap();
    let v = probe + j * n / mass;
    let nodes = [0, 1, 2].map(|i| row.reaction[i] * j / m[i]);
    let energy = mass * (v.length_squared() - probe.length_squared()) / 2.
        + (0..3)
            .map(|i| m[i] * nodes[i].length_squared() / 2.)
            .sum::<f64>();
    let dp = mass * (v - probe) + (0..3).map(|i| nodes[i] * m[i]).sum::<DVec3>();
    let dl =
        p.cross(mass * (v - probe)) + (0..3).map(|i| x[i].cross(m[i] * nodes[i])).sum::<DVec3>();
    let after = row.speed(v, nodes);
    assert!(dp.length() < 1e-12 && dl.length() < 1e-12 && energy.abs() < 1e-12);
    assert!((before + after).abs() < 1e-12 && after > 0.);
    assert_eq!(row.elastic_impulse(after, mass, m), Some(0.));
    json!({"point":p.to_array(),"normal":n.to_array(),"impulse_ns":j,"energy_change_j":energy,
        "momentum_change":dp.to_array(),"angular_momentum_change":dl.to_array(),
        "before_mps":before,"after_mps":after})
}

#[test]
#[ignore = "standalone diagnostic on the stock midsize export in KIT_CORNER_RIG"]
fn windscreen_plane_bound() {
    assert!(std::env::var_os("KIT_CORNER_RIG").is_some(), "Run intact_openings to generate a fresh kit or set KIT_CORNER_RIG for this standalone check");
    let (car, vis) = load();
    measure(&car, &vis, None);
}

pub(super) fn measure(car: &ExplicitBeams, vis: &ShowcaseVisual, output: Option<&std::path::Path>) {
    let unit = vis
        .units
        .iter()
        .position(|u| u.name == "glass_windshield_c")
        .unwrap() as u32;
    let mesh: Vec<Face> = vis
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
    let (_, mut ids) = car
        .triangles
        .iter()
        .enumerate()
        .filter(|(i, _)| !car.tri_torn(*i) && !car.tri_anti_only(*i))
        .filter_map(|(_, t)| {
            let ids = t.nodes.map(|i| i as usize);
            ray(centre, Vec3::Z, ids.map(|i| surface[i] + car.origin)).map(|r| (r.t, ids))
        })
        .max_by(|a, b| a.0.total_cmp(&b.0))
        .unwrap();
    let top = (0..3)
        .max_by(|&i, &j| surface[ids[i]].y.total_cmp(&surface[ids[j]].y))
        .unwrap();
    ids.rotate_left(top);
    let x = ids.map(|i| (surface[i] + car.origin).as_dvec3());
    let n = cross(x).normalize();
    assert!(n.z > 0.);
    let area = 0.5 * cross(x).length();
    let (mut low, mut high) = (f64::INFINITY, f64::NEG_INFINITY);
    let mut sides = [0.; 2];
    for &face in &mesh {
        let poly = clip(face, x);
        if poly.len() < 3 {
            continue;
        }
        for &p in &poly {
            let h = (p - x[0]).dot(n);
            low = low.min(h);
            high = high.max(h);
        }
        let a = 0.5
            * poly
                .iter()
                .zip(poly.iter().cycle().skip(1))
                .map(|(a, b)| (*a - x[0]).cross(*b - x[0]).dot(n))
                .sum::<f64>();
        sides[usize::from(a > 0.)] += a.abs();
    }
    // This projected-area check independently integrates both sides.
    // It verifies coverage accounting, not suitability of the flat plate.
    assert!(sides.into_iter().all(|v| (v - area).abs() < area * 1e-8));
    assert!(low.is_finite() && high.is_finite());
    let corners = x.map(|p| section(&mesh, p, n));
    let mid = x[0].lerp((x[1] + x[2]) / 2., 0.5);
    let sample = section(&mesh, mid, n);
    let lower = bound(corners, [0.5, 0.25, 0.25], sample);
    println!("support={ids:?} area={area} sides={sides:?} heights={low}..{high} corners={corners:?} middle={sample:?} lower={lower}");
    // Use the two same visible witnesses as the free launches, away
    // from the crease where two adjacent outer facets have different normals.
    let hits = [-0.075, 0.075].map(|offset| {
        let p = centre + Vec3::X * offset;
        let a = mesh
            .iter()
            .filter_map(|&f| ray(p, Vec3::Z, f.map(|q| q.as_vec3())))
            .max_by(|a, b| a.t.total_cmp(&b.t))
            .unwrap();
        let point = (p + a.t * Vec3::Z).as_dvec3();
        trial(
            x,
            ids.map(|i| car.nodes[i].mass as f64),
            point,
            a.n.as_dvec3().normalize(),
        )
    });
    println!("virtual samples {hits:?}");
    if let Some(dir) = output {
        std::fs::create_dir_all(dir).unwrap();
        let profile: Vec<_> = (0..=40)
            .map(|i| section(&mesh, x[0].lerp((x[1] + x[2]) * 0.5, i as f64 / 40.), n))
            .collect();
        let data = json!({"node_indices":ids,"support":x.map(|p|p.to_array()),"projected_area_m2":area,
            "projected_sides_m2":sides,"range_m":[low,high],"corners_m":corners,"mid_m":sample,
            "plane_error_lower_bound_m":lower,"isolated_contacts":hits,"profile_m":profile});
        let html = include_str!("curvature.html").replace("__DATA__", &data.to_string());
        std::fs::write(dir.join("curvature.html"), html).unwrap();
        std::fs::write(
            dir.join("curvature.json"),
            serde_json::to_vec_pretty(&data).unwrap(),
        )
        .unwrap();
    }
}
