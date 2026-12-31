//! Locate the S11 whole-skin lamp failure on an existing midsize export.
//! Use the same environment as kit_bumper and run this ignored test. It
//! reports raw lens motion before visual cuts. Keep the original gate.
mod kit_corner_fixture;

use engine_softbody::crash_reference::{self as cr, Contact, CpuRunner, Jitter, Runner};
use engine_softbody::explicit_skin::closest_on_triangle;
use engine_softbody_authoring::{crash_templates, flexskin};
use glam::Vec3;

// A triangle can straddle the wall corner with every node outside.
// Clip against the open box, including both limits along each axis.
fn crosses(tri: [Vec3; 3], centre: Vec3, half: Vec3) -> bool {
    let mut poly = tri.to_vec();
    for axis in 0..3 {
        for sign in [-1., 1.] {
            let distance = |p: Vec3| half[axis] - sign * (p[axis] - centre[axis]);
            let mut next = Vec::new();
            let mut last = *poly.last().unwrap();
            for &p in &poly {
                let (a, b) = (distance(last), distance(p));
                if (a > 0.) != (b > 0.) {
                    next.push(last.lerp(p, a / (a - b)));
                }
                if b > 0. {
                    next.push(p);
                }
                last = p;
            }
            if next.is_empty() {
                return false;
            }
            poly = next;
        }
    }
    true
}

#[test]
fn finite_corner_can_cut_an_edge_with_no_node_inside() {
    let a = Vec3::new(1.2, 0., 0.5);
    let b = Vec3::new(0.5, 0., 1.2);
    assert!(crosses([a, b, a + Vec3::Y], Vec3::ZERO, Vec3::ONE));
    assert!(!crosses(
        [a, b, a + Vec3::Y].map(|p| p + Vec3::splat(0.2)),
        Vec3::ZERO,
        Vec3::ONE
    ));
    assert!(!crosses(
        [Vec3::X, Vec3::X + Vec3::Y, Vec3::X + Vec3::Z],
        Vec3::ZERO,
        Vec3::ONE
    ));
}

#[test]
#[ignore = "requires a midsize export with independent headlamps"]
fn lens_vs_live_faces() {
    let name = "kit_midsize";
    let files = kit_corner_fixture::files();
    let car = crash_templates::template_from_files(name, &files).unwrap();
    let skin =
        flexskin::SkinBytes::parse(&files.iter().find(|(p, _)| p.ends_with(".rskin")).unwrap().1)
            .unwrap();
    let ids: Vec<_> = skin
        .nodes
        .iter()
        .map(|n| {
            car.desc
                .nodes
                .iter()
                .position(|node| &node.name == n)
                .unwrap()
        })
        .collect();
    let s = cr::get("S11").unwrap();
    let (family, base) = s.family().unwrap();
    let values = family
        .parse_onto(
            base,
            &[
                ("car".into(), name.into()),
                ("speed".into(), "108".into()),
                ("overlap".into(), "0.5".into()),
            ],
        )
        .unwrap();
    let templates = cr::Templates::from([(name.to_string(), car)]);
    let mut built = s
        .with_values(&values)
        .unwrap()
        .build(&templates, Jitter::run(0), Contact::Edge)
        .unwrap();
    built.fleet[0].series_bar = true;
    assert_eq!(built.layout.yaw_of(0), 0.);
    let (centre, half) = built.layout.boxes[0];
    let depth = |p: Vec3| (half - (p - centre).abs()).min_element();
    let mut runner = CpuRunner::new(&built);
    let mut samples = Vec::new();
    for ms in (-100..=400).step_by(4) {
        let f = runner.sample().unwrap();
        let nodes = ids.iter().map(|&i| f.pos[0][i]).collect::<Vec<_>>();
        let body = &runner.0.vehicles[0];
        let mut faces = Vec::new();
        for (i, t) in body.triangles.iter().enumerate() {
            if body.tri_anti_only(i)
                || body.tri_dead.get(i) == Some(&true)
                || t.nodes.iter().any(|&n| body.is_retired(n as usize))
            {
                continue;
            }
            faces.push(t.nodes);
        }
        samples.push((ms, nodes, faces));
        if ms < 400 {
            runner.frame(cr::SAMPLE_STEPS).unwrap();
        }
    }
    println!(
        "Edge contact work {:?} J, tyre wall {:?}, box {:?} {:?}",
        runner.contact_removed(),
        runner.0.vehicles[0].drive.as_ref().unwrap().tyre_wall,
        centre,
        half
    );
    for side in ["l", "r"] {
        let lamp = format!("headlamp_{side}");
        let part = templates[name]
            .desc
            .part(&format!("{name}_{lamp}"))
            .unwrap();
        let belongs = |tri: &&[u32; 3]| tri.iter().all(|n| part.nodes.contains(n));
        let in_skin = |i: u32| ids.iter().position(|&id| id == i as usize).unwrap();
        let vertices = skin
            .mesh(&format!("{lamp}_lens"))
            .unwrap()
            .verts()
            .collect::<Vec<_>>();
        assert!(!vertices.is_empty(), "{lamp} has no lens vertices");
        assert!(
            samples[0].2.iter().any(|t| belongs(&t)),
            "{lamp} starts without collision faces"
        );
        let mut peak = (f32::NEG_INFINITY, 0, 0, Vec3::ZERO);
        let mut node_peak = f32::NEG_INFINITY;
        let mut hits = Vec::new();
        let mut min_faces = usize::MAX;
        for (k, (ms, nodes, faces)) in samples.iter().enumerate() {
            for &n in &part.nodes {
                node_peak = node_peak.max(depth(nodes[in_skin(n)]));
            }
            let tris = faces.iter().filter(belongs).collect::<Vec<_>>();
            min_faces = min_faces.min(tris.len());
            if tris
                .iter()
                .any(|t| crosses(t.map(|i| nodes[in_skin(i)]), centre, half))
            {
                hits.push(*ms);
            }
            for (i, v) in vertices.iter().enumerate() {
                let p = flexskin::eval(&v.w, v.off, v.nrm, nodes).0;
                assert!(p.is_finite());
                if depth(p) > peak.0 {
                    peak = (depth(p), k, i, p);
                }
            }
        }
        let (d, k, index, p) = peak;
        let (ms, nodes, faces) = &samples[k];
        let v = &vertices[index];
        let support = flexskin::eval(&v.w, [0.; 3], v.nrm, nodes).0;
        let rest = flexskin::eval(&v.w, v.off, v.nrm, &samples[0].1).0;
        let gap = |p: Vec3, q: &[Vec3], faces: &[[u32; 3]]| {
            faces
                .iter()
                .filter(belongs)
                .map(|t| {
                    let [a, b, c] = t.map(|i| q[in_skin(i)]);
                    p.distance(closest_on_triangle(p, a, b, c).0)
                })
                .fold(f32::INFINITY, f32::min)
        };
        println!("{lamp} peak {:.1} mm @ {ms} ms vertex {index}, peak of nodes {:.1} mm, min faces {min_faces}, crossing frames {hits:?}",d*1e3,node_peak*1e3);
        println!("lens {p:?} support {support:?}, support depth {:.1} mm offset {:.1} mm, face gap rest {:.1} mm current {:.1} mm",depth(support)*1e3,p.distance(support)*1e3,gap(rest,&samples[0].1,&samples[0].2)*1e3,gap(p,nodes,faces)*1e3);
        let (j, w, _, _) = *v.w.iter().max_by(|a, b| a.1.total_cmp(&b.1)).unwrap();
        let j = j as usize;
        let incident = samples[0]
            .2
            .iter()
            .filter(belongs)
            .filter(|t| t.contains(&(ids[j] as u32)))
            .count();
        let worst = vertices
            .iter()
            .map(|v| {
                let p = flexskin::eval(&v.w, v.off, v.nrm, &samples[0].1).0;
                gap(p, &samples[0].1, &samples[0].2)
            })
            .fold(0., f32::max);
        println!("strongest node {} {:.1}% weight, {} rest faces, {:.1} mm from lens point. Maximum lens gap at rest {:.1} mm",
                 skin.nodes[j], w*100., incident, rest.distance(samples[0].1[j])*1000., worst*1000.);
    }
}
