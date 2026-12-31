//! The front-end conversion fixes (`fe-import-camry-nhtsa.md` section 7) on the box car
//! (`tests/data/fe_import/box_car/`): a lump at its real extent keeps its FE mass, centre and
//! second moments exactly (`mass::lump_frame`); a lump stop has its gap (precompression
//! 1 - gap / L) and a yield no harder than the body beam it bears on. The box car has no
//! bumper: the bumper split is measured on the real models (`fleet_accept.py`).
use engine_softbody_authoring::authoring::fe_import::coarse::*;
use engine_softbody_authoring::authoring::fe_import::{lump_sag, reduce, summary::Summary};
use engine_vehiclegen::crash::Zone;
use glam::DVec3;
use std::path::PathBuf;
use std::sync::OnceLock;

fn summary() -> &'static Summary {
    static S: OnceLock<Summary> = OnceLock::new();
    S.get_or_init(|| Summary::load(&PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/data/fe_import/box_car")).unwrap())
}

fn reduced() -> &'static reduce::Reduced {
    static R: OnceLock<reduce::Reduced> = OnceLock::new();
    R.get_or_init(|| reduce::reduce(summary(), &reduce::Options::default()).unwrap())
}

#[test]
fn a_lump_at_its_extent_keeps_mass_centre_and_second_moments() {
    let (r, s) = (reduced(), summary());
    let f = r.report.mass.lumps.iter().find(|f| f.group == "engine").expect("an engine frame");
    // the FE side: every node of the parts the engine carries
    let ids: Vec<i64> = r.report.decisions.iter().filter(|d| d.host == "engine").map(|d| d.id).collect();
    let (mut m, mut c) = (0.0, DVec3::ZERO);
    let mut pts = Vec::new();
    for id in ids {
        let pi = s.part_index[&id];
        for i in s.part_nodes(pi) {
            if s.mass(i) > 0.0 {
                pts.push((s.pos(i), s.mass(i)));
                m += s.mass(i);
                c += s.pos(i) * s.mass(i);
            }
        }
    }
    c /= m;
    let fe2: Vec<f64> = (0..3).map(|k| pts.iter().map(|(p, w)| w * (p[k] - c[k]).powi(2)).sum::<f64>()).collect();
    // the coarse side: the engine part's nodes, as written
    let ns: Vec<_> = r.car.nodes.iter().filter(|n| n.part == "engine").collect();
    let cm: f64 = ns.iter().map(|n| n.mass).sum();
    let cc = ns.iter().map(|n| DVec3::from_array(n.pos) * n.mass).sum::<DVec3>() / cm;
    let co2: Vec<f64> = (0..3).map(|k| ns.iter().map(|n| n.mass * (n.pos[k] - cc[k]).powi(2)).sum::<f64>()).collect();
    println!("engine {} nodes: {cm:.3} kg against {m:.3}; centre {:.2} mm off; second moments {co2:?} against {fe2:?}; half extents {:?}, corners {:.2} kg, centre {:.2} kg", ns.len(), 1e3 * cc.distance(c), f.a, f.corner_kg, f.centre_kg);
    assert!((cm - m).abs() <= 1e-6 * m);
    // (the coarse car's positions are on a 0.1 mm grid)
    assert!(cc.distance(c) <= 2e-4, "centre {:.3} mm off", 1e3 * cc.distance(c));
    for k in 0..3 {
        assert!((co2[k] / fe2[k] - 1.0).abs() <= 2e-3, "axis {k}: {} against {}", co2[k], fe2[k]);
    }
    // the corners at the robust extent: the box covers 96 % of the mass on every axis
    for k in 0..3 {
        let inside: f64 = pts.iter().filter(|(p, _)| (p[k] - c[k]).abs() <= f.a[k] * 1.001).map(|x| x.1).sum();
        assert!(inside >= 0.9 * m, "axis {k}: {:.1} % of the mass inside the corners", 100.0 * inside / m);
    }
    assert!(ns.len() >= 9 && ns.len() <= 13);
}

#[test]
fn a_lump_stop_has_its_gap_and_yields_at_the_body() {
    let r = reduced();
    let car = &r.car;
    let engine: Vec<&str> = car.nodes.iter().filter(|n| n.part == "engine").map(|n| n.name.as_str()).collect();
    let stops: Vec<_> = car.beams.iter().filter(|b| b.part == "engine" && b.kind == BeamKind::Support).collect();
    let pos = |n: &str| DVec3::from_array(car.nodes.iter().find(|x| x.name == n).unwrap().pos);
    let mut gapped = 0;
    for b in &stops {
        let p = b.precompression.unwrap_or(1.0);
        let l = pos(&b.a).distance(pos(&b.b));
        // pushes only once shorter than p L: at rest (length L) it carries nothing
        assert!(p > 0.0 && p <= 1.0, "{}-{}: precompression {p}", b.a, b.b);
        gapped += (p < 1.0) as usize;
        let y = b.yield_n.expect("a stop's yield (Y11)");
        // no harder than the strongest beam at its body end
        let body = if engine.contains(&b.a.as_str()) { &b.b } else { &b.a };
        let strongest = car.beams.iter().filter(|o| (o.a == *body || o.b == *body) && o.kind == BeamKind::Normal && o.part != "engine").filter_map(|o| o.yield_n).fold(0.0, f64::max);
        assert!(y <= strongest + 1e-6, "{}-{}: yield {y} over {strongest}", b.a, b.b);
        let _ = l;
    }
    println!("engine stops {}: {gapped} with a gap", stops.len());
    assert!(stops.len() >= 36, "P8: {} stops", stops.len());
    assert!(gapped > 0, "no stop has a gap");
}

/// A cradle (its corners and centre) on
/// rail nodes: at each mount point two links from its nearest corners, and its centre tied to
/// the first carrier. `mounts` are (x, z) of the carrier nodes; each rail node is held by three
/// body beams to fixed body nodes. Returns the car and each beam's spring (N/m).
fn cradle_car(mounts: &[(f64, f64)]) -> (CoarseCar, Vec<f64>) {
    let mut car = CoarseCar {
        format: FORMAT,
        name: "cradle".into(),
        source: String::new(),
        parts: vec![
            CoarsePart { name: "body".into(), class: PartClass::Body, zone: Zone::Cabin, self_group: None },
            CoarsePart { name: "lump_cradle".into(), class: PartClass::Lump, zone: Zone::Other, self_group: None },
        ],
        nodes: Vec::new(),
        beams: Vec::new(),
        triangles: Vec::new(),
        wheels: Vec::new(),
        refs: Refs { origin: String::new(), back: String::new(), left: String::new(), up: String::new() },
        gauges: Vec::new(),
        expect: Expect { total_mass: 0.0 },
        tri_aero: None,
        friction: None,
        visual: None,
    };
    let mut ks = Vec::new();
    fn node(car: &mut CoarseCar, name: String, part: &str, p: [f64; 3], m: f64) {
        car.nodes.push(CoarseNode { name, part: part.into(), pos: p, mass: m, contact: false, zone: None });
    }
    fn beam(car: &mut CoarseCar, ks: &mut Vec<f64>, a: &str, b: &str, part: &str, k: f64) {
        car.beams.push(CoarseBeam { a: a.into(), b: b.into(), part: part.into(), kind: BeamKind::Normal, role: BeamRole::Structure, yield_n: None, break_n: None, k: Some(k), deform_limit: None, deform_limit_expansion: None, break_at_expansion: false, tension_yield_n: None, sheet_sites: None, break_group: None, deform_group: None, precompression: None });
        ks.push(k);
    }
    let mut corners = Vec::new();
    for x in [-0.5f64, 0.5] {
        for y in [0.15f64, 0.35] {
            for z in [-0.35f64, 0.45] {
                let name = format!("c{}", corners.len());
                node(&mut car, name.clone(), "lump_cradle", [x, y, z], 2.0);
                corners.push((name, DVec3::new(x, y, z)));
            }
        }
    }
    // 36 kg in all, as the 2001 Taurus's: a 120 kg centre on these 3e6 N/m diagonals (the
    // corners' node budget) sags 2.9 mm on its own lattice, the effect P16's solve sees
    node(&mut car, "cc".into(), "lump_cradle", [0.0, 0.25, 0.05], 20.0);
    let lump: Vec<String> = car.nodes.iter().map(|n| n.name.clone()).collect();
    for i in 0..lump.len() {
        for j in i + 1..lump.len() {
            beam(&mut car, &mut ks, &lump[i], &lump[j], "lump_cradle", 3e6);
        }
    }
    for (m, &(x, z)) in mounts.iter().enumerate() {
        let c = DVec3::new(1.1 * x, 0.45, z);
        let name = format!("r{m}");
        node(&mut car, name.clone(), "body", c.to_array(), 4.0);
        for (a, d) in [DVec3::new(0.0, 0.0, 0.4), DVec3::new(-0.3 * x.signum(), 0.3, 0.0), DVec3::new(0.0, 0.3, -0.2)].iter().enumerate() {
            let an = format!("a{m}_{a}");
            node(&mut car, an.clone(), "body", (c + *d).to_array(), 4.0);
            beam(&mut car, &mut ks, &name, &an, "body", 5e6);
        }
        let mut near = corners.clone();
        near.sort_by(|a, b| a.1.distance(c).total_cmp(&b.1.distance(c)));
        for (cn, _) in near.iter().take(2) {
            beam(&mut car, &mut ks, cn, &name, "lump_cradle", 1.5e6);
        }
    }
    beam(&mut car, &mut ks, "cc", "r0", "lump_cradle", 1.5e6);
    (car, ks)
}

/// Rulebook P16 on a cradle by formula and measured: on four mounts (the corners of its
/// footprint) its rigid sag is W / Σ k cos²θ over its links, and the static solve (its lattice
/// and the rails' nodes free) sags at least that and under 2.5 mm; on its two front mounts
/// alone (the 2001 Taurus cradle's FE joins to the body) the same cradle sags more.
#[test]
fn a_cradle_on_four_mounts_sags_under_the_limit() {
    let (car, ks) = cradle_car(&[(0.5, 0.45), (-0.5, 0.45), (0.5, -0.35), (-0.5, -0.35)]);
    let all = lump_sag::measure_k(&car, &ks);
    let s = all.iter().find(|s| s.group == "lump_cradle").expect("the cradle's sag");
    let pos = |n: &str| DVec3::from_array(car.nodes.iter().find(|x| x.name == n).unwrap().pos);
    let lump = |n: &str| n.starts_with('c');
    let kv: f64 = car
        .beams
        .iter()
        .zip(&ks)
        .filter(|(b, _)| lump(&b.a) != lump(&b.b))
        .map(|(b, k)| {
            let u = (pos(&b.b) - pos(&b.a)).normalize();
            k * u.y * u.y
        })
        .sum();
    let w = car.nodes.iter().filter(|n| n.part == "lump_cradle").map(|n| n.mass).sum::<f64>() * 9.81;
    println!("four mounts: rigid {:.3} mm (formula {:.3}), measured {:.3} mm at {}", s.rigid_m * 1e3, w / kv * 1e3, s.sag_m * 1e3, s.at);
    assert!((s.rigid_m - w / kv).abs() <= 1e-9 * s.rigid_m);
    assert!(s.sag_m >= s.rigid_m && s.sag_m <= lump_sag::SAG_MAX, "{} mm", s.sag_m * 1e3);
    let (car2, ks2) = cradle_car(&[(0.5, 0.45), (-0.5, 0.45)]);
    let all2 = lump_sag::measure_k(&car2, &ks2);
    let s2 = all2.iter().find(|s| s.group == "lump_cradle").unwrap();
    println!("two front mounts: rigid {:.3} mm, measured {:.3} mm at {}", s2.rigid_m * 1e3, s2.sag_m * 1e3, s2.at);
    // more, or no static solution at all (five links: a mechanism)
    assert!(!(s2.sag_m <= s.sag_m), "{} mm on two against {} on four", s2.sag_m * 1e3, s.sag_m * 1e3);
}

#[test]
fn passive_sheet_sites_cannot_silently_lose_a_support() {
    let mut car = reduced().car.clone();
    let indices: Vec<_> = car.beams.iter().enumerate()
        .filter(|(_, b)| b.kind == BeamKind::Normal && b.break_group.is_none() && b.part == "body")
        .take(5).map(|(i, _)| i).collect();
    assert_eq!(indices.len(), 5);
    for (i, &j) in indices.iter().enumerate() {
        let b = &mut car.beams[j];
        b.yield_n = Some(500.);
        b.deform_limit_expansion = Some(0.32);
        b.break_at_expansion = true;
        b.sheet_sites = Some(SheetSites::Edge(format!("edge{i}")));
    }
    let tie = indices[4];
    car.beams[tie].sheet_sites = Some(SheetSites::Follows(vec!["edge0".into(), "edge1".into(), "edge2".into()]));
    car.validate().unwrap();
    car.beams[tie].sheet_sites = Some(SheetSites::Follows((0..4).map(|i| format!("edge{i}")).collect()));
    car.validate().unwrap();
    for bad in [vec![], vec![0, 0], vec![4], vec![0, 1, 2, 3, 1]] {
        car.beams[tie].sheet_sites = Some(SheetSites::Follows(bad.iter().map(|i| format!("edge{i}")).collect()));
        assert!(car.validate().unwrap_err().contains("distinct sheet sites"));
    }
}
