//! The front-end conversion fixes (`fe-import-camry-nhtsa.md` section 7) on the box car
//! (`tests/data/fe_import/box_car/`): a lump at its real extent keeps its FE mass, centre and
//! second moments exactly (`mass::lump_frame`); a lump stop has its gap (precompression
//! 1 - gap / L) and a yield no harder than the body beam it bears on. The box car has no
//! bumper: the bumper split is measured on the real models (`fleet_accept.py`).
use engine_softbody_authoring::authoring::fe_import::{coarse::BeamKind, reduce, summary::Summary};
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
