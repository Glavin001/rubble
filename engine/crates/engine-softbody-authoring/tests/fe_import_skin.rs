//! The collision skin (`fe_import::skin`) on the committed box car summary
//! (`tests/data/fe_import/box_car/`): every skin hard rule of the lint passes on the surface
//! skin (no fallback to the hull); the skin follows the car, not its convex hull (the hood's
//! triangles lie on the hood, 0.47 m under the roof, and the roof's inside the cabin's width,
//! narrower than the doors); the FE outer surface lies near the skin; each door has its own
//! patch and is an opening of the body's; the same skin twice. Parking 1 s within 5 mm and a
//! 30 km/h wall creating no energy are `fe_import_reduce`'s tests, on this same skin.
//!
//! `cargo test --release -p engine-softbody-authoring --test fe_import_skin -- --nocapture`

use engine_softbody_authoring::authoring::fe_import::{self, reduce, summary::Summary};
use engine_softbody_authoring::authoring::lint::Level;
use glam::DVec3;
use std::collections::HashMap;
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

/// The skin's triangles as (part, three corners).
fn skin() -> Vec<(String, [DVec3; 3])> {
    let c = &reduced().car;
    let at: HashMap<&str, DVec3> = c.nodes.iter().map(|n| (n.name.as_str(), DVec3::from_array(n.pos))).collect();
    c.triangles.iter().map(|t| (t.part.clone(), [0, 1, 2].map(|k| at[t.nodes[k].as_str()]))).collect()
}

/// The highest skin point straight under (x, z), if any (a vertical line down).
fn top(tris: &[(String, [DVec3; 3])], x: f64, z: f64) -> Option<f64> {
    let mut best: Option<f64> = None;
    for (_, [a, b, c]) in tris {
        let (u, v, w) = (DVec3::new(a.x, 0.0, a.z), DVec3::new(b.x, 0.0, b.z), DVec3::new(c.x, 0.0, c.z));
        let p = DVec3::new(x, 0.0, z);
        let area = (v - u).cross(w - u).y;
        if area.abs() < 1e-12 {
            continue;
        }
        let l1 = (w - v).cross(p - v).y / area;
        let l2 = (u - w).cross(p - w).y / area;
        let l3 = 1.0 - l1 - l2;
        if l1 >= 0.0 && l2 >= 0.0 && l3 >= 0.0 {
            let y = l1 * a.y + l2 * b.y + l3 * c.y;
            best = Some(best.map_or(y, |q: f64| q.max(y)));
        }
    }
    best
}

#[test]
fn every_skin_hard_rule_passes_on_the_surface_skin() {
    let r = reduced();
    let k = &r.report.skin;
    println!("skin: {}; {} triangles (v1 hull {}); left out {:?}", k.method, k.triangles, k.hull_triangles, k.left_out);
    assert_eq!(k.method, "surface", "fell back: {:?}", k.failing);
    assert!(k.failing.is_empty(), "{:?}", k.failing);
    let conv = fe_import::convert(&r.car.to_json()).unwrap();
    for rule in ["skin_winding", "skin_facing", "skin_self_crossing", "skin_clearance", "skin_holes", "rest_penetration"] {
        let f = conv.gate.findings.iter().find(|f| f.rule == rule).unwrap_or_else(|| panic!("no finding {rule}"));
        println!("{rule}: {:?} {}", f.level, f.value);
        assert_ne!(f.level, Level::Fail, "{rule}: {} {:?}", f.value, f.offenders);
    }
    // a patch per part: every triangle's corners are its own part's nodes
    let part: HashMap<&str, &str> = r.car.nodes.iter().map(|n| (n.name.as_str(), n.part.as_str())).collect();
    for t in &r.car.triangles {
        assert!(t.nodes.iter().all(|n| part[n.as_str()] == t.part), "{:?} of {}", t.nodes, t.part);
    }
}

#[test]
fn the_skin_follows_the_hood_and_the_roof_not_a_hull() {
    // the deck: hood flat at y 0.9 (z 0.55 to 0.9, |x| < 0.7), roof at 1.37 (z -0.65 to
    // -2.4, |x| < 0.7), doors at |x| 0.85; the hull spans from the roof's front edge to the
    // hood's nose, 0.1-0.4 m above the hood
    let tris = skin();
    let hood: Vec<_> = tris.iter().filter(|t| t.0 == "hood").cloned().collect();
    assert!(!hood.is_empty());
    for (_, c) in &hood {
        for p in c {
            assert!((p.y - 0.9).abs() <= 0.03, "hood skin corner at {p:?}");
        }
    }
    let mut n = 0;
    for x in [-0.4, 0.0, 0.4] {
        for z in [0.2, 0.45, 0.7] {
            if let Some(y) = top(&tris, x, z) {
                println!("over the hood ({x}, {z}): skin at {y:.3}");
                assert!((y - 0.9).abs() <= 0.03, "over the hood at ({x}, {z}) the skin is at {y:.3}, not the hood's 0.9");
                n += 1;
            }
        }
    }
    assert!(n >= 6, "the hood's skin covers {n} of 9 probes");
    let mut m = 0;
    for x in [-0.4, 0.0, 0.4] {
        for z in [-1.0, -1.5, -2.0] {
            if let Some(y) = top(&tris, x, z) {
                assert!((y - 1.37).abs() <= 0.03, "over the roof at ({x}, {z}) the skin is at {y:.3}");
                m += 1;
            }
        }
    }
    assert!(m >= 6, "the roof's skin covers {m} of 9 probes");
    // the roof's skin keeps to the cabin's width (pillars at |x| 0.79), inside the doors'
    for (part, c) in &tris {
        if part == "body" && c.iter().all(|p| p.y > 1.25) {
            assert!(c.iter().all(|p| p.x.abs() <= 0.79 + 0.03), "roof skin wider than the cabin: {c:?}");
        }
    }
}

#[test]
fn the_fe_outer_surface_lies_near_the_skin() {
    let k = &reduced().report.skin;
    for p in &k.parts {
        println!(
            "{}: {} skin nodes, {} triangles, edge p50 {:.3} m, FE to skin mean {:.3} p99 {:.3} max {:.3} m, lost {:.2} m2",
            p.part, p.skin_nodes, p.triangles, p.edge_p50_m, p.fe_to_skin_mean_m, p.fe_to_skin_p99_m, p.fe_to_skin_max_m, p.lost_m2
        );
    }
    println!("whole car: mean {:.3} p99 {:.3} max {:.3} m (v1 hull {:?})", k.fe_to_skin[0], k.fe_to_skin[1], k.fe_to_skin[2], k.hull_fe_to_skin);
    // the closures (doors, hood): p99 within 0.25 m of their own skin (measured 0.11 and
    // 0.17); the whole car's mean within 0.08 m (measured 0.073: the body's pillars and sills,
    // 6 cm wide members, carry no triangles at this node spacing)
    for p in k.parts.iter().filter(|p| p.part != "body") {
        assert!(p.fe_to_skin_p99_m <= 0.25, "{}: p99 {:.3} m", p.part, p.fe_to_skin_p99_m);
    }
    assert!(k.fe_to_skin[0] <= 0.08, "mean {:.3} m", k.fe_to_skin[0]);
}

#[test]
fn each_door_has_its_own_patch_and_is_an_opening_of_the_body() {
    let tris = skin();
    for (door, s) in [("door_FL", 1.0), ("door_FR", -1.0)] {
        let own: Vec<_> = tris.iter().filter(|t| t.0 == door).collect();
        assert!(own.len() >= 4, "{door}: {} triangles", own.len());
        // its skin on the door's plane (|x| 0.85)
        for (_, c) in &own {
            assert!(c.iter().all(|p| (p.x * s - 0.85).abs() <= 0.03), "{door}: {c:?}");
        }
        // no body triangle over the door's aperture (z -0.7 to -1.65, y 0.41 to 1.26, at
        // the door's side)
        for (part, c) in tris.iter().filter(|t| t.0 == "body") {
            let m = (c[0] + c[1] + c[2]) / 3.0;
            let over = m.x * s > 0.75 && (-1.63..=-0.72).contains(&m.z) && (0.43..=1.24).contains(&m.y);
            assert!(!over, "{part} triangle over {door}'s aperture: {c:?}");
        }
    }
    let k = &reduced().report.skin;
    let body = k.parts.iter().find(|p| p.part == "body").unwrap();
    assert!(body.openings >= 1 && body.holes == 0, "body: {} openings, {} holes", body.openings, body.holes);
}

#[test]
fn the_same_skin_twice() {
    let a = reduce::reduce(summary(), &reduce::Options::default()).unwrap();
    let b = reduce::reduce(summary(), &reduce::Options::default()).unwrap();
    assert_eq!(serde_json::to_string(&a.car.triangles).unwrap(), serde_json::to_string(&b.car.triangles).unwrap());
    assert_eq!(serde_json::to_string(&a.report.skin).unwrap(), serde_json::to_string(&b.report.skin).unwrap());
}
