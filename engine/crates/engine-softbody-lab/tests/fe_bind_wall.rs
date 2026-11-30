//! Our own box car (`engine-softbody-authoring`'s `tests/data/fe_import/box_car`, its visual
//! `box_visual`) converted with its paint bound (`fe_import::convert_with`), written as
//! `fe_convert` writes a car folder, and crashed in S11 (56.3 km/h full-width rigid wall, CPU
//! reference) through `fe_bind_check`'s own path (`--crash`): the deepest painted panel or trim
//! vertex in the wall is within [`LEAD`] of the deepest node at 60 ms and at the end. The box
//! car's painted front leads its part's front-most nodes by 54 mm (a fascia with no node under
//! it), so the paint may be that much ahead of the nodes, no more. Measured (2026-11-29): 0 mm
//! at 60 ms and the end with V10 (paint out of the skin's reach on its part's volume fit); 74 mm
//! before V10 (`FE_BIND_REACH=0`), which fails it.
//! Wheels (one frame on their hub; the raycast wheel has no wall contact) are reported apart.
//!
//! `cargo test --release -p engine-softbody-lab --test fe_bind_wall -- --nocapture`
#[allow(dead_code)]
#[path = "../examples/fe_bind_check.rs"]
mod fe_bind_check;

use engine_softbody_authoring::authoring::fe_import::{self, bind, reduce, summary::Summary};
use std::path::PathBuf;

/// The most the deepest panel vertex may be in the wall past the deepest node (m): the box
/// car's paint lead over its part's front-most nodes at rest (54 mm, measured by the binding
/// test) and 10 mm for the frame's turn.
const LEAD: f64 = 0.065;

#[test]
fn box_car_paint_stays_with_its_nodes_in_a_56_kmh_wall() {
    let data = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../engine-softbody-authoring/tests/data/fe_import");
    let s = Summary::load(&data.join("box_car")).unwrap();
    let cj = reduce::reduce(&s, &reduce::Options::default()).unwrap().car.to_json();
    let (g, info) = bind::load_visual(&data.join("box_visual")).unwrap();
    let c = fe_import::convert_with(&cj, Some((&g, &info))).unwrap();
    let root = PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join("fe_bind_wall");
    let dir = root.join("car");
    let _ = std::fs::remove_dir_all(&root);
    for (p, b) in &c.files {
        let f = dir.join(p);
        std::fs::create_dir_all(f.parent().unwrap()).unwrap();
        std::fs::write(f, b).unwrap();
    }
    if let Some(b) = &c.bind {
        std::fs::write(dir.join("bind_report.json"), serde_json::to_vec_pretty(b).unwrap()).unwrap();
    }
    let visual = data.join("box_visual");
    let args: Vec<String> = [dir.to_str().unwrap(), "--crash", "--visual", visual.to_str().unwrap()].iter().map(|s| s.to_string()).collect();
    let out = fe_bind_check::check(&args).unwrap();
    let rest = &out["rest"];
    assert!(rest["rest_max_m"].as_f64().unwrap() < 1e-5, "rest {rest}");
    let depths: Vec<&serde_json::Value> = out["stretch"].as_array().unwrap().iter().filter(|x| x["label"].as_str().unwrap().starts_with("depth")).collect();
    assert_eq!(depths.len(), 2, "60 ms and the end");
    let mut bad = Vec::new();
    for d in depths {
        let (paint, node) = (d["paint_m"].as_f64().unwrap(), d["node_m"].as_f64().unwrap());
        println!(
            "{}: panels {:.1} mm ({}), glass {:.1}, frames {:.1}, wheels {:.1} mm ({}); deepest node {:.1} mm",
            d["label"], paint * 1e3, d["panels_piece"], d["glass_m"].as_f64().unwrap() * 1e3, d["frames_m"].as_f64().unwrap() * 1e3,
            d["wheels_m"].as_f64().unwrap() * 1e3, d["wheels_piece"], node * 1e3
        );
        if paint > node + LEAD {
            bad.push(format!("{}: panels {:.0} mm into the wall, nodes {:.0} mm", d["label"], paint * 1e3, node * 1e3));
        }
    }
    let m = &out["s11"]["metrics"];
    println!("S11: crush peak {} m, energy created {} J", m["car.crush_peak"], m["all.energy_gain_j"]);
    assert!(bad.is_empty(), "{bad:?}");
}
