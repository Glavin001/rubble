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
    let dir = root.join("alternate-kit-output");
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
    let film = root.join("stills");
    let args: Vec<String> = [dir.to_str().unwrap(), "--crash", "--visual", visual.to_str().unwrap(), "--film", film.to_str().unwrap()].iter().map(|s| s.to_string()).collect();
    let out = fe_bind_check::check(&args).unwrap();
    let scene = read_scene(&film);
    assert_eq!(scene["scenario"], "S11");
    assert_eq!(scene["provenance"]["run"], 0);
    assert_eq!(scene["contact"], "edge");
    assert_eq!(scene["frames"], 3);
    assert_eq!(scene["times_ms"][1], 60.);
    assert!(scene["beams"].is_null());
    assert!(!film.join("nodes.bin").exists());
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
    check_synchronized_film(&root, &dir, &scene["design"]);
}

fn read_scene(dir: &std::path::Path) -> serde_json::Value {
    serde_json::from_slice(&std::fs::read(dir.join("scene.json")).unwrap()).unwrap()
}

/// Reuse the box-car fixture above. Check a different scenario in the same process,
/// including that a second run has its own times, obstacle, contact mode and units.
fn check_synchronized_film(root: &std::path::Path, dir: &std::path::Path, design: &serde_json::Value) {
    let film = root.join("dense");
    let skin = root.join("skin");
    let args: Vec<_> = [
        dir.to_str().unwrap(), "--scenario", "s01", "--continuous", "--run", "3",
        "--every-ms", "4", "--start-ms", "-4", "--end-ms", "8",
        "--film", film.to_str().unwrap(), "--skin-film", skin.to_str().unwrap(),
    ].iter().map(|s| s.to_string()).collect();
    let report = fe_bind_check::check(&args).unwrap();
    assert!(report.get("s11").is_none());
    let crash = &report["s01"];
    assert!(crash["metrics"]["all.contact_removed_j"].is_number());
    assert!(crash["series"]["t_ms"].as_array().unwrap().len() > 4);
    let scene = read_scene(&film);
    assert_eq!(scene["scenario"], "S01");
    assert_eq!(scene["provenance"]["run"], 3);
    assert_eq!(scene["speed_kmh"], 64.);
    assert_eq!(scene["design"], *design);
    assert_ne!(scene["design"], dir.file_name().unwrap().to_str().unwrap());
    assert_eq!(scene["provenance"], crash["provenance"]);
    assert_eq!(scene["contact"], "continuous");
    assert_eq!(scene["continuous"], true);
    assert_eq!(scene["obstacles"][0]["box"]["half"][1], 1.0);
    assert_eq!(scene["dt"], 0.004);
    assert_eq!(scene["frames"], 4);
    assert_eq!(scene["times_ms"], serde_json::json!([-4., 0., 4., 8.]));
    assert_eq!(scene["times_ms"], read_scene(&skin)["times_ms"]);
    let n = scene["node_count"].as_u64().unwrap() as usize;
    let b = scene["beams"].as_array().unwrap().len();
    assert!(n > 0 && b > 0);
    assert_eq!(scene["beam_is_length"].as_array().unwrap().len(), b);
    assert_eq!(scene["beam_broken_ms"].as_array().unwrap().len(), b);
    assert_eq!(std::fs::read(film.join("beam_flags.bin")).unwrap().len(), 4 * b);
    let members: serde_json::Value = serde_json::from_slice(&std::fs::read(film.join("members.json")).unwrap()).unwrap();
    assert_eq!(members["nodes"].as_array().unwrap().len(), n);
    assert_eq!(members["beams"].as_array().unwrap().len(), b);
    let rest = std::fs::read(film.join("beam_rest.bin")).unwrap();
    assert_eq!(rest.len(), 4 * b * 4);
    for i in 0..b {
        assert_eq!(members["beams"][i]["ends"], scene["beams"][i]);
        assert!(members["beams"][i]["rest_m"].is_number());
    }
    let nodes = std::fs::read(film.join("nodes.bin")).unwrap();
    assert_eq!(nodes.len(), 4 * n * 12);
    for (k, frame) in nodes.chunks_exact(n * 12).enumerate() {
        let name = format!("frame_{k:04}.bin");
        assert_eq!(frame, std::fs::read(skin.join(&name)).unwrap());
        assert_eq!(std::fs::read(film.join(name)).unwrap().len(), 12 * report["rest"]["vertices"].as_u64().unwrap() as usize);
    }
}
