//! A generated design written as the finite-element import's summary (`gen2::fe_summary`):
//! the files load and validate as a real model's do, the design's members are there as sheet
//! at their gauge and grade, and the reduction makes a car of them with the crumple zone's
//! step by construction (`docs/generated-vehicles-lessons.md` §30).

use engine_softbody_authoring::authoring::fe_import::{reduce, summary::Summary};
use engine_softbody_authoring::authoring::gen2::fe_summary;

fn sedan() -> Summary {
    let dir = std::env::temp_dir().join(format!("rubble_fe_summary_{}", std::process::id()));
    let notes = fe_summary::write("sedan", "{}", &dir).expect("write the sedan's summary");
    assert!(!notes.is_empty());
    let s = Summary::load(&dir).expect("the summary loads and validates");
    let _ = std::fs::remove_dir_all(&dir);
    s
}

#[test]
fn a_generated_sedan_is_a_valid_model_and_reduces_to_a_car() {
    let s = sedan();
    let part = |n: &str| s.model.parts.iter().find(|p| p.name == n).unwrap_or_else(|| panic!("no part {n}"));
    // the design's own sections, as sheet
    for (name, gauge, yield_mpa) in [("front_rail_l", 1.8e-3, 340.0), ("sill_l", 1.4e-3, 340.0), ("b_pillar_l", 1.6e-3, 1000.0), ("crash_box_l", 1.5e-3, 340.0)] {
        let p = part(name);
        assert!(p.kind == "shell" && (p.thickness_m.unwrap() - gauge).abs() < 1e-9, "{name}: {:?} {:?}", p.kind, p.thickness_m);
        assert!((p.material.as_ref().unwrap().yield_pa.unwrap() / 1e6 - yield_mpa).abs() < 1e-6, "{name}'s grade");
        assert!(p.is_metal_shell(), "{name} is steel sheet to the reduction");
    }
    // a side door's intrusion beam (rule 4), welded to its door
    let (beam, door) = (part("door_FL_beam"), part("door_FL"));
    assert!(beam.material.as_ref().unwrap().yield_pa.unwrap() >= 1.0e9);
    assert!(s.model.joins.iter().any(|j| j.kind == "spotweld" && [j.a, j.b].contains(&beam.id) && [j.a, j.b].contains(&door.id)));
    // glass is glass, a block is a block
    assert!(!part("glass_windshield").is_metal_shell() && part("engine").kind == "solid");
    assert!((s.model.mass.total_kg - 1450.0).abs() < 75.0, "{} kg", s.model.mass.total_kg);
    // the longest edge written (the reduction's lattice is 2 to 3 cm)
    let long = s.tris.iter().map(|t| (0..3).map(|k| { let (a, b) = (s.nodes[t[k] as usize], s.nodes[t[(k + 1) % 3] as usize]); ((a[0] - b[0]).powi(2) + (a[1] - b[1]).powi(2) + (a[2] - b[2]).powi(2)).sqrt() }).fold(0.0f32, f32::max)).fold(0.0f32, f32::max);
    assert!(f64::from(long) <= fe_summary::EDGE * 1.001, "an edge of {long} m");

    let r = reduce::reduce(&s, &reduce::Options::default()).expect("the reduction makes a car");
    let groups: Vec<&str> = r.report.groups.iter().map(|g| g.name.as_str()).collect();
    for g in ["body", "door_FL", "door_RR", "hood", "trunk", "engine"] {
        assert!(groups.contains(&g), "no group {g} in {groups:?}");
    }
    assert_eq!(r.car.wheels.len(), 4);
    // the engine group is the block, its transmission and the light parts the reduction
    // rides on it (215 kg of block and transmission; all the mechanical parts are 515 kg)
    let engine: f64 = r.car.nodes.iter().filter(|n| n.part == "engine").map(|n| n.mass).sum();
    assert!((215.0..290.0).contains(&engine), "the engine group is {engine} kg");
    let nose = r.car.nodes.iter().filter(|n| n.part == "body" || n.part.starts_with("bumper")).map(|n| n.pos[2]).fold(f64::MIN, f64::max);
    let block = r.car.nodes.iter().filter(|n| n.part == "engine").map(|n| n.pos[2]).fold(f64::MIN, f64::max);
    assert!(block < nose - 0.3, "the engine's front at {block} m, the nose at {nose} m");
}
