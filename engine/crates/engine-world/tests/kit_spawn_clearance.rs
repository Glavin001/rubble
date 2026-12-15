//! CPU-only preflight for an exported kit. Use the lab's placement and the
//! GPU plan's clearance test before spending a Chrome run on this export.
#![cfg(feature = "stress")]
use engine_exec::explicit_plan::continuous::CC_SELF_GAP;
use engine_softbody::{explicit_beams::ExplicitBeams, explicit_contact::own_clearance};
use engine_softbody_authoring::crash_templates;
use glam::Vec3;
use rubble::vehicle_lab::{lab_car, LabOptions, Start};
use std::{fs, path::PathBuf};

#[test]
#[ignore = "set KIT_CORNER_RIG to a generated kit_midsize or fitted replacement"]
fn offset_spawn_clearance() {
    let dir = PathBuf::from(std::env::var_os("KIT_CORNER_RIG").unwrap());
    let paths: Vec<String> =
        serde_json::from_slice(&fs::read(dir.join("files.json")).unwrap()).unwrap();
    let files = paths
        .into_iter()
        .filter(|p| p.ends_with(".pc") || p.ends_with(".jbeam"))
        .map(|p| {
            let contents = fs::read(dir.join(&p)).unwrap();
            (p, contents)
        })
        .collect::<Vec<_>>();
    let car = crash_templates::template_from_files("kit_midsize", &files).unwrap();
    let (template, _) =
        ExplicitBeams::from_desc_jbeam_raycast(&car.desc, Vec3::ZERO, Vec3::ZERO, car.settings)
            .unwrap();
    assert!(!template.triangles.is_empty());
    // pairStart('offset') in vehicle-lab-pair.mjs. A fitted bay can
    // pass local lint yet fail after centring, rotation and translation.
    let opts = LabOptions {
        surface_contact: true,
        continuous: true,
        wall_contact: true,
        series_bar: true,
        cars: 2,
        wide: false,
        ..LabOptions::default()
    };
    let check = |start: Start| {
        let car = lab_car(&template, &opts, Some(start));
        let x = car
            .nodes
            .iter()
            .map(|n| car.origin + n.pos)
            .collect::<Vec<_>>();
        own_clearance(&x, &car, CC_SELF_GAP).unwrap_or_else(|e| panic!("{start:?}: {e}"));
    };
    check(Start::default());
    for kmh in [115., 50.] {
        check(Start {
            speed: kmh as f32 / 3.6,
            at: [0., (-0.35_f64 * kmh / 3.6 - 4.9) as f32],
            ..Start::default()
        });
    }
    check(Start {
        yaw: 165_f32.to_radians(),
        at: [0.32, 0.],
        ..Start::default()
    });
}
