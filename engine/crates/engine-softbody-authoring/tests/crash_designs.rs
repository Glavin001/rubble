//! The project keeps one list of its vehicles (`engine_vehiclegen::vehicles`): the web build
//! writes it as `__mods/designs.json`, which the vehicle lab, the crash lab and the reference
//! studio list their cars from. A crash scenario's design parameter takes any of them, or one
//! of the crash rigs that are not vehicles (`crash_reference::family::RIGS`).

use engine_softbody::crash_reference::family::{is_design_name, RIGS};

#[test]
fn every_vehicle_is_a_design_a_crash_takes() {
    let all = engine_vehiclegen::vehicles();
    let mut names: Vec<&str> = all.iter().map(|v| v.name).collect();
    // the generated designs, then the kit's shipped designs, each once
    let mut want: Vec<&str> = engine_vehiclegen::designs::names();
    want.extend(engine_vehiclegen::kit::wholes::SHIPPED);
    assert_eq!(names, want);
    names.sort_unstable();
    names.dedup();
    assert_eq!(names.len(), all.len(), "a vehicle listed twice");
    for v in &all {
        assert!(is_design_name(v.name), "{}: not a plain design name", v.name);
        assert!(!RIGS.contains(&v.name), "{}: a vehicle named as a crash rig", v.name);
        assert!(!v.title.is_empty() && !v.title.contains('"'), "{}: its title {:?}", v.name, v.title);
        // each is built by its own route: a generated design's code, or the kit's committed design
        if v.kit {
            assert!(engine_vehiclegen::kit::wholes::whole(v.name).is_some(), "{}: no kit whole", v.name);
        } else {
            assert!(engine_vehiclegen::default_params_json(v.name).is_ok(), "{}: no generated design", v.name);
        }
    }
}

#[test]
fn an_unknown_vehicle_fails_where_its_template_is_built() {
    let e = engine_softbody_authoring::crash_templates::template("bus").err().expect("no vehicle named bus");
    assert!(e.contains("bus"), "{e}");
}

