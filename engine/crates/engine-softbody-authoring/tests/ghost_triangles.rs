//! No ghost collision triangles on the generated vehicles (2026-12-01,
//! `docs/measurements/ghost-triangles.md`): a triangle on two or more parts must die when a
//! part it stands on comes off, so that a torn-off part does not drag an invisible sheet
//! (the generated sedan's underside triangles stretched to 363 m on the mountain). The
//! rigger writes each such triangle's detach conditions (`rubbleDetach`, spec §18.5); this
//! checks, on every design as the site builds it, that the loaded car carries exactly the
//! conditions the structure asks for, and audits it against random damage: no triangle is
//! killed while its nodes are still joined (no hole in intact structure), and the samples
//! where one outlives its nodes' separation (assemblies of more than
//! `explicit_tri_detach::DETACH_SET` parts coming off as one) only go down.
//!
//! Run: `cargo test --release -p engine-softbody-authoring --test ghost_triangles -- --nocapture`

use engine_softbody::explicit_beams::{ExplicitBeams, JbeamWheels};
use engine_softbody::explicit_tri_detach::{audit, detach_conditions, unit_of, Structure, Unit};
use engine_softbody_authoring::authoring::rig;
use engine_softbody_authoring::vehicle_compare::settings;
use glam::Vec3;
use std::collections::BTreeSet;

/// The audit's samples, and the ghost samples allowed per design (measured 2026-12-01 with
/// `DETACH_SET` 3; before the rule the sedan had 94 ghost triangles in 61,866 samples).
const SAMPLES: u32 = 3000;
const GHOST_SAMPLES_MAX: &[(&str, u32)] = &[("sedan", 2162)];

fn load(design: &str) -> ExplicitBeams {
    let built = rig::rig_vehicle(design, None, None).expect("rig");
    let files = rig::mod_files(&built);
    let refs: Vec<(String, String)> = files
        .iter()
        .filter(|(p, _)| p.ends_with(".jbeam"))
        .map(|(p, b)| (p.clone(), String::from_utf8_lossy(b).into_owned()))
        .collect();
    let pc = files
        .iter()
        .find(|(p, _)| p.ends_with(".pc"))
        .map(|(_, b)| String::from_utf8_lossy(b).into_owned());
    let r: Vec<(&str, &str)> = refs.iter().map(|(a, b)| (a.as_str(), b.as_str())).collect();
    let desc = engine_softbody::jbeam::load_jbeam(&r, pc.as_deref()).expect("load");
    ExplicitBeams::from_desc_jbeam_with(
        &desc,
        JbeamWheels::Raycast,
        Vec3::ZERO,
        Vec3::ZERO,
        settings(),
    )
    .expect("spawn")
    .0
}

#[test]
fn generated_vehicles_have_no_ghost_triangles() {
    let mut fails = Vec::new();
    for design in engine_vehiclegen::design_titles().into_iter().map(|d| d.0) {
        let s = load(design);
        let want = detach_conditions(&s).expect("every part joined to the car");
        let st = Structure::of(&s);
        let mut wrong = 0;
        for (t, w) in want.iter().enumerate() {
            let have: BTreeSet<BTreeSet<Unit>> = s
                .tri_detach
                .get(t)
                .map(|cs| {
                    cs.iter()
                        .map(|c| c.iter().map(|&j| unit_of(&s, j as usize)).collect())
                        .collect()
                })
                .unwrap_or_default();
            let w: BTreeSet<BTreeSet<Unit>> =
                w.iter().map(|c| c.iter().copied().collect()).collect();
            // (A condition the loader folded in from a full kill list is a single beam.)
            if !w.is_subset(&have) {
                wrong += 1;
            }
        }
        let a = audit(&s, SAMPLES);
        let ghost: u32 = a.iter().map(|x| x.ghost).sum();
        let early: u32 = a.iter().map(|x| x.early).sum();
        let multi = s
            .triangles
            .iter()
            .filter(|t| {
                t.nodes
                    .iter()
                    .map(|&i| st.comp[i as usize])
                    .collect::<BTreeSet<_>>()
                    .len()
                    > 1
            })
            .count();
        println!(
            "| {design} | {} triangles, {multi} on two or more parts | conditions missing on {wrong} | audit: ghost {} triangles {ghost} samples, early {} triangles {early} samples |",
            s.triangles.len(),
            a.iter().filter(|x| x.ghost > 0).count(),
            a.iter().filter(|x| x.early > 0).count()
        );
        if wrong > 0 {
            fails.push(format!(
                "{design}: {wrong} triangles lack the conditions the structure asks for"
            ));
        }
        if early > 0 {
            fails.push(format!(
                "{design}: {early} samples kill a triangle whose nodes are still joined"
            ));
        }
        if let Some(&(_, max)) = GHOST_SAMPLES_MAX.iter().find(|(d, _)| *d == design) {
            if ghost > max {
                fails.push(format!("{design}: {ghost} ghost samples, at most {max}"));
            }
        }
    }
    assert!(fails.is_empty(), "{fails:#?}");
}
