//! The gate for every shipped vehicle-kit design (`engine_vehiclegen::kit::wholes::SHIPPED`):
//! no design is named here. Each is built from its committed source alone
//! (`fe_import::kit_car::build`: summary, reduction, drawing bound, conversion, rule gate) and:
//!
//! * loads (JBeam + `.pc`) with no hard lint failure;
//! * parks 1 s on raycast wheels: every node within 5 mm of design about the body's rigid fit
//!   (hub nodes left out, and the tyre points that ride on them: the suspension settles), no beam
//!   broken, state finite.
//!
//! Run in release: `cargo test --release -p engine-softbody-authoring --test kit_designs --
//! --nocapture` (about 40 s a design).
use engine_softbody::explicit_beams::ExplicitBeams;
use engine_softbody_authoring::authoring::fe_import::kit_car;
use engine_softbody_authoring::vehicle_compare::{lowest_point, rigid_fit, settings};
use glam::Vec3;

#[test]
fn every_shipped_kit_design_builds_and_parks() {
    for &name in engine_vehiclegen::kit::wholes::SHIPPED {
        let work =
            std::env::temp_dir().join(format!("rubble-kit-test-{name}-{}", std::process::id()));
        let car = kit_car::build(name, "{}", &work);
        let _ = std::fs::remove_dir_all(&work);
        let car = car.unwrap_or_else(|e| panic!("{name}: {e}"));
        println!("{}", car.log.lines().next().unwrap_or(""));
        let text = |p: &str| {
            car.files
                .iter()
                .find(|(q, _)| q == p)
                .map(|(_, b)| String::from_utf8_lossy(b).into_owned())
        };
        let jb: Vec<(String, String)> = car
            .files
            .iter()
            .filter(|(p, _)| p.ends_with(".jbeam"))
            .map(|(p, b)| (p.clone(), String::from_utf8_lossy(b).into_owned()))
            .collect();
        let refs: Vec<(&str, &str)> = jb.iter().map(|(a, b)| (a.as_str(), b.as_str())).collect();
        let desc = engine_softbody::jbeam::load_jbeam(&refs, text(&car.pc).as_deref())
            .unwrap_or_else(|e| panic!("{name}: load: {e}"));
        let (mut sim, _) =
            ExplicitBeams::from_desc_jbeam_raycast(&desc, Vec3::ZERO, Vec3::ZERO, settings())
                .unwrap_or_else(|e| panic!("{name}: {e}"));
        sim.surface_contact = true;
        let nd = desc.nodes.len();
        let design: Vec<Vec3> = desc.nodes.iter().map(|n| Vec3::from(n.position)).collect();
        let low = lowest_point(&sim);
        for n in &mut sim.nodes {
            n.pos.y += 0.02 - low;
        }
        for _ in 0..2000 {
            sim.step();
        }
        let now: Vec<Vec3> = (0..nd).map(|i| sim.origin + sim.nodes[i].pos).collect();
        assert!(
            now.iter().all(|p| p.is_finite()),
            "{name}: a node is not finite after parking"
        );
        let ids: Vec<u32> = (0..nd as u32)
            .filter(|&i| !["hub", "tyre_"].iter().any(|w| desc.nodes[i as usize].name.starts_with(w)))
            .collect();
        let fit = rigid_fit(&design, &now, &ids);
        let drift = |i: u32| (fit.to_rest(now[i as usize]) - design[i as usize]).length();
        let most = ids.iter().copied().max_by(|&a, &b| drift(a).total_cmp(&drift(b))).unwrap();
        let (worst, at) = (drift(most), &desc.nodes[most as usize].name);
        let broken = sim.beams.iter().filter(|b| b.broken).count();
        println!(
            "{name}: parked 1 s, worst drift {:.2} mm ({at}), {broken} beams broken",
            worst * 1e3
        );
        assert!(
            worst <= 0.005,
            "{name}: {at} drifted {:.2} mm parked (at most 5)",
            worst * 1e3
        );
        assert_eq!(broken, 0, "{name}: {broken} beams broken parked");
    }
}
