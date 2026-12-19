//! The optional visual trim is generated from kit geometry, never a registered design.
use engine_vehiclegen::kit::{asm::Piece, detail, wholes::whole};
use glam::DVec3;
use std::collections::BTreeMap;

#[test]
fn no_car_features_on_a_ladder_frame() {
    let a = (whole("kit_frame").unwrap().build)("{}").unwrap();
    assert!(detail::trim(&a).is_empty());
}

#[test]
fn trim_follows_the_car_and_respects_authored_components() {
    let mut a = (whole("kit_midsize").unwrap().build)("{}").unwrap();
    let parts = detail::trim(&a);
    let meshes: BTreeMap<_, _> = parts.iter().map(|(n, m)| (n.as_str(), m)).collect();
    assert_eq!(meshes.len(), parts.len(), "duplicate trim name");
    for (name, m) in &parts {
        assert!(
            !m.v.is_empty() && m.v.iter().all(|v| v.is_finite()),
            "{name}"
        );
        assert!(m.ntris() > 0, "empty trim item {name}");
        // Before the GLB splits vertices at material/UV seams each shell must already
        // have a back and edges, even when it is part of a larger assembly.
        let mut edges = BTreeMap::new();
        for tri in m.triangles() {
            for j in 0..3 {
                let (a, b) = (tri[j], tri[(j + 1) % 3]);
                assert!((a as usize) < m.v.len() && a != b, "{name}");
                let pair = edges.entry((a.min(b), a.max(b))).or_insert([0, 0]);
                pair[usize::from(a < b)] += 1;
            }
        }
        assert!(
            edges.values().all(|&pair| pair == [1, 1]),
            "open or inconsistently wound shell in {name}"
        );
    }
    for name in [
        "fuel_flap",
        "bumper_cover_front_c_grille_louvres",
        "seat_front_L",
        "seat_front_R",
        "seat_rear",
        "dashboard",
        "steering_wheel",
    ] {
        assert!(meshes.contains_key(name), "{name}");
    }
    for (side, s) in [("L", 1.0), ("R", -1.0)] {
        let mirror = meshes[format!("mirror_{side}").as_str()];
        for row in ["F", "R"] {
            let handle = meshes[format!("handle_{row}{side}").as_str()];
            let liner = meshes[format!("door_trim_{row}{side}").as_str()];
            let extent = |m: &engine_vehiclegen::mesh::Mesh| {
                m.v.iter().map(|v| v.x * s).reduce(f64::max).unwrap()
            };
            assert!(extent(mirror) > extent(handle) && extent(handle) > extent(liner));
        }
        for kind in ["projector", "bezel"] {
            assert!(
                meshes.contains_key(format!("headlamp_{}_{kind}", side.to_lowercase()).as_str())
            );
        }
    }
    let offset = DVec3::new(0.0, 0.15, 1.32);
    for p in &mut a.pieces {
        for v in p
            .mesh
            .0
            .iter_mut()
            .chain(p.drawn.iter_mut().flat_map(|m| &mut m.0))
            .chain(p.insert.iter_mut().flat_map(|m| &mut m.0))
        {
            *v += offset;
        }
    }
    for ax in &mut a.axles {
        ax.z += offset.z;
        ax.wheel_y += offset.y;
    }
    a.add(Piece::block("dashboard", 1.0, (vec![], vec![])));
    let moved = detail::trim(&a);
    assert!(!moved.iter().any(|(n, _)| n == "dashboard"));
    assert_eq!(moved.len() + 1, parts.len());
    for (name, m) in moved {
        let ref_mesh = meshes[name.as_str()];
        let center = |m: &engine_vehiclegen::mesh::Mesh| (m.bbox().0 + m.bbox().1) * 0.5;
        assert!(
            (center(&m) - center(ref_mesh) - offset).length() < 0.01,
            "{name} did not follow its landmarks"
        );
    }
}
