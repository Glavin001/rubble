use super::*;
use crate::flexskin::eval;

#[test]
fn dense_lip_follows_the_fold_without_moving_the_rear_or_rest_shape() {
    // Symmetric leading pair, striker and three coarser transverse rows.
    // Fold all metal forward of the striker down by a right angle.
    let mut rest = vec![
        Vec3::new(-0.065, -0.6, 0.),
        Vec3::new(0.065, -0.6, 0.),
        Vec3::new(0., -0.48, 0.),
    ];
    for y in [-0.2, 0.1, 0.4] {
        for x in [-0.6, -0.3, 0., 0.3, 0.6] {
            rest.push(Vec3::new(x, y, 0.));
        }
    }
    let ids: Vec<_> = (0..rest.len() as u32).collect();
    let surface = vec![true; rest.len()];
    let lip = rest[0].midpoint(rest[1]);
    let corner = Vec3::new(0.58, 0.37, 0.);
    let edge = lip + 0.01 * Vec3::X;
    let make = |section, local| {
        bind_section(
            section,
            &ids,
            &surface,
            &rest,
            &[lip, lip, corner, edge],
            &[Vec3::Z, Vec3::NEG_Z, Vec3::Z, Vec3::Z],
            local,
        )
        .unwrap()
        .0
    };
    let old = make(Section::Hood, false);
    let new = make(Section::Hood, true);
    let mut folded = rest.clone();
    for node in &mut folded[..2] {
        node.y = -0.48;
        node.z = -0.12;
    }
    let pose = |v: &Vert, nodes: &[Vec3]| eval(&v.w, v.off, v.nrm, nodes);
    let target = folded[0].midpoint(folded[1]);
    let error = |v: &Vert| pose(v, &folded).0.distance(target);
    assert!(error(&new[0]) < error(&old[0]));
    assert_eq!(pose(&new[2], &folded), pose(&old[2], &folded));
    assert_eq!(pose(&new[0], &folded).0, pose(&new[1], &folded).0);
    let layered = make(
        Section::LayeredHood {
            lip_fit: true,
            pitch_fit: false,
        },
        true,
    );
    let narrow = make(
        Section::LayeredHood {
            lip_fit: false,
            pitch_fit: false,
        },
        true,
    );
    // The leading supports spread under an oblique load. Check a 10 mm
    // edge on the centre return, where the local affine fit extrapolated.
    let mut spread = rest.clone();
    spread[0].x -= 0.08;
    spread[1].x += 0.08;
    let length = |field: &[Vert]| {
        pose(&field[0], &spread)
            .0
            .distance(pose(&field[3], &spread).0)
    };
    assert!(length(&layered) < length(&narrow));
    assert!(length(&layered) > edge.distance(lip));
    assert_eq!(layered[2], narrow[2]);
    assert_eq!(pose(&layered[0], &folded).0, pose(&layered[1], &folded).0);
    assert!(error(&layered[0]) < error(&old[0]));
    for ((v, n), point) in layered
        .iter()
        .chain(&new)
        .zip([Vec3::Z, Vec3::NEG_Z, Vec3::Z, Vec3::Z].into_iter().cycle())
        .zip([lip, lip, corner, edge].into_iter().cycle())
    {
        let (p, dir) = pose(v, &rest);
        assert!(p.distance(point) < 1e-5);
        assert!(dir.distance(n) < 1e-5);
    }
}

/// Reproduce the baseline position weights and offsets before trying a new field.
/// Write a fresh folder with the inputs needed for KIT_CORNER_RIG replay.
#[test]
#[ignore = "requires an exported layered hood and fresh KIT_HOOD_OUTPUT"]
fn rebind_layered_hood() {
    use crate::{flexskin, glb};
    use std::{fs, path::PathBuf};
    let base = PathBuf::from(std::env::var_os("KIT_CORNER_RIG").unwrap());
    let target = PathBuf::from(std::env::var_os("KIT_HOOD_OUTPUT").unwrap());
    let file = |ext: &str| base.join(format!("kit_midsize/kit_midsize{ext}"));
    let source = fs::read(file(".rskin")).unwrap();
    let mut skin = flexskin::Skin::decode(&source).unwrap();
    let model = glb::read(&fs::read(file(".glb")).unwrap()).unwrap();
    let rig: serde_json::Value =
        serde_json::from_slice(&fs::read(file("_hood.jbeam")).unwrap()).unwrap();
    let hood = &rig["kit_midsize_hood"];
    let index = |v: &serde_json::Value| {
        skin.nodes
            .iter()
            .position(|n| n == v.as_str().unwrap())
            .unwrap()
    };
    let mut ids = vec![];
    let mut rest = vec![Vec3::ZERO; skin.nodes.len()];
    for row in hood["nodes"].as_array().unwrap().iter().skip(1) {
        let id = index(&row[0]);
        rest[id] = Vec3::from_array([1, 2, 3].map(|i| row[i].as_f64().unwrap() as f32));
        ids.push(id as u32);
    }
    let mut surface = vec![false; skin.nodes.len()];
    for row in hood["triangles"].as_array().unwrap().iter().skip(1) {
        for i in 0..3 {
            surface[index(&row[i])] = true;
        }
    }
    for name in ["hood_outer_c", "hood_inner_c"] {
        let mesh = flexskin::glb_mesh(
            &model,
            model.meshes.iter().find(|m| m.name == name).unwrap(),
        );
        let packed = skin.meshes.iter_mut().find(|m| m.name == name).unwrap();
        let fit = |lip_fit, pitch_fit| {
            bind_section(
                Section::LayeredHood { lip_fit, pitch_fit },
                &ids,
                &surface,
                &rest,
                &mesh.pos,
                &mesh.nrm,
                true,
            )
            .unwrap()
            .0
        };
        // GLB normals can differ by a final bit after export. The wider
        // position footprint keeps the orientation kernel unchanged, so
        // preserve the original packed normal on the same gradient basis.
        let pitch = std::env::var("FE_HOOD_PITCH_FIT").as_deref() == Ok("1");
        let actual = fit(pitch, false);
        let mut next = fit(true, pitch);
        assert_eq!(packed.verts.len(), actual.len());
        let gradients = |v: &Vert| {
            v.w.iter()
                .filter(|e| e.2 != 0. || e.3 != 0.)
                .map(|e| (e.0, e.2, e.3))
                .collect::<Vec<_>>()
        };
        for ((old, mut check), new) in packed.verts.iter().zip(actual).zip(&mut next) {
            assert!(Vec3::from_array(old.nrm).distance(Vec3::from_array(check.nrm)) < 1e-6);
            check.nrm = old.nrm;
            assert_eq!(*old, check, "{name} baseline mismatch");
            assert_eq!(gradients(old), gradients(new));
            new.nrm = old.nrm;
        }
        packed.verts = next;
    }
    super::rebind::publish(&base, &target, &source, &skin);
}

#[test]
fn front_pitch_uses_the_first_distinct_surface_rows_and_leaves_the_rim_alone() {
    let nodes = [
        Vec3::new(0., -0.3, 0.9),
        Vec3::new(0.2, -0.8, 0.7),
        Vec3::new(0., -0.7, 0.8),
        Vec3::new(0., -0.7, 0.81),
        Vec3::new(0., 0.2, 1.),
    ];
    assert_eq!(centre_pitch(&[1, 2, 3], &nodes), None);
    let (centre, pitch) = centre_pitch(&[4, 1, 0, 2, 3], &nodes).unwrap();
    assert!(centre.distance(DVec2::new(0., -0.5)) < 1e-6);
    assert!((pitch - 0.4).abs() < 1e-6);
    let width = |x| support_width(0.08, DVec2::new(x, 0.), pitch);
    assert!(width(0.) >= pitch / 4.);
    assert_eq!(width(0.1), width(-0.1));
    assert_eq!(width(pitch), 0.08);
    assert_eq!(width(2. * pitch), 0.08);
    for i in 0..100 {
        let x = pitch * f64::from(i) * 0.01;
        let drop = width(x) - width(x + pitch * 0.01);
        assert!((0.0..0.002).contains(&drop));
    }
}
