//! Match the centre of each front layer to its own load-bearing faces.
//! Keep the original rotating frame and the actual rest offset. In particular,
//! the two sides of a return share position weights without collapsing together.
use super::{amplification, bind, pack, Section, Vert, AMP_MAX};
use glam::{DVec3, Vec3};

pub(in super::super) fn bind_carrier(
    assembly: (&super::super::CoarseCar, &str),
    section: Section,
    ids: &[u32],
    on_skin: &[bool],
    rest: &[Vec3],
    points: &[Vec3],
    normals: &[Vec3],
) -> Result<(Vec<Vert>, usize), String> {
    let (mut verts, used) = bind(section, ids, on_skin, rest, points, normals)?;
    if matches!(
        section,
        Section::Cover | Section::TearCover | Section::Reinforcement
    ) && std::env::var("FE_FRONT_FACE_FIT").as_deref() == Ok("1")
    {
        if ["FE_COVER_FIT", "FE_COVER_TEAR"]
            .iter()
            .any(|k| std::env::var(k).as_deref() != Ok("1"))
        {
            return Err("FE_FRONT_FACE_FIT requires FE_COVER_FIT=1 and FE_COVER_TEAR=1".into());
        }
        let (car, part) = assembly;
        // Include the bar's inner collision web. Its diagonal braces are
        // not part of the metal surface.
        let index: std::collections::HashMap<_, _> = car
            .nodes
            .iter()
            .enumerate()
            .map(|(i, n)| (n.name.as_str(), i))
            .collect();
        let faces = car
            .triangles
            .iter()
            .filter(|t| t.part == part)
            .map(|t| [0, 1, 2].map(|i| index[t.nodes[i].as_str()]))
            .collect::<Vec<_>>();
        refit(
            &mut verts,
            rest,
            &faces,
            points,
            matches!(section, Section::TearCover),
        )?;
    }
    Ok((verts, used))
}

// Slice a triangle at constant transverse x. Clamp height to the edges
// of that slice. A Euclidean closest point can jump sideways to the
// opposite face under the centre of a shallow V-shaped lower edge.
fn vertical(point: Vec3, ids: [usize; 3], rest: &[Vec3]) -> Option<(f64, DVec3, [usize; 3])> {
    let mut sorted = ids;
    sorted.sort_unstable_by(|&a, &b| rest[a].x.total_cmp(&rest[b].x));
    let [l, m, r] = sorted.map(|i| rest[i].as_dvec3());
    let x = point.x as f64;
    if x < l.x || x > r.x || r.x - l.x < 1e-6 {
        return None;
    }
    let u = (x - l.x) / (r.x - l.x);
    let left = x < m.x || m.x == r.x;
    let short = if left {
        (x - l.x) / (m.x - l.x)
    } else {
        (x - m.x) / (r.x - m.x)
    };
    let w = if left {
        DVec3::new(1. - short, short, 0.)
    } else {
        DVec3::new(0., 1. - short, short)
    };
    let v = DVec3::new(1. - u, 0., u);
    let heights = DVec3::new(l.z, m.z, r.z);
    let lo = v.dot(heights);
    let d = w.dot(heights) - lo;
    let t = if d.abs() < 1e-8 {
        0.
    } else {
        ((point.z as f64 - lo) / d).clamp(0., 1.)
    };
    Some(((point.z as f64 - lo - t * d).abs(), v.lerp(w, t), sorted))
}

fn fade(u: f64) -> f64 {
    let t = u.clamp(0., 1.);
    1. - t * t * (3. - 2. * t)
}

fn refit(
    verts: &mut [Vert],
    rest: &[Vec3],
    faces: &[[usize; 3]],
    points: &[Vec3],
    cover: bool,
) -> Result<(), String> {
    let mut entries = Vec::new();
    for (old, &point) in verts.iter_mut().zip(points) {
        // Generated midsize dimensions, in metres. The bar band ends at
        // 600 mm, below the separately tearing upper grille. Keep a full
        // anchor over one web depth at the centre, and fade to the original
        // field by the first side station and the top and bottom returns.
        let lateral = fade((point.x.abs() as f64 - 0.04) / (0.33 - 0.04));
        let height = if cover {
            fade((point.z as f64 - 0.53).abs() / 0.30)
        } else {
            1.
        };
        let mix = lateral * height;
        if mix <= 0. {
            continue;
        }
        let (_, weights, ids) = faces
            .iter()
            .filter(|f| f.iter().all(|&i| rest[i].z <= 0.60))
            .filter_map(|&f| vertical(point, f, rest))
            .min_by(|a, b| a.0.total_cmp(&b.0))
            .ok_or_else(|| format!("missing physical bumper face at {point:?}"))?;
        entries.clear();
        for &(id, w, u, v) in &old.w {
            entries.push((id, (1. - mix) * w as f64, u as f64, v as f64));
        }
        for (id, w) in ids.into_iter().zip(weights.to_array()) {
            if let Some(a) = entries.iter_mut().find(|e| e.0 == id as u32) {
                a.1 += mix * w;
            } else {
                entries.push((id as u32, mix * w, 0., 0.));
            }
        }
        let mut new =
            pack(&entries, rest, point, Vec3::Y).ok_or("cannot encode bumper surface fit")?;
        if amplification(&new) > AMP_MAX {
            return Err("bumper surface fit exceeds amplification limit".into());
        }
        new.nrm = old.nrm;
        *old = new;
    }
    Ok(())
}

#[test]
#[ignore = "requires KIT_CORNER_RIG with the tearing cover and fresh KIT_FACE_OUTPUT"]
fn rebind_bumper_faces() {
    use crate::{flexskin, glb};
    use std::{fs, path::PathBuf};
    let base = PathBuf::from(std::env::var_os("KIT_CORNER_RIG").unwrap());
    let target = PathBuf::from(std::env::var_os("KIT_FACE_OUTPUT").unwrap());
    let file = |ext: &str| base.join(format!("kit_midsize/kit_midsize{ext}"));
    let source = fs::read(file(".rskin")).unwrap();
    let mut skin = flexskin::Skin::decode(&source).unwrap();
    let model = glb::read(&fs::read(file(".glb")).unwrap()).unwrap();
    for part in ["bumper_F", "bumper_beam_F"] {
        let rig: serde_json::Value =
            serde_json::from_slice(&fs::read(file(&format!("_{part}.jbeam"))).unwrap()).unwrap();
        let data = &rig[format!("kit_midsize_{part}")];
        let index = |v: &serde_json::Value| {
            skin.nodes
                .iter()
                .position(|n| n == v.as_str().unwrap())
                .unwrap()
        };
        let mut rest = vec![Vec3::ZERO; skin.nodes.len()];
        for r in data["nodes"].as_array().unwrap().iter().skip(1) {
            rest[index(&r[0])] = Vec3::from_array([1, 2, 3].map(|i| r[i].as_f64().unwrap() as f32));
        }
        let faces = data["triangles"]
            .as_array()
            .unwrap()
            .iter()
            .skip(1)
            .filter(|r| r.is_array())
            .map(|r| [0, 1, 2].map(|i| index(&r[i])))
            .collect::<Vec<_>>();
        let cover = part == "bumper_F";
        let names: &[&str] = if cover {
            &[
                "bumper_cover_front_c",
                "bumper_cover_front_c_grille",
                "bumper_cover_front_c_grille_louvres",
            ]
        } else {
            &["bumper_beam_front_c"]
        };
        for &name in names {
            let mesh = flexskin::glb_mesh(
                &model,
                model.meshes.iter().find(|m| m.name == name).unwrap(),
            );
            let packed = skin.meshes.iter_mut().find(|m| m.name == name).unwrap();
            assert_eq!(mesh.pos.len(), packed.verts.len());
            let check = |verts: &[Vert]| {
                for (v, p) in verts.iter().zip(&mesh.pos) {
                    assert!(flexskin::eval(&v.w, v.off, v.nrm, &rest).0.distance(*p) < 1e-5);
                }
            };
            check(&packed.verts);
            refit(&mut packed.verts, &rest, &faces, &mesh.pos, cover).unwrap();
            check(&packed.verts);
        }
    }
    super::rebind::publish(&base, &target, &source, &skin);
}

#[test]
fn centre_returns_follow_their_face_and_keep_thickness() {
    use crate::flexskin::eval;
    let rest = [
        Vec3::new(0., -0.94, 0.46),
        Vec3::new(0., -0.94, 0.60),
        Vec3::new(0.33, -0.91, 0.59),
        Vec3::new(-0.33, -0.91, 0.59),
    ];
    let faces = [[0, 1, 2], [3, 1, 0]];
    let p = rest[0].midpoint(rest[1]);
    let points = [p, p + Vec3::Y * 0.002, rest[2]];
    let (mut verts, _) = super::bind_section(
        Section::TearCover,
        &[0, 1, 2, 3],
        &[true; 4],
        &rest,
        &points,
        &[Vec3::NEG_Y, Vec3::Y, Vec3::NEG_Y],
        true,
    )
    .unwrap();
    let old = verts.clone();
    assert!(refit(&mut verts, &rest, &[], &points, true).is_err());
    refit(&mut verts, &rest, &faces, &points, true).unwrap();
    let pose = |v: &Vert, nodes: &[Vec3]| eval(&v.w, v.off, v.nrm, nodes).0;
    let mut moved = rest;
    moved[0].y += 0.07;
    moved[1].y += 0.12;
    for (v, p) in verts.iter().zip(points) {
        assert!(pose(v, &rest).distance(p) < 1e-5);
    }
    assert!(pose(&verts[0], &moved).distance(moved[0].midpoint(moved[1])) < 1e-5);
    assert!((pose(&verts[0], &moved).distance(pose(&verts[1], &moved)) - 0.002).abs() < 1e-5);
    assert_eq!(verts[2], old[2]);
    assert_ne!(verts[0], old[0]);
}
