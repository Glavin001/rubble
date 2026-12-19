//! Experimental hood binding. Use the actual outer face for translation.
//! The normal and rest offset retain their original smooth rotation basis,
//! including on both sides of a shared edge. Blend back to the original
//! weights near the hinges and leave the unsupported rear overhang alone.
use super::{pack, Vec3, Vert};
use engine_softbody::explicit_skin::closest_on_triangle;

pub(super) fn bind(
    tris: &[[usize; 3]],
    rest: &[Vec3],
    points: &[Vec3],
    normals: &[Vec3],
    verts: &mut [Vert],
) -> Result<(), String> {
    if tris.is_empty() || points.len() != normals.len() || points.len() != verts.len() {
        return Err("hood binding needs collision faces and matched vertex arrays".into());
    }
    let mut lo = f32::INFINITY;
    let mut hi = f32::NEG_INFINITY;
    for t in tris {
        let [a, b, c] = t.map(|i| rest[i]);
        if (a - b).cross(c - b).length_squared() < 1e-14 {
            return Err("degenerate hood face".into());
        }
        for p in [a, b, c] {
            lo = lo.min(p.y);
            hi = hi.max(p.y)
        }
    }
    if hi - lo < 1e-5 {
        return Err("missing hood depth".into());
    }
    for ((&p, &n), vert) in points.iter().zip(normals).zip(verts) {
        // Full influence in the leading half. Smooth transition across
        // the next quarter of the hood, shared by both pressings.
        let t = ((p.y - lo) / (hi - lo) * 4. - 2.).clamp(0., 1.) as f64;
        if t >= 1. {
            continue;
        }
        let old = t * t * (3. - 2. * t);
        let (_, face, bary) = tris
            .iter()
            .map(|&tri| {
                let [a, b, c] = tri.map(|i| rest[i]);
                let (q, _, [u, v, w]) = closest_on_triangle(p, a, b, c);
                (p.distance_squared(q), tri, [w, u, v])
            })
            .min_by(|a, b| a.0.total_cmp(&b.0))
            .unwrap();
        let mut acc: Vec<_> = vert
            .w
            .iter()
            .map(|&(id, a, u, v)| (id, old * a as f64, u as f64, v as f64))
            .collect();
        for (i, w) in face.into_iter().zip(bary) {
            let weight = (1. - old) * w as f64;
            if let Some(e) = acc.iter_mut().find(|e| e.0 == i as u32) {
                e.1 += weight
            } else {
                acc.push((i as u32, weight, 0., 0.))
            }
        }
        *vert = pack(&acc, rest, p, n).ok_or("unable to encode local hood vertex")?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{flexskin, glb};
    #[test]
    fn crease_does_not_pull_from_the_distant_corner() {
        let rest = [Vec3::ZERO, Vec3::X, Vec3::Y, Vec3::ONE];
        let p = Vec3::new(0.2, 0.3, 0.01);
        let v = pack(
            &[
                (0, 0.25, -1., -1.),
                (1, 0.25, 1., 0.),
                (2, 0.25, 0., 1.),
                (3, 0.25, 0., 0.),
            ],
            &rest,
            p,
            Vec3::Z,
        )
        .unwrap();
        let mut vs = [v];
        bind(&[[0, 1, 2]], &rest, &[p], &[Vec3::Z], &mut vs).unwrap();
        let mut next = rest;
        next[3] += Vec3::X;
        let v = &vs[0];
        assert!(v.w.iter().all(|w| w.0 != 3));
        let (x, n) = flexskin::eval(&v.w, v.off, v.nrm, &next);
        assert!(x.distance(p) < 1e-6 && n.distance(Vec3::Z) < 1e-6);
        assert!((v.w[1].1 - 0.2).abs() < 1e-4);
        assert!((v.w[2].1 - 0.3).abs() < 1e-4);
    }

    #[test]
    #[ignore = "requires KIT_CORNER_RIG and fresh KIT_HOOD_OUTPUT"]
    fn rebind_hood_lip() {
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
        let mut rest = vec![Vec3::ZERO; skin.nodes.len()];
        for r in hood["nodes"].as_array().unwrap().iter().skip(1) {
            rest[index(&r[0])] = Vec3::from_array([1, 2, 3].map(|i| r[i].as_f64().unwrap() as f32));
        }
        let tris: Vec<_> = hood["triangles"]
            .as_array()
            .unwrap()
            .iter()
            .skip(1)
            .filter(|r| r.is_array())
            .map(|r| [0, 1, 2].map(|i| index(&r[i])))
            .collect();
        for name in ["hood_outer_c", "hood_inner_c"] {
            let mesh = flexskin::glb_mesh(
                &model,
                model.meshes.iter().find(|m| m.name == name).unwrap(),
            );
            let packed = skin.meshes.iter_mut().find(|m| m.name == name).unwrap();
            bind(&tris, &rest, &mesh.pos, &mesh.nrm, &mut packed.verts).unwrap();
            for (v, p) in packed.verts.iter().zip(&mesh.pos) {
                assert!(flexskin::eval(&v.w, v.off, v.nrm, &rest).0.distance(*p) < 1e-5);
            }
        }
        super::super::fascia::rebind::publish(&base, &target, &source, &skin)
    }
}
