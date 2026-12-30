//! Preserve detail smaller than the position resolution of packed cover weights.
//! One quantum shifted across the transverse supports can move an endpoint
//! by width × Q_A. At twice that distance the uncertainty of independently
//! rounded endpoints overlaps. Use one support for the whole connected group
//! only if its diameter is also within that bound. Never merge vertices.
//! Each point retains its own rotating offset and hard-edge normal.
use super::{pack, AMP_MAX};
use crate::flexskin::{self, Vert};
use glam::Vec3;

use crate::glb::{Glb, Mesh};
use std::collections::{BTreeMap, BTreeSet};

pub(super) fn enabled() -> Result<bool, String> {
    let on = std::env::var("FE_COVER_MICRO_FIT").as_deref() == Ok("1");
    if on && std::env::var("FE_FRONT_FACE_FIT").as_deref() != Ok("1") {
        return Err("FE_COVER_MICRO_FIT requires FE_FRONT_FACE_FIT=1".into());
    }
    Ok(on)
}

/// Repack an already fitted front cover. This is also used by the CPU
/// diagnostic to compare bindings on exactly the same exported physics.
pub fn cover(
    verts: &mut [Vert],
    rest: &[Vec3],
    points: &[Vec3],
    glb: &Glb,
    mesh: &Mesh,
    to_jbeam: &dyn Fn(Vec3) -> Vec3,
) -> Result<usize, String> {
    if super::super::bind_draw::grille_carrier(&mesh.name).is_some() {
        return Ok(0);
    }
    let seam = glb
        .meshes
        .iter()
        .filter(|m| super::super::bind_draw::grille_carrier(&m.name) == Some(&mesh.name))
        .flat_map(|m| &m.prims)
        .flat_map(|p| &p.pos)
        .map(|&x| to_jbeam(Vec3::from_array(x)).to_array().map(f32::to_bits))
        .collect();
    condition(
        verts,
        rest,
        points,
        &flexskin::glb_mesh(glb, mesh).tris,
        &seam,
    )
}
fn condition(
    verts: &mut [Vert],
    rest: &[Vec3],
    points: &[Vec3],
    tris: &[[u32; 3]],
    seam: &BTreeSet<[u32; 3]>,
) -> Result<usize, String> {
    if verts.len() != points.len()
        || verts
            .iter()
            .flat_map(|v| &v.w)
            .any(|e| e.0 as usize >= rest.len())
        || tris.iter().flatten().any(|&i| i as usize >= points.len())
    {
        return Err("invalid cover support or topology".into());
    }
    let (lo, hi) = verts
        .iter()
        .flat_map(|v| &v.w)
        .map(|w| rest[w.0 as usize].x)
        .fold((f32::INFINITY, f32::NEG_INFINITY), |(lo, hi), x| {
            (lo.min(x), hi.max(x))
        });
    let diameter = hi - lo;
    let tol = 2. * diameter * flexskin::Q_A as f32;
    let key = |i: usize| points[i].to_array().map(f32::to_bits);
    // A paint position can have several indices at a normal or UV split.
    let mut links = BTreeMap::<_, BTreeSet<usize>>::new();
    for t in tris {
        for j in 0..3 {
            let (a, b) = (t[j] as usize, t[(j + 1) % 3] as usize);
            if points[a].distance(points[b]) <= tol {
                links.entry(key(a)).or_default().insert(b);
                links.entry(key(b)).or_default().insert(a);
            }
        }
    }
    let mut moved = 0;
    let mut copies = BTreeMap::<_, Vec<usize>>::new();
    for i in 0..points.len() {
        if links.contains_key(&key(i)) {
            copies.entry(key(i)).or_default().push(i);
        }
    }
    while let Some((&p, _)) = links.first_key_value() {
        let mut todo = vec![p];
        let mut group = Vec::new();
        while let Some(s) = todo.pop() {
            if let Some(refs) = links.remove(&s) {
                group.push(copies[&s][0]);
                todo.extend(refs.into_iter().map(key));
            }
        }
        if group.len() < 2
            || group.iter().any(|&i| seam.contains(&key(i)))
            || group
                .iter()
                .any(|&i| group.iter().any(|&j| points[i].distance(points[j]) > tol))
        {
            continue;
        }
        // Sharing across a frame discontinuity or a physical split is unsafe.
        let basis = &verts[group[0]].w;
        let same_frame = |i: usize| {
            let w = &verts[i].w;
            w.len() == basis.len()
                && w.iter()
                    .zip(basis)
                    .all(|(a, b)| (a.0, a.2, a.3) == (b.0, b.2, b.3))
        };
        if group.iter().any(|&i| {
            copies[&key(i)]
                .iter()
                .any(|&j| !same_frame(j) || verts[j].w != verts[i].w)
        }) {
            continue;
        }
        let mut entries = Vec::new();
        for (k, &(id, _, a, b)) in basis.iter().enumerate() {
            let mut sum = 0.;
            for &i in &group {
                sum += verts[i].w[k].1 as f64;
            }
            entries.push((id, sum / group.len() as f64, a as f64, b as f64));
        }
        for i in group {
            for &j in &copies[&key(i)] {
                let mut new =
                    pack(&entries, rest, points[j], Vec3::Y).ok_or("cannot encode cover edge")?;
                if flexskin::amplification(&new) > AMP_MAX {
                    return Err("cover micro-fit exceeds support amplification limit".into());
                }
                new.nrm = verts[j].nrm;
                verts[j] = new;
                moved += 1;
            }
        }
    }
    Ok(moved)
}

#[cfg(test)]
mod tests {
    use super::*;
    const REST: [Vec3; 3] = [Vec3::NEG_X, Vec3::X, Vec3::Y];
    fn fitted(p: &[Vec3]) -> Vec<Vert> {
        p.iter()
            .enumerate()
            .map(|(i, &x)| {
                let delta = if x.x == 0. { 0. } else { 2. * flexskin::Q_A };
                pack(
                    &[
                        (0, 0.375 - delta, -0.5, -0.5),
                        (1, 0.375 + delta, 0.5, -0.5),
                        (2, 0.25, 0., 1.),
                    ],
                    &REST,
                    x,
                    if i == 3 { Vec3::X } else { Vec3::Z },
                )
                .unwrap()
            })
            .collect()
    }
    #[test]
    fn keep_subquantum_vertices_and_split_normals_in_rotating_rest_frame() {
        let x = Vec3::X * 0.0002;
        let p = [Vec3::ZERO, x, Vec3::Y, Vec3::ZERO, x * 0.1];
        let mut v = fitted(&p);
        let before = v.clone();
        assert_ne!(before[0].w, before[1].w);
        assert_eq!(
            condition(&mut v, &REST, &p, &[[0, 1, 2]], &Default::default()).unwrap(),
            3
        );
        assert_eq!(v[0].w, v[1].w);
        assert_eq!(v[0].w, v[3].w);
        assert_ne!(v[0].off, v[1].off);
        assert_ne!(v[0].nrm, v[3].nrm);
        assert_eq!(v[4], before[4]); // Nearby but not joined.
        let rot = glam::Quat::from_rotation_z(0.8);
        let turned = REST.map(|x| rot * x);
        for (i, b) in v.iter().enumerate() {
            assert_eq!(b.nrm, before[i].nrm);
            assert!(
                flexskin::eval(&b.w, b.off, b.nrm, &turned)
                    .0
                    .distance(rot * p[i])
                    < 1e-6
            );
        }
    }
    #[test]
    fn never_chain_along_a_panel_or_across_an_insert_joint() {
        let x = Vec3::X * 0.0003;
        let p = [Vec3::ZERO, x, x * 2., Vec3::Y];
        let mut v = fitted(&p);
        assert_eq!(
            condition(
                &mut v,
                &REST,
                &p,
                &[[0, 1, 3], [1, 2, 3]],
                &Default::default()
            )
            .unwrap(),
            0
        );
        let seam = [x.to_array().map(f32::to_bits)].into_iter().collect();
        assert_eq!(
            condition(&mut v, &REST, &p, &[[0, 1, 3]], &seam).unwrap(),
            0
        );
        assert_eq!(v, fitted(&p));
    }
}
