//! The asset's chunks in the lab: each chunk's bounding box, and the check that the stress
//! import numbers its chunks as the lab scene does. A child of `lab.rs`, so that file stays
//! within its size allowance.

use crate::*;

/// A chunk's bounding box in its own (principal) frame: the box's frame and half extents.
/// A single box's is its own; anything else gets the frame-aligned box around its shapes.
pub(super) fn chunk_bound(c: &ChunkDesc) -> (Transform, [f32; 3]) {
    if let [Geometry::Box { half, transform }] = &c.shapes[..] {
        return (*transform, *half);
    }
    let (mut lo, mut hi) = (glam::Vec3::splat(f32::INFINITY), glam::Vec3::splat(f32::NEG_INFINITY));
    let mut take = |t: &Transform, p: glam::Vec3| {
        let w = glam::Vec3::from(t.position) + glam::Quat::from_array(t.rotation) * p;
        lo = lo.min(w);
        hi = hi.max(w);
    };
    for shape in &c.shapes {
        match shape {
            Geometry::Box { half, transform } => {
                for i in 0..8 {
                    let s = glam::Vec3::new(if i & 1 == 0 { -1.0 } else { 1.0 }, if i & 2 == 0 { -1.0 } else { 1.0 }, if i & 4 == 0 { -1.0 } else { 1.0 });
                    take(transform, s * glam::Vec3::from(*half));
                }
            }
            Geometry::Hull { hull, transform } => {
                for v in &hull.vertices {
                    take(transform, glam::Vec3::from(<[f32; 3]>::from(*v)));
                }
            }
            Geometry::Sphere { center, radius } => {
                for s in [-1.0, 1.0] {
                    take(&Transform::IDENTITY, glam::Vec3::from(*center) + glam::Vec3::splat(s * radius));
                }
            }
            Geometry::Capsule { center, radius, half_len } => {
                for s in [-1.0, 1.0] {
                    take(&Transform::IDENTITY, glam::Vec3::from(*center) + glam::Vec3::splat(s * (radius + half_len)));
                }
            }
            Geometry::Plane { .. } | Geometry::HeightField { .. } => {}
        }
    }
    if !lo.is_finite() {
        return (Transform::IDENTITY, [0.0; 3]);
    }
    (Transform::new((0.5 * (lo + hi)).to_array(), [0.0, 0.0, 0.0, 1.0]), (0.5 * (hi - lo)).to_array())
}

/// The stress import's first chunks are the asset's chunks (the lab scene's bodies after
/// the ground), in order: each chunk's centre (stress frame, turned Y up, plus the
/// placement) on its chunk.
pub fn check_lab_chunk_order(desc: &DestructibleAssetDesc) -> anyhow::Result<()> {
    let stress = desc
        .stress
        .as_ref()
        .ok_or_else(|| anyhow::anyhow!("no stress import"))?;
    let n = desc.chunks.len();
    let scene = stress.scene()?;
    let p = stress.placement();
    let rot = |q: [f64; 4], v: [f64; 3]| {
        let q = glam::DQuat::from_xyzw(q[1], q[2], q[3], q[0]);
        (q * glam::DVec3::from(v)).to_array()
    };
    let mut k = 0;
    for body in &scene.bodies {
        for ch in &body.chunks {
            if k >= n {
                return Ok(());
            }
            let c = rot(body.orientation, ch.center);
            let zup = [body.position[0] + c[0], body.position[1] + c[1], body.position[2] + c[2]];
            // Z up to Y up: (x, y, z) -> (x, z, -y).
            let at = [p[0] + zup[0], p[1] + zup[2], p[2] - zup[1]];
            let dist = |i: usize| {
                let b = desc.chunks[i - 1].pose.position;
                (0..3).map(|j| (at[j] - b[j] as f64).powi(2)).sum::<f64>().sqrt()
            };
            let d = dist(1 + k);
            // The import's centre is its box's, the lab's the mesh's centre of mass: within
            // the chunk's bounds, and nearer its own body than the bodies numbered next to it.
            let bound = ch.half_extents.iter().map(|h| h * h).sum::<f64>().sqrt();
            let neighbours = [k, k + 2].into_iter().filter(|&i| i >= 1 && i <= n).map(dist);
            anyhow::ensure!(
                d <= bound && neighbours.into_iter().all(|o| d <= o),
                "the stress import's chunk {k} is {d:.3} m from the lab scene's chunk {k} (chunk order differs)"
            );
            k += 1;
        }
    }
    anyhow::ensure!(k >= n, "the stress import has {k} chunks for the asset's {n}");
    Ok(())
}
