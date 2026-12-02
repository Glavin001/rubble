//! Measurement: a moment's node–proxy pairs counted on the CPU from the explicit buffers
//! (`docs/measurements/ring-impact.md`): what the coupling's per-step contact work
//! scales with. Reads only; the kernels' own tests are `explicit_beams_rigid*.slang`.

use super::super::{CouplingLayout, Span};
use glam::{Quat, Vec3};

/// One vehicle's pairs at a moment.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Census {
    /// Proxy shapes in the vehicle's region.
    pub shapes: u32,
    /// Node–shape pairs within the shape's cull sphere (`cplSpheresBy`'s radius).
    pub sphere_pairs: u32,
    /// Node–shape pairs with the node inside a box shape (a contact this step: its force,
    /// a count and six sums' atomics).
    pub inside_pairs: u32,
    /// Nodes inside at least one shape.
    pub nodes_inside: u32,
    /// Shapes with a node inside, and the most nodes inside one shape.
    pub shapes_touched: u32,
    pub most_in_one: u32,
}

/// Per vehicle the pairs of the coupling region in `misc` (gMisc, words) against the
/// nodes' positions in `nodes` (gNodes, 4 words a vec4, 3 a node: vehicle-local, as the
/// proxy records are).
pub fn census(c: &CouplingLayout, spans: &[Span], misc: &[u32], nodes: &[u32]) -> Vec<Census> {
    let f4 = |w: &[u32], rec: u32| -> [f32; 4] { std::array::from_fn(|i| f32::from_bits(w[rec as usize * 4 + i])) };
    let u = |rec: u32, i: usize| misc[rec as usize * 4 + i];
    spans
        .iter()
        .enumerate()
        .map(|(v, sp)| {
            let v = v as u32;
            let ns = u(c.vehicle(v), 1).min(c.cap.shapes);
            // Each shape's centre, cull radius squared, rotation, kind and half extents.
            let shapes: Vec<(Vec3, f32, Quat, u32, Vec3)> = (0..ns)
                .map(|k| {
                    let at = c.shape(v, k);
                    let b = c.body(v, u(at, 1));
                    let (c0, q, lp, lq, pr) = (f4(misc, b), f4(misc, b + 1), f4(misc, at + 1), f4(misc, at + 2), f4(misc, at + 3));
                    let q = Quat::from_array(q);
                    let p = Vec3::from_slice(&c0[..3]) + q * Vec3::from_slice(&lp[..3]);
                    let big = p.abs().max_element().max(pr[2].abs());
                    let r = pr[2] * 1.001 + 0.01 + 1.0e-4 * big;
                    (p, r * r, (q * Quat::from_array(lq)).normalize(), u(at, 0), Vec3::new(lp[3], pr[0], pr[1]))
                })
                .collect();
            let mut out = Census { shapes: ns, ..Census::default() };
            let mut per = vec![0u32; ns as usize];
            for i in 0..sp.nodes {
                let x = Vec3::from_slice(&f4(nodes, (sp.node_off + i) * 3)[..3]);
                let mut any = false;
                for (k, (p, r2, rot, kind, h)) in shapes.iter().enumerate() {
                    if (x - *p).length_squared() >= *r2 {
                        continue;
                    }
                    out.sphere_pairs += 1;
                    if *kind == 0 && (rot.inverse() * (x - *p)).abs().cmplt(*h).all() {
                        out.inside_pairs += 1;
                        per[k] += 1;
                        any = true;
                    }
                }
                out.nodes_inside += u32::from(any);
            }
            out.shapes_touched = per.iter().filter(|n| **n > 0).count() as u32;
            out.most_in_one = per.iter().copied().max().unwrap_or(0);
            out
        })
        .collect()
}
