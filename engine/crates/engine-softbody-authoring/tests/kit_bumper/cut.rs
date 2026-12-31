//! How far a sheet's drawing is stretched where its metal still holds, and how much of it lies
//! over a tear. A sheet that tears opens a gap, and paint bound to both of its lips spans it.
//! There the page discards what is stretched 2.5 times and what hangs on a broken beam
//! (`showcase-car-render.mjs`, `torn`); the raw paint has no such cut. Everywhere else the
//! drawing may stretch no further than on a sheet that cannot tear.
use super::{flexskin, Vec3};
use engine_softbody_authoring::flexmesh::DaeMesh;

/// One sampled moment: the time (ms), the skin's nodes, and which of the car's beams are broken.
pub type Sample = (i32, Vec<Vec3>, Vec<bool>);

/// The most of a sheet's drawing that may lie over a tear and be stretched past the limit there. The
/// front cover, struck by half a wall at 108 km/h, has 5.3 %; the bonnet's two sheets 0.1 % and less.
pub const OVER: f32 = 0.06;

pub struct Drawn {
    /// The most that an edge at least 0.1 mm long is stretched on metal that holds, when (ms) and which.
    pub worst: (f32, i32, [u32; 2]),
    /// The largest share of the drawing's area at any moment that lies over a tear and is stretched past `limit`.
    pub over: f32,
}

/// `ids`: the car's node behind each of the skin's; `beams`: the car's beams' ends.
pub fn stretch(mesh: &DaeMesh, verts: &[flexskin::Vert], ids: &[usize], beams: &[[u32; 2]], samples: &[Sample], limit: f32) -> Drawn {
    // when each pair of the skin's nodes first lost a beam between them
    let of = |n: u32| ids.iter().position(|&i| i == n as usize).map(|i| i as u32);
    let mut lost: Vec<(u32, u32, usize)> = Vec::new();
    for (k, &[a, b]) in beams.iter().enumerate() {
        if let (Some(a), Some(b), Some(t)) = (of(a), of(b), samples.iter().position(|s| s.2[k])) {
            lost.push((a, b, t));
        }
    }
    let holds = |i: u32, n: u32| verts[i as usize].w.iter().any(|e| e.0 == n && e.1 != 0.0);
    let torn: Vec<usize> = mesh
        .tris
        .iter()
        .map(|t| {
            let on = |n: u32| t.iter().any(|&i| holds(i, n));
            lost.iter().filter(|&&(a, b, _)| on(a) && on(b)).map(|l| l.2).min().unwrap_or(usize::MAX)
        })
        .collect();
    let area = |t: &[u32; 3]| {
        let [a, b, c] = t.map(|i| mesh.pos[i as usize]);
        0.5 * (b - a).cross(c - a).length()
    };
    let whole: f32 = mesh.tris.iter().map(area).sum();
    let mut out = Drawn { worst: (0.0, 0, [0; 2]), over: 0.0 };
    for (step, (ms, nodes, _)) in samples.iter().enumerate() {
        let pos: Vec<Vec3> = verts.iter().map(|v| flexskin::eval(&v.w, v.off, v.nrm, nodes).0).collect();
        let mut over = 0.0;
        for (t, &when) in mesh.tris.iter().zip(&torn) {
            let mut most = 0.0f32;
            for k in 0..3 {
                let edge = [t[k], t[(k + 1) % 3]];
                let [a, b] = edge.map(|i| i as usize);
                let rest = mesh.pos[a].distance(mesh.pos[b]);
                if rest < 1e-4 {
                    continue;
                }
                let ratio = pos[a].distance(pos[b]) / rest;
                most = most.max(ratio);
                if step < when && ratio > out.worst.0 {
                    out.worst = (ratio, *ms, edge);
                }
            }
            if step >= when && most > limit {
                over += area(t);
            }
        }
        out.over = out.over.max(over / whole);
    }
    out
}
