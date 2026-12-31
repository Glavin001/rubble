//! The collision skin's fallback (and v1, the "before" the surface skin is measured
//! against): the convex hull of the outer groups' colliding nodes (body,
//! frame, closures, bumpers; not lumps, hubs or rigidifiers), wound outward. A hull is
//! closed, faces out and does not cross itself by construction, so the skin's hard rules
//! hold; what it does not do is follow the car's concave places (the windscreen's base, a
//! notchback's rear window, the wheel arches, a pickup's bed), which it spans flat. Nodes
//! nearer than [`SKIN_GAP`] to one already taken are left out (closures and bumpers are
//! taken first), and a hull node within [`CLEAR`] of a triangle or an edge it is not on is
//! dropped and the hull made again, so no two of the skin's primitives start within the
//! lint's 2 mm. A triangle owned by a closure or bumper when one of its nodes is one (the
//! moving part owns the bridge), and in that part's latch or first bolt group when it also
//! has a node of another part.

use super::classify::Kind;
use super::draft::{DTri, Draft};
use super::hardware::Site;
use glam::DVec3;
use std::collections::HashMap;

pub const SKIN_GAP: f64 = 0.03;
pub const CLEAR: f64 = 0.004;

/// The convex hull of `pts` (indices into it), wound so a→b × a→c faces out. Points on a
/// face's plane are left inside.
pub fn hull(pts: &[DVec3]) -> Vec<[usize; 3]> {
    let n = pts.len();
    if n < 4 {
        return Vec::new();
    }
    let scale = pts.iter().fold(0.0f64, |a, p| a.max(p.abs().max_element())).max(1.0);
    let eps = 1e-9 * scale;
    let i0 = (0..n).min_by(|&a, &b| pts[a].x.total_cmp(&pts[b].x).then(a.cmp(&b))).unwrap();
    let far = |f: &dyn Fn(usize) -> f64| (0..n).max_by(|&a, &b| f(a).total_cmp(&f(b)).then(b.cmp(&a))).unwrap();
    let i1 = far(&|i| pts[i].distance(pts[i0]));
    let i2 = far(&|i| (pts[i] - pts[i0]).cross(pts[i1] - pts[i0]).length());
    let nrm = (pts[i1] - pts[i0]).cross(pts[i2] - pts[i0]);
    let i3 = far(&|i| (pts[i] - pts[i0]).dot(nrm).abs());
    if (pts[i3] - pts[i0]).dot(nrm).abs() < eps * scale {
        return Vec::new();
    }
    let inside = (pts[i0] + pts[i1] + pts[i2] + pts[i3]) / 4.0;
    let plane = |f: [usize; 3]| {
        let nn = (pts[f[1]] - pts[f[0]]).cross(pts[f[2]] - pts[f[0]]).normalize_or_zero();
        (nn, nn.dot(pts[f[0]]))
    };
    let mut faces: Vec<([usize; 3], DVec3, f64, bool)> = Vec::new();
    for f in [[i0, i1, i2], [i0, i1, i3], [i0, i2, i3], [i1, i2, i3]] {
        let (nn, off) = plane(f);
        let f = if nn.dot(inside) - off > 0.0 { [f[0], f[2], f[1]] } else { f };
        let (nn, off) = plane(f);
        faces.push((f, nn, off, true));
    }
    for p in 0..n {
        if [i0, i1, i2, i3].contains(&p) {
            continue;
        }
        let q = pts[p];
        let vis: Vec<usize> = (0..faces.len()).filter(|&k| faces[k].3 && faces[k].1.dot(q) - faces[k].2 > eps).collect();
        if vis.is_empty() {
            continue;
        }
        let mut edges: HashMap<(usize, usize), usize> = HashMap::new();
        for (k, f) in faces.iter().enumerate().filter(|(_, f)| f.3) {
            for e in 0..3 {
                edges.insert((f.0[e], f.0[(e + 1) % 3]), k);
            }
        }
        let mut horizon = Vec::new();
        for &k in &vis {
            let f = faces[k].0;
            for e in 0..3 {
                let (a, b) = (f[e], f[(e + 1) % 3]);
                if let Some(&o) = edges.get(&(b, a)) {
                    if !vis.contains(&o) {
                        horizon.push((a, b));
                    }
                }
            }
        }
        for &k in &vis {
            faces[k].3 = false;
        }
        for (a, b) in horizon {
            let f = [a, b, p];
            let (nn, off) = plane(f);
            faces.push((f, nn, off, true));
        }
    }
    faces.into_iter().filter(|f| f.3).map(|f| f.0).collect()
}

fn seg_dist(p: DVec3, q: DVec3, a: DVec3, b: DVec3) -> f64 {
    // closest points of two segments (clamped)
    let (d1, d2, r) = (q - p, b - a, p - a);
    let (aa, ee, ff) = (d1.dot(d1), d2.dot(d2), d2.dot(r));
    let (c, bb) = (d1.dot(r), d1.dot(d2));
    let den = aa * ee - bb * bb;
    let mut s = if den > 1e-12 { ((bb * ff - c * ee) / den).clamp(0.0, 1.0) } else { 0.0 };
    let mut t = (bb * s + ff) / ee.max(1e-12);
    if t < 0.0 {
        t = 0.0;
        s = (-c / aa.max(1e-12)).clamp(0.0, 1.0);
    } else if t > 1.0 {
        t = 1.0;
        s = ((bb - c) / aa.max(1e-12)).clamp(0.0, 1.0);
    }
    (p + d1 * s).distance(a + d2 * t)
}

fn tri_dist(p: DVec3, a: DVec3, b: DVec3, c: DVec3) -> f64 {
    let n = (b - a).cross(c - a);
    let nn = n.length_squared();
    if nn > 1e-18 {
        let t = (p - a).dot(n) / nn;
        let q = p - n * t;
        let inside = [(a, b), (b, c), (c, a)].iter().all(|&(u, v)| (v - u).cross(q - u).dot(n) >= 0.0);
        if inside {
            return (p - q).length();
        }
    }
    seg_dist(p, p, a, b).min(seg_dist(p, p, b, c)).min(seg_dist(p, p, c, a))
}

/// The first offending hull node (by index), if any primitive pair is nearer than CLEAR.
fn offender(pts: &[DVec3], tris: &[[usize; 3]]) -> Option<usize> {
    let mut verts: Vec<usize> = tris.iter().flatten().copied().collect();
    verts.sort_unstable();
    verts.dedup();
    for &v in &verts {
        for t in tris {
            if !t.contains(&v) && tri_dist(pts[v], pts[t[0]], pts[t[1]], pts[t[2]]) < CLEAR {
                return Some(v);
            }
        }
    }
    let mut edges: Vec<(usize, usize)> = tris.iter().flat_map(|t| [(t[0], t[1]), (t[1], t[2]), (t[2], t[0])]).map(|(a, b)| (a.min(b), a.max(b))).collect();
    edges.sort_unstable();
    edges.dedup();
    for (x, &(a, b)) in edges.iter().enumerate() {
        for &(c, e) in &edges[x + 1..] {
            if [c, e].contains(&a) || [c, e].contains(&b) {
                continue;
            }
            if seg_dist(pts[a], pts[b], pts[c], pts[e]) < CLEAR {
                return Some(a.max(c));
            }
        }
    }
    None
}

/// The hull skin into `d.tris`; returns the nodes left out for clearance.
pub fn build(d: &mut Draft, sites: &[Site]) -> usize {
    let outer = |k: Kind| matches!(k, Kind::Body | Kind::Frame | Kind::Door | Kind::Hood | Kind::Trunk | Kind::Bumper);
    let movable = |k: Kind| matches!(k, Kind::Door | Kind::Hood | Kind::Trunk | Kind::Bumper);
    let mut order: Vec<usize> = (0..d.nodes.len()).filter(|&i| d.nodes[i].contact && !d.rigid.contains(&i) && outer(d.groups[d.nodes[i].group].kind)).collect();
    order.sort_by_key(|&i| (!movable(d.groups[d.nodes[i].group].kind), i));
    let mut take: Vec<usize> = Vec::new();
    for i in order {
        if take.iter().all(|&j| d.len(i, j) >= SKIN_GAP) {
            take.push(i);
        }
    }
    let mut dropped = 0;
    let tris = loop {
        let pts: Vec<DVec3> = take.iter().map(|&i| d.p(i)).collect();
        let t = hull(&pts);
        match offender(&pts, &t) {
            Some(v) if dropped < 60 => {
                take.remove(v);
                dropped += 1;
            }
            _ => break t.into_iter().map(|f| f.map(|k| take[k])).collect::<Vec<[usize; 3]>>(),
        }
    };
    for t in tris {
        let gs = t.map(|i| d.nodes[i].group);
        let own = gs.iter().copied().find(|&g| movable(d.groups[g].kind)).unwrap_or(gs[0]);
        let mixed = gs.iter().any(|&g| g != own);
        let bg = if mixed && movable(d.groups[own].kind) {
            sites.iter().filter(|s| s.g == own).max_by_key(|s| (s.kind == super::hardware::SiteKind::Latch) as u8).map(|s| s.name.clone())
        } else {
            None
        };
        d.tris.push(DTri { inner: false, n: t, group: own, break_group: bg });
    }
    dropped
}
