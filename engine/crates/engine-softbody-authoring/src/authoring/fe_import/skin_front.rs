//! A patch's manifold ([`Sheet`]: the checks every triangle passes to join it) and the
//! closing of its front ([`close`]), after [`super::skin_mesh`]'s restricted Delaunay pass.
//!
//! The Delaunay pass takes a triangle only where the three nodes' cells meet on the surface,
//! so it stops short of a part's outline and of narrow places: a door's bottom edge below its
//! lowest row of nodes, the strip of a bumper's face, a fender or a rear quarter joined to the
//! rest of the body's skin through a pillar. Those pieces then cover less of the surface than
//! the nodes on it could, or are left islands the hole rule drops. The front is closed with
//! the nodes the patch already has: for each open edge, the node that makes the best
//! triangle with it (smallest circumradius) where that triangle lies on the surface (its
//! points on a grid [`GRID`] apart within [`super::skin_mesh::on_tol`]), faces out along the
//! open edge's own winding (|cos| to the samples' normal at least `LEAN`), is no sliver,
//! has no edge over [`FRONT_REACH`], fits the manifold ([`Sheet::fits`]) and crosses no
//! triangle of the patch; repeated until no edge takes one. Adds no node.

use super::skin_mesh::{self, Surface, LEAN};
use glam::{DVec2, DVec3};
use std::collections::HashMap;

/// The longest edge a front triangle may have (m): the rulebook's skin edge band reaches
/// 0.54 m at p50 (C9); a door's or a bumper's outline between its corner nodes is up to a
/// metre.
pub const FRONT_REACH: f64 = 1.0;
/// The spacing of the points a front triangle is checked on the surface at (m).
pub const GRID: f64 = 0.06;

/// Whether triangles `t` and `u` overlap in `t`'s plane (each shrunk 2 % about its centroid,
/// so a shared edge or corner is no overlap).
fn overlap(pos: &[DVec3], t: &[usize; 3], u: &[usize; 3]) -> bool {
    let [a, b, c] = t.map(|i| pos[i]);
    let n = (b - a).cross(c - a).normalize_or_zero();
    let e1 = (b - a).normalize_or_zero();
    let e2 = n.cross(e1);
    let proj = |tr: &[usize; 3]| {
        let p = tr.map(|i| pos[i]);
        let cen = (p[0] + p[1] + p[2]) / 3.0;
        p.map(|q| {
            let q = cen + (q - cen) * 0.98;
            DVec2::new((q - a).dot(e1), (q - a).dot(e2))
        })
    };
    let (p, q) = (proj(t), proj(u));
    for tri in [&p, &q] {
        for k in 0..3 {
            let d = tri[(k + 1) % 3] - tri[k];
            let ax = DVec2::new(-d.y, d.x);
            let (lo1, hi1) = p.iter().fold((f64::MAX, f64::MIN), |(l, h), v| (l.min(v.dot(ax)), h.max(v.dot(ax))));
            let (lo2, hi2) = q.iter().fold((f64::MAX, f64::MIN), |(l, h), v| (l.min(v.dot(ax)), h.max(v.dot(ax))));
            if hi1 <= lo2 || hi2 <= lo1 {
                return false;
            }
        }
    }
    true
}

/// Whether segment `p`-`q` passes through triangle `t` (strictly inside both).
fn seg_through(p: DVec3, q: DVec3, t: [DVec3; 3]) -> bool {
    let (e1, e2) = (t[1] - t[0], t[2] - t[0]);
    let d = q - p;
    let h = d.cross(e2);
    let det = e1.dot(h);
    if det.abs() < 1e-12 {
        return false;
    }
    let f = 1.0 / det;
    let s = p - t[0];
    let u = f * s.dot(h);
    let qv = s.cross(e1);
    let v = f * d.dot(qv);
    let w = f * e2.dot(qv);
    let eps = 1e-6;
    u > eps && v > eps && u + v < 1.0 - eps && w > eps && w < 1.0 - eps
}

/// A patch's triangles with the manifold's bookkeeping: every edge on at most two, walked
/// opposite ways, not folded onto each other (normals at most about 100° apart), and no two
/// overlapping in their plane.
pub struct Sheet<'a> {
    pos: &'a [DVec3],
    walk: HashMap<(usize, usize), usize>,
    pub tris: Vec<[usize; 3]>,
    /// Rejections: edge walked, folded, overlap.
    pub why: [usize; 3],
}

impl<'a> Sheet<'a> {
    pub fn new(pos: &'a [DVec3]) -> Self {
        Sheet { pos, walk: HashMap::new(), tris: Vec::new(), why: [0; 3] }
    }
    fn nrm(&self, t: &[usize; 3]) -> DVec3 {
        let p = self.pos;
        (p[t[1]] - p[t[0]]).cross(p[t[2]] - p[t[0]]).normalize_or_zero()
    }
    fn bbox(&self, t: &[usize; 3]) -> (DVec3, DVec3) {
        let p = self.pos;
        (p[t[0]].min(p[t[1]]).min(p[t[2]]), p[t[0]].max(p[t[1]]).max(p[t[2]]))
    }
    /// Whether `t` may join (see the type's docs); counts the reason when not.
    pub fn fits(&mut self, t: &[usize; 3]) -> bool {
        let n0 = self.nrm(t);
        for k in 0..3 {
            let (a, b) = (t[k], t[(k + 1) % 3]);
            if self.walk.contains_key(&(a, b)) {
                self.why[0] += 1;
                return false;
            }
            if let Some(&o) = self.walk.get(&(b, a)) {
                if self.nrm(&self.tris[o]).dot(n0) < -0.2 {
                    self.why[1] += 1;
                    return false;
                }
            }
        }
        let (lo, hi) = self.bbox(t);
        for u in &self.tris {
            let (l2, h2) = self.bbox(u);
            if hi.cmplt(l2).any() || h2.cmplt(lo).any() || self.nrm(u).dot(n0) < 0.3 {
                continue;
            }
            if overlap(self.pos, t, u) {
                self.why[2] += 1;
                return false;
            }
        }
        true
    }
    pub fn add(&mut self, t: [usize; 3]) {
        for k in 0..3 {
            self.walk.insert((t[k], t[(k + 1) % 3]), self.tris.len());
        }
        self.tris.push(t);
    }
    /// Whether `t` and a triangle of the sheet sharing no node with it pass through each
    /// other (an edge of one through the other).
    fn crosses(&self, t: &[usize; 3]) -> bool {
        let p = self.pos;
        let w = t.map(|i| p[i]);
        let (lo, hi) = self.bbox(t);
        self.tris.iter().any(|u| {
            let (l2, h2) = self.bbox(u);
            if hi.cmplt(l2).any() || h2.cmplt(lo).any() {
                return false;
            }
            let v = u.map(|i| p[i]);
            let shared = |a: usize, b: usize, tr: &[usize; 3]| tr.contains(&a) || tr.contains(&b);
            (0..3).any(|k| !shared(t[k], t[(k + 1) % 3], u) && seg_through(w[k], w[(k + 1) % 3], v))
                || (0..3).any(|k| !shared(u[k], u[(k + 1) % 3], t) && seg_through(v[k], v[(k + 1) % 3], w))
        })
    }
}

/// Whether triangle `t` lies on the surface: points on a grid about [`GRID`] apart over it
/// (its corners' own excepted) each within `on_tol` of its longest edge.
fn on_surface(pos: &[DVec3], surf: &Surface, t: &[usize; 3]) -> bool {
    let [a, b, c] = t.map(|i| pos[i]);
    let l = skin_mesh::longest(a, b, c);
    let tol = skin_mesh::on_tol(l);
    let m = ((l / GRID).ceil() as usize).max(2);
    for i in 0..=m {
        for j in 0..=(m - i) {
            if (i == 0 && j == 0) || i == m || j == m {
                continue;
            }
            let q = a + (b - a) * (i as f64 / m as f64) + (c - a) * (j as f64 / m as f64);
            if !surf.on(q, tol) {
                return false;
            }
        }
    }
    true
}

/// Close the front of `sheet` with its own nodes (see the module docs); returns how many
/// triangles were added.
pub fn close(pos: &[DVec3], surf: &Surface, sheet: &mut Sheet) -> usize {
    let n = pos.len();
    let mut added = 0;
    loop {
        // open edges, each walked by its triangle a -> b: the new one walks b -> a
        let mut open: Vec<(usize, usize)> = sheet.walk.keys().copied().filter(|&(a, b)| !sheet.walk.contains_key(&(b, a))).collect();
        open.sort_unstable();
        let mut cands: Vec<(f64, [usize; 3])> = Vec::new();
        for &(a, b) in &open {
            let mid = 0.5 * (pos[a] + pos[b]);
            for c in 0..n {
                if c == a || c == b || pos[c].distance(mid) > FRONT_REACH {
                    continue;
                }
                let t = [b, a, c];
                let [pa, pb, pc] = t.map(|i| pos[i]);
                if skin_mesh::longest(pa, pb, pc) > FRONT_REACH || skin_mesh::sliver(pa, pb, pc) {
                    continue;
                }
                let cen = (pa + pb + pc) / 3.0;
                let nn = (pb - pa).cross(pc - pa).normalize_or_zero();
                let cos = nn.dot(surf.normal(cen, 0.12_f64.max(0.5 * skin_mesh::longest(pa, pb, pc))));
                if let Ok(v) = std::env::var("FE_FRONT_PROBE") {
                    let f: Vec<f64> = v.split(',').map(|x| x.parse().unwrap()).collect();
                    let c0 = DVec3::new(f[0], f[1], f[2]);
                    if [pa, pb, pc].iter().all(|p| p.distance(c0) < f[3]) {
                        eprintln!("   front {:?}: {pa:.2} {pb:.2} {pc:.2} cos {cos:.2} on {} fits? crosses {}", t, on_surface(pos, surf, &t), sheet.crosses(&t));
                    }
                }
                if cos < LEAN {
                    continue;
                }
                if !on_surface(pos, surf, &t) {
                    continue;
                }
                cands.push((skin_mesh::circumradius(pa, pb, pc), t));
            }
        }
        cands.sort_by(|x, y| x.0.total_cmp(&y.0).then(x.1.cmp(&y.1)));
        let mut round = 0;
        for (_, t) in cands {
            if sheet.fits(&t) && !sheet.crosses(&t) {
                sheet.add(t);
                round += 1;
            }
        }
        added += round;
        if round == 0 {
            return added;
        }
    }
}
