//! One part's collision patch: a triangulation of its skin nodes on its outer surface
//! samples ([`super::skin_surface`]), after the generated cars' `gen2::rig::skin_hull`
//! (the render skin's restricted Delaunay triangles) with the FE surface in its place.
//!
//! Each sample's cell is its nearest skin node. Two nodes are neighbours where their cells
//! meet (samples of the two within [`TOUCH`]: the restricted Delaunay edges, which span glass
//! and wide panels), or where they are within [`REACH`] and the straight line between them
//! runs on the surface (a strip one cell wide, a bumper's face, has no cells meeting three at
//! a time). Every triple of neighbours is a candidate; it is kept when it is no sliver
//! (height at least [`SLIVER`] of its longest edge), its centroid and edge midpoints lie on
//! the surface ([`on_tol`]: it does not span a concave place), and it faces the samples'
//! outward normal round its centroid (|cos| at least [`LEAN`]), wound along it. Then a
//! manifold is taken greedily, smallest circumradius first (as a Delaunay triangulation
//! would): a triangle goes in only when each of its edges has at most one triangle already,
//! walked the other way, not folded onto it, and it overlaps no triangle taken (in its own
//! plane). Last, each piece's holes (its loops of open edges but the outline) under
//! [`FILL_MAX`] round are filled by ear clipping, and a piece whose open edges all lie on
//! loops under [`FILL_MAX`] is dropped: by the lint's rule it would be a hole, not skin.
//! Loops are joined at shared nodes as the lint joins them: a piece meeting the rest of
//! the patch at one node (the Camry's fender at the A-pillar's foot, between the hood, the
//! door, the bumper and the wheel opening) is part of the rest's outline and stays.

use super::skin_surface::Sample;
use super::skin_voxels::VOXEL;
use super::summary::Grid;
use glam::{DVec2, DVec3};
use std::collections::{BTreeMap, BTreeSet, HashMap};

/// Samples of two cells nearer than this make the cells neighbours (m).
pub const TOUCH: f64 = 1.9 * VOXEL;
/// Nodes this near whose line runs on the surface are neighbours (m).
pub const REACH: f64 = 0.7;
/// A triangle's least height over its longest edge (the lint's sliver).
pub const SLIVER: f64 = 0.1;
/// A triangle's least |cos| to the surface's outward normal round it.
pub const LEAN: f64 = 0.7;
/// Holes shorter than this round are filled, pieces with a shorter outline dropped (the
/// lint's `SKIN_HOLE_MAX`).
pub const FILL_MAX: f64 = 2.5;

/// How far a point of a candidate with longest edge `l` may lie from the surface (m): 4 cm
/// and the sag of a chord of that length on a 1.25 m radius (10 cm a metre).
pub fn on_tol(l: f64) -> f64 {
    0.04 + 0.1 * l
}

/// A patch: triangles over the nodes' indices (into `pos`).
pub struct Patch {
    pub tris: Vec<[usize; 3]>,
    /// The candidates on the surface, oriented (for a look).
    pub cands: Vec<[usize; 3]>,
}

fn quality(a: DVec3, b: DVec3, c: DVec3) -> f64 {
    let ang = |p: DVec3, q: DVec3, r: DVec3| (q - p).angle_between(r - p);
    ang(a, b, c).min(ang(b, c, a)).min(ang(c, a, b))
}

fn longest(a: DVec3, b: DVec3, c: DVec3) -> f64 {
    (a - b).length().max((b - c).length()).max((c - a).length())
}

pub fn sliver(a: DVec3, b: DVec3, c: DVec3) -> bool {
    let l = longest(a, b, c);
    l <= 0.0 || (b - a).cross(c - a).length() / l < SLIVER * l
}

fn circumradius(a: DVec3, b: DVec3, c: DVec3) -> f64 {
    let (x, y, z) = (a.distance(b), b.distance(c), c.distance(a));
    let area2 = (b - a).cross(c - a).length();
    x * y * z / (2.0 * area2).max(1e-12)
}

struct Surface<'a> {
    s: &'a [Sample],
    grid: Grid,
}

impl Surface<'_> {
    fn on(&self, p: DVec3, tol: f64) -> bool {
        self.grid.nearest(p, tol).is_some()
    }
    /// The samples' outward normal round `p` (area-weighted, within `r`).
    fn normal(&self, p: DVec3, r: f64) -> DVec3 {
        let mut n = DVec3::ZERO;
        self.grid.within(p, r, |i, _| n += self.s[i as usize].n * self.s[i as usize].area);
        n.normalize_or_zero()
    }
}

/// The neighbours (see the module docs).
fn neighbours(pos: &[DVec3], samples: &[Sample], surf: &Surface) -> Vec<BTreeSet<usize>> {
    let n = pos.len();
    let cell: Vec<usize> = samples
        .iter()
        .map(|s| (0..n).min_by(|&a, &b| pos[a].distance_squared(s.p).total_cmp(&pos[b].distance_squared(s.p)).then(a.cmp(&b))).unwrap_or(0))
        .collect();
    let mut adj: Vec<BTreeSet<usize>> = vec![BTreeSet::new(); n];
    for (i, s) in samples.iter().enumerate() {
        surf.grid.within(s.p, TOUCH, |j, _| {
            let (a, b) = (cell[i], cell[j as usize]);
            if a != b {
                adj[a].insert(b);
                adj[b].insert(a);
            }
        });
    }
    for a in 0..n {
        for b in a + 1..n {
            let l = pos[a].distance(pos[b]);
            if l <= REACH && [0.25, 0.5, 0.75].iter().all(|&t| surf.on(pos[a].lerp(pos[b], t), on_tol(l))) {
                adj[a].insert(b);
                adj[b].insert(a);
            }
        }
    }
    adj
}

/// The patch over `pos` (the part's skin nodes) from `samples` (its outer surface).
pub fn patch(pos: &[DVec3], samples: &[Sample]) -> Patch {
    let n = pos.len();
    let surf = Surface { s: samples, grid: Grid::new(samples.iter().map(|s| s.p).collect(), 0.05) };
    let adj = neighbours(pos, samples, &surf);
    let mut kept: Vec<([usize; 3], f64)> = Vec::new();
    let mut n_cand = 0;
    for a in 0..n {
        for &b in adj[a].range(a + 1..) {
            for &c in adj[b].range(b + 1..) {
                if !adj[a].contains(&c) {
                    continue;
                }
                n_cand += 1;
                let [pa, pb, pc] = [pos[a], pos[b], pos[c]];
                if sliver(pa, pb, pc) {
                    continue;
                }
                let tol = on_tol(longest(pa, pb, pc));
                let cen = (pa + pb + pc) / 3.0;
                if ![cen, 0.5 * (pa + pb), 0.5 * (pb + pc), 0.5 * (pc + pa)].iter().all(|&q| surf.on(q, tol)) {
                    continue;
                }
                let nr = surf.normal(cen, 0.12_f64.max(0.5 * longest(pa, pb, pc)));
                let nn = (pb - pa).cross(pc - pa).normalize_or_zero();
                let cos = nn.dot(nr);
                if cos.abs() < LEAN {
                    continue;
                }
                kept.push((if cos < 0.0 { [a, c, b] } else { [a, b, c] }, circumradius(pa, pb, pc)));
            }
        }
    }
    kept.sort_by(|x, y| x.1.total_cmp(&y.1).then(x.0.cmp(&y.0)));
    let n_kept = kept.len();
    let cands: Vec<[usize; 3]> = kept.iter().map(|x| x.0).collect();
    let mut tris = manifold(pos, kept.into_iter().map(|x| x.0));
    let n_man = tris.len();
    fill(pos, &surf, &mut tris);
    let n_fill = tris.len();
    drop_islands(pos, &mut tris);
    if std::env::var("FE_SKIN_DEBUG").is_ok() {
        eprintln!("  patch: {n} nodes, {} samples, {n_cand} candidates, {n_kept} on the surface, {n_man} manifold, {n_fill} filled, {} kept", samples.len(), tris.len());
    }
    Patch { tris, cands }
}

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

/// Take triangles in the given order while every edge keeps at most two, walked opposite
/// ways, not folded onto each other, and none overlaps one taken.
pub fn manifold(pos: &[DVec3], order: impl Iterator<Item = [usize; 3]>) -> Vec<[usize; 3]> {
    let mut walk: HashMap<(usize, usize), usize> = HashMap::new();
    let mut out: Vec<[usize; 3]> = Vec::new();
    let nrm = |t: &[usize; 3]| (pos[t[1]] - pos[t[0]]).cross(pos[t[2]] - pos[t[0]]).normalize_or_zero();
    let bbox = |t: &[usize; 3]| (pos[t[0]].min(pos[t[1]]).min(pos[t[2]]), pos[t[0]].max(pos[t[1]]).max(pos[t[2]]));
    let mut why = [0usize; 3];
    'next: for t in order {
        let n0 = nrm(&t);
        for k in 0..3 {
            let (a, b) = (t[k], t[(k + 1) % 3]);
            if walk.contains_key(&(a, b)) {
                why[0] += 1;
                continue 'next;
            }
            if let Some(&o) = walk.get(&(b, a)) {
                if nrm(&out[o]).dot(n0) < -0.2 {
                    why[1] += 1;
                    continue 'next;
                }
            }
        }
        let (lo, hi) = bbox(&t);
        for u in &out {
            let (l2, h2) = bbox(u);
            if hi.cmplt(l2).any() || h2.cmplt(lo).any() || nrm(u).dot(n0) < 0.3 {
                continue;
            }
            if overlap(pos, &t, u) {
                why[2] += 1;
                continue 'next;
            }
        }
        for k in 0..3 {
            walk.insert((t[k], t[(k + 1) % 3]), out.len());
        }
        out.push(t);
    }
    if std::env::var("FE_SKIN_DEBUG").is_ok() {
        eprintln!("    manifold rejects: edge walked {}, folded {}, overlap {}", why[0], why[1], why[2]);
    }
    out
}

/// Loops of open edges, each as the walk that fills it (each open edge reversed).
pub fn holes(tris: &[[usize; 3]]) -> Vec<Vec<usize>> {
    let mut dir: BTreeSet<(usize, usize)> = BTreeSet::new();
    for t in tris {
        for k in 0..3 {
            dir.insert((t[k], t[(k + 1) % 3]));
        }
    }
    let mut next: BTreeMap<usize, Vec<usize>> = BTreeMap::new();
    for &(a, b) in &dir {
        if !dir.contains(&(b, a)) {
            next.entry(b).or_default().push(a);
        }
    }
    let mut used: BTreeSet<(usize, usize)> = BTreeSet::new();
    let mut loops = Vec::new();
    let starts: Vec<(usize, usize)> = next.iter().flat_map(|(&a, v)| v.iter().map(move |&b| (a, b))).collect();
    for (a0, b0) in starts {
        if used.contains(&(a0, b0)) {
            continue;
        }
        let mut lp = vec![a0];
        let (mut a, mut b) = (a0, b0);
        loop {
            used.insert((a, b));
            if b == a0 {
                break;
            }
            lp.push(b);
            let Some(nb) = next.get(&b).and_then(|v| v.iter().copied().find(|&c| !used.contains(&(b, c)))) else {
                lp.clear();
                break;
            };
            a = b;
            b = nb;
            if lp.len() > 10_000 {
                lp.clear();
                break;
            }
        }
        if lp.len() >= 3 {
            loops.push(lp);
        }
    }
    loops
}

/// Each triangle's piece (triangles joined by edges), as the index of its first triangle.
fn pieces(tris: &[[usize; 3]]) -> (Vec<usize>, HashMap<(usize, usize), Vec<usize>>) {
    let mut by: HashMap<(usize, usize), Vec<usize>> = HashMap::new();
    for (k, t) in tris.iter().enumerate() {
        for e in 0..3 {
            let (a, b) = (t[e], t[(e + 1) % 3]);
            by.entry((a.min(b), a.max(b))).or_default().push(k);
        }
    }
    let mut comp = vec![usize::MAX; tris.len()];
    for s in 0..tris.len() {
        if comp[s] != usize::MAX {
            continue;
        }
        comp[s] = s;
        let mut stack = vec![s];
        while let Some(k) = stack.pop() {
            for e in 0..3 {
                let (a, b) = (tris[k][e], tris[k][(e + 1) % 3]);
                for &j in &by[&(a.min(b), a.max(b))] {
                    if comp[j] == usize::MAX {
                        comp[j] = s;
                        stack.push(j);
                    }
                }
            }
        }
    }
    (comp, by)
}

fn round(pos: &[DVec3], lp: &[usize]) -> f64 {
    (0..lp.len()).map(|k| pos[lp[k]].distance(pos[lp[(k + 1) % lp.len()]])).sum()
}

/// Fill each piece's holes under [`FILL_MAX`] round (its loops but the longest, the outline).
fn fill(pos: &[DVec3], surf: &Surface, tris: &mut Vec<[usize; 3]>) {
    let (comp, by) = pieces(tris);
    let loops = holes(tris);
    // a loop's piece: the triangle on its first edge
    let piece = |lp: &Vec<usize>| by[&(lp[0].min(lp[1]), lp[0].max(lp[1]))].first().map(|&k| comp[k]);
    let mut outline: BTreeMap<usize, f64> = BTreeMap::new();
    for lp in &loops {
        if let Some(p) = piece(lp) {
            let e = outline.entry(p).or_insert(0.0);
            *e = e.max(round(pos, lp));
        }
    }
    let mut have: BTreeSet<[usize; 3]> = tris.iter().map(|t| { let mut k = *t; k.sort(); k }).collect();
    for lp in loops {
        let r = round(pos, &lp);
        if r >= FILL_MAX || piece(&lp).is_none_or(|p| outline[&p] <= r) {
            continue;
        }
        let mut v = lp.clone();
        let mut add: Vec<[usize; 3]> = Vec::new();
        while v.len() > 3 {
            let m = v.len();
            let best = (0..m)
                .map(|i| {
                    let t = [v[(i + m - 1) % m], v[i], v[(i + 1) % m]];
                    let [a, b, c] = t.map(|j| pos[j]);
                    let nn = (b - a).cross(c - a).normalize_or_zero();
                    let ok = nn.dot(surf.normal((a + b + c) / 3.0, 0.3)) > 0.0 && !sliver(a, b, c);
                    (i, ok, quality(a, b, c))
                })
                .max_by(|x, y| (x.1, x.2).partial_cmp(&(y.1, y.2)).unwrap().then(y.0.cmp(&x.0)))
                .unwrap();
            let i = best.0;
            add.push([v[(i + m - 1) % m], v[i], v[(i + 1) % m]]);
            v.remove(i);
        }
        add.push([v[0], v[1], v[2]]);
        if add.iter().any(|t| { let mut k = *t; k.sort(); have.contains(&k) }) {
            continue;
        }
        for t in add {
            let mut k = t;
            k.sort();
            have.insert(k);
            tris.push(t);
        }
    }
}

/// Each open edge's loop, as the lint's `skin_holes` finds them: the open edges joined at
/// shared nodes, with each loop's length. `(edge -> loop, loop lengths)`.
fn open_loops(pos: &[DVec3], by: &HashMap<(usize, usize), Vec<usize>>) -> (BTreeMap<(usize, usize), usize>, Vec<f64>) {
    let open: BTreeSet<(usize, usize)> = by.iter().filter(|(_, v)| v.len() == 1).map(|(&e, _)| e).collect();
    let mut nb: BTreeMap<usize, Vec<usize>> = BTreeMap::new();
    for &(a, b) in &open {
        nb.entry(a).or_default().push(b);
        nb.entry(b).or_default().push(a);
    }
    let mut node_loop: BTreeMap<usize, usize> = BTreeMap::new();
    let mut len: Vec<f64> = Vec::new();
    for &s in nb.keys() {
        if node_loop.contains_key(&s) {
            continue;
        }
        let id = len.len();
        len.push(0.0);
        node_loop.insert(s, id);
        let mut stack = vec![s];
        while let Some(x) = stack.pop() {
            for &y in &nb[&x] {
                if let std::collections::btree_map::Entry::Vacant(e) = node_loop.entry(y) {
                    e.insert(id);
                    stack.push(y);
                }
            }
        }
    }
    for &(a, b) in &open {
        len[node_loop[&a]] += pos[a].distance(pos[b]);
    }
    (open.iter().map(|&(a, b)| ((a, b), node_loop[&a])).collect(), len)
}

/// The lengths of the loops of open edges, joined at shared nodes as the lint joins them.
pub fn loop_lengths(pos: &[DVec3], tris: &[[usize; 3]]) -> Vec<f64> {
    open_loops(pos, &pieces(tris).1).1
}

/// Drop every piece whose open edges all lie on loops under [`FILL_MAX`] round, the loops
/// joined at shared nodes as the lint joins them (a piece meeting the rest at a corner is
/// part of the rest's outline, not a hole), until none is left (see the module docs).
fn drop_islands(pos: &[DVec3], tris: &mut Vec<[usize; 3]>) {
    loop {
        let (comp, by) = pieces(tris);
        let (edge_loop, len) = open_loops(pos, &by);
        // a piece is kept when one of its open edges is on a long loop (or it has none)
        let mut keep: BTreeMap<usize, bool> = (0..tris.len()).map(|k| (comp[k], true)).collect();
        let mut short: BTreeMap<usize, bool> = BTreeMap::new();
        for (k, t) in tris.iter().enumerate() {
            for j in 0..3 {
                let (a, b) = (t[j], t[(j + 1) % 3]);
                if let Some(&l) = edge_loop.get(&(a.min(b), a.max(b))) {
                    *short.entry(comp[k]).or_insert(true) &= len[l] < FILL_MAX;
                }
            }
        }
        for (c, s) in short {
            keep.insert(c, !s);
        }
        if keep.values().all(|&v| v) {
            return;
        }
        if std::env::var("FE_SKIN_DEBUG").is_ok() {
            for (&c, _) in keep.iter().filter(|x| !*x.1) {
                let ts: Vec<&[usize; 3]> = tris.iter().enumerate().filter(|(k, _)| comp[*k] == c).map(|x| x.1).collect();
                let cen = ts.iter().flat_map(|t| t.iter()).map(|&i| pos[i]).sum::<DVec3>() / (3 * ts.len()) as f64;
                eprintln!("    dropped piece: {} triangles at {cen:.2}", ts.len());
            }
        }
        let mut k = 0;
        tris.retain(|_| {
            k += 1;
            keep[&comp[k - 1]]
        });
    }
}
