//! One part's collision patch: the restricted Delaunay triangulation of its skin nodes on
//! its outer surface samples ([`super::skin_surface`]), the method of the generated cars'
//! `gen2::rig::skin_hull` on the FE surface in place of the render skin.
//!
//! Each sample's cell is its nearest skin node; two nodes are neighbours where their cells
//! meet (samples of the two within [`TOUCH`]); every triple of pairwise neighbours is a
//! candidate, and of four mutual neighbours the longer diagonal is left out (a quad keeps
//! its shorter one). A candidate is kept when it is no sliver (height at least
//! [`SLIVER`] of its longest edge) and faces its three cells' area-weighted outward normal
//! (|cos| at least [`LEAN`]), wound along that normal. Then a manifold is taken greedily,
//! best triangles first: a triangle goes in only when each of its edges has at most one
//! triangle already, walked the other way, and the two do not fold onto each other. Last,
//! every loop of open edges shorter than [`FILL_MAX`] round is filled by ear clipping
//! (the ear whose least angle is largest first, facing its corners' cells).

use super::skin_surface::Sample;
use super::skin_voxels::VOXEL;
use super::summary::Grid;
use glam::DVec3;
use std::collections::{BTreeMap, BTreeSet, HashMap};

/// Samples of two cells nearer than this make the cells neighbours (m).
pub const TOUCH: f64 = 1.9 * VOXEL;
/// A triangle's least height over its longest edge (the lint's sliver).
pub const SLIVER: f64 = 0.1;
/// A triangle's least |cos| to its cells' outward normal.
pub const LEAN: f64 = 0.7;
/// Holes shorter than this round are filled (the lint's `SKIN_HOLE_MAX`).
pub const FILL_MAX: f64 = 2.5;

/// A patch: triangles over the nodes' indices (into `pos`), and each node's cell normal.
pub struct Patch {
    pub tris: Vec<[usize; 3]>,
    pub normal: Vec<DVec3>,
    /// Each sample's cell (node index).
    pub cell: Vec<usize>,
}

fn quality(a: DVec3, b: DVec3, c: DVec3) -> f64 {
    // the least angle (rad)
    let ang = |p: DVec3, q: DVec3, r: DVec3| (q - p).angle_between(r - p);
    ang(a, b, c).min(ang(b, c, a)).min(ang(c, a, b))
}

fn sliver(a: DVec3, b: DVec3, c: DVec3) -> bool {
    let l = (a - b).length().max((b - c).length()).max((c - a).length());
    l <= 0.0 || (b - a).cross(c - a).length() / l < SLIVER * l
}

/// The patch over `pos` (the part's skin nodes) from `samples` (its outer surface).
pub fn patch(pos: &[DVec3], samples: &[Sample]) -> Patch {
    let n = pos.len();
    let cell: Vec<usize> = samples
        .iter()
        .map(|s| (0..n).min_by(|&a, &b| pos[a].distance_squared(s.p).total_cmp(&pos[b].distance_squared(s.p)).then(a.cmp(&b))).unwrap_or(0))
        .collect();
    let mut normal = vec![DVec3::ZERO; n];
    for (s, &c) in samples.iter().zip(&cell) {
        normal[c] += s.n * s.area;
    }
    let grid = Grid::new(samples.iter().map(|s| s.p).collect(), TOUCH);
    let mut adj: Vec<BTreeSet<usize>> = vec![BTreeSet::new(); n];
    for (i, s) in samples.iter().enumerate() {
        grid.within(s.p, TOUCH, |j, _| {
            let (a, b) = (cell[i], cell[j as usize]);
            if a != b {
                adj[a].insert(b);
                adj[b].insert(a);
            }
        });
    }
    let mut cands: BTreeSet<[usize; 3]> = BTreeSet::new();
    for a in 0..n {
        for &b in adj[a].range(a + 1..) {
            for &c in adj[b].range(b + 1..) {
                if adj[a].contains(&c) {
                    cands.insert([a, b, c]);
                }
            }
        }
    }
    let mut drop: BTreeSet<(usize, usize)> = BTreeSet::new();
    for &[a, b, c] in &cands {
        for &e in adj[c].range(c + 1..) {
            if !(adj[a].contains(&e) && adj[b].contains(&e)) {
                continue;
            }
            let q = [a, b, c, e];
            let dd = |i: usize, j: usize| pos[q[i]].distance(pos[q[j]]);
            let pairings = [((0, 1), (2, 3)), ((0, 2), (1, 3)), ((0, 3), (1, 2))];
            let ((i0, j0), (i1, j1)) = *pairings.iter().max_by(|x, y| (dd(x.0 .0, x.0 .1) + dd(x.1 .0, x.1 .1)).total_cmp(&(dd(y.0 .0, y.0 .1) + dd(y.1 .0, y.1 .1)))).unwrap();
            let long = if dd(i0, j0) > dd(i1, j1) { (q[i0], q[j0]) } else { (q[i1], q[j1]) };
            drop.insert((long.0.min(long.1), long.0.max(long.1)));
        }
    }
    let mut kept: Vec<([usize; 3], f64)> = Vec::new();
    for t in cands {
        if [(t[0], t[1]), (t[0], t[2]), (t[1], t[2])].iter().any(|e| drop.contains(e)) {
            continue;
        }
        let [a, b, c] = t.map(|i| pos[i]);
        if sliver(a, b, c) {
            continue;
        }
        let nr = (normal[t[0]] + normal[t[1]] + normal[t[2]]).normalize_or_zero();
        let nn = (b - a).cross(c - a).normalize_or_zero();
        let cos = nn.dot(nr);
        if cos.abs() < LEAN {
            continue;
        }
        let w = if cos < 0.0 { [t[0], t[2], t[1]] } else { t };
        kept.push((w, quality(a, b, c) * cos.abs()));
    }
    kept.sort_by(|x, y| y.1.total_cmp(&x.1).then(x.0.cmp(&y.0)));
    let tris = manifold(pos, kept.into_iter().map(|x| x.0));
    let mut p = Patch { tris, normal, cell };
    fill(pos, &mut p);
    drop_islands(pos, &mut p.tris);
    p
}

/// Drop every piece of the patch (triangles joined by edges) whose open edges total under
/// [`FILL_MAX`]: a fragment small enough to be a hole by the lint's rule, not skin.
fn drop_islands(pos: &[DVec3], tris: &mut Vec<[usize; 3]>) {
    let mut by: HashMap<(usize, usize), Vec<usize>> = HashMap::new();
    for (k, t) in tris.iter().enumerate() {
        for e in 0..3 {
            let (a, b) = (t[e], t[(e + 1) % 3]);
            by.entry((a.min(b), a.max(b))).or_default().push(k);
        }
    }
    let mut comp = vec![usize::MAX; tris.len()];
    let mut keep = vec![true; tris.len()];
    for s in 0..tris.len() {
        if comp[s] != usize::MAX {
            continue;
        }
        let (mut stack, mut members) = (vec![s], vec![s]);
        comp[s] = s;
        while let Some(k) = stack.pop() {
            for e in 0..3 {
                let (a, b) = (tris[k][e], tris[k][(e + 1) % 3]);
                for &j in &by[&(a.min(b), a.max(b))] {
                    if comp[j] == usize::MAX {
                        comp[j] = s;
                        stack.push(j);
                        members.push(j);
                    }
                }
            }
        }
        let tr: &[[usize; 3]] = tris;
        let open: f64 = members
            .iter()
            .flat_map(|&k| (0..3).map(move |e| (tr[k][e], tr[k][(e + 1) % 3])))
            .filter(|&(a, b)| by[&(a.min(b), a.max(b))].len() == 1)
            .map(|(a, b)| pos[a].distance(pos[b]))
            .sum();
        if open < FILL_MAX {
            for k in members {
                keep[k] = false;
            }
        }
    }
    let mut k = 0;
    tris.retain(|_| {
        k += 1;
        keep[k - 1]
    });
}

/// Take triangles in the given order while every edge keeps at most two, walked opposite
/// ways, not folded onto each other.
pub fn manifold(pos: &[DVec3], order: impl Iterator<Item = [usize; 3]>) -> Vec<[usize; 3]> {
    let mut walk: HashMap<(usize, usize), usize> = HashMap::new();
    let mut out: Vec<[usize; 3]> = Vec::new();
    let nrm = |t: &[usize; 3]| (pos[t[1]] - pos[t[0]]).cross(pos[t[2]] - pos[t[0]]).normalize_or_zero();
    'next: for t in order {
        let n0 = nrm(&t);
        for k in 0..3 {
            let (a, b) = (t[k], t[(k + 1) % 3]);
            if walk.contains_key(&(a, b)) {
                continue 'next;
            }
            if let Some(&o) = walk.get(&(b, a)) {
                if nrm(&out[o]).dot(n0) < -0.2 {
                    continue 'next;
                }
            }
        }
        for k in 0..3 {
            walk.insert((t[k], t[(k + 1) % 3]), out.len());
        }
        out.push(t);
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

/// Fill every hole under [`FILL_MAX`] round (see the module docs).
fn fill(pos: &[DVec3], p: &mut Patch) {
    let mut have: BTreeSet<[usize; 3]> = p.tris.iter().map(|t| { let mut k = *t; k.sort(); k }).collect();
    for lp in holes(&p.tris) {
        let round: f64 = (0..lp.len()).map(|k| pos[lp[k]].distance(pos[lp[(k + 1) % lp.len()]])).sum();
        if round >= FILL_MAX {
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
                    let nr = (p.normal[t[0]] + p.normal[t[1]] + p.normal[t[2]]).normalize_or_zero();
                    let ok = nn.dot(nr) > 0.0 && !sliver(a, b, c);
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
            p.tris.push(t);
        }
    }
}
