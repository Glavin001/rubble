//! The shell's bracing rule (`engine/docs/beamng-structure-study.md` §3.1, §3.5, rule 7), on
//! any node set: after the members' edges, every node takes its nearest nodes until it has
//! [`DEGREE`] neighbours (none over [`REACH`]), then each flat node (direction spread under
//! [`FLAT`]) or node in no tetrahedron takes a fourth corner along its weakest axis, with at
//! most [`LONG_BUDGET`] braces over 0.9 m (both lengths scaled by `tall`, a cabin taller
//! than 1.07 m).
//!
//! The generated sedan's shell (`shell::lattice_defined`) calls it on its 131 named nodes;
//! the FE import's reduction (`fe_import::connect`) on a converted body's nodes, with
//! `blocked` keeping braces out of openings and glass (rulebook B7). The sedan passes no
//! `blocked`, so its lattice is the one it always had (bit for bit: its digests).

use super::shell::Class;
use glam::{DMat3, DVec3};
use std::collections::{BTreeSet, HashMap};

/// Neighbours each node is braced to (the study's 9–11 neighbours, rule 4: beams per node
/// 5.0–5.8).
pub const DEGREE: usize = 10;
/// The nearest-neighbour braces' reach (m).
pub const REACH: f64 = 0.80;
/// A node is flat below this direction spread.
pub const FLAT: f64 = 0.03;
/// Braces over 0.9 m (× `tall`) the repair may add (study rule 7: six through the cabin; a
/// brace off the centre plane counts twice, its mirror image being the second).
pub const LONG_BUDGET: usize = 6;

/// The edges: (a, b) with a < b to (class, primary).
pub type Edges = HashMap<(usize, usize), (Class, bool)>;

/// What the bracing reads.
pub struct BraceInput<'a> {
    pub pos: &'a [DVec3],
    /// Each node's mirror image (itself on the centre plane or with none).
    pub mirror: &'a [usize],
    /// The cabin's height over 1.07 m, at least 1.
    pub tall: f64,
    /// Pairs no brace may join (an opening between them); None: none.
    pub blocked: Option<&'a dyn Fn(usize, usize) -> bool>,
}

/// Brace `edges` (see the module docs). Returns the long braces' cost spent.
pub fn brace(inp: &BraceInput, edges: &mut Edges) -> usize {
    let (pos, mirror) = (inp.pos, inp.mirror);
    let n = pos.len();
    let ok = |a: usize, b: usize| inp.blocked.is_none_or(|f| !f(a, b));
    let degree = |edges: &Edges, i: usize| edges.keys().filter(|k| k.0 == i || k.1 == i).count();
    for i in 0..n {
        let mut near: Vec<usize> = (0..n).filter(|&j| j != i && (pos[i] - pos[j]).length() <= REACH).collect();
        near.sort_by(|&a, &b| (pos[i] - pos[a]).length().total_cmp(&(pos[i] - pos[b]).length()));
        for j in near {
            if degree(edges, i) >= DEGREE {
                break;
            }
            if !edges.contains_key(&(i.min(j), i.max(j))) && ok(i, j) && ok(mirror[i], mirror[j]) {
                for (a, b) in [(i, j), (mirror[i], mirror[j])] {
                    if a != b {
                        edges.entry((a.min(b), a.max(b))).or_insert((Class::Brace, false));
                    }
                }
            }
        }
    }
    let mut long = 0usize;
    let (reach_long, reach_cost) = (1.25 * inp.tall, 0.9 * inp.tall);
    let pair_cost = |a: usize, b: usize| {
        if (pos[a] - pos[b]).length() <= reach_cost {
            0
        } else if mirror[a] == a && mirror[b] == b {
            1
        } else {
            2
        }
    };
    for _ in 0..6 {
        let nb = neighbours(n, edges.keys());
        // (the flattest nodes first: the long braces go where they are needed)
        let mut order: Vec<usize> = (0..n).filter(|&i| spread_of(pos, &nb[i], i).0 < FLAT || !tetrahedron_at(pos, &nb, i)).collect();
        if order.is_empty() {
            break;
        }
        order.sort_by(|&a, &b| spread_of(pos, &nb[a], a).0.total_cmp(&spread_of(pos, &nb[b], b).0));
        let mut done: BTreeSet<usize> = BTreeSet::new();
        for i in order {
            if done.contains(&i) {
                continue;
            }
            let axis = spread_of(pos, &nb[i], i).1;
            // A fourth corner j for a triangle (i, k, l) the node already has: the one most
            // along the weak axis for its length, which makes the least flat tetrahedron with
            // the fewest long beams.
            let mut best: Option<(f64, usize, usize, usize, usize)> = None;
            let v: Vec<usize> = nb[i].iter().copied().collect();
            for j in (0..n).filter(|&j| j != i && (pos[j] - pos[i]).length() <= reach_long) {
                let dj = pos[j] - pos[i];
                for (x, &k) in v.iter().enumerate() {
                    for &l in &v[x + 1..] {
                        if k == j || l == j || !nb[k].contains(&l) {
                            continue;
                        }
                        let vol = dj.normalize().dot((pos[k] - pos[i]).normalize().cross((pos[l] - pos[i]).normalize())).abs();
                        if vol <= 0.12 || (pos[j] - pos[k]).length() > reach_long || (pos[j] - pos[l]).length() > reach_long {
                            continue;
                        }
                        let new: Vec<(usize, usize)> = [(i, j), (j, k), (j, l)].into_iter().filter(|&(a, b)| !nb[a].contains(&b)).collect();
                        if new.iter().any(|&(a, b)| !ok(a, b) || !ok(mirror[a], mirror[b])) {
                            continue;
                        }
                        let cost: usize = new.iter().map(|&(a, b)| pair_cost(a, b)).sum();
                        if long + cost > LONG_BUDGET {
                            continue;
                        }
                        let score = vol * dj.normalize().dot(axis).abs().max(0.2) / (dj.length().max(0.2) * (1.0 + cost as f64) * (1.0 + new.len() as f64));
                        if best.is_none_or(|b| score > b.0) {
                            best = Some((score, j, k, l, cost));
                        }
                    }
                }
            }
            if let Some((_, j, k, l, cost)) = best {
                long += cost;
                for (a, b) in [(i, j), (j, k), (j, l)] {
                    for (a, b) in [(a, b), (mirror[a], mirror[b])] {
                        if a != b {
                            edges.entry((a.min(b), a.max(b))).or_insert((Class::Brace, false));
                        }
                    }
                }
                done.insert(mirror[i]);
            }
        }
    }
    long
}

pub fn neighbours<'a>(n: usize, edges: impl Iterator<Item = &'a (usize, usize)>) -> Vec<BTreeSet<usize>> {
    let mut nb = vec![BTreeSet::new(); n];
    for &(a, b) in edges {
        nb[a].insert(b);
        nb[b].insert(a);
    }
    nb
}

/// Beam-direction spread at a node: the smallest eigenvalue of the mean of d dᵀ over its
/// beams (0: all in a plane), and that axis.
pub fn spread_of(pos: &[DVec3], nb: &BTreeSet<usize>, i: usize) -> (f64, DVec3) {
    let mut m = DMat3::ZERO;
    for &j in nb {
        let d = (pos[j] - pos[i]).normalize();
        m += DMat3::from_cols(d * d.x, d * d.y, d * d.z);
    }
    m *= 1.0 / nb.len().max(1) as f64;
    let tr = m.x_axis.x + m.y_axis.y + m.z_axis.z;
    let shifted = DMat3::from_diagonal(DVec3::splat(tr + 1e-6)) - m;
    let mut v = DVec3::new(0.577, 0.577, 0.577);
    for _ in 0..200 {
        v = (shifted * v).normalize_or(DVec3::X);
    }
    (v.dot(m * v), v)
}

/// Is node `i` a corner of a non-flat tetrahedron of beams?
pub fn tetrahedron_at(pos: &[DVec3], nb: &[BTreeSet<usize>], i: usize) -> bool {
    let v: Vec<usize> = nb[i].iter().copied().collect();
    for a in 0..v.len() {
        for b in a + 1..v.len() {
            if !nb[v[a]].contains(&v[b]) {
                continue;
            }
            for c in b + 1..v.len() {
                if nb[v[a]].contains(&v[c]) && nb[v[b]].contains(&v[c]) {
                    let (p, q, s) = (pos[v[a]] - pos[i], pos[v[b]] - pos[i], pos[v[c]] - pos[i]);
                    // (not a sliver: the three edges at the node span a solid angle; 0.003 is
                    // about 10 degrees out of plane)
                    if p.normalize().dot(q.normalize().cross(s.normalize())).abs() > 0.003 * 30.0 {
                        return true;
                    }
                }
            }
        }
    }
    false
}
