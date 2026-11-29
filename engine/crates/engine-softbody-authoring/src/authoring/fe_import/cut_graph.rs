//! A section's walls as a graph: which walls form closed cells and which are open.
//!
//! Vertices are where walls meet: an open wall's end within `tol` of another wall meets it
//! there (two ends within `tol` of each other are one vertex; an end on another wall's
//! middle splits that wall). Edges are the walls' pieces between their vertices; a closed
//! wall with no vertex on it is a loop. A **cell** is a 2-edge-connected part of the graph
//! (its edges are on cycles: the bridges, found by Tarjan's lowpoint, are removed): a box
//! rail's tube, a hat on its closing plate, a sill's outer, inner and side panel. Bridges
//! and the trees hanging off cells (flanges, a floor between two sills) are open walls.
//! Three walls ending at one point are one vertex, so a branch is not a cycle.
//!
//! The tolerance may depend on the two walls' parts and where they meet
//! ([`Graph::build_with`]): two sheets welded to each other there meet within the gap their
//! own welds span (`cut::CutIndex::join_tol`; rulebook 12.u).

use super::cut::{dist, Polyline};
use std::collections::HashMap;

/// The segment grid's cell (m).
const GRID: f64 = 0.02;
/// An end does not meet its own wall within this arc length of itself (m).
const OWN_ARC: f64 = 0.03;

#[derive(Clone, Debug)]
pub struct Edge {
    pub wall: usize,
    /// Arc positions along the wall (s0 < s1; a closed wall's edge may wrap: s1 past its length).
    pub s0: f64,
    pub s1: f64,
    pub a: usize,
    pub b: usize,
    pub bridge: bool,
    pub cell: Option<usize>,
}

#[derive(Clone, Debug, Default)]
pub struct Graph {
    pub vertices: usize,
    pub edges: Vec<Edge>,
    /// Closed cells (2-edge-connected groups).
    pub cells: usize,
    /// Independent cycles: non-bridge edges − their vertices + cells.
    pub loops: usize,
    /// Each wall's segments' cell (None: open wall).
    pub seg_cell: Vec<Vec<Option<usize>>>,
}

fn find(p: &mut [usize], mut x: usize) -> usize {
    while p[x] != x {
        p[x] = p[p[x]];
        x = p[x];
    }
    x
}

fn union(p: &mut [usize], a: usize, b: usize) {
    let (a, b) = (find(p, a), find(p, b));
    if a != b {
        p[a.max(b)] = a.min(b);
    }
}

/// The closest point of segment (a, b) to p: (distance, fraction along).
pub fn seg_point(a: [f64; 2], b: [f64; 2], p: [f64; 2]) -> (f64, f64) {
    let d = [b[0] - a[0], b[1] - a[1]];
    let l2 = d[0] * d[0] + d[1] * d[1];
    let t = if l2 > 0.0 { (((p[0] - a[0]) * d[0] + (p[1] - a[1]) * d[1]) / l2).clamp(0.0, 1.0) } else { 0.0 };
    (dist(p, [a[0] + d[0] * t, a[1] + d[1] * t]), t)
}

fn seg_seg(a: ([f64; 2], [f64; 2]), b: ([f64; 2], [f64; 2])) -> f64 {
    let o = |p: [f64; 2], q: [f64; 2], r: [f64; 2]| (q[0] - p[0]) * (r[1] - p[1]) - (q[1] - p[1]) * (r[0] - p[0]);
    let (d1, d2, d3, d4) = (o(a.0, a.1, b.0), o(a.0, a.1, b.1), o(b.0, b.1, a.0), o(b.0, b.1, a.1));
    if (d1 > 0.0) != (d2 > 0.0) && (d3 > 0.0) != (d4 > 0.0) {
        return 0.0;
    }
    seg_point(a.0, a.1, b.0).0.min(seg_point(a.0, a.1, b.1).0).min(seg_point(b.0, b.1, a.0).0).min(seg_point(b.0, b.1, a.1).0)
}

/// Segments by grid cell (each in every cell its box, grown by `tol`, touches).
struct SegGrid {
    map: HashMap<[i32; 2], Vec<(u32, u32)>>,
}

impl SegGrid {
    fn new(walls: &[Polyline], tol: f64) -> SegGrid {
        let mut map: HashMap<[i32; 2], Vec<(u32, u32)>> = HashMap::new();
        for (w, pl) in walls.iter().enumerate() {
            for (k, (a, b)) in pl.segs().enumerate() {
                let lo = [((a[0].min(b[0]) - tol) / GRID).floor() as i32, ((a[1].min(b[1]) - tol) / GRID).floor() as i32];
                let hi = [((a[0].max(b[0]) + tol) / GRID).floor() as i32, ((a[1].max(b[1]) + tol) / GRID).floor() as i32];
                for x in lo[0]..=hi[0] {
                    for y in lo[1]..=hi[1] {
                        map.entry([x, y]).or_default().push((w as u32, k as u32));
                    }
                }
            }
        }
        SegGrid { map }
    }
    fn at(&self, p: [f64; 2]) -> &[(u32, u32)] {
        self.map.get(&[(p[0] / GRID).floor() as i32, (p[1] / GRID).floor() as i32]).map_or(&[], |v| v.as_slice())
    }
    /// Every segment listed in a cell the segment (a, b) touches.
    fn along(&self, a: [f64; 2], b: [f64; 2], mut f: impl FnMut(u32, u32)) {
        let lo = [(a[0].min(b[0]) / GRID).floor() as i32, (a[1].min(b[1]) / GRID).floor() as i32];
        let hi = [(a[0].max(b[0]) / GRID).floor() as i32, (a[1].max(b[1]) / GRID).floor() as i32];
        for x in lo[0]..=hi[0] {
            for y in lo[1]..=hi[1] {
                if let Some(v) = self.map.get(&[x, y]) {
                    for &(w, k) in v {
                        f(w, k);
                    }
                }
            }
        }
    }
}

fn arcs(pl: &Polyline) -> Vec<f64> {
    let mut s = vec![0.0];
    for (a, b) in pl.segs() {
        s.push(s.last().unwrap() + dist(a, b));
    }
    s
}

impl Graph {
    /// The wall nearest `p` and its distance (ties: the lower index).
    pub fn nearest(&self, walls: &[Polyline], p: [f64; 2]) -> Option<(usize, f64)> {
        let mut best: Option<(usize, f64)> = None;
        for (w, pl) in walls.iter().enumerate() {
            for (a, b) in pl.segs() {
                let d = seg_point(a, b, p).0;
                if best.is_none_or(|x| d < x.1) {
                    best = Some((w, d));
                }
            }
        }
        best
    }

    pub fn build(walls: &[Polyline], tol: f64) -> Graph {
        Graph::build_with(walls, tol, &|_, _, _| tol)
    }

    /// As [`Graph::build`], two walls meeting within `tol(part a, part b, point)` (never past
    /// `reach`, the grid's reach).
    pub fn build_with(walls: &[Polyline], reach: f64, tol: &dyn Fn(u32, u32, [f64; 2]) -> f64) -> Graph {
        let grid = SegGrid::new(walls, reach);
        let arc: Vec<Vec<f64>> = walls.iter().map(arcs).collect();
        // anchors: (wall, arc position); the first 2 per wall are its ends (open walls)
        let mut anchors: Vec<(usize, f64)> = Vec::new();
        let mut end_anchor = vec![[usize::MAX; 2]; walls.len()];
        for (w, pl) in walls.iter().enumerate() {
            if !pl.closed {
                end_anchor[w] = [anchors.len(), anchors.len() + 1];
                anchors.push((w, 0.0));
                anchors.push((w, *arc[w].last().unwrap()));
            }
        }
        let mut joins: Vec<(usize, usize)> = Vec::new();
        for (w, pl) in walls.iter().enumerate() {
            if pl.closed {
                continue;
            }
            let len = *arc[w].last().unwrap();
            for e in 0..2 {
                let p = if e == 0 { pl.pts[0] } else { *pl.pts.last().unwrap() };
                let s_self = if e == 0 { 0.0 } else { len };
                // per wall the nearest hit within tol: (distance, arc position)
                let mut hit: std::collections::BTreeMap<usize, (f64, f64, f64)> = Default::default();
                for &(w2, k) in grid.at(p) {
                    let (w2, k) = (w2 as usize, k as usize);
                    let n2 = walls[w2].pts.len();
                    let (a, b) = (walls[w2].pts[k], walls[w2].pts[(k + 1) % n2]);
                    let (d, t) = seg_point(a, b, p);
                    let s = arc[w2][k] + t * (arc[w2][k + 1] - arc[w2][k]);
                    if d > reach || (w2 == w && (s - s_self).abs() < OWN_ARC) {
                        continue;
                    }
                    let tl = tol(pl.part, walls[w2].part, p);
                    if d > tl {
                        continue;
                    }
                    let e = hit.entry(w2).or_insert((d, s, tl));
                    if d < e.0 {
                        *e = (d, s, tl);
                    }
                }
                for (w2, (_, s, tl)) in hit {
                    let l2 = *arc[w2].last().unwrap();
                    let me = end_anchor[w][e];
                    if !walls[w2].closed && s <= tl {
                        joins.push((me, end_anchor[w2][0]));
                    } else if !walls[w2].closed && s >= l2 - tl {
                        joins.push((me, end_anchor[w2][1]));
                    } else {
                        anchors.push((w2, s));
                        joins.push((me, anchors.len() - 1));
                    }
                }
            }
        }
        // a closed wall with nothing on it: one anchor (its loop)
        for (w, pl) in walls.iter().enumerate() {
            if pl.closed && !anchors.iter().any(|a| a.0 == w) {
                anchors.push((w, 0.0));
            }
        }
        let mut uf: Vec<usize> = (0..anchors.len()).collect();
        for &(a, b) in &joins {
            union(&mut uf, a, b);
        }
        let mut by_wall: Vec<Vec<(f64, usize)>> = vec![Vec::new(); walls.len()];
        for (i, &(w, s)) in anchors.iter().enumerate() {
            by_wall[w].push((s, i));
        }
        let mut pieces: Vec<(usize, f64, f64, usize, usize)> = Vec::new();
        for (w, v) in by_wall.iter_mut().enumerate() {
            v.sort_by(|x, y| x.0.total_cmp(&y.0).then(x.1.cmp(&y.1)));
            let len = *arc[w].last().unwrap();
            let n = v.len();
            let m = if walls[w].closed { n } else { n.saturating_sub(1) };
            for i in 0..m {
                let (s0, a) = v[i];
                let (mut s1, b) = v[(i + 1) % n];
                if walls[w].closed && i + 1 == n {
                    s1 += len;
                }
                if s1 - s0 < 1e-9 && !(walls[w].closed && n == 1) {
                    union(&mut uf, a, b);
                } else {
                    pieces.push((w, s0, s1, a, b));
                }
            }
        }
        let mut vid: HashMap<usize, usize> = HashMap::new();
        let mut roots: Vec<usize> = (0..anchors.len()).map(|i| find(&mut uf, i)).collect();
        roots.sort_unstable();
        roots.dedup();
        for r in roots {
            let n = vid.len();
            vid.insert(r, n);
        }
        let mut edges: Vec<Edge> = pieces
            .into_iter()
            .map(|(wall, s0, s1, a, b)| Edge { wall, s0, s1, a: vid[&find(&mut uf, a)], b: vid[&find(&mut uf, b)], bridge: false, cell: None })
            .collect();
        let nv = vid.len();
        mark_bridges(nv, &mut edges);
        let (cells, loops) = mark_cells(nv, &mut edges);
        let seg_cell = walls
            .iter()
            .enumerate()
            .map(|(w, pl)| {
                let len = *arc[w].last().unwrap();
                pl.segs()
                    .enumerate()
                    .map(|(k, _)| {
                        let s = 0.5 * (arc[w][k] + arc[w][k + 1]);
                        edges.iter().filter(|e| e.wall == w).find(|e| (e.s0 <= s && s <= e.s1) || (e.s1 > len && s + len <= e.s1)).and_then(|e| e.cell)
                    })
                    .collect()
            })
            .collect();
        Graph { vertices: nv, edges, cells, loops, seg_cell }
    }
}

/// Tarjan's bridges on a multigraph (edge ids, so parallel edges are not bridges; a
/// self-loop never is), iteratively.
fn mark_bridges(nv: usize, edges: &mut [Edge]) {
    let mut adj: Vec<Vec<(usize, usize)>> = vec![Vec::new(); nv];
    for (i, e) in edges.iter().enumerate() {
        adj[e.a].push((e.b, i));
        if e.a != e.b {
            adj[e.b].push((e.a, i));
        }
    }
    let (mut disc, mut low) = (vec![usize::MAX; nv], vec![0usize; nv]);
    let mut t = 0;
    for root in 0..nv {
        if disc[root] != usize::MAX {
            continue;
        }
        // (vertex, edge it was entered by, next adjacency index)
        let mut st: Vec<(usize, usize, usize)> = vec![(root, usize::MAX, 0)];
        disc[root] = t;
        low[root] = t;
        t += 1;
        while let Some(top) = st.last_mut() {
            let (v, pe) = (top.0, top.1);
            if top.2 < adj[v].len() {
                let (w, ei) = adj[v][top.2];
                top.2 += 1;
                if ei == pe {
                    continue;
                }
                if disc[w] == usize::MAX {
                    disc[w] = t;
                    low[w] = t;
                    t += 1;
                    st.push((w, ei, 0));
                } else {
                    low[v] = low[v].min(disc[w]);
                }
            } else {
                st.pop();
                if let Some(&(p, _, _)) = st.last() {
                    low[p] = low[p].min(low[v]);
                    if low[v] > disc[p] {
                        edges[pe].bridge = true;
                    }
                }
            }
        }
    }
}

/// Cells: vertices joined by non-bridge edges; returns (cells, independent cycles).
fn mark_cells(nv: usize, edges: &mut [Edge]) -> (usize, usize) {
    let mut uf: Vec<usize> = (0..nv).collect();
    for e in edges.iter().filter(|e| !e.bridge) {
        union(&mut uf, e.a, e.b);
    }
    let mut id: HashMap<usize, usize> = HashMap::new();
    let mut verts: std::collections::HashSet<usize> = Default::default();
    let mut ne = 0;
    for e in edges.iter_mut().filter(|e| !e.bridge) {
        let r = find(&mut uf, e.a);
        let n = id.len();
        e.cell = Some(*id.entry(r).or_insert(n));
        verts.insert(e.a);
        verts.insert(e.b);
        ne += 1;
    }
    (id.len(), (ne + id.len()).saturating_sub(verts.len()))
}

/// Walls within `tol` of the seed wall, transitively (any segment of one within `tol` of
/// any segment of the other).
pub fn connected(walls: &[Polyline], seed: usize, tol: f64) -> Vec<bool> {
    connected_with(walls, seed, tol, &|_, _, _| tol)
}

/// As [`connected`], with the tolerance of [`Graph::build_with`] (at the nearer segment's start).
pub fn connected_with(walls: &[Polyline], seed: usize, reach: f64, tol: &dyn Fn(u32, u32, [f64; 2]) -> f64) -> Vec<bool> {
    let grid = SegGrid::new(walls, reach);
    let mut keep = vec![false; walls.len()];
    keep[seed] = true;
    let mut st = vec![seed];
    while let Some(w) = st.pop() {
        let segs: Vec<([f64; 2], [f64; 2])> = walls[w].segs().collect();
        for (a, b) in segs {
            grid.along(a, b, |w2, k| {
                let w2 = w2 as usize;
                if keep[w2] {
                    return;
                }
                let n2 = walls[w2].pts.len();
                let s2 = (walls[w2].pts[k as usize], walls[w2].pts[(k as usize + 1) % n2]);
                let d = seg_seg((a, b), s2);
                if d <= reach && d <= tol(walls[w].part, walls[w2].part, a) {
                    keep[w2] = true;
                    st.push(w2);
                }
            });
        }
    }
    keep
}
