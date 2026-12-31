//! Plane cuts through a finite-element car's shells: the real steel in a member's section
//! (`engine/docs/fe-import.md` "Strength from the real section").
//!
//! [`CutMesh`] is the summary's mesh in plain arrays (made by `Summary::cut_mesh`);
//! [`CutIndex`] puts its steel triangles in a uniform grid once (a triangle in every cell its
//! box touches). [`CutIndex::cut`] intersects the triangles near a plane with it, inside a
//! rectangular window centred on the plane's origin, and returns the [`Section`]: the cut
//! segments chained into walls (one polyline per run of a part's mesh, exact where two
//! triangles share an edge), per part its wall length, gauge, steel area, flow and yield
//! stress; for the whole cut its steel area, area-weighted gauge and stresses, centroid,
//! second moments, extents, squash load, and its closed cells ([`super::cut_graph`]). A vertex exactly on the plane counts as on the positive side, so two triangles sharing an
//! edge always agree on where the plane crosses it. Segments are clipped to the window.

use super::cut_graph::{self, Graph};
use engine_vehiclegen::thin_wall::{Properties, ThinSection, Wall};
use glam::DVec3;
use serde::Serialize;
use std::collections::HashMap;

/// The grid's cell (m).
pub const CELL: f64 = 0.05;

/// The mesh in plain arrays: triangles index `positions`; `tri_part` indexes the per-part
/// arrays (the summary's part order); a part with no gauge or no curve has 0.
#[derive(Clone, Debug, Default)]
pub struct CutMesh {
    pub positions: Vec<[f32; 3]>,
    pub triangles: Vec<[u32; 3]>,
    pub tri_part: Vec<u32>,
    pub part_thickness_m: Vec<f32>,
    pub part_flow_pa: Vec<f32>,
    pub part_yield_pa: Vec<f32>,
    pub part_e_pa: Vec<f32>,
    /// Cowper-Symonds C (1/s) and p; 0 when the deck gives none.
    pub part_cs: Vec<[f32; 2]>,
    /// The cuts count this part's steel: a deformable metal shell, not excluded, with a gauge
    /// and a flow stress.
    pub part_steel: Vec<bool>,
    /// Each part's shape group (`FePart::shape_of`, its own index when none or empty).
    pub part_shape_of: Vec<u32>,
    /// The deck's welds (point, the gap it spans in m, the two parts a < b): where two parts'
    /// walls are joined beyond `CutOptions::tol` ([`CutIndex::join_tol`]).
    pub welds: Vec<([f32; 3], f32, [u32; 2])>,
}

/// A plane through `origin` with unit `normal`; `u`, `v` span it (`u` horizontal where it
/// can be: normal × up, else +X), so a section's coordinates are (u, v) about the origin.
#[derive(Clone, Copy, Debug, Serialize)]
pub struct Plane {
    pub origin: [f64; 3],
    pub normal: [f64; 3],
    pub u: [f64; 3],
    pub v: [f64; 3],
}

impl Plane {
    pub fn new(origin: DVec3, normal: DVec3) -> Plane {
        let n = normal.normalize();
        let mut u = DVec3::Y.cross(n);
        if u.length() < 1e-6 {
            u = DVec3::X;
        }
        let u = u.normalize();
        let v = n.cross(u).normalize();
        Plane { origin: origin.to_array(), normal: n.to_array(), u: u.to_array(), v: v.to_array() }
    }
    pub fn o(&self) -> DVec3 {
        DVec3::from_array(self.origin)
    }
    pub fn n(&self) -> DVec3 {
        DVec3::from_array(self.normal)
    }
    /// A point of the plane from its (u, v).
    pub fn at(&self, p: [f64; 2]) -> DVec3 {
        self.o() + DVec3::from_array(self.u) * p[0] + DVec3::from_array(self.v) * p[1]
    }
    fn uv(&self, p: DVec3) -> [f64; 2] {
        let d = p - self.o();
        [d.dot(DVec3::from_array(self.u)), d.dot(DVec3::from_array(self.v))]
    }
}

/// How to cut.
#[derive(Clone, Debug)]
pub struct CutOptions<'a> {
    /// The window's half sizes along u and v (m).
    pub half: [f64; 2],
    /// Walls closer than this (m, mid-surface to mid-surface) are joined: a polyline's end
    /// within it of another wall meets that wall; with `connected`, walls within it of each
    /// other are one section.
    pub tol: f64,
    /// Keep only the walls connected (within `tol`) to the wall nearest the origin.
    pub connected: bool,
    /// Only these parts (by index); None: every steel part.
    pub parts: Option<&'a [bool]>,
}

impl Default for CutOptions<'_> {
    fn default() -> Self {
        CutOptions { half: [0.2, 0.2], tol: DEFAULT_TOL, connected: true, parts: None }
    }
}

/// Two spot-welded sheets' mid-surfaces lie a gauge or two apart; the reader ties weld-beam
/// ends to the nearest shell node within 4 mm (`fe_load_path.py` `TIE_MM`). Walls within
/// this are joined.
pub const DEFAULT_TOL: f64 = 0.004;

/// Two parts welded to each other "there": a weld of theirs within this of the point (m; 1.2 ×
/// half the widest weld pitch the decks use, 0.10 m, plus the flange's edge 10 mm off the weld
/// line, so a cut between two welds still sees one).
pub const WELD_THERE: f64 = 0.06;
/// Their walls meet within that weld's own gap plus this (m: the cut's chord of a curved
/// flange against the weld's node-to-node length).
pub const WELD_MARGIN: f64 = 0.001;
/// A link longer than this is not a flange's weld (m): nodal rigid bodies through spacers and
/// bolts join parts, not two walls of one section. Every spot weld of the five decks is under it
/// (the Taurus's longest 25 mm).
pub const WELD_GAP_MAX: f64 = 0.03;

/// One cut segment in plane coordinates (m) and its part.
#[derive(Clone, Copy, Debug)]
pub struct Seg {
    pub a: [f64; 2],
    pub b: [f64; 2],
    pub part: u32,
    keys: [Option<u64>; 2],
}

/// A wall: a part's segments chained in order (`pts` its vertices; closed: the last joins
/// the first).
#[derive(Clone, Debug)]
pub struct Polyline {
    pub part: u32,
    pub pts: Vec<[f64; 2]>,
    pub closed: bool,
}

impl Polyline {
    pub fn segs(&self) -> impl Iterator<Item = ([f64; 2], [f64; 2])> + '_ {
        let n = self.pts.len();
        let m = if self.closed { n } else { n.saturating_sub(1) };
        (0..m).map(move |i| (self.pts[i], self.pts[(i + 1) % n]))
    }
    pub fn length(&self) -> f64 {
        self.segs().map(|(a, b)| dist(a, b)).sum()
    }
}

pub fn dist(a: [f64; 2], b: [f64; 2]) -> f64 {
    (a[0] - b[0]).hypot(a[1] - b[1])
}

/// One part's walls in a section.
#[derive(Clone, Debug, Serialize)]
pub struct PartWall {
    pub part: usize,
    pub length_m: f64,
    pub t_m: f64,
    pub area_m2: f64,
    pub flow_pa: f64,
    pub yield_pa: f64,
}

/// What a set of walls amounts to (thin walls: area L·t, moments of the mid-lines).
#[derive(Clone, Debug, Default, Serialize)]
pub struct Stats {
    pub area_m2: f64,
    pub length_m: f64,
    /// Area-weighted gauge Σ L t / Σ L (m).
    pub t_m: f64,
    /// Area-weighted flow and yield stress, modulus (Pa).
    pub flow_pa: f64,
    pub yield_pa: f64,
    pub e_pa: f64,
    /// Σ σ_y L t (N).
    pub squash_n: f64,
    pub centroid_uv: [f64; 2],
    /// Principal second moments of area about the centroid (m⁴, i1 ≥ i2) of the mid-lines,
    /// and the angle of the axis of greatest spread from u (rad).
    pub i1: f64,
    pub i2: f64,
    pub angle: f64,
    /// Mid-line extents along u and v (m).
    pub width_m: f64,
    pub height_m: f64,
    /// Mid-line extents along the principal axes (b along the greatest spread; u and v when
    /// the two moments are within 5 %).
    pub b_m: f64,
    pub h_m: f64,
    /// The mid-lines' box in (u, v).
    pub lo: [f64; 2],
    pub hi: [f64; 2],
}

/// A cut.
#[derive(Clone, Debug)]
pub struct Section {
    pub plane: Plane,
    pub walls: Vec<Polyline>,
    pub parts: Vec<PartWall>,
    pub all: Stats,
    /// The walls' graph: closed cells and open walls.
    pub graph: Graph,
    /// The distance from the origin to the nearest wall (m); infinite with no steel.
    pub seed_m: f64,
    /// The wall nearest the origin.
    pub seed: Option<usize>,
}

/// The grid over the steel triangles.
pub struct CutIndex {
    pub mesh: CutMesh,
    inv: f64,
    cells: HashMap<[i32; 3], (u32, u32)>,
    items: Vec<u32>,
    /// The welds (index into `mesh.welds`) by `WELD_THERE` cell; empty with `FE_WELD_JOIN=0`
    /// (measuring only: every wall joins within `tol` alone, as before format 2).
    weld_cells: HashMap<[i32; 3], Vec<u32>>,
}

fn cell_of(inv: f64, p: [f32; 3]) -> [i32; 3] {
    [0, 1, 2].map(|k| (p[k] as f64 * inv).floor() as i32)
}

impl CutIndex {
    /// The index over `mesh`'s steel triangles (two passes: count, then fill).
    pub fn new(mesh: CutMesh) -> CutIndex {
        let inv = 1.0 / CELL;
        let boxes = |t: &[u32; 3]| {
            let c = t.map(|i| cell_of(inv, mesh.positions[i as usize]));
            let lo = [0, 1, 2].map(|k| c[0][k].min(c[1][k]).min(c[2][k]));
            let hi = [0, 1, 2].map(|k| c[0][k].max(c[1][k]).max(c[2][k]));
            (lo, hi)
        };
        let steel = |ti: usize| mesh.part_steel.get(mesh.tri_part[ti] as usize).copied().unwrap_or(false);
        let mut count: HashMap<[i32; 3], u32> = HashMap::new();
        for (ti, t) in mesh.triangles.iter().enumerate() {
            if !steel(ti) {
                continue;
            }
            let (lo, hi) = boxes(t);
            for x in lo[0]..=hi[0] {
                for y in lo[1]..=hi[1] {
                    for z in lo[2]..=hi[2] {
                        *count.entry([x, y, z]).or_insert(0) += 1;
                    }
                }
            }
        }
        let mut keys: Vec<[i32; 3]> = count.keys().copied().collect();
        keys.sort_unstable();
        let mut cells = HashMap::with_capacity(keys.len());
        let mut next = 0u32;
        for k in keys {
            let n = count[&k];
            cells.insert(k, (next, next));
            next += n;
        }
        let mut items = vec![0u32; next as usize];
        for (ti, t) in mesh.triangles.iter().enumerate() {
            if !steel(ti) {
                continue;
            }
            let (lo, hi) = boxes(t);
            for x in lo[0]..=hi[0] {
                for y in lo[1]..=hi[1] {
                    for z in lo[2]..=hi[2] {
                        let e = cells.get_mut(&[x, y, z]).unwrap();
                        items[e.1 as usize] = ti as u32;
                        e.1 += 1;
                    }
                }
            }
        }
        let mut weld_cells: HashMap<[i32; 3], Vec<u32>> = HashMap::new();
        if std::env::var("FE_WELD_JOIN").map_or(true, |v| v != "0") {
            for (i, w) in mesh.welds.iter().enumerate() {
                if (w.1 as f64) <= WELD_GAP_MAX && w.2[0] != w.2[1] {
                    weld_cells.entry(cell_of(1.0 / WELD_THERE, w.0)).or_default().push(i as u32);
                }
            }
        }
        CutIndex { mesh, inv, cells, items, weld_cells }
    }

    /// How close two walls of parts `a` and `b` meeting at `p` must be to join: `base`, or
    /// where the two parts are welded to each other within `WELD_THERE` of `p`, the largest gap
    /// those welds span plus `WELD_MARGIN` (a flange welded to its closing plate 6 mm away,
    /// mid-surface to mid-surface, closes the cell its welds close).
    pub fn join_tol(&self, a: u32, b: u32, p: DVec3, base: f64) -> f64 {
        if a == b || self.weld_cells.is_empty() {
            return base;
        }
        let key = [a.min(b), a.max(b)];
        let c = cell_of(1.0 / WELD_THERE, p.as_vec3().to_array());
        let mut best = base;
        for dx in -1..=1 {
            for dy in -1..=1 {
                for dz in -1..=1 {
                    if let Some(v) = self.weld_cells.get(&[c[0] + dx, c[1] + dy, c[2] + dz]) {
                        for &i in v {
                            let w = &self.mesh.welds[i as usize];
                            if w.2 == key {
                                let q = DVec3::new(w.0[0] as f64, w.0[1] as f64, w.0[2] as f64);
                                if q.distance(p) <= WELD_THERE {
                                    best = best.max(w.1 as f64 + WELD_MARGIN);
                                }
                            }
                        }
                    }
                }
            }
        }
        best
    }

    /// The grid's reach for [`CutIndex::join_tol`] at `base`.
    fn join_reach(&self, base: f64) -> f64 {
        if self.weld_cells.is_empty() {
            base
        } else {
            base.max(WELD_GAP_MAX + WELD_MARGIN)
        }
    }

    pub fn triangles(&self) -> usize {
        self.mesh.triangles.len()
    }

    /// The segments where the plane crosses the steel triangles, clipped to the window.
    pub fn segments(&self, pl: &Plane, o: &CutOptions) -> Vec<Seg> {
        let (u, v, n, org) = (DVec3::from_array(pl.u), DVec3::from_array(pl.v), pl.n(), pl.o());
        let corners = [(-1.0, -1.0), (1.0, -1.0), (1.0, 1.0), (-1.0, 1.0)].map(|(a, b)| org + u * (a * o.half[0]) + v * (b * o.half[1]));
        let lo = corners.iter().fold(DVec3::splat(f64::MAX), |m, c| m.min(*c));
        let hi = corners.iter().fold(DVec3::splat(f64::MIN), |m, c| m.max(*c));
        let (clo, chi) = (cell_of(self.inv, lo.as_vec3().to_array()), cell_of(self.inv, hi.as_vec3().to_array()));
        let reach = 0.5 * CELL * 3f64.sqrt();
        let pos = |i: u32| {
            let p = self.mesh.positions[i as usize];
            DVec3::new(p[0] as f64, p[1] as f64, p[2] as f64)
        };
        let mut cand: Vec<u32> = Vec::new();
        for x in clo[0]..=chi[0] {
            for y in clo[1]..=chi[1] {
                for z in clo[2]..=chi[2] {
                    let c = DVec3::new(x as f64 + 0.5, y as f64 + 0.5, z as f64 + 0.5) * CELL;
                    if (c - org).dot(n).abs() > reach {
                        continue;
                    }
                    if let Some(&(s, e)) = self.cells.get(&[x, y, z]) {
                        cand.extend_from_slice(&self.items[s as usize..e as usize]);
                    }
                }
            }
        }
        cand.sort_unstable();
        cand.dedup();
        let mut out = Vec::new();
        for ti in cand {
            let t = self.mesh.triangles[ti as usize];
            let part = self.mesh.tri_part[ti as usize];
            if o.parts.is_some_and(|m| !m.get(part as usize).copied().unwrap_or(false)) {
                continue;
            }
            if let Some(sg) = cross(pl, &t, &t.map(pos), part, o.half) {
                out.push(sg);
            }
        }
        out
    }

    /// The section where the plane cuts the steel inside the window (see the module docs).
    pub fn cut(&self, pl: &Plane, o: &CutOptions) -> Section {
        let segs = self.segments(pl, o);
        let walls = chain(&segs);
        let reach = self.join_reach(o.tol);
        let tolf = |a: u32, b: u32, p: [f64; 2]| self.join_tol(a, b, pl.at(p), o.tol);
        let g0 = Graph::build_with(&walls, reach, &tolf);
        let near0 = g0.nearest(&walls, [0.0, 0.0]);
        let (walls, seed) = match (o.connected, near0) {
            (true, Some((w, _))) => {
                let keep = cut_graph::connected_with(&walls, w, reach, &tolf);
                let mut kept = Vec::new();
                let mut seed = 0;
                for (i, p) in walls.into_iter().enumerate() {
                    if keep[i] {
                        if i == w {
                            seed = kept.len();
                        }
                        kept.push(p);
                    }
                }
                (kept, Some(seed))
            }
            (_, s) => (walls, s.map(|x| x.0)),
        };
        let graph = if o.connected { Graph::build_with(&walls, reach, &tolf) } else { g0 };
        let all: Vec<usize> = (0..walls.len()).collect();
        let parts = self.part_walls(&walls, &all);
        let stats = self.stats(&walls, &all, |_| true);
        Section { plane: *pl, walls, parts, all: stats, graph, seed_m: near0.map_or(f64::INFINITY, |x| x.1), seed }
    }

    /// Per part: wall length, gauge, area, stresses of the walls `which`.
    pub fn part_walls(&self, walls: &[Polyline], which: &[usize]) -> Vec<PartWall> {
        let mut by: std::collections::BTreeMap<usize, f64> = Default::default();
        for &w in which {
            *by.entry(walls[w].part as usize).or_insert(0.0) += walls[w].length();
        }
        by.into_iter()
            .map(|(p, l)| {
                let m = &self.mesh;
                let t = m.part_thickness_m[p] as f64;
                PartWall { part: p, length_m: l, t_m: t, area_m2: l * t, flow_pa: m.part_flow_pa[p] as f64, yield_pa: m.part_yield_pa[p] as f64 }
            })
            .collect()
    }

    /// The stats of the walls `which`, counting only the segments `keep` accepts (by index
    /// in the wall).
    pub fn stats(&self, walls: &[Polyline], which: &[usize], keep: impl Fn((usize, usize)) -> bool) -> Stats {
        let m = &self.mesh;
        let (mut a, mut l, mut f, mut y, mut e) = (0.0, 0.0, 0.0, 0.0, 0.0);
        let (mut su, mut sv, mut suu, mut svv, mut suv) = (0.0, 0.0, 0.0, 0.0, 0.0);
        let (mut lo, mut hi) = ([f64::MAX; 2], [f64::MIN; 2]);
        let mut pts: Vec<[f64; 2]> = Vec::new();
        for &w in which {
            let pw = &walls[w];
            let p = pw.part as usize;
            let t = m.part_thickness_m[p] as f64;
            for (k, (s0, s1)) in pw.segs().enumerate() {
                if !keep((w, k)) {
                    continue;
                }
                let len = dist(s0, s1);
                let da = len * t;
                a += da;
                l += len;
                f += da * m.part_flow_pa[p] as f64;
                y += da * m.part_yield_pa[p] as f64;
                e += da * m.part_e_pa[p] as f64;
                su += da * 0.5 * (s0[0] + s1[0]);
                sv += da * 0.5 * (s0[1] + s1[1]);
                suu += da * (s0[0] * s0[0] + s0[0] * s1[0] + s1[0] * s1[0]) / 3.0;
                svv += da * (s0[1] * s0[1] + s0[1] * s1[1] + s1[1] * s1[1]) / 3.0;
                suv += da * (2.0 * s0[0] * s0[1] + s0[0] * s1[1] + s1[0] * s0[1] + 2.0 * s1[0] * s1[1]) / 6.0;
                for q in [s0, s1] {
                    lo = [lo[0].min(q[0]), lo[1].min(q[1])];
                    hi = [hi[0].max(q[0]), hi[1].max(q[1])];
                    pts.push(q);
                }
            }
        }
        if a <= 0.0 {
            return Stats::default();
        }
        let c = [su / a, sv / a];
        let (cuu, cvv, cuv) = (suu - a * c[0] * c[0], svv - a * c[1] * c[1], suv - a * c[0] * c[1]);
        let mean = 0.5 * (cuu + cvv);
        let r = (0.25 * (cuu - cvv).powi(2) + cuv * cuv).sqrt();
        // the axis of greatest spread (of ∫(position along it)²); I about an axis is the
        // spread across it, so i1 is about the axis of least spread
        let iso = 2.0 * r < 0.05 * (cuu + cvv);
        let angle = if iso { 0.0 } else { 0.5 * (2.0 * cuv).atan2(cuu - cvv) };
        let (e1, e2) = ([angle.cos(), angle.sin()], [-angle.sin(), angle.cos()]);
        let ext = |d: [f64; 2]| {
            let pr = pts.iter().map(|p| p[0] * d[0] + p[1] * d[1]);
            let (mn, mx) = pr.fold((f64::MAX, f64::MIN), |(a, b), x| (a.min(x), b.max(x)));
            mx - mn
        };
        Stats {
            area_m2: a,
            length_m: l,
            t_m: a / l,
            flow_pa: f / a,
            yield_pa: y / a,
            e_pa: e / a,
            squash_n: y,
            centroid_uv: c,
            i1: mean + r,
            i2: mean - r,
            angle,
            width_m: hi[0] - lo[0],
            height_m: hi[1] - lo[1],
            b_m: ext(e1),
            h_m: ext(e2),
            lo,
            hi,
        }
    }

    /// The walls `which` as a thin-walled section (one wall per segment, its part's gauge),
    /// for exact second moments and plastic moduli.
    pub fn thin_section(&self, walls: &[Polyline], which: &[usize], keep: impl Fn((usize, usize)) -> bool) -> ThinSection {
        let mut s = ThinSection::default();
        for &w in which {
            let t = self.mesh.part_thickness_m[walls[w].part as usize] as f64;
            for (k, (a, b)) in walls[w].segs().enumerate() {
                if keep((w, k)) && dist(a, b) > 1e-6 {
                    s.walls.push(Wall { points: vec![a, b], t, closed: false });
                }
            }
        }
        s
    }

    /// Properties of [`Self::thin_section`] and its plastic moduli about its principal axes
    /// (strong, weak; m³).
    pub fn properties(&self, walls: &[Polyline], which: &[usize], keep: impl Fn((usize, usize)) -> bool + Copy) -> Option<(Properties, [f64; 2])> {
        let ts = self.thin_section(walls, which, keep);
        let p = ts.properties().ok()?;
        let z1 = ts.plastic_modulus_at(p.principal_angle).ok()?.1;
        let z2 = ts.plastic_modulus_at(p.principal_angle + std::f64::consts::FRAC_PI_2).ok()?.1;
        Some((p, [z1.max(z2), z1.min(z2)]))
    }
}

/// The segment where the plane crosses triangle `t` (positions `p`), clipped to the window;
/// a vertex on the plane counts as on its positive side.
fn cross(pl: &Plane, t: &[u32; 3], p: &[DVec3; 3], part: u32, half: [f64; 2]) -> Option<Seg> {
    let n = pl.n();
    let o = pl.o();
    let d = p.map(|q| (q - o).dot(n));
    let pos = d.map(|x| x >= 0.0);
    if pos[0] == pos[1] && pos[1] == pos[2] {
        return None;
    }
    let mut hits: Vec<([f64; 2], u64)> = Vec::with_capacity(2);
    for (i, j) in [(0usize, 1usize), (1, 2), (2, 0)] {
        if pos[i] != pos[j] {
            let s = d[i] / (d[i] - d[j]);
            let q = p[i] + (p[j] - p[i]) * s;
            let (a, b) = (t[i].min(t[j]) as u64, t[i].max(t[j]) as u64);
            hits.push((pl.uv(q), (a << 32) | b));
        }
    }
    if hits.len() != 2 {
        return None;
    }
    clip(hits[0], hits[1], half).map(|(a, b, ka, kb)| Seg { a, b, part, keys: [ka, kb] })
}

/// Liang-Barsky against |u| ≤ half[0], |v| ≤ half[1]; a clipped end loses its edge key.
#[allow(clippy::type_complexity)]
fn clip(a: ([f64; 2], u64), b: ([f64; 2], u64), half: [f64; 2]) -> Option<([f64; 2], [f64; 2], Option<u64>, Option<u64>)> {
    let (p, q) = (a.0, b.0);
    let d = [q[0] - p[0], q[1] - p[1]];
    let (mut t0, mut t1) = (0.0f64, 1.0f64);
    for k in 0..2 {
        for (pk, qk) in [(-d[k], p[k] + half[k]), (d[k], half[k] - p[k])] {
            if pk == 0.0 {
                if qk < 0.0 {
                    return None;
                }
            } else {
                let r = qk / pk;
                if pk < 0.0 {
                    t0 = t0.max(r);
                } else {
                    t1 = t1.min(r);
                }
            }
        }
    }
    if t0 > t1 {
        return None;
    }
    let at = |t: f64| [p[0] + d[0] * t, p[1] + d[1] * t];
    Some((at(t0), at(t1), (t0 == 0.0).then_some(a.1), (t1 == 1.0).then_some(b.1)))
}

/// Segments chained into walls: through every edge key that exactly two segments of one part
/// share; a key on one, three or more segments, or a clipped end, ends a wall.
pub fn chain(segs: &[Seg]) -> Vec<Polyline> {
    let mut at: HashMap<(u32, u64), Vec<(usize, usize)>> = HashMap::new();
    for (i, s) in segs.iter().enumerate() {
        for e in 0..2 {
            if let Some(k) = s.keys[e] {
                at.entry((s.part, k)).or_default().push((i, e));
            }
        }
    }
    let pt = |i: usize, e: usize| if e == 0 { segs[i].a } else { segs[i].b };
    // the other segment end through the key at (i, e), when the key joins exactly two
    let next = |i: usize, e: usize| -> Option<(usize, usize)> {
        let k = segs[i].keys[e]?;
        let v = &at[&(segs[i].part, k)];
        (v.len() == 2).then(|| if v[0] == (i, e) { v[1] } else { v[0] })
    };
    let mut used = vec![false; segs.len()];
    let mut out = Vec::new();
    let walk = |start: usize, from_e: usize, used: &mut Vec<bool>| -> (Vec<[f64; 2]>, bool) {
        let mut pts = vec![pt(start, from_e)];
        let (mut i, mut e) = (start, from_e);
        loop {
            used[i] = true;
            let out_e = 1 - e;
            pts.push(pt(i, out_e));
            match next(i, out_e) {
                Some((j, je)) if j == start => {
                    pts.pop();
                    let _ = je;
                    return (pts, true);
                }
                Some((j, je)) if !used[j] => {
                    i = j;
                    e = je;
                }
                _ => return (pts, false),
            }
        }
    };
    // open walls first, from an end that does not continue; then the loops
    for i in 0..segs.len() {
        if used[i] {
            continue;
        }
        for e in 0..2 {
            if !used[i] && next(i, e).is_none() {
                let (pts, closed) = walk(i, e, &mut used);
                out.push(Polyline { part: segs[i].part, pts, closed });
            }
        }
    }
    for i in 0..segs.len() {
        if !used[i] {
            let (pts, closed) = walk(i, 0, &mut used);
            out.push(Polyline { part: segs[i].part, pts, closed });
        }
    }
    out
}
