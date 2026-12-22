//! The general shapes every piece of an assembly is made of ([`super::asm`]): a section
//! swept along a path, the section free to change from station to station; a panel over a
//! grid of points with holes; a box. Nothing here knows what a vehicle is: a rail, a pillar,
//! a truck's frame member or a crane's boom is a sweep, a floor, a door skin or a hull plate
//! a panel.

use super::shape::Tri;
use glam::DVec3;

/// One station of a sweep: where it is, the section's own axes there (unit, square to the
/// path) and the section's outline in them (m).
#[derive(Clone, Debug)]
pub struct Station {
    pub at: DVec3,
    pub u: DVec3,
    pub v: DVec3,
    pub ring: Vec<[f64; 2]>,
}

/// Axes for a section at each point of a path: `u` as near `side` as the path allows, `v`
/// square to both. A path that turns keeps its section from twisting.
pub fn frames(path: &[DVec3], side: DVec3) -> Vec<(DVec3, DVec3)> {
    (0..path.len())
        .map(|i| {
            let t = (path[(i + 1).min(path.len() - 1)] - path[i.saturating_sub(1)]).normalize_or_zero();
            let u = (side - t * side.dot(t)).normalize_or_zero();
            (u, t.cross(u))
        })
        .collect()
}

/// Stations along `path` with one outline each from `ring(i, s)`: `i` the point, `s` its
/// distance along the path as a fraction (0 to 1).
pub fn stations(path: &[DVec3], side: DVec3, ring: impl Fn(usize, f64) -> Vec<[f64; 2]>) -> Vec<Station> {
    let len: Vec<f64> = std::iter::once(0.0)
        .chain(path.windows(2).scan(0.0, |a, w| {
            *a += (w[1] - w[0]).length();
            Some(*a)
        }))
        .collect();
    let total = len.last().copied().unwrap_or(0.0).max(1e-12);
    frames(path, side).into_iter().enumerate().map(|(i, (u, v))| Station { at: path[i], u, v, ring: ring(i, len[i] / total) }).collect()
}

/// A rectangle `wide` along u and `deep` along v about the path, counter-clockwise.
pub fn rect(wide: f64, deep: f64) -> Vec<[f64; 2]> {
    let (w, d) = (0.5 * wide, 0.5 * deep);
    vec![[-w, -d], [w, -d], [w, d], [-w, d]]
}

/// A hat (open towards -v): flange, wall, crown, wall, flange. Five segments, six points.
pub fn hat(wide: f64, deep: f64, flange: f64) -> Vec<[f64; 2]> {
    let (w, d) = (0.5 * wide, 0.5 * deep);
    vec![[-w - flange, -d], [-w, -d], [-w, d], [w, d], [w, -d], [w + flange, -d]]
}

/// A section swept through its stations: `closed` joins each outline's last point to its
/// first (a cell); otherwise the outline is an open channel. The ends are open, as a
/// pressed member's are. Every station must have the same number of points.
pub fn sweep(st: &[Station], closed: bool) -> Result<Tri, String> {
    let k = st.first().map_or(0, |s| s.ring.len());
    if st.len() < 2 || k < 2 || (closed && k < 3) {
        return Err(format!("sweep: {} stations of {k} points make no surface", st.len()));
    }
    if let Some(i) = st.iter().position(|s| s.ring.len() != k) {
        return Err(format!("sweep: station {i} has {} points, the first {k}", st[i].ring.len()));
    }
    let v: Vec<DVec3> = st.iter().flat_map(|s| s.ring.iter().map(move |p| s.at + s.u * p[0] + s.v * p[1])).collect();
    let mut t = Vec::new();
    for r in 0..st.len() - 1 {
        for j in 0..if closed { k } else { k - 1 } {
            let (a, b) = ((r * k + j) as u32, (r * k + (j + 1) % k) as u32);
            let (c, d) = (a + k as u32, b + k as u32);
            t.push([a, b, c]);
            t.push([b, d, c]);
        }
    }
    Ok((v, t))
}

/// A panel over a grid of points, row by row; a cell is drawn where all four of its corners
/// are there (`None` is a hole or outside the panel's outline).
pub fn grid(rows: &[Vec<Option<DVec3>>]) -> Result<Tri, String> {
    grid_cells(rows, false)
}

/// A panel over a grid whose outline cuts cells across: as [`grid`], and a cell with three of
/// its corners there is drawn as one triangle, so the edge runs diagonally instead of in steps.
pub fn grid_trimmed(rows: &[Vec<Option<DVec3>>]) -> Result<Tri, String> {
    grid_cells(rows, true)
}

fn grid_cells(rows: &[Vec<Option<DVec3>>], trimmed: bool) -> Result<Tri, String> {
    let nv = rows.first().map_or(0, Vec::len);
    if rows.len() < 2 || nv < 2 || rows.iter().any(|r| r.len() != nv) {
        return Err("grid: needs at least two rows of at least two points, all rows as long".into());
    }
    let mut id = vec![u32::MAX; rows.len() * nv];
    let mut v = Vec::new();
    for (i, r) in rows.iter().enumerate() {
        for (j, p) in r.iter().enumerate() {
            if let Some(p) = p {
                id[i * nv + j] = v.len() as u32;
                v.push(*p);
            }
        }
    }
    let mut t = Vec::new();
    for i in 0..rows.len() - 1 {
        for j in 0..nv - 1 {
            let q = [id[i * nv + j], id[i * nv + j + 1], id[(i + 1) * nv + j + 1], id[(i + 1) * nv + j]];
            let have: Vec<u32> = q.iter().copied().filter(|k| *k != u32::MAX).collect();
            if have.len() == 4 {
                t.push([q[0], q[1], q[2]]);
                t.push([q[0], q[2], q[3]]);
            } else if trimmed && have.len() == 3 {
                t.push([have[0], have[1], have[2]]);
            }
        }
    }
    if t.is_empty() {
        return Err("grid: no cell has all four corners".into());
    }
    Ok((v, t))
}

/// A closed box between two corners (a block's solid).
pub fn cuboid(lo: DVec3, hi: DVec3) -> Tri {
    let v: Vec<DVec3> = (0..8).map(|i| DVec3::new(if i & 1 == 0 { lo.x } else { hi.x }, if i & 2 == 0 { lo.y } else { hi.y }, if i & 4 == 0 { lo.z } else { hi.z })).collect();
    let q = [[0, 2, 3, 1], [4, 5, 7, 6], [0, 1, 5, 4], [2, 6, 7, 3], [0, 4, 6, 2], [1, 3, 7, 5]];
    (v, q.iter().flat_map(|f| [[f[0], f[1], f[2]], [f[0], f[2], f[3]]]).collect())
}

/// A closed cylinder about the x axis: centre `c`, radius `r`, `wide` across, `n` sides.
pub fn wheel_solid(c: DVec3, r: f64, wide: f64, n: usize) -> Tri {
    let mut v = vec![c - DVec3::X * (0.5 * wide), c + DVec3::X * (0.5 * wide)];
    for i in 0..n {
        let a = std::f64::consts::TAU * i as f64 / n as f64;
        let rim = DVec3::new(0.0, r * a.sin(), r * a.cos());
        v.push(c - DVec3::X * (0.5 * wide) + rim);
        v.push(c + DVec3::X * (0.5 * wide) + rim);
    }
    let mut t = Vec::new();
    for i in 0..n as u32 {
        let (a, b) = (2 + 2 * i, 2 + 2 * ((i + 1) % n as u32));
        t.extend([[0, b, a], [1, a + 1, b + 1], [a, b, b + 1], [a, b + 1, a + 1]]);
    }
    (v, t)
}

/// The nearest point of triangle `a b c` to `p` (Ericson, Real-Time Collision Detection 5.1.5).
pub fn nearest_on_triangle(p: DVec3, a: DVec3, b: DVec3, c: DVec3) -> DVec3 {
    let (ab, ac, ap) = (b - a, c - a, p - a);
    let (d1, d2) = (ab.dot(ap), ac.dot(ap));
    if d1 <= 0.0 && d2 <= 0.0 {
        return a;
    }
    let bp = p - b;
    let (d3, d4) = (ab.dot(bp), ac.dot(bp));
    if d3 >= 0.0 && d4 <= d3 {
        return b;
    }
    let vc = d1 * d4 - d3 * d2;
    if vc <= 0.0 && d1 >= 0.0 && d3 <= 0.0 {
        return a + ab * (d1 / (d1 - d3));
    }
    let cp = p - c;
    let (d5, d6) = (ab.dot(cp), ac.dot(cp));
    if d6 >= 0.0 && d5 <= d6 {
        return c;
    }
    let vb = d5 * d2 - d1 * d6;
    if vb <= 0.0 && d2 >= 0.0 && d6 <= 0.0 {
        return a + ac * (d2 / (d2 - d6));
    }
    let va = d3 * d6 - d5 * d4;
    if va <= 0.0 && (d4 - d3) >= 0.0 && (d5 - d6) >= 0.0 {
        return b + (c - b) * ((d4 - d3) / ((d4 - d3) + (d5 - d6)));
    }
    let denom = 1.0 / (va + vb + vc);
    a + ab * (vb * denom) + ac * (vc * denom)
}

/// Points spread over a mesh's surface no further apart than `step` (each triangle's
/// corners and, cut along its two longest sides, the points between).
pub fn samples(mesh: &Tri, step: f64) -> Vec<DVec3> {
    let mut out = Vec::new();
    for t in &mesh.1 {
        let [a, b, c] = t.map(|i| mesh.0[i as usize]);
        let n = (((b - a).length().max((c - a).length()).max((c - b).length())) / step.max(1e-6)).ceil().max(1.0) as usize;
        for i in 0..=n {
            for j in 0..=n - i {
                let (s, r) = (i as f64 / n as f64, j as f64 / n as f64);
                out.push(a + (b - a) * s + (c - a) * r);
            }
        }
    }
    out
}

/// The least distance from `p` to a mesh and the point of the mesh it is to.
pub fn nearest(p: DVec3, mesh: &Tri) -> (f64, DVec3) {
    mesh.1.iter().fold((f64::MAX, p), |best, t| {
        let q = nearest_on_triangle(p, mesh.0[t[0] as usize], mesh.0[t[1] as usize], mesh.0[t[2] as usize]);
        let d = (q - p).length();
        if d < best.0 {
            (d, q)
        } else {
            best
        }
    })
}

/// A mesh's triangles bucketed by cell, for nearest-point queries within one cell's reach.
pub struct TriGrid<'a> {
    mesh: &'a Tri,
    cell: f64,
    map: std::collections::HashMap<(i64, i64, i64), Vec<u32>>,
}

impl<'a> TriGrid<'a> {
    pub fn new(mesh: &'a Tri, cell: f64) -> TriGrid<'a> {
        let mut map: std::collections::HashMap<(i64, i64, i64), Vec<u32>> = std::collections::HashMap::new();
        let key = |p: DVec3| ((p.x / cell).floor() as i64, (p.y / cell).floor() as i64, (p.z / cell).floor() as i64);
        for (k, t) in mesh.1.iter().enumerate() {
            let [a, b, c] = t.map(|i| mesh.0[i as usize]);
            let (lo, hi) = (key(a.min(b).min(c)), key(a.max(b).max(c)));
            for x in lo.0..=hi.0 {
                for y in lo.1..=hi.1 {
                    for z in lo.2..=hi.2 {
                        map.entry((x, y, z)).or_default().push(k as u32);
                    }
                }
            }
        }
        TriGrid { mesh, cell, map }
    }
    /// The nearest point of the mesh to `p` if one is within a cell of it.
    pub fn near(&self, p: DVec3) -> Option<(f64, DVec3)> {
        let c = ((p.x / self.cell).floor() as i64, (p.y / self.cell).floor() as i64, (p.z / self.cell).floor() as i64);
        let mut best: Option<(f64, DVec3)> = None;
        for dx in -1..=1 {
            for dy in -1..=1 {
                for dz in -1..=1 {
                    for &k in self.map.get(&(c.0 + dx, c.1 + dy, c.2 + dz)).map_or(&[][..], Vec::as_slice) {
                        let t = self.mesh.1[k as usize];
                        let q = nearest_on_triangle(p, self.mesh.0[t[0] as usize], self.mesh.0[t[1] as usize], self.mesh.0[t[2] as usize]);
                        let d = (q - p).length();
                        if best.map_or(true, |b| d < b.0) {
                            best = Some((d, q));
                        }
                    }
                }
            }
        }
        best.filter(|b| b.0 <= self.cell)
    }
}
