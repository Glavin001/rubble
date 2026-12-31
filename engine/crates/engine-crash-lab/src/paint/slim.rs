//! Takes out of a drawing the triangles nobody would miss: where a surface is flat enough that
//! fewer of them lie within a hair of it. Corners stay where they were and keep their normals.
//! No edge gets longer than a dent needs to show.

use super::glb::{Corner, Drawn};
use glam::{DMat3, DVec3, Vec3};
use std::cmp::Reverse;
use std::collections::{BTreeMap, BinaryHeap};

/// How far a surface may go from where it was (m), on average over the metal round a corner, and
/// the longest edge left (m): that of a panel whose folds are to be seen (`crumple`), and of all else.
pub const OFF: f64 = 0.4e-3;
pub const FINE: f64 = 0.02;
pub const LONG: f64 = 0.05;
/// Normals further apart than this are a sharp edge (cosine).
const SHARP: f32 = 0.74;

/// The squared distance from some planes, weighed by the area that lies in each.
#[derive(Clone, Copy)]
struct Planes {
    a: DMat3,
    b: DVec3,
    c: f64,
    area: f64,
}

impl Planes {
    const NONE: Planes = Planes {
        a: DMat3::ZERO,
        b: DVec3::ZERO,
        c: 0.0,
        area: 0.0,
    };
    fn of(n: DVec3, at: DVec3, area: f64) -> Self {
        let d = -n.dot(at);
        Planes {
            a: DMat3::from_cols(n * n.x, n * n.y, n * n.z) * area,
            b: n * (d * area),
            c: d * d * area,
            area,
        }
    }
    fn add(&mut self, o: &Planes) {
        self.a += o.a;
        self.b += o.b;
        self.c += o.c;
        self.area += o.area;
    }
    fn off(&self, p: DVec3) -> f64 {
        let sum = p.dot(self.a * p) + 2.0 * self.b.dot(p) + self.c;
        (sum.max(0.0) / self.area.max(1e-30)).sqrt()
    }
}

struct Mesh {
    /// The longest edge left (m).
    long: f64,
    x: Vec<DVec3>,
    planes: Vec<Planes>,
    tris: Vec<[u32; 3]>,
    look: Vec<u8>,
    /// The triangles at each point.
    on: Vec<Vec<u32>>,
    /// Times each point has changed.
    turn: Vec<u32>,
    gone: Vec<bool>,
}

impl Mesh {
    fn normal(&self, t: [u32; 3]) -> DVec3 {
        let [a, b, c] = t.map(|i| self.x[i as usize]);
        (b - a).cross(c - a)
    }
    fn near(&self, i: u32) -> Vec<u32> {
        let all = self.on[i as usize].iter();
        let mut all: Vec<u32> = all.flat_map(|&t| self.tris[t as usize]).collect();
        all.sort_unstable();
        all.dedup();
        all.retain(|&j| j != i);
        all
    }
    /// The triangles on edge i–j.
    fn between(&self, i: u32, j: u32) -> Vec<u32> {
        let all = self.on[i as usize].iter().copied();
        all.filter(|&t| self.tris[t as usize].contains(&j))
            .collect()
    }
    /// An edge that bounds a surface, or parts two looks.
    fn border(&self, on: &[u32]) -> bool {
        on.len() != 2 || self.look[on[0] as usize] != self.look[on[1] as usize]
    }
    /// What it costs to move point `i` onto its neighbour `j`, if it may.
    fn cost(&self, i: u32, j: u32) -> Option<f64> {
        let (from, to) = (self.x[i as usize], self.x[j as usize]);
        let off = self.planes[i as usize].off(to);
        if off > OFF {
            return None;
        }
        let shared = self.between(i, j);
        let (near, there) = (self.near(i), self.near(j));
        // A point on a border may only go along it.
        if !self.border(&shared) && near.iter().any(|&k| self.border(&self.between(i, k))) {
            return None;
        }
        // Closing the gap between two sheets would join them.
        if near.iter().filter(|k| there.contains(k)).count() != shared.len() {
            return None;
        }
        for &t in &self.on[i as usize] {
            let v = self.tris[t as usize];
            if v.contains(&j) {
                continue;
            }
            let new = v.map(|k| if k == i { j } else { k });
            let (n, m) = (self.normal(v), self.normal(new));
            let long = v.iter().filter(|&&k| k != i);
            let long = long.map(|&k| self.x[k as usize].distance(to));
            if n.dot(m) < 0.9 * n.length() * m.length() || long.fold(0.0, f64::max) > self.long {
                return None;
            }
            // Nor may it leave a sliver, unless it was one.
            let size = |a: DVec3, n: DVec3| {
                let e = (0..3).map(|c| self.x[new[c] as usize].distance_squared(a));
                n.length() / e.fold(1e-30, f64::max)
            };
            if size(to, m) < 0.1 && size(to, m) < size(from, n) {
                return None;
            }
        }
        Some(off * off + 1e-9 * from.distance_squared(to))
    }
    fn join(&mut self, i: u32, j: u32) {
        let sum = self.planes[i as usize];
        self.planes[j as usize].add(&sum);
        for t in std::mem::take(&mut self.on[i as usize]) {
            let v = self.tris[t as usize];
            if v.contains(&j) {
                self.gone[t as usize] = true;
                for k in v {
                    self.on[k as usize].retain(|&o| o != t);
                }
            } else {
                self.tris[t as usize] = v.map(|k| if k == i { j } else { k });
                self.on[j as usize].push(t);
            }
        }
        self.turn[i as usize] += 1;
        self.turn[j as usize] += 1;
    }
}

/// A slimmer mesh that looks the same.
pub fn slim(d: &Drawn, long: f64) -> Drawn {
    // Corners at one place are one point, however many normals or looks meet there.
    let mut known = BTreeMap::new();
    let mut x = Vec::new();
    let mut point = Vec::new();
    for c in &d.corners {
        let key = c.at.to_array().map(|v| (v * 1e5).round() as i32);
        let new = x.len() as u32;
        let i = *known.entry(key).or_insert(new);
        if i == new {
            x.push(c.at.as_dvec3());
        }
        point.push(i);
    }
    let mut here: Vec<Vec<(u8, Corner)>> = vec![Vec::new(); x.len()];
    let (mut tris, mut look) = (Vec::new(), Vec::new());
    for (t, &l) in d.tris.iter().zip(&d.look) {
        for &c in t {
            let own = &mut here[point[c as usize] as usize];
            let c = (l, d.corners[c as usize]);
            if !own.contains(&c) {
                own.push(c);
            }
        }
        let v = t.map(|c| point[c as usize]);
        if v[0] != v[1] && v[1] != v[2] && v[2] != v[0] {
            tris.push(v);
            look.push(l);
        }
    }
    let n = x.len();
    let mut m = Mesh {
        long,
        x,
        planes: vec![Planes::NONE; n],
        on: vec![Vec::new(); n],
        turn: vec![0; n],
        gone: vec![false; tris.len()],
        tris,
        look,
    };
    for (k, t) in (0..).zip(&m.tris) {
        t.iter().for_each(|&i| m.on[i as usize].push(k));
    }
    let mut borders = Vec::new();
    for &t in &m.tris {
        let n = m.normal(t);
        let (area, n) = (0.5 * n.length(), n.normalize_or_zero());
        let p = Planes::of(n, m.x[t[0] as usize], area);
        t.iter().for_each(|&i| m.planes[i as usize].add(&p));
        for c in 0..3 {
            let (a, b) = (t[c], t[(c + 1) % 3]);
            if m.border(&m.between(a, b)) {
                let (p, q) = (m.x[a as usize], m.x[b as usize]);
                let side = (q - p).cross(n).normalize_or_zero();
                borders.push((a, b, Planes::of(side, p, area + (q - p).length_squared())));
            }
        }
    }
    for (a, b, p) in borders {
        m.planes[a as usize].add(&p);
        m.planes[b as usize].add(&p);
    }
    let mut next = BinaryHeap::new();
    let ask = |m: &Mesh, i: u32, j: u32, next: &mut BinaryHeap<_>| {
        if let Some(c) = m.cost(i, j) {
            let turn = (m.turn[i as usize], m.turn[j as usize]);
            // In whole numbers, which can be put in order.
            next.push(Reverse(((c * 1e18) as u64, i, j, turn)));
        }
    };
    for i in 0..n as u32 {
        m.near(i).iter().for_each(|&j| ask(&m, i, j, &mut next));
    }
    while let Some(Reverse((_, i, j, turn))) = next.pop() {
        if turn != (m.turn[i as usize], m.turn[j as usize]) || m.cost(i, j).is_none() {
            continue;
        }
        m.join(i, j);
        for k in m.near(j) {
            ask(&m, j, k, &mut next);
            ask(&m, k, j, &mut next);
        }
    }
    dress(d, &m, &here)
}

/// Gives each corner of the triangles that are left the normal the drawing had there.
fn dress(d: &Drawn, m: &Mesh, here: &[Vec<(u8, Corner)>]) -> Drawn {
    let mut out = Drawn {
        name: d.name.clone(),
        corners: Vec::new(),
        tris: Vec::new(),
        look: Vec::new(),
    };
    // By its point, its look, and which of the drawing's normals it has there or its own.
    let mut made: BTreeMap<(u32, u8, [i32; 3]), u32> = BTreeMap::new();
    for (k, &t) in m.tris.iter().enumerate().filter(|(k, _)| !m.gone[*k]) {
        let (n, l) = (m.normal(t).normalize_or_zero().as_vec3(), m.look[k]);
        let v = t.map(|i| {
            let all = here[i as usize].iter().enumerate();
            let fits = |c: &(u8, Corner)| c.1.normal.dot(n) + if c.0 == l { 2.0 } else { 0.0 };
            let best = all.max_by(|a, b| fits(a.1).total_cmp(&fits(b.1)));
            let (which, &(_, mut c)) = best.unwrap();
            let sharp = c.normal.dot(n) < SHARP;
            if sharp {
                c.normal = if n == Vec3::ZERO { c.normal } else { n };
            }
            let new = out.corners.len() as u32;
            let own = (n * 100.0).round().as_ivec3().to_array();
            let key = (i, l, if sharp { own } else { [which as i32, 0, 999] });
            let id = *made.entry(key).or_insert(new);
            if id == new {
                out.corners.push(c);
            }
            id
        });
        out.tris.push(v);
        out.look.push(l);
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A curved panel in fine triangles.
    fn panel(n: u32) -> Drawn {
        let at = |i: u32, j: u32| {
            let (x, z) = (i as f32 / n as f32 - 0.5, j as f32 / n as f32 - 0.5);
            let y = -0.1 * x * x;
            Corner {
                at: Vec3::new(x, y, z),
                normal: Vec3::new(0.2 * x, 1.0, 0.0).normalize(),
                tint: [255; 4],
            }
        };
        let corners = (0..=n).flat_map(|i| (0..=n).map(move |j| at(i, j)));
        let mut d = Drawn {
            name: "panel".into(),
            corners: corners.collect(),
            tris: Vec::new(),
            look: Vec::new(),
        };
        for i in 0..n {
            for j in 0..n {
                let a = i * (n + 1) + j;
                let (b, c, e) = (a + n + 1, a + 1, a + n + 2);
                d.tris.extend([[a, c, b], [c, e, b]]);
                d.look.extend([(i >= n / 2) as u8; 2]);
            }
        }
        d
    }

    #[test]
    fn a_slim_panel_is_the_same_panel() {
        let d = panel(100);
        let s = slim(&d, LONG);
        let area = |d: &Drawn, look: u8| {
            let own = d.tris.iter().zip(&d.look).filter(|t| t.1 == &look);
            let one = |(t, _): (&[u32; 3], _)| {
                let [a, b, c] = t.map(|i| d.corners[i as usize].at.as_dvec3());
                0.5 * (b - a).cross(c - a).length()
            };
            own.map(one).sum::<f64>()
        };
        assert!(s.tris.len() * 7 < d.tris.len(), "{} left", s.tris.len());
        for look in 0..2 {
            assert!((area(&s, look) / area(&d, look) - 1.0).abs() < 1e-3);
        }
        for t in &s.tris {
            let [a, b, c] = t.map(|i| s.corners[i as usize]);
            let mid = (a.at + b.at + c.at) / 3.0;
            assert!((mid.y + 0.1 * mid.x * mid.x).abs() < 1.5e-3);
            assert!(a.at.distance(b.at) < 1.01 * LONG as f32);
            assert!((b.at - a.at).cross(c.at - a.at).dot(a.normal) > 0.0);
        }
    }
}
