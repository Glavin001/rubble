//! Did anything cross? Asked of every step's motion, by a method the contact solver does not
//! share: where the four corners of a pair pass through one plane (a cubic in time), are they
//! touching there? Slow and exhaustive; for tests and reports.

use crate::Sim;
use glam::DVec3;
use std::collections::{BTreeMap, BTreeSet};

/// A point through a face, or an edge through an edge, and when in the step (0 to 1).
#[derive(Clone, Copy, Debug)]
pub struct Crossing {
    pub face: bool,
    pub v: [u32; 4],
    pub at: f64,
}

/// Everything that crossed in a simulation's last step, which began with its points at `from`.
pub fn in_step(tris: &[[u32; 3]], from: &[DVec3], s: &Sim) -> Vec<Crossing> {
    let mut stops = vec![from];
    stops.extend(s.bends.iter().map(|b| &b[..]));
    stops.push(&s.x);
    stops
        .windows(2)
        .flat_map(|w| crossings(tris, w[0], w[1]))
        .collect()
}

/// Everything that crosses while the points move evenly from `from` to `to`.
pub fn crossings(tris: &[[u32; 3]], from: &[DVec3], to: &[DVec3]) -> Vec<Crossing> {
    let cell = 2.0
        * tris
            .iter()
            .map(|t| from[t[0] as usize].distance(from[t[1] as usize]))
            .sum::<f64>()
        / tris.len().max(1) as f64;
    let mut grid: BTreeMap<[i32; 3], Vec<u32>> = BTreeMap::new();
    let swept = |ids: &[u32]| {
        ids.iter()
            .flat_map(|&i| [from[i as usize], to[i as usize]])
            .fold((DVec3::MAX, DVec3::MIN), |(l, h), p| (l.min(p), h.max(p)))
    };
    for (k, t) in tris.iter().enumerate() {
        let (lo, hi) = swept(t);
        let (l, h) = (
            (lo / cell).floor().as_ivec3(),
            (hi / cell).floor().as_ivec3(),
        );
        for x in l.x..=h.x {
            for y in l.y..=h.y {
                for z in l.z..=h.z {
                    grid.entry([x, y, z]).or_default().push(k as u32);
                }
            }
        }
    }
    let mut seen = BTreeSet::new();
    let mut out = Vec::new();
    for list in grid.values() {
        for (i, &a) in list.iter().enumerate() {
            for &b in &list[i + 1..] {
                let (a, b) = (a.min(b), a.max(b));
                let (p, q) = (tris[a as usize], tris[b as usize]);
                let ((pl, ph), (ql, qh)) = (swept(&p), swept(&q));
                if (pl - qh).max(ql - ph).max_element() > 0.0 || !seen.insert((a, b)) {
                    continue;
                }
                let mut ask = |face: bool, v: [u32; 4]| {
                    let (x, y) = (v.map(|i| from[i as usize]), v.map(|i| to[i as usize]));
                    if let Some(at) = crosses(face, &x, &y) {
                        out.push(Crossing { face, v, at });
                    }
                };
                for c in 0..3 {
                    if !q.contains(&p[c]) {
                        ask(true, [p[c], q[0], q[1], q[2]]);
                    }
                    if !p.contains(&q[c]) {
                        ask(true, [q[c], p[0], p[1], p[2]]);
                    }
                    for d in 0..3 {
                        let (e, f) = ([p[c], p[(c + 1) % 3]], [q[d], q[(d + 1) % 3]]);
                        if !e.contains(&f[0]) && !e.contains(&f[1]) {
                            ask(false, [e[0], e[1], f[0], f[1]]);
                        }
                    }
                }
            }
        }
    }
    out
}

/// When a pair moving evenly from `x` to `y` crosses, if it does.
fn crosses(face: bool, x: &[DVec3; 4], y: &[DVec3; 4]) -> Option<f64> {
    let at = |t: f64| -> [DVec3; 4] { std::array::from_fn(|i| x[i].lerp(y[i], t)) };
    let volume = |p: &[DVec3; 4]| (p[1] - p[0]).cross(p[2] - p[0]).dot(p[3] - p[0]);
    // The volume is a cubic in t: its Bernstein values from four samples.
    let v: [f64; 4] = std::array::from_fn(|k| volume(&at(k as f64 / 3.0)));
    let b1 = (-5.0 * v[0] + 18.0 * v[1] - 9.0 * v[2] + 2.0 * v[3]) / 6.0;
    let b2 = (2.0 * v[0] - 9.0 * v[1] + 18.0 * v[2] - 5.0 * v[3]) / 6.0;
    let mut roots = Vec::new();
    split([v[0], b1, b2, v[3]], 0.0, 1.0, &mut roots);
    roots.into_iter().find(|&t| touching(face, &at(t)))
}

/// Roots of a cubic in Bernstein form, by halving.
fn split(b: [f64; 4], lo: f64, hi: f64, out: &mut Vec<f64>) {
    if b.iter().all(|&v| v > 0.0) || b.iter().all(|&v| v < 0.0) {
        return;
    }
    let mid = 0.5 * (lo + hi);
    if hi - lo < 1e-12 {
        out.push(mid);
        return;
    }
    let h = |a: f64, b: f64| 0.5 * (a + b);
    let (p, q, r) = (h(b[0], b[1]), h(b[1], b[2]), h(b[2], b[3]));
    let (s, t) = (h(p, q), h(q, r));
    let m = h(s, t);
    if out.len() < 64 {
        split([b[0], p, s, m], lo, mid, out);
        split([m, t, r, b[3]], mid, hi, out);
    }
}

/// Four points in one plane: does the first lie in the triangle, or do the two edges meet?
fn touching(face: bool, p: &[DVec3; 4]) -> bool {
    let n = if face {
        (p[2] - p[1]).cross(p[3] - p[1])
    } else {
        (p[1] - p[0]).cross(p[3] - p[2])
    };
    let l = n.length_squared();
    if l < 1e-24 {
        return false;
    }
    let side = |a: DVec3, b: DVec3, c: DVec3| (b - a).cross(c - a).dot(n) / l;
    if face {
        let w = [
            side(p[0], p[2], p[3]),
            side(p[0], p[3], p[1]),
            side(p[0], p[1], p[2]),
        ];
        w.iter().all(|&w| w >= 0.0)
    } else {
        // Each edge's ends are on opposite sides of the other.
        let s = (p[2] - p[0]).cross(p[3] - p[2]).dot(n) / l;
        let t = (p[2] - p[0]).cross(p[1] - p[0]).dot(n) / l;
        (0.0..=1.0).contains(&s) && (0.0..=1.0).contains(&t)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn it_sees_what_goes_through_and_only_that() {
        let v = DVec3::new;
        let tri = [v(0.0, 0.0, 0.0), v(1.0, 0.0, 0.0), v(0.0, 1.0, 0.0)];
        let tris = [[0, 1, 2], [3, 4, 5]];
        let other = |z: f64, x: f64| [v(x, 0.2, z), v(x + 0.1, 0.2, z + 1.0), v(x, 0.3, z + 1.0)];
        let at = |b: [DVec3; 3]| tri.iter().chain(&b).copied().collect::<Vec<_>>();
        let through = crossings(&tris, &at(other(0.1, 0.2)), &at(other(-0.1, 0.2)));
        assert!(
            through
                .iter()
                .any(|c| c.face && c.v == [3, 0, 1, 2] && (c.at - 0.5).abs() < 1e-9),
            "{through:?}"
        );
        assert!(crossings(&tris, &at(other(0.1, 0.2)), &at(other(0.01, 0.2))).is_empty());
        assert!(crossings(&tris, &at(other(0.1, 1.2)), &at(other(-0.1, 1.2))).is_empty());
        // Two crossed edges passing through each other.
        let edge = |z: f64| at([v(0.5, -0.5, z), v(0.5, 0.2, z), v(3.0, -0.5, z)]);
        assert!(crossings(&tris, &edge(0.1), &edge(-0.1))
            .iter()
            .any(|c| !c.face));
    }
}
