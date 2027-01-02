//! A piece of surface over a rectangle of two numbers: how a panel is written once and cut at any
//! fineness, coarse for the solvers and fine to draw. Lines that must be there (an opening's edges,
//! a crease) are named, and the spacing between them is even.

use crate::kit::shape::Tri;
use glam::DVec3;
use std::collections::HashMap;

/// The values of one direction: `marks` themselves, and between each two of them as many as keep
/// them no further apart than `step`.
pub fn ticks(marks: &[f64], step: f64) -> Vec<f64> {
    let mut all = vec![marks[0]];
    for w in marks.windows(2) {
        let n = ((w[1] - w[0]) / step - 1e-6).ceil().max(1.0) as usize;
        all.extend((1..=n).map(|i| w[0] + (w[1] - w[0]) * i as f64 / n as f64));
    }
    all
}

/// An opening, between two values of `u` and two of `v`.
#[derive(Clone, Copy, Debug)]
pub struct Hole {
    pub u: [f64; 2],
    pub v: [f64; 2],
}

impl Hole {
    fn has(&self, u: f64, v: f64) -> bool {
        u > self.u[0] && u < self.u[1] && v > self.v[0] && v < self.v[1]
    }
}

/// A surface `at(u, v)`, seen from outside with `u` to the right and `v` up.
pub struct Patch<'a> {
    pub u: Vec<f64>,
    pub v: Vec<f64>,
    pub holes: Vec<Hole>,
    pub at: Box<dyn Fn(f64, f64) -> DVec3 + 'a>,
}

impl<'a> Patch<'a> {
    pub fn new(u: &[f64], v: &[f64], at: impl Fn(f64, f64) -> DVec3 + 'a) -> Self {
        Patch { u: u.into(), v: v.into(), holes: Vec::new(), at: Box::new(at) }
    }

    pub fn open(mut self, u: [f64; 2], v: [f64; 2]) -> Self {
        self.holes.push(Hole { u, v });
        self
    }

    /// How long the surface is across and up, by its two longest lines of the marks (m).
    fn reach(&self) -> [f64; 2] {
        let along = |n: &dyn Fn(f64) -> DVec3| {
            let p: Vec<DVec3> = (0..=24).map(|k| n(f64::from(k) / 24.0)).collect();
            p.windows(2).map(|w| w[0].distance(w[1])).sum::<f64>()
        };
        let on = |m: &[f64], t: f64| m[0] + (m[m.len() - 1] - m[0]) * t;
        let most = |a: f64, b: f64| a.max(b);
        [
            self.v.iter().map(|&v| along(&|t| (self.at)(on(&self.u, t), v))).fold(0.0, most),
            self.u.iter().map(|&u| along(&|t| (self.at)(u, on(&self.v, t)))).fold(0.0, most),
        ]
    }

    /// Cut into cells of about `step` (m).
    pub fn cut(&self, step: f64) -> Tri {
        let wide = self.reach();
        let of = |m: &[f64], long: f64| ticks(m, (m[m.len() - 1] - m[0]) * (step / long.max(step)));
        let (us, vs) = (of(&self.u, wide[0]), of(&self.v, wide[1]));
        let x: Vec<DVec3> = us.iter().flat_map(|&u| vs.iter().map(move |&v| (u, v))).map(|(u, v)| (self.at)(u, v)).collect();
        let n = vs.len() as u32;
        let mut t = Vec::new();
        for i in 0..us.len() - 1 {
            for j in 0..vs.len() - 1 {
                let (u, v) = (0.5 * (us[i] + us[i + 1]), 0.5 * (vs[j] + vs[j + 1]));
                if self.holes.iter().any(|h| h.has(u, v)) {
                    continue;
                }
                let a = i as u32 * n + j as u32;
                quad(&mut t, [a, a + n, a + n + 1, a + 1], &x);
            }
        }
        weld(&(x, t))
    }
}

/// The edge of a window: the strip between its outline and one a little inside, on the pane.
pub fn edge(p: &Patch, wide: [f64; 2], step: f64) -> Tri {
    let ends = |m: &[f64]| (m[0], m[m.len() - 1]);
    let ((a, b), (c, d)) = (ends(&p.u), ends(&p.v));
    let (u, v) = ([a + wide[0], b - wide[0]], [c + wide[1], d - wide[1]]);
    Patch { u: vec![a, u[0], u[1], b], v: vec![c, v[0], v[1], d], holes: vec![Hole { u, v }], at: Box::new(|x, y| (p.at)(x, y)) }.cut(step)
}

/// Two triangles for four corners, parted along the shorter way across.
pub fn quad(t: &mut Vec<[u32; 3]>, [a, b, c, d]: [u32; 4], x: &[DVec3]) {
    let far = |i: u32, j: u32| x[i as usize].distance_squared(x[j as usize]);
    if far(a, c) <= far(b, d) {
        t.extend([[a, b, c], [a, c, d]]);
    } else {
        t.extend([[a, b, d], [b, c, d]]);
    }
}

/// The mesh with its corners that are in one place made one, and without the triangles that this
/// leaves no surface and the corners that nothing uses.
pub fn weld(m: &Tri) -> Tri {
    let mut of: HashMap<[i64; 3], u32> = HashMap::new();
    let mut x = Vec::new();
    let mut t = Vec::new();
    for tri in &m.1 {
        let [a, b, c] = tri.map(|i| m.0[i as usize]);
        if (b - a).cross(c - a).length() < 1e-9 {
            continue;
        }
        t.push([a, b, c].map(|p| {
            let key = (p * 1e5).round().as_i64vec3().to_array();
            *of.entry(key).or_insert_with(|| {
                x.push(p);
                x.len() as u32 - 1
            })
        }));
    }
    t.retain(|t: &[u32; 3]| t[0] != t[1] && t[1] != t[2] && t[2] != t[0]);
    (x, t)
}

/// Several meshes as one, joined where their corners meet.
pub fn join(all: &[Tri]) -> Tri {
    let mut m = Tri::default();
    for a in all {
        let base = m.0.len() as u32;
        m.0.extend(&a.0);
        m.1.extend(a.1.iter().map(|t| t.map(|i| i + base)));
    }
    weld(&m)
}

/// The same where it is, facing the other way.
pub fn turned_over(m: &Tri) -> Tri {
    (m.0.clone(), m.1.iter().map(|t| [t[0], t[2], t[1]]).collect())
}

/// Across the car.
pub fn flip(m: &Tri) -> Tri {
    let x = m.0.iter().map(|p| DVec3::new(-p.x, p.y, p.z)).collect();
    (x, m.1.iter().map(|t| [t[0], t[2], t[1]]).collect())
}

/// Each corner's own direction out of the mesh, by the triangles round it.
pub fn normals(m: &Tri) -> Vec<DVec3> {
    let mut n = vec![DVec3::ZERO; m.0.len()];
    for t in &m.1 {
        let [a, b, c] = t.map(|i| m.0[i as usize]);
        let up = (b - a).cross(c - a);
        t.iter().for_each(|&i| n[i as usize] += up);
    }
    n.iter().map(|n| n.normalize_or(DVec3::Y)).collect()
}

/// The mesh moved so far along its own directions (m).
pub fn off(m: &Tri, by: f64) -> Tri {
    let n = normals(m);
    (m.0.iter().zip(n).map(|(p, n)| *p + n * by).collect(), m.1.clone())
}

/// The mesh with its edges turned in by `by` (m): as a pressed panel's flange, so that an edge has
/// a thickness to see.
pub fn hem(m: &Tri, by: f64) -> Tri {
    let n = normals(m);
    let mut edges: HashMap<[u32; 2], [u32; 2]> = HashMap::new();
    for t in &m.1 {
        for k in 0..3 {
            let (a, b) = (t[k], t[(k + 1) % 3]);
            // An edge that is on two triangles goes once each way.
            if edges.remove(&[b, a]).is_none() {
                edges.insert([a, b], [a, b]);
            }
        }
    }
    let mut rim: Vec<[u32; 2]> = edges.into_values().collect();
    rim.sort_unstable();
    let (mut x, mut t) = m.clone();
    for [a, b] in rim {
        let [p, q] = [a, b].map(|i| m.0[i as usize]);
        let base = x.len() as u32;
        x.extend([p, q, q - n[b as usize] * by, p - n[a as usize] * by]);
        t.extend([[base + 1, base, base + 3], [base + 1, base + 3, base + 2]]);
    }
    (x, t)
}
