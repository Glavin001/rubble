//! Shapes for what is only drawn: pipes, turned parts, blocks with rounded edges.

use super::patch::{quad, weld};
use crate::kit::shape::Tri;
use crate::mesh::{self, Grid2, Mat, Mesh, SweepOpts};
use glam::{DMat3, DVec2, DVec3};

fn tri(m: Mesh) -> Tri {
    weld(&(m.v.clone(), m.triangles()))
}

/// The path with its corners rounded.
pub fn smooth(path: &[[f64; 3]], n: usize) -> Vec<DVec3> {
    let p: Vec<DVec3> = path.iter().map(|&q| q.into()).collect();
    mesh::catmull(&p, n, false)
}

pub fn pipe(path: &[DVec3], r: f64, n: usize) -> Tri {
    let any = path[path.len() - 1] - path[0];
    let up = if any.normalize_or_zero().y.abs() > 0.8 { DVec3::Z } else { DVec3::Y };
    tri(mesh::sweep(path, &mesh::circle(r, n, 0.0, 0.0), Mat::Paint, &SweepOpts { up, ..Default::default() }))
}

/// A band: so wide, so thick, along a path, its face towards `up`.
pub fn band(path: &[DVec3], wide: f64, thick: f64, up: DVec3) -> Tri {
    let r = 0.3 * thick;
    tri(mesh::sweep(path, &mesh::rrect(wide, thick, r, 2), Mat::Paint, &SweepOpts { up, ..Default::default() }))
}

/// Turned about `axis` through `at`: the outline as (how far out, how far along).
pub fn turned(outline: &[(f64, f64)], at: DVec3, axis: DVec3, n: usize) -> Tri {
    let mut m = mesh::closed_lathe(outline, n, Mat::Paint);
    m.transform(Some(crate::parts::rot_to(axis)), at);
    tri(m)
}

pub fn disc(r: f64, thick: f64, at: DVec3, axis: DVec3, n: usize) -> Tri {
    turned(&[(0.0, 0.0), (r, 0.0), (r, thick), (0.0, thick)], at, axis, n)
}

/// A block with rounded edges.
pub fn block(at: DVec3, half: DVec3, r: f64) -> Tri {
    tri(mesh::rbox(at, half, r, 2, Mat::Paint))
}

pub fn turn(m: &Tri, r: DMat3, about: DVec3) -> Tri {
    (m.0.iter().map(|p| about + r * (*p - about)).collect(), m.1.clone())
}

/// A solid over sections of as many points each.
pub fn loft(rings: &[Vec<DVec3>]) -> Tri {
    let g = Grid2::from_fn(rings.len(), rings[0].len(), |i, j| rings[i][j]);
    tri(mesh::orient_outward(mesh::loft(&g, Mat::Paint, true)))
}

/// An outline of an oval, or of anything between that and a box (`square` from 2 up).
pub fn oval(at: DVec3, u: DVec3, v: DVec3, square: f64, n: usize) -> Vec<DVec3> {
    let round = |c: f64| c.signum() * c.abs().powf(2.0 / square);
    (0..n)
        .map(|k| std::f64::consts::TAU * k as f64 / n as f64)
        .map(|a| at + u * round(a.cos()) + v * round(a.sin()))
        .collect()
}

/// A plate to an outline in the plane of `u` and `v`, so thick towards `u` × `v`.
pub fn plate(outline: &[DVec2], at: DVec3, u: DVec3, v: DVec3, thick: f64) -> Tri {
    let on = |q: &DVec2| at + u * q.x + v * q.y;
    let up = u.cross(v).normalize() * thick;
    let n = outline.len() as u32;
    let mut x: Vec<DVec3> = outline.iter().map(|q| on(q) + up).collect();
    x.extend(outline.iter().map(on));
    let ring: Vec<u32> = (0..n).collect();
    let mut t = mesh::zigzag_cap(&ring, &x, up);
    let back: Vec<[u32; 3]> = t.iter().map(|t| [t[0] + n, t[2] + n, t[1] + n]).collect();
    t.extend(back);
    let mut sides = Vec::new();
    for i in 0..n {
        let j = (i + 1) % n;
        quad(&mut sides, [i + n, j + n, j, i], &x);
    }
    t.extend(sides);
    let m = Mesh::from_faces(x, vec![], t, Mat::Paint, None, -1);
    tri(mesh::orient_outward(m))
}

pub fn all(parts: impl IntoIterator<Item = Tri>) -> Tri {
    let mut m = Tri::default();
    for p in parts {
        let base = m.0.len() as u32;
        m.0.extend(p.0);
        m.1.extend(p.1.iter().map(|t| t.map(|i| i + base)));
    }
    m
}

/// A spring of so many turns about a line.
pub fn spring(a: DVec3, b: DVec3, r: f64, turns: f64, wire: f64) -> Tri {
    let d = (b - a).normalize();
    let u = d.any_orthonormal_vector();
    let v = d.cross(u);
    let n = (turns * 18.0) as usize;
    let path: Vec<DVec3> = (0..=n).map(|k| {
        let t = k as f64 / n as f64;
        let g = std::f64::consts::TAU * turns * t;
        a.lerp(b, t) + (u * g.cos() + v * g.sin()) * r
    }).collect();
    pipe(&path, wire, 7)
}

/// A plain box.
pub fn bar(at: DVec3, half: DVec3) -> Tri {
    crate::kit::prim::cuboid(at - half, at + half)
}
