//! A bound for a material lip at signed height h over a triangle of
//! linearly drifting nodes. Work in fractions of a step, in f64.
use super::{coords, Point, Result, V};

#[derive(Clone, Copy)]
pub(super) struct Path {
    pub point: Point,
    pub from: [V; 3],
    pub to: [V; 3],
}
impl Path {
    pub fn at(self, t: f64) -> [V; 3] {
        [0, 1, 2].map(|i| self.from[i].lerp(self.to[i], t))
    }
    // a = u × v, n = a / |a|. a' is affine so its norm reaches
    // its maximum at an endpoint. Twice differentiating n gives
    // |n''| <= |a''|/|a| + 3(|a'|/|a|)². The affine part adds none.
    pub(super) fn acceleration(self) -> Result<f64> {
        if self.point.h == 0. {
            return Ok(0.);
        }
        let [a, b, c] = self.from;
        let [x, y, z] = self.to;
        let (u, v) = (b - a, c - a);
        let (du, dv) = (y - x - u, z - x - v);
        let r = du.cross(v) + u.cross(dv);
        let s = 2. * du.cross(dv);
        let speed = r.length().max((r + s).length());
        let min = u.cross(v).length() - speed;
        if !(min > 0.) {
            return Err("unstable rotating lip frame");
        }
        Ok(self.point.h.abs() * (s.length() / min + 3. * (speed / min).powi(2)))
    }
}

fn triangle(paths: [Path; 3], t: f64) -> Result<[V; 3]> {
    let mut out = [V::ZERO; 3];
    for (x, p) in out.iter_mut().zip(paths) {
        *x = p.point.mapped(p.at(t))?
    }
    Ok(out)
}

pub(super) fn sweep(paths: [Path; 3], x: V, y: V) -> Result<Option<(f64, [f64; 3], V)>> {
    let a = triangle(paths, 0.)?;
    let b = triangle(paths, 1.)?;
    let mut accel = [0.; 3];
    for (d, p) in accel.iter_mut().zip(paths) {
        *d = p.acceleration()?
    }
    let vecs = |p: [V; 3], tip: V| [p[1] - p[0], p[2] - p[0], tip - p[0]];
    let (u, v) = (vecs(a, x), vecs(b, y));
    let dd = [accel[1] + accel[0], accel[2] + accel[0], accel[0]];
    // For |r''| <= M the chord error is <= M/8 and the
    // departure from the mean velocity is <= M/2.
    let len = [0, 1, 2].map(|i| u[i].length().max(v[i].length()) + dd[i] / 8.);
    let speed = [0, 1, 2].map(|i| u[i].distance(v[i]) + dd[i] / 2.);
    let mut bound = 0.;
    for [i, j, k] in [[0, 1, 2], [1, 2, 0], [2, 0, 1]] {
        bound += dd[i] * len[j] * len[k] + 2. * len[i] * speed[j] * speed[k];
    }
    let vol = |[p, q, r]: [V; 3]| p.cross(q).dot(r);
    let (va, vb) = (vol(u), vol(v));
    if va * vb > 0. && va.abs().min(vb.abs()) > bound / 8. {
        return Ok(None);
    }
    if !((vb - va).abs() > bound / 2.) {
        return Err("rotating lip needs multiple-root sweep");
    }
    if va * vb > 0. {
        return Ok(None);
    }
    let (mut lo, mut hi) = (0., 1.);
    for _ in 0..52 {
        let t = (lo + hi) * 0.5;
        if vol(vecs(triangle(paths, t)?, x.lerp(y, t))) * va > 0. {
            lo = t
        } else {
            hi = t
        }
    }
    let tri = triangle(paths, hi)?;
    let (weights, _) = coords(tri, x.lerp(y, hi))?;
    if weights.iter().any(|&v| v < -1e-12) {
        return Ok(None);
    }
    if va == 0. || weights.iter().any(|&v| v <= 1e-12) {
        return Err("boundary contact requires manifold");
    }
    let normal = (tri[1] - tri[0]).cross(tri[2] - tri[0]).normalize() * va.signum();
    Ok(Some((hi, weights, normal)))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn offset_rotating_plane() {
        // The plane z = t*y/5 carries material at h = 1/32 m along
        // its unit normal. Intersect its centroid at t = 1/2.
        let h = 1. / 32.;
        let mut paths = [0, 1, 2].map(|i| {
            let mut w = [0.; 3];
            w[i] = 1.;
            let mut point = Point::linear([0, 1, 2], w);
            point.h = h;
            point.arms = Some([0, 1]);
            Path {
                point,
                from: [V::ZERO, V::X, V::Y],
                to: [V::ZERO, V::X, V::Y + 0.2 * V::Z],
            }
        });
        let normal = V::new(0., -0.1, 1.).normalize();
        let target = V::new(1., 1., 0.1) / 3. + h * normal;
        let x = target + 0.1 * V::Z;
        let y = target - 0.1 * V::Z;
        let (t, w, n) = sweep(paths, x, y).unwrap().unwrap();
        assert!((t - 0.5).abs() < 1e-13);
        assert!(w.iter().all(|v| (*v - 1. / 3.).abs() < 1e-13));
        assert!(normal.distance(n) < 1e-13);
        assert!(sweep(paths, x + V::X, y + V::X).unwrap().is_none());
        assert!(sweep(paths, x, y + V::Z).unwrap().is_none());
        // The support collapses halfway through, even though both
        // end poses are finite.
        for path in &mut paths {
            path.to[2] = -V::Y
        }
        assert!(sweep(paths, x, y).is_err());
    }
}
