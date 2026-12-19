//! Find the earliest transverse hit in the point's moving frame. Linear
//! node drift does not imply linear vertex drift when the offset rotates.
use super::{unit_rate, DVec3, WeightedContact, WeightedVertex};

#[derive(Clone, Copy)]
struct Motion {
    x: [DVec3; 3],
    v: [DVec3; 3],
    offset: DVec3,
    speed: f64,
    accel: f64,
    lo: DVec3,
    hi: DVec3,
}

impl Motion {
    fn new(vertex: &WeightedVertex, nodes: &[DVec3], vel: &[DVec3], h: f64) -> Self {
        let x = vertex.basis(nodes);
        let v = vertex.basis(vel);
        let [_, u, b] = x;
        let [vp, du, db] = v;
        // For n = normalize(r), |n'| <= |r'|/min|r| and
        // |n''| <= |r''|/min|r| + 3 (max|r'|/min|r|)^2.
        let bend = 2. * du.cross(db).length();
        let turn = (du.cross(b) + u.cross(db)).length() + h * bend;
        // Closest point on the chord, less the maximum quadratic sag
        // h² |r''| / 8. A speed-only bound fails for a rotating edge
        // even if its projection along the rest edge never shrinks.
        let closest = |a: DVec3, delta: DVec3| {
            let t = if delta.length_squared() > 0. {
                (-a.dot(delta) / delta.length_squared()).clamp(0., 1.)
            } else {
                0.
            };
            (a + delta * t).length()
        };
        let c = u.cross(b);
        let cmin = closest(c, (u + du * h).cross(b + db * h) - c) - h * h * bend / 8.;
        let umin = closest(u, du * h);
        assert!(umin > 0. && cmin > 0., "uncertified rotating skin basis");
        let rt = du.length() / umin;
        let rn = turn / cmin;
        let at = 3. * rt * rt;
        let an = 3. * rn * rn + bend / cmin;
        let o = vertex.offset.abs();
        let speed = vp.length() + o.dot(DVec3::new(rt, rt + rn, rn));
        let accel = o.dot(DVec3::new(at, at + an + 2. * rt * rn, an));
        let mut m = Self {
            x,
            v,
            offset: vertex.offset,
            speed,
            accel,
            lo: DVec3::ZERO,
            hi: DVec3::ZERO,
        };
        let p = m.eval(0.).0;
        let radius = DVec3::splat(speed * h);
        m.lo = p - radius;
        m.hi = p + radius;
        m
    }

    fn eval(&self, time: f64) -> (DVec3, DVec3) {
        let [p, u0, b0] = self.x;
        let u = u0 + time * self.v[1];
        let b = b0 + time * self.v[2];
        let [dp, du, db] = self.v;
        let t = u.normalize();
        let n = u.cross(b).normalize();
        let dt = unit_rate(u, du);
        let dn = unit_rate(u.cross(b), du.cross(b) + u.cross(db));
        let o = self.offset;
        (
            // Cancel the rest offset before adding the small drift.
            p + o.x * t + o.y * n.cross(t) + o.z * n + time * dp,
            dp + o.x * dt + o.y * (dn.cross(t) + n.cross(dt)) + o.z * dn,
        )
    }
}

// Endpoint chord with a bound on the departure of the turning offset.
// Parameterize the whole drift on [0,1]. The linear interpolation error
// is at most sup |x″| / 8.
pub(super) fn chord(
    vertex: &WeightedVertex,
    nodes: &[DVec3],
    delta: &[DVec3],
) -> (DVec3, DVec3, f64) {
    let m = Motion::new(vertex, nodes, delta, 1.);
    (m.eval(0.).0, m.eval(1.).0, m.accel / 8.)
}

pub(super) struct Hit {
    pub time: f64,
    pub normal: DVec3,
    pub face: usize,
    pub bary: [f64; 3],
}

struct Triangle([Motion; 3]);

impl Triangle {
    // Signed volume and rate. Use local edges to reduce cancellation.
    fn volume(&self, time: f64) -> (f64, f64) {
        let [(a, da), (b, db), (c, dc)] = self.0.map(|m| m.eval(time));
        let (e, f) = (b - a, c - a);
        let n = e.cross(f);
        (
            a.dot(n),
            da.dot(n) + a.dot((db - da).cross(f) + e.cross(dc - da)),
        )
    }

    fn search(&self, face: usize, l: f64, r: f64, depth: u32) -> Option<Hit> {
        let mid = (l + r) * 0.5;
        let dt = (r - l) * 0.5;
        let [a, b, c] = self.0.map(|m| m.eval(mid).0);
        let rates = |[i, j, k]: [f64; 3]| [i, i + j, i + k];
        let v = rates(self.0.map(|m| m.speed));
        let acc = rates(self.0.map(|m| m.accel));
        let mut len = [a.length(), (b - a).length(), (c - a).length()];
        for i in 0..3 {
            len[i] += v[i] * dt;
        }
        // Product rule twice on det(a,b-a,c-a).
        let mut bound = 0.;
        for i in 0..3 {
            let (j, k) = ((i + 1) % 3, (i + 2) % 3);
            bound += acc[i] * len[j] * len[k] + 2. * v[i] * v[j] * len[k];
        }
        // Under common translation both edges are constant, so signed
        // volume is affine. In particular a coplanar slide has no root
        // with an incoming velocity, even at nonzero tangential speed.
        if self
            .0
            .iter()
            .all(|m| m.v == [self.0[0].v[0], DVec3::ZERO, DVec3::ZERO])
        {
            bound = 0.;
        }
        let (g, dg) = self.volume(mid);
        if g.abs() > dt * (dg.abs() + 0.5 * dt * bound) || (bound == 0. && dg == 0.) {
            return None;
        }
        if dg.abs() <= dt * bound {
            assert!(depth < 36, "unresolved tangency in isolated tap");
            return self
                .search(face, l, mid, depth + 1)
                .or_else(|| self.search(face, mid, r, depth + 1));
        }
        // Strictly monotone on this interval. The sign handles either winding.
        let sign = dg.signum();
        if sign * self.volume(l).0 > 0. || sign * self.volume(r).0 < 0. {
            return None;
        }
        let (mut lo, mut hi) = (l, r);
        for _ in 0..52 {
            let t = (lo + hi) * 0.5;
            if self.volume(t).0 * sign < 0. {
                lo = t
            } else {
                hi = t
            }
        }
        let time = (lo + hi) * 0.5;
        let [a, b, c] = self.0.map(|m| m.eval(time).0);
        let n = (b - a).cross(c - a);
        let mut bary = [b.cross(c), c.cross(a), a.cross(b)].map(|w| w.dot(n) / n.length_squared());
        if !bary.iter().all(|w| w.is_finite() && *w >= -1e-12) {
            return None;
        }
        bary[0] = 1. - bary[1] - bary[2];
        Some(Hit {
            time,
            face,
            bary,
            normal: n.normalize() * sign,
        })
    }
}

impl WeightedContact {
    pub(super) fn first(&self, x: &[DVec3], v: &[DVec3], start: f64, h: f64) -> Option<Hit> {
        if start >= h {
            return None;
        }
        let motion: Vec<_> = self
            .vertices
            .iter()
            .map(|s| Motion::new(s, x, v, h))
            .collect();
        let mut first = None;
        let mut end = h;
        for (face, &ids) in self.faces.iter().enumerate() {
            let [a, b, c] = ids.map(|i| &motion[i]);
            if a.lo.min(b.lo).min(c.lo).max_element() > 0.
                || a.hi.max(b.hi).max(c.hi).min_element() < 0.
            {
                continue;
            }
            if let Some(hit) = Triangle([*a, *b, *c]).search(face, start, end, 0) {
                end = hit.time;
                first = Some(hit);
            }
        }
        first
    }
}
