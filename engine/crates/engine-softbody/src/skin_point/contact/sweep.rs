//! Isolated point sweep against a deforming, offset patch over a drift.
//! The carrier's edges move linearly but the *unit* normal does not.
//! Locate plane crossings in the material frame, where clipping is fixed.
use super::SkinPoint;
use glam::{DMat3, DVec3};
type Face = [DVec3; 3];
type Linear = [DVec3; 2];
pub(super) type Quadratic = [DVec3; 3];
type Quartic = [f64; 5];

pub(super) fn cross([a, b]: Linear, [c, d]: Linear) -> Quadratic {
    [a.cross(c), a.cross(d) + b.cross(c), b.cross(d)]
}
fn dot(a: Quadratic, b: Quadratic) -> Quartic {
    let mut c = [0.; 5];
    for i in 0..3 {
        for j in 0..3 {
            c[i + j] += a[i].dot(b[j]);
        }
    }
    c
}
fn value(c: &[f64], t: f64) -> f64 {
    c.iter().rev().fold(0., |s, &v| s * t + v)
}
fn root(mut a: f64, mut b: f64, f: impl Fn(f64) -> f64) -> f64 {
    let negative = f(a) < 0.;
    for _ in 0..60 {
        let m = (a + b) * 0.5;
        if a == m || b == m {
            break;
        }
        let fm = f(m);
        if fm == 0. {
            return m;
        }
        if (fm < 0.) == negative {
            a = m
        } else {
            b = m
        }
    }
    (a + b) * 0.5
}

// Recursively partition a polynomial into monotone intervals. Only
// turning points and endpoints are needed. A horizontal inflection
// leaves the adjoining intervals monotone.
fn partition(c: &[f64]) -> Vec<f64> {
    let Some(k) = c.iter().rposition(|&a| a != 0.) else {
        return vec![0., 1.];
    };
    if k <= 1 {
        return vec![0., 1.];
    }
    let d: Vec<f64> = (1..=k).map(|i| c[i] * i as f64).collect();
    let mut cuts = vec![0.];
    for ab in partition(&d).windows(2) {
        let (a, b) = (ab[0], ab[1]);
        let (lo, hi) = (value(&d, a), value(&d, b));
        if a > 0. && lo == 0. {
            cuts.push(a)
        }
        if lo != 0. && hi != 0. && (lo < 0.) != (hi < 0.) {
            cuts.push(root(a, b, |t| value(&d, t)));
        }
    }
    cuts.push(1.);
    cuts
}

/// The sign of the plane distance is that of A+B√Q, Q>0. Between
/// *any two* zeros, A²−B²Q must have an extremum (Rolle). Partition
/// there, then bisect the unsquared expression. This admits transient
/// contact with positive gaps at both ends and rejects spurious roots
/// introduced by squaring. In the polynomial identity case the gap
/// either vanishes identically or has B's sign, so include B's extrema.
fn crossings(a: Quartic, b: Quartic, q: Quartic, mut accept: impl FnMut(f64) -> bool) {
    let mut square = [0.; 11];
    for i in 0..5 {
        for j in 0..5 {
            square[i + j] += a[i] * a[j];
        }
    }
    // B is a scalar triple product of three linear vectors, degree 3.
    for i in 0..4 {
        for j in 0..4 {
            for k in 0..5 {
                square[i + j + k] -= b[i] * b[j] * q[k];
            }
        }
    }
    let mut cuts = partition(&square);
    cuts.extend(partition(&b));
    cuts.extend(partition(&a));
    cuts.sort_by(f64::total_cmp);
    cuts.dedup();
    let gap = |t: f64| value(&a, t) + value(&b, t) * value(&q, t).sqrt();
    for ab in cuts.windows(2) {
        let (l, h) = (ab[0], ab[1]);
        let (u, v) = (gap(l), gap(h));
        if u >= 0. && v <= 0. && u > v {
            let s = if u == 0. {
                l
            } else if v == 0. {
                h
            } else {
                root(l, h, gap)
            };
            if accept(s) {
                break;
            }
        }
    }
}

pub(super) struct Drift {
    x: Face,
    displacement: Face,
    tip: DVec3,
    travel: DVec3,
    u: Quartic,
    v: Quartic,
    h: Quartic,
    denominator: Quartic,
    director: Quadratic,
    q: Quartic,
}
fn basis([a, b, c]: Face) -> DMat3 {
    DMat3::from_cols(b - a, c - a, (b - a).cross(c - a).normalize())
}
impl Drift {
    pub(super) fn new(
        x: Face,
        v: Face,
        tip: DVec3,
        speed: DVec3,
        duration: f64,
        shared: Option<Quadratic>,
    ) -> Self {
        let displacement = v.map(|vel| vel * duration);
        let travel = speed * duration;
        let edge = |i: usize| [x[i] - x[0], displacement[i] - displacement[0]];
        let (e, f, d) = (edge(1), edge(2), [tip - x[0], travel - displacement[0]]);
        let n = cross(e, f);
        // For a shared director D, inverse material coordinates are
        // (U,V,H|D|) / ((e×f)·D) by Cramer's rule. D=e×f on one face.
        let director = shared.unwrap_or(n);
        let denominator = dot(n, director);
        let q = dot(director, director);
        let limit = [e, f]
            .map(|[a, b]| a.length_squared().max((a + b).length_squared()))
            .into_iter()
            .fold(0., f64::max);
        assert!(
            partition(&denominator)
                .into_iter()
                .all(|s| value(&denominator, s) > f64::EPSILON * limit * limit),
            "singular carrier during sweep"
        );
        Self {
            x,
            displacement,
            tip,
            travel,
            denominator,
            director,
            q,
            u: dot(cross(d, f), director),
            v: dot(cross(e, d), director),
            h: dot([d[0], d[1], DVec3::ZERO], n),
        }
    }
    fn pose(&self, s: f64) -> Face {
        [0, 1, 2].map(|i| self.x[i] + s * self.displacement[i])
    }
}

pub(super) fn first(
    rest: Face,
    facets: &[Face],
    x: Face,
    velocity: Face,
    tip: DVec3,
    vp: DVec3,
    duration: f64,
) -> Option<(f64, super::super::NormalRow)> {
    let drift = Drift::new(x, velocity, tip, vp, duration, None);
    drift.hit(rest, facets, basis(rest), duration, |s, p, outward| {
        let sample = SkinPoint::bind(rest, p)?;
        let row = sample.normal_row(drift.pose(s), outward)?;
        (row.speed(vp, velocity) < 0.).then_some(row)
    })
}

impl Drift {
    pub(super) fn hit<const N: usize>(
        &self,
        rest: Face,
        facets: &[Face],
        material: DMat3,
        duration: f64,
        bind: impl Fn(f64, DVec3, DVec3) -> Option<super::super::NormalRow<N>>,
    ) -> Option<(f64, super::super::NormalRow<N>)> {
        let drift = self;
        let mut best = None;
        for &[a, b, c] in facets {
            let Some(normal) = (b - a).cross(c - a).try_normalize() else {
                continue;
            };
            let plane = material.transpose() * normal;
            if plane.z <= 0. {
                continue;
            }
            let d = (rest[0] - a).dot(normal);
            let linear = [0, 1, 2, 3, 4]
                .map(|i| plane.x * drift.u[i] + plane.y * drift.v[i] + d * drift.denominator[i]);
            let turning = drift.h.map(|h| plane.z * h);
            crossings(linear, turning, drift.q, |s| {
                let time = s * duration;
                if best.as_ref().is_some_and(|&(t, _)| time >= t) {
                    return true;
                }
                let pose = drift.pose(s);
                let [n0, n1, n2] = drift.director;
                let normal_dir = (n0 + s * (n1 + s * n2)).normalize();
                let inv =
                    DMat3::from_cols(pose[1] - pose[0], pose[2] - pose[0], normal_dir).inverse();
                let p = rest[0] + material * (inv * (drift.tip + s * drift.travel - pose[0]));
                if ![(a, b), (b, c), (c, a)]
                    .into_iter()
                    .all(|(u, v)| (v - u).cross(p - u).dot(normal) >= 0.)
                {
                    return false;
                }
                let Some(row) = bind(s, p, inv.transpose() * plane) else {
                    return false;
                };
                best = Some((time, row));
                true
            });
        }
        best
    }
}
