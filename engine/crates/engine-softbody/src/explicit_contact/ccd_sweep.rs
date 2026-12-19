//! Separating plane certificate when a rotating skin withdraws.
//! A normal held at its initial orientation can sweep into a neighbour
//! even when the actual surface stays clear. Bound the whole turn, not
//! just the endpoints. Uncertain, degenerate or expensive cases decline.
use super::*;

struct Drift {
    p: DVec3,
    d: DVec3,
}

impl Drift {
    fn at(&self, t: f64) -> DVec3 {
        self.p + t * self.d
    }
}

struct Surface {
    point: Drift,
    offset: f64,
    faces: Vec<[Drift; 3]>,
}

impl Surface {
    // Upper bounds for the projected offset at both ends of [t-h,t+h],
    // plus a bound on the distance above its chord. For u = x / |x|,
    // |u'| <= |x'| / min |x| and |u''| <= |x''| / min |x| + 3|u'|_bound².
    // Apply these twice, to each face and then to their normalized sum.
    fn chord(&self, axis: DVec3, t: f64, h: f64) -> Option<([f64; 2], f64)> {
        if self.offset == 0. {
            return Some(([0.; 2], 0.));
        }
        let mut sum = DVec3::ZERO;
        let mut ends = [DVec3::ZERO; 2];
        let (mut speed, mut acceleration) = (0., 0.);
        for [a, b, c] in &self.faces {
            let (u, v) = (b.at(t) - a.at(t), c.at(t) - a.at(t));
            let (du, dv) = (b.d - a.d, c.d - a.d);
            let n = u.cross(v);
            let rate = du.cross(v) + u.cross(dv);
            let quad = du.cross(dv);
            let min = n.length() - h * (rate.length() + h * quad.length());
            if !(min > 0.) {
                return None;
            }
            let first = (rate.length() + 2. * h * quad.length()) / min;
            speed += first;
            acceleration += 2. * quad.length() / min + 3. * first * first;
            sum += n.try_normalize()?;
            for (end, dt) in ends.iter_mut().zip([-h, h]) {
                *end += (n + dt * (rate + dt * quad)).try_normalize()?;
            }
        }
        let min = sum.length() - h * speed;
        if !(min > 0.) {
            return None;
        }
        let second = acceleration / min + 3. * (speed / min).powi(2);
        // The greatest interpolation error is M (2h)² / 8. Clipping
        // negative offsets to zero at the endpoints only raises the chord.
        let error = self.offset.abs() * axis.length() * second * h * h * 0.5;
        let mut limits = [0.; 2];
        for (limit, n) in limits.iter_mut().zip(ends) {
            *limit = (self.offset * axis.dot(n.try_normalize()?)).max(0.);
        }
        Some((limits, error))
    }
}

fn clear(a: &Surface, b: &Surface, n: DVec3, t: f64, h: f64, budget: &mut u32) -> bool {
    if *budget == 0 {
        return false;
    }
    *budget -= 1;
    if let (Some((x, ex)), Some((y, ey))) = (a.chord(n, t, h), b.chord(-n, t, h)) {
        if [t - h, t + h].into_iter().enumerate().all(|(i, u)| {
            let d = (b.point.at(u) - a.point.at(u)).dot(n);
            d >= x[i] + y[i] + ex + ey - f64::from(f32::EPSILON)
        }) {
            return true;
        }
    }
    if h <= 2f64.powi(-24) {
        return false;
    }
    let r = h * 0.5;
    clear(a, b, n, t - r, r, budget) && clear(a, b, n, t + r, r, budget)
}

pub(in super::super) fn swept(
    geo: &Geometry<'_>,
    p: &CcdPair,
    start: &State,
    end: &State,
    n: Vec3,
) -> bool {
    let Some(cars) = geo.rotating else {
        return false;
    };
    // The normalized fan bound cannot certify a material frame after a tear.
    if p.k.iter().any(|&(v, i)| cars[v].skin_binding(i).is_some()) {
        return false;
    }
    let Some(faces) = fans(geo, &p.k.into_iter().collect()) else {
        return false;
    };
    let drift = |key| {
        let x = at(start, key).as_dvec3();
        Drift {
            p: x,
            d: at(end, key).as_dvec3() - x,
        }
    };
    let vertices = p.k.map(|key @ (v, i)| Surface {
        point: drift(key),
        offset: f64::from(*cars[v].contact_offset.get(i as usize).unwrap_or(&0.)),
        faces: faces
            .get(&key)
            .into_iter()
            .flatten()
            .map(|f| f.map(drift))
            .collect(),
    });
    let n = n.as_dvec3();
    // Bound interval subdivision. Exhaustion declines the trial.
    let mut budget = 1024;
    for a in &vertices[..p.nn] {
        for b in &vertices[p.nn..] {
            let lower = (b.point.p - a.point.p).dot(n) + (b.point.d - a.point.d).dot(n).min(0.);
            if lower < f64::from(geo.gap) || !clear(a, b, n, 0.5, 0.5, &mut budget) {
                return false;
            }
        }
    }
    true
}

// A correction to the velocity changes the clearance at fraction t
// proportionally to t. Minimise clearance / t on a withdrawing arc.
// This supplies a trial impulse only. The independent whole-interval
// certificate rejects a missed extremum or a vanishing normal.
pub(super) fn interior(
    ctx: &Ctx,
    geo: &Geometry,
    fans: &Fans,
    r: &VRow,
    end: &State,
) -> Option<(f64, f64)> {
    let cars = geo.rotating?;
    let pos = |k, t| at(ctx.x0, k).as_dvec3().lerp(at(end, k).as_dvec3(), t);
    let evaluate = |t: f64| -> Option<f64> {
        let mut gap = 0.;
        for (&k @ (v, i), w) in r.k.iter().zip(r.w) {
            if w == 0. {
                continue;
            }
            let mut p = pos(k, t);
            let offset = f64::from(*cars[v].contact_offset.get(i as usize).unwrap_or(&0.));
            if let Some(binding) = cars[v].skin_binding(i) {
                p += binding.offset(|k| pos((v, k), t))?;
            } else if offset != 0. {
                let mut sum = DVec3::ZERO;
                for tri in fans.get(&k)? {
                    let [a, b, c] = tri.map(|id| pos(id, t));
                    sum += (b - a).cross(c - a).try_normalize()?;
                }
                p += offset * sum.try_normalize()?;
            }
            gap += f64::from(w) * r.n.as_dvec3().dot(p - pos(r.k[0], t));
        }
        Some(gap / t)
    };
    let (mut lo, mut hi) = (0., 1.);
    for _ in 0..20 {
        let step = (hi - lo) / 3.;
        if evaluate(lo + step)? < evaluate(hi - step)? {
            hi -= step;
        } else {
            lo += step;
        }
    }
    let t = (hi + lo) * 0.5;
    Some((evaluate(t)?, t))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn path(p: DVec3, d: DVec3) -> Drift {
        Drift { p, d }
    }

    // The cross product of Y and (-z,0,1) is (1,0,z).
    // The offset projects to 1/(8 sqrt(1+z²)) along X.
    fn fan(z: f64, dz: f64) -> Surface {
        Surface {
            point: path(DVec3::ZERO, DVec3::ZERO),
            offset: 0.125,
            faces: vec![[
                path(DVec3::ZERO, DVec3::ZERO),
                path(DVec3::Y, DVec3::ZERO),
                path(DVec3::Z - z * DVec3::X, -dz * DVec3::X),
            ]],
        }
    }

    fn probe(x: f64, dx: f64) -> Surface {
        Surface {
            point: path(x * DVec3::X, dx * DVec3::X),
            offset: 0.,
            faces: vec![],
        }
    }

    // Starts horizontally at the maximum possible projection of 1/8 m.
    // A probe resting there is clear. Closing at 1/20 m per step also
    // ends clear, but at t=1/10 the offset is 1/(8 sqrt(1.04)) > 0.120 m.
    #[test]
    fn tangent_release_and_midstep_intrusion() {
        let a = fan(0., 2.);
        for (dx, pass) in [(0., true), (0.05, true), (-0.05, false)] {
            let b = probe(0.125, dx);
            let mut budget = 1024;
            assert_eq!(clear(&a, &b, DVec3::X, 0.5, 0.5, &mut budget), pass);
            assert!(budget > 0, "exhaustion is inconclusive");
        }
    }

    #[test]
    fn grazing_arc_predicts_the_tangent_speed() {
        use crate::explicit_beams::{ExplicitBeams, ExplicitBeamsSettings};
        // Outward reach q(t) = 1/(8 sqrt(1+t²/4)). Strictly concave
        // on [0,1]. The tangent at t=5/6 is the fastest non-crossing
        // drift from its intercept. sqrt(1+(5/12)²) = 13/12.
        let t = 5. / 6.;
        let slope = -t / 32. * (12f64 / 13.).powi(3);
        let intercept = 12. / (8. * 13.) - t * slope;
        let x = [
            vec![Vec3::ZERO, Vec3::Y, Vec3::Z],
            vec![Vec3::X * intercept as f32],
        ];
        let mut car = ExplicitBeams::empty(ExplicitBeamsSettings::default());
        car.contact_offset = vec![0.125, 0., 0.];
        let cars = [car, ExplicitBeams::empty(ExplicitBeamsSettings::default())];
        let geo = Geometry {
            off: &[],
            gap: 0.,
            fresh_only: false,
            rotating: Some(&cars),
        };
        let fans = Fans::from([((0, 0), vec![[(0, 0), (0, 1), (0, 2)]])]);
        let ctx = Ctx {
            pairs: &[],
            x0: &x,
            im: &[],
            h: 1.,
            iters: 0,
            newton_e: 0.,
            pressure: false,
            precise: false,
            first_sphere: None,
        };
        let row = VRow {
            q: 0,
            k: [(0, 0), (0, 1), (0, 2), (1, 0)],
            n: Vec3::X,
            w: [-1., 0., 0., 1.],
            s0: 0.,
            b: 0.,
            l: 0.,
            imp: false,
        };
        for delta in [-0.001, 0., 0.001] {
            let mut end = x.clone();
            end[0][2].x = -0.5;
            end[1][0].x += (slope + delta) as f32;
            let (gap, time) = interior(&ctx, &geo, &fans, &row, &end).unwrap();
            assert!((time - t).abs() < 0.0004); // (2/3)^20 plus input rounding
            assert!((gap - delta).abs() < f64::from(f32::EPSILON));
        }
    }

    #[test]
    fn turning_clearance_needs_the_whole_drift() {
        // The point closes by 50 mm. The initial offset held fixed
        // would cross it. The moving surface stays clear.
        let (a, b) = (fan(0., 2.), probe(0.14, -0.05));
        let mut budget = 1024;
        assert!(clear(&a, &b, DVec3::X, 0.5, 0.5, &mut budget));
        assert!(!clear(&a, &b, DVec3::X, 0.5, 0.5, &mut 0));
        // Both ends clear by over 11 mm. Penetrates by 25 mm at t=1/2.
        let (a, b) = (fan(-1., 2.), probe(0.1, 0.));
        assert!(!clear(&a, &b, DVec3::X, 0.5, 0.5, &mut 256));
        // A vanishing face does not prove a clear path.
        let mut bad = fan(0., 0.);
        bad.faces[0][2].d = -2. * DVec3::Z;
        assert!(!clear(&bad, &probe(1., 0.), DVec3::X, 0.5, 0.5, &mut 256));
    }
}
