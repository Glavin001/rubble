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
    // Bound the outward projection of a vertex offset on [t-h,t+h].
    // A face cross product is quadratic. If a vector stays within r of
    // v, the derivative of normalization is bounded by 1/(|v|-r) on
    // the ball. Apply this once per face and once to the sum of normals.
    fn reach(&self, axis: DVec3, t: f64, h: f64) -> Option<f64> {
        if self.offset == 0. {
            return Some(0.);
        }
        let mut sum = DVec3::ZERO;
        let mut radius = 0.;
        for [a, b, c] in &self.faces {
            let (u, v) = (b.at(t) - a.at(t), c.at(t) - a.at(t));
            let (du, dv) = (b.d - a.d, c.d - a.d);
            let n = u.cross(v);
            let r = h * ((du.cross(v) + u.cross(dv)).length() + h * du.cross(dv).length());
            if !(n.length() > r) {
                return None;
            }
            sum += n.try_normalize()?;
            radius += r / (n.length() - r);
        }
        if !(sum.length() > radius) {
            return None;
        }
        let projection = self.offset * axis.dot(sum.try_normalize()?);
        let error = self.offset.abs() * axis.length() * radius / (sum.length() - radius);
        Some((projection + error).max(0.))
    }
}

fn clear(a: &Surface, b: &Surface, n: DVec3, t: f64, h: f64, budget: &mut u32) -> bool {
    if *budget == 0 {
        return false;
    }
    *budget -= 1;
    let lower = (b.point.at(t) - a.point.at(t)).dot(n) - h * (b.point.d - a.point.d).dot(n).abs();
    if let (Some(x), Some(y)) = (a.reach(n, t, h), b.reach(-n, t, h)) {
        // Same metre roundoff allowance as supported().
        if lower >= x + y - f64::from(f32::EPSILON) {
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
