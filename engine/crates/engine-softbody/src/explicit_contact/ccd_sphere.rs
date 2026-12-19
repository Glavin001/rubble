//! For an isolated sphere hitting the interior of a translating face,
//! the signed distance is affine until impact. Additive CCD's conservative
//! time is fine for discovery but precedes the true point of application.
use super::{CcdPair, Vec3};

pub(super) fn interior(
    pair: &CcdPair,
    start: [Vec3; 4],
    end: [Vec3; 4],
) -> Option<(f32, [f32; 4], Vec3)> {
    if pair.nn != 3 {
        return None;
    }
    let p = start.map(|x| x.as_dvec3());
    let delta: [_; 4] = std::array::from_fn(|i| end[i].as_dvec3() - p[i]);
    if delta[0] != delta[1] || delta[1] != delta[2] {
        return None;
    }
    let (e, f, r) = (p[1] - p[0], p[2] - p[0], p[3] - p[0]);
    let area = e.cross(f);
    let n = area.try_normalize()?;
    let n = n * n.dot(r).signum();
    let gap = n.dot(r) - f64::from(pair.xi);
    let travel = delta[3] - delta[0];
    let closing = -n.dot(travel);
    if !(gap > 0. && gap <= closing) {
        return None;
    }
    let t = gap / closing;
    let hit = r + travel * t;
    let u = hit.cross(f).dot(area) / area.length_squared();
    let v = e.cross(hit).dot(area) / area.length_squared();
    let w = 1. - u - v;
    if !(u > 0. && v > 0. && w > 0.) {
        return None;
    }
    Some((
        t as f32,
        [-(w as f32), -(u as f32), -(v as f32), 1.],
        n.as_vec3(),
    ))
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn translating_face_requires_an_interior_crossing() {
        let pair = CcdPair {
            covered: 0,
            k: [(0, 0), (0, 1), (0, 2), (1, 0)],
            nn: 3,
            xi: 0.25,
        };
        // A common translation cancels. Centre falls by one metre
        // relative to the face, from 0.75 m to -0.25 m.
        for side in [-1., 1.] {
            let a = [
                Vec3::ZERO,
                Vec3::X,
                Vec3::Y,
                Vec3::new(0.125, 0.25, side * 0.75),
            ];
            let mut b = a.map(|p| p + Vec3::new(-1., 1., 0.25));
            b[3] += Vec3::new(0.25, 0., -side);
            let (t, w, n) = interior(&pair, a, b).unwrap();
            assert_eq!(t, 0.5);
            assert_eq!(w, [-0.5, -0.25, -0.25, 1.]);
            assert_eq!(n, side * Vec3::Z);
            // Fall short, hit outside the face, or rotate the carrier.
            // In all three cases retain the general CCD path.
            for (i, d) in [
                (3, side * 0.625 * Vec3::Z),
                (3, 2. * Vec3::X),
                (0, 0.125 * Vec3::Z),
            ] {
                let mut other = b;
                other[i] += d;
                assert!(interior(&pair, a, other).is_none());
            }
        }
    }
}
