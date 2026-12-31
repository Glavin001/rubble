//! Continuous point-face and edge-edge side changes missed by conservative advancement.
//! Isolate roots of the oriented volume on its monotone intervals, then
//! check the finite features at the root, including after a missed first root.
use glam::{DVec3, Vec3};

pub(super) fn crossing(a: [Vec3; 4], b: [Vec3; 4]) -> Option<f32> {
    root(a, b, false)
}

pub(super) fn edges(a: [Vec3; 4], b: [Vec3; 4]) -> Option<f32> {
    root(a, b, true)
}

/// Whether segments 0..p and d..d+q touch. The distance is continuous, so it is zero at a true
/// crossing. The volume also changes sign where the segments align and only their normal flips.
/// Within rounding of parallel the interior solution is noise, but then an end lies as close.
fn meet(p: DVec3, q: DVec3, d: DVec3) -> bool {
    const TOUCH: f64 = 1e-6;
    let n = p.cross(q);
    let den = n.length_squared();
    let (s, t) = (d.cross(q).dot(n) / den, d.cross(p).dot(n) / den);
    let off = |x: DVec3, a: DVec3, u: DVec3| (x - a - u * ((x - a).dot(u) / u.length_squared()).clamp(0., 1.)).length();
    (d - s * p + t * q).length() < TOUCH
        || [off(DVec3::ZERO, d, q), off(p, d, q), off(d, DVec3::ZERO, p), off(d + q, DVec3::ZERO, p)].iter().any(|&x| x < TOUCH)
}

fn root(a: [Vec3; 4], b: [Vec3; 4], edges: bool) -> Option<f32> {
    let relative = |p: [Vec3; 4]| {
        let [a, b, c, d] = p.map(|v| v.as_dvec3());
        if edges {
            [b - a, d - c, c - a]
        } else {
            [b - a, c - a, d - a]
        }
    };
    let [u, v, w] = relative(a);
    let [r, s, t] = relative(b);
    let (du, dv, dw) = (r - u, s - v, t - w);
    let normal = u.cross(v);
    let turn = du.cross(v) + u.cross(dv);
    let bend = du.cross(dv);
    let c0 = normal.dot(w);
    let c1 = normal.dot(dw) + turn.dot(w);
    let c2 = turn.dot(dw) + bend.dot(w);
    let c3 = bend.dot(dw);
    // Bernstein control values (interior two scaled by three).
    let last = r.cross(s).dot(t);
    if [3. * c0 + c1, 3. * c0 + 2. * c1 + c2, last]
        .iter()
        .all(|&x| x * c0 > 0.)
    {
        return None;
    }
    let at = |x: f64| (u + x * du, v + x * dv, w + x * dw);
    let volume = |x| {
        let (p, q, d) = at(x);
        p.cross(q).dot(d)
    };
    let mut cuts = [1.; 3];
    // Roots of 3 c3 x² + 2 c2 x + c1 = 0. Use the product of
    // roots to recover the small root without cancellation.
    let disc = c2 * c2 - 3. * c3 * c1;
    if disc > 0. {
        let h = -c2 - disc.sqrt().copysign(c2);
        for (slot, x) in cuts.iter_mut().zip([h / (3. * c3), c1 / h]) {
            if x > 0. && x < 1. {
                *slot = x;
            }
        }
        cuts.sort_by(f64::total_cmp);
    }
    let mut left = 0.;
    for right in cuts {
        let sign = volume(left);
        if sign * volume(right) < 0. {
            let (mut lo, mut hi) = (left, right);
            for _ in 0..48 {
                let mid = 0.5 * (lo + hi);
                if volume(mid) * sign > 0. {
                    lo = mid;
                } else {
                    hi = mid;
                }
            }
            let (p, q, d) = at(hi);
            let n = p.cross(q);
            let den = n.length_squared();
            let inside = |a: DVec3, b: DVec3| a.cross(b).dot(n) >= 0.;
            // At coplanarity, d = s p - t q for edges, d = s p + t q
            // for the face. Check each segment parameter independently.
            let finite = if edges {
                let within = |v: DVec3| (0.0..=den).contains(&d.cross(v).dot(n));
                within(q) && within(p) && meet(p, q, d)
            } else {
                inside(d, q) && inside(p, d) && inside(p - d, q - d)
            };
            if den > 0. && finite {
                // Evaluate the normal on the incoming side, as for edges.
                return Some((left + 0.95 * (lo - left)) as f32);
            }
        }
        left = right;
    }
    None
}

#[cfg(test)]
mod tests {
    use super::super::{slide, CcdPair};
    use super::*;

    fn tilt(gap: f32, rise: f32, slope: f32) -> ([Vec3; 4], [Vec3; 4]) {
        let a = [
            Vec3::new(-1., -1., 0.),
            Vec3::new(1., -1., 0.),
            Vec3::Y,
            Vec3::Z * gap,
        ];
        let mut b = a.map(|p| p + Vec3::Z * (p.x * slope));
        b[3] += Vec3::new(0.375, 0., rise);
        (a, b)
    }

    fn face() -> CcdPair {
        CcdPair {
            k: [(0, 0), (0, 1), (0, 2), (0, 3)],
            nn: 3,
            xi: 0.001,
            covered: 0,
        }
    }

    #[test]
    fn initially_parting_slider_returns_through_rotating_face() {
        // At x=3t/8 the plane z=t*x/128 catches a slider at
        // z=(1+t)/2048 when 6t²=1+t, i.e. t=1/2.
        let (a, b) = tilt(1. / 2048., 1. / 2048., 1. / 128.);
        assert!(slide::detect(&face(), a, b, true, false).is_none());
        let t = crossing(a, b).unwrap();
        // Normal sample lies 95% of the way from the turning point (1/12) to the root.
        assert!((t - (1. / 12. + 0.95 * (0.5 - 1. / 12.))).abs() < f32::EPSILON);
        let mut reversed = a;
        reversed.swap(1, 2);
        let mut end = b;
        end.swap(1, 2);
        assert_eq!(crossing(reversed, end), Some(t));
        assert!(CcdPair::new_closing(
            &[],
            &[face()],
            &[a.to_vec()],
            &[b.to_vec()],
            true
        ));
    }

    #[test]
    fn same_side_endpoints_do_not_rule_out_two_crossings() {
        // Relative height 3(t-1/4)(t-3/4)/1024, with both
        // intersections inside the triangle. Only the first is needed.
        let (mut a, mut b) = tilt(9. / 16384., -3. / 1024., -1. / 128.);
        assert!((crossing(a, b).unwrap() - 0.95 * 0.25).abs() < f32::EPSILON);
        a[3].y = 2.;
        b[3].y = 2.;
        assert_eq!(crossing(a, b), None, "outside finite face");
        let (a, b) = tilt(3. / 4096., -3. / 1024., -1. / 128.);
        assert_eq!(crossing(a, b), None, "tangent, no side change");
    }

    #[test]
    fn probe_crossing_before_leaving_the_face_still_counts() {
        // The triangle occupies |x| <= 1/2 on y=0. At t=1/2
        // the point hits at x=7/16 and then leaves the footprint.
        let (a, mut b) = tilt(1. / 2048., -2. / 2048., 0.);
        b[3].x = 7. / 8.;
        assert_eq!(crossing(a, b), Some(0.475));
        // Same normal motion, but already beyond the rim at t=1/2.
        b[3].x = 9. / 8.;
        assert_eq!(crossing(a, b), None);
    }

    #[test]
    fn wider_listing_requires_a_new_closing_constraint() {
        let (a, b) = tilt(1. / 2048., 1. / 2048., 1. / 128.);
        let mut start = a.to_vec();
        let mut end = b.to_vec();
        start.push(Vec3::Z);
        end.push(2. * Vec3::Z);
        let separating = CcdPair {
            k: [(0, 0), (0, 1), (0, 2), (0, 4)],
            ..face()
        };
        let start = [start];
        let end = [end];
        assert!(!CcdPair::new_closing(
            &[face()],
            &[face(), separating],
            &start,
            &end,
            true
        ));
        let changed = CcdPair {
            xi: 0.002,
            ..face()
        };
        assert!(CcdPair::new_closing(
            &[face()],
            &[changed],
            &start,
            &end,
            true
        ));
    }
}

#[cfg(test)]
#[test]
fn parallel_edges_can_load_both_ends_without_freezing_slide() {
    use super::{resolve, CcdPair, CcdStats};
    use crate::explicit_contact::ccd_vel::Warm;

    // Two equal pairs of 1 kg end masses at contact. Equal and opposite
    // normal velocities cancel independently at each end. Both edges
    // translate freely along X. Replacing a row by its opposite end
    // alternately releases one end instead of supporting both.
    for rounds in [1, 8] {
        for reverse in [false, true] {
            let h = 0.0005;
            let mut pair = CcdPair {
                k: [(0, 0), (0, 1), (1, 0), (1, 1)],
                nn: 2,
                xi: 0.0005,
                covered: 0,
            };
            if reverse {
                pair.k.reverse();
            }
            let a = [
                vec![-Vec3::X, Vec3::X],
                vec![-Vec3::X + pair.xi * Vec3::Z, Vec3::X + pair.xi * Vec3::Z],
            ];
            let incoming = [1., -1.].map(|sign| {
                vec![
                    Vec3::X + sign * 0.25 * Vec3::Z,
                    Vec3::X + sign * 0.375 * Vec3::Z,
                ]
            });
            let mut b = a.clone();
            for i in 0..2 {
                for j in 0..2 {
                    b[i][j] += h * incoming[i][j];
                }
            }
            let mass = [vec![1.; 2], vec![1.; 2]];
            let mut v = incoming.clone();
            let mut warm = Warm {
                vf: v.to_vec(),
                ..Default::default()
            };
            let mut st = CcdStats::default();
            resolve(
                &[pair],
                &a,
                &mut b,
                &mut v,
                &mass,
                &mass,
                h,
                rounds,
                0,
                None,
                &mut st,
                &incoming,
                0.,
                Some(&mut warm),
                None,
                None,
                None,
            );
            assert_eq!((st.rigid_projections, st.unresolved, st.zones), (0, 0, 0));
            // Two independent normal impacts remove 1/4² + 3/8² J.
            assert!((st.work_rows + 0.203125).abs() < 1e-6);
            for u in v.iter().flatten() {
                assert!(u.distance(Vec3::X) < 1e-6, "{v:?}");
            }
        }
    }
}

#[cfg(test)]
#[test]
fn rotating_edges_cross_twice_between_clear_endpoints() {
    // Edge A tilts about Y, z = -t*x/128. Edge B stays parallel to Y
    // at x = 3t/8, z = 9/16384 - 3t/1024. Relative height is
    // 3(t-1/4)(t-3/4)/1024. Reversing the winding cannot change either root.
    let path = |lo: f32, hi: f32, lift: f32| {
        let frame = |t: f32| {
            let a = |x| Vec3::new(x, 0., -x * t / 128.);
            let c = Vec3::new(3. * t / 8., 0., 9. / 16384. - 3. * t / 1024. + lift);
            [a(lo), a(hi), c - Vec3::Y, c + Vec3::Y]
        };
        (frame(0.), frame(1.))
    };
    for (lo, hi, at) in [(-1., 1., 0.95 * 0.25), (0.125, 1., 0.5 + 0.95 * 0.25)] {
        let (a, b) = path(lo, hi, 0.);
        for order in [[0, 1, 2, 3], [1, 0, 2, 3], [0, 1, 3, 2], [2, 3, 0, 1]] {
            let t = edges(order.map(|i| a[i]), order.map(|i| b[i])).unwrap();
            assert!((t - at).abs() < f32::EPSILON);
        }
    }
    // Both roots on the infinite lines, neither on the segments.
    let (a, b) = path(0.5, 1., 0.);
    assert_eq!(edges(a, b), None);
    // At the minimum the two lines touch without exchanging sides.
    let (a, b) = path(-1., 1., 3. / 16384.);
    assert_eq!(edges(a, b), None);
}

#[cfg(test)]
#[test]
fn skew_edge_balanced_impact() {
    use super::{resolve, CcdPair, CcdStats};
    use crate::explicit_contact::ccd_vel::Warm;

    // Free drift makes a flat 0.4 mm gap. Only the midpoints coincide
    // in XY at that time. With 1 kg per endpoint, moving each edge by
    // 0.05 mm away from the other takes +/-0.1 m/s per endpoint.
    // Fitting only the last closest point alternates between two loads.
    let h = 0.0005;
    let pair = CcdPair {
        k: [(0, 0), (0, 1), (1, 0), (1, 1)],
        nn: 2,
        xi: 0.0005,
        covered: 0,
    };
    let a = [
        vec![-0.1 * Vec3::X, 0.1 * Vec3::X],
        vec![Vec3::new(-0.1, -0.0002, 0.00055), Vec3::new(0.1, 0.0002, 0.00065)],
    ];
    let incoming = [vec![Vec3::ZERO; 2], vec![-0.3 * Vec3::Z, -0.5 * Vec3::Z]];
    let mut b = a.clone();
    for i in 0..2 {
        for j in 0..2 {
            b[i][j] += incoming[i][j] * h;
        }
    }
    let mass = [vec![1.; 2], vec![1.; 2]];
    let mut v = incoming.clone();
    let mut warm = Warm { vf: v.to_vec(), ..Default::default() };
    let mut st = CcdStats::default();
    resolve(
        &[pair], &a, &mut b, &mut v, &mass, &mass, h, 8, 0, None, &mut st,
        &incoming, 0., Some(&mut warm), None, None, None,
    );
    assert_eq!((st.rigid_projections, st.unresolved, st.zones), (0, 0, 0));
    // Independent separating axis. Bounding all four z differences bounds
    // every convex combination, even if the closest-point routine is wrong.
    // Split the 2% clearance allowance equally across the two equal masses.
    let gap_tol = 0.02 * 0.0005;
    for p in &b[0] {
        for q in &b[1] {
            assert!((q.z - p.z - 0.0005).abs() <= gap_tol);
        }
    }
    let mut momentum = Vec3::ZERO;
    let mut work = 0.;
    for (i, dv) in [-0.1, 0.1].into_iter().enumerate() {
        for j in 0..2 {
            let delta = v[i][j] - incoming[i][j];
            assert!(delta.distance(dv * Vec3::Z) <= gap_tol / (2. * h));
            momentum += delta;
            work += 0.5 * (v[i][j].length_squared() - incoming[i][j].length_squared());
        }
    }
    assert!(momentum.length() < 4. * f32::EPSILON);
    assert!(work < 0. && (st.work_rows - f64::from(work)).abs() < 4. * f64::from(f32::EPSILON));
}

/// Two mirrored bumper edges, `GAP` apart, that tilt through exactly parallel: their normal flips
/// there, and so does the signed volume, without the edges meeting. Reduced from two Kits head on
/// at 100 km/h, where strict contact could not remove such a crossing 122 mm away and stopped.
#[cfg(test)]
#[test]
fn mirrored_edges_do_not_meet_when_they_align() {
    const GAP: f32 = 0.122;
    const TILT: f32 = 0.0001;
    let at = |tilt: f32, gap: f32| {
        [Vec3::new(-0.4, 0., 0.), Vec3::new(0.4, tilt, 0.), Vec3::new(0.4, 0., gap), Vec3::new(-0.4, tilt, gap)]
    };
    for end in [TILT, 0.3 * TILT, 0.] {
        assert_eq!(edges(at(TILT, GAP), at(-end, GAP)), None, "tilt to -{end}");
    }
    // The control: the same edges, crossed over at mid step, before or after they align.
    for (a, b) in [(TILT, -0.5 * TILT), (TILT, -2. * TILT), (TILT, TILT), (0.1, 0.1)] {
        let t = edges(at(a, GAP), at(b, -GAP)).expect("they meet halfway");
        assert!((0.45..=0.5001).contains(&t), "met at {t}");
    }
}

/// A press's plate and the corner of a bumper cover, as they stood in the step that let it through:
/// 0.05 mm apart, closing at 0.2 m/s, ending 0.05 mm past. Closer than the gap contact keeps, the
/// advance sees them neither apart nor closing by more than rounding. Velocity contact must still
/// see the side change.
#[test]
fn a_node_lying_on_a_large_plate_does_not_slip_through() {
    use super::{resolve, CcdPair, CcdStats};
    use crate::explicit_contact::ccd_vel::Warm;
    let plate = [
        Vec3::new(0.2838216, -6.0017138, -7.9809995),
        Vec3::new(0.2836547, -6.0017138, 8.0374),
        Vec3::new(0.28381422, 7.6339865, 8.0374),
    ];
    let node = Vec3::new(0.28374115, 0.24387206, 1.5324045);
    let h = 0.0005;
    let x0 = [vec![node], plate.to_vec()];
    let vel = [
        vec![Vec3::new(-1.79, -5.68, -4.15)],
        vec![Vec3::new(-2., 0., 0.); 3],
    ];
    let end: Vec<Vec<Vec3>> = (0..2)
        .map(|b| (0..x0[b].len()).map(|i| x0[b][i] + vel[b][i] * h).collect())
        .collect();
    let k = [(1, 0), (1, 1), (1, 2), (0, 0)];
    let at = |x: &[Vec<Vec3>]| k.map(|(b, i): (usize, u32)| x[b][i as usize]);
    assert!(
        crossing(at(&x0), at(&end)).is_some(),
        "the free motion crosses"
    );
    let (mut end, mut v, mut st) = (end, vel.clone(), CcdStats::default());
    let mut warm = Warm {
        vf: vel.to_vec(),
        ..Default::default()
    };
    let m = [vec![0.1], vec![1e5; 3]];
    let inverse = m.each_ref().map(|m| m.iter().map(|m| 1. / m).collect());
    let pairs = [CcdPair {
        covered: 0,
        k,
        nn: 3,
        xi: 0.0005,
    }];
    resolve(
        &pairs,
        &x0,
        &mut end,
        &mut v,
        &m,
        &inverse,
        h,
        8,
        0,
        Some(16),
        &mut st,
        &vel,
        0.,
        Some(&mut warm),
        None,
        None,
        None,
    );
    assert_eq!((crossing(at(&x0), at(&end)), st.unresolved), (None, 0));
}
