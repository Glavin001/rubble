//! Two crossed, freely moving 2 kg rods. At +3 m/s relative speed
//! they moved from 0.25 to 1.75 mm in a step. An internal spring kick
//! reverses the speed. At -5 m/s, the reduced mass is 1 kg, so 2 N s
//! brings them to -3 m/s and back to the same clearance. The centred
//! work is zero. Stopping at the search gap would create 0.625 J.
use super::*;
use crate::explicit_contact::ccd::{resolve, CcdPair, CcdStats};

fn edges() -> CcdPair {
    CcdPair {
        k: [(0, 0), (0, 1), (1, 0), (1, 1)],
        nn: 2,
        xi: 0.0005,
        covered: 0,
    }
}

fn start() -> [Vec<Vec3>; 2] {
    let z = Vec3::Z * 0.000875;
    [
        vec![-Vec3::X - z, Vec3::X - z],
        vec![-Vec3::Y + z, Vec3::Y + z],
    ]
}

#[test]
fn free_edge_reversal_has_zero_centred_work() {
    let x = start();
    let h = 0.0005;
    let masses = [vec![1.; 2], vec![1.; 2]];
    let speed = |v: f32| [vec![Vec3::Z * (-0.5 * v); 2], vec![Vec3::Z * (0.5 * v); 2]];
    for swap in [false, true] {
        let mut pair = edges();
        if swap {
            pair.k.rotate_left(2);
        }
        for free in [-5., -3., -2.] {
            let mut v = speed(free);
            let mut end = x.clone();
            for b in 0..2 {
                for i in 0..2 {
                    end[b][i] += h * v[b][i];
                }
            }
            let mut warm = Warm {
                surface_impacts: true,
                surface_gap: Some(pair.xi),
                vf: v.to_vec(),
                ..Default::default()
            };
            let mut st = CcdStats::default();
            resolve(
                std::slice::from_ref(&pair),
                &x,
                &mut end,
                &mut v,
                &masses,
                &masses,
                h,
                8,
                0,
                Some(16),
                &mut st,
                &speed(3.),
                0.,
                Some(&mut warm),
                None,
                None,
                None,
            );
            let expected = speed(free.max(-3.));
            for b in 0..2 {
                for i in 0..2 {
                    assert!(v[b][i].distance(expected[b][i]) < 1e-6, "{v:?}");
                    assert!(end[b][i].distance(x[b][i] + h * expected[b][i]) < 1e-9);
                }
            }
            assert_eq!((st.zones, st.unresolved), (0, 0));
            assert!(st.work_rows.abs() < 2e-6);
            assert!(st.dp < 1e-6 && st.dl < 1e-6);
        }
    }
}

#[test]
fn returning_edges_require_clear_corners_and_no_physical_radius() {
    let x = start();
    let pairs = [edges()];
    let masses = [vec![1.; 2], vec![1.; 2]];
    let mut ctx = Ctx {
        pairs: &pairs,
        x0: &x,
        im: &masses,
        h: 0.0005,
        iters: 32,
        newton_e: 0.,
        pressure: false,
        precise: false,
        first_sphere: None,
    };
    let mut warm = Warm {
        surface_gap: Some(pairs[0].xi),
        ..Default::default()
    };
    let pre = [vec![Vec3::ZERO; 2], vec![3. * Vec3::Z; 2]];
    let mut r = VRow {
        q: 0,
        k: pairs[0].k,
        n: Vec3::Z,
        w: [-0.5, -0.5, 0.5, 0.5],
        s0: 0.00175,
        b: 2.5,
        l: 0.,
        imp: false,
    };
    assert!(ctx.return_bound(&mut r, &pre, &warm));
    let a = r.k.map(|(b, i)| x[b][i as usize]);
    let mut b = a;
    for v in &mut b[2..] {
        v.z -= 0.0015;
    }
    assert!(ctx.sweep_passes(&r, a, b, 0.00025, &warm));
    // The midpoints keep their signed separation, but one endpoint
    // passes through the opposite rod with the rods now parallel.
    b[2] = b[0] - Vec3::Z * 0.00025;
    b[3] = b[1] + Vec3::Z * 0.00075;
    assert!(!ctx.sweep_passes(&r, a, b, 0.00025, &warm));
    ctx.first_sphere = Some(1);
    assert!(!ctx.return_bound(&mut r, &pre, &warm));
    ctx.first_sphere = None;
    warm.surface_gap = None;
    assert!(!ctx.return_bound(&mut r, &pre, &warm));
}

// Each rod has two 1 kg nodes. Their reduced mass is 1 kg. A stale
// reaction twice the required impulse used to launch the rods apart
// even though the solver's absolute impulse-work test was satisfied.
#[test]
fn old_pressure_does_not_launch_free_edges() {
    let pairs = [edges()];
    let mass = [vec![1.; 2], vec![1.; 2]];
    let ctx = Ctx {
        pairs: &pairs,
        x0: &[],
        im: &mass,
        h: 0.0005,
        iters: 32,
        newton_e: 0.,
        pressure: false,
        precise: false,
        first_sphere: None,
    };
    let j = 1. / 1024.;
    for old in [0., j, 2. * j] {
        for direction in [-1., 0., 1.] {
            let mut r = VRow {
                q: 0,
                k: pairs[0].k,
                n: Vec3::Z,
                w: [-0.5, -0.5, 0.5, 0.5],
                s0: pairs[0].xi,
                b: 0.,
                l: old,
                imp: false,
            };
            let speeds = |s: f32| {
                [
                    vec![Vec3::X + Vec3::Z * s; 2],
                    vec![Vec3::Y - Vec3::Z * s; 2],
                ]
            };
            let base = speeds(direction * j * 0.5);
            let mut v = base.clone();
            assert!(ctx.solve(
                std::slice::from_mut(&mut r),
                &base,
                &mut v,
                &mut CcdStats::default()
            ));
            assert_eq!(v, speeds(direction.min(0.) * j * 0.5));
            assert_eq!(r.l, direction.max(0.) * j);
        }
    }
}

/// A 1 kg point 0.4998 mm over a face ends 4 mm under it. Refitted at the end, its row points down
/// and counts the point as 4 mm clear. Only the path says it went through. Two Kit fronts met like
/// this in one of eight 100 km/h starts. The control goes down past the rim, where there is no face.
#[test]
fn a_row_turned_round_by_a_crossing_does_not_pass_it() {
    let pair = CcdPair { covered: 0, k: [(0, 0), (0, 1), (0, 2), (1, 0)], nn: 3, xi: 0.0005 };
    let masses = [vec![1.; 3], vec![1.]];
    for (x, through) in [(0., true), (0.5, false)] {
        let (gap, under) = (0.0004998, 0.004);
        let face = [Vec3::new(-0.1, -0.1, 0.), Vec3::new(0.1, -0.1, 0.), Vec3::new(0., 0.2, 0.)];
        let (a, b) = ([face[0], face[1], face[2], Vec3::new(x, 0., gap)], [face[0], face[1], face[2], Vec3::new(x, 0., -under)]);
        let start = [face.to_vec(), vec![a[3]]];
        let ctx = Ctx {
            pairs: std::slice::from_ref(&pair),
            x0: &start,
            im: &masses,
            h: 0.0005,
            iters: 32,
            newton_e: 0.,
            pressure: false,
            precise: false,
            first_sphere: None,
        };
        let row = VRow { q: 0, k: pair.k, n: -Vec3::Z, w: [-0.25, -0.25, -0.5, 1.], s0: -gap, b: 0., l: 0., imp: false };
        assert_eq!(pair.crossing(a, b).is_some(), through);
        assert_eq!(ctx.sweep_passes(&row, a, b, under, &Warm::default()), !through, "{x} m along");
    }
}
