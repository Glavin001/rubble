//! Features that part while still inside their clearance, then get pulled
//! back by a force kick. Reduced from step 66 of the generated sedan
//! opening: +1.64 m/s before the kick, -23.7 m/s after it, 52.16 mm of
//! a 59.09 mm clearance. An impulse J at the kick does centred work
//! J (u + v) / 2. Holding the start gap (v = 0) does J u / 2 > 0. The
//! features came from u h closer one step earlier. Returning exactly
//! there gives v = -u and zero work. They may never go closer.
use super::*;
use crate::explicit_contact::ccd::{resolve, CcdPair, CcdStats};

const H: f32 = 0.0005;

struct Out {
    speed: f32,
    gap: f32,
    work: f64,
}

/// Closest features of `pair` at `gap` along Z with relative normal speed
/// `pre` before the kick and `free` after it. Every node has 1 kg.
/// A common transverse velocity must survive unchanged.
fn run(nn: usize, one_body: bool, xi: f32, gap: f32, pre: f32, free: f32, strict: bool) -> Out {
    let local = if nn == 2 {
        [-Vec3::X, Vec3::X, -Vec3::Y, Vec3::Y]
    } else {
        // The point is over the centroid.
        [
            Vec3::new(-1., -1., 0.),
            Vec3::new(1., -1., 0.),
            2. * Vec3::Y,
            Vec3::ZERO,
        ]
    };
    let lift = |j: usize, z: f32| Vec3::Z * if j < nn { 0. } else { z };
    let body = |j: usize| usize::from(j >= nn && !one_body);
    let index = |j: usize| if one_body || j < nn { j } else { j - nn };
    let pack = |f: &dyn Fn(usize) -> Vec3| {
        let mut out = vec![Vec::new(); if one_body { 1 } else { 2 }];
        for j in 0..4 {
            out[body(j)].push(f(j));
        }
        out
    };
    let x = pack(&|j| local[j] + lift(j, gap));
    let slide = Vec3::new(3., -2., 0.);
    let speed = |v: f32| pack(&|j| slide + lift(j, v));
    let mut vel = speed(free);
    let mut end = x.clone();
    for (e, v) in end.iter_mut().flatten().zip(vel.iter().flatten()) {
        *e += H * *v;
    }
    let mass: Vec<_> = x.iter().map(|b| vec![1.; b.len()]).collect();
    let pair = CcdPair {
        k: [0, 1, 2, 3].map(|j| (body(j), index(j) as u32)),
        nn,
        xi,
        covered: 0,
    };
    let mut warm = Warm {
        vf: vel.clone(),
        measure_rows: true,
        ..Default::default()
    };
    let mut st = CcdStats::default();
    resolve(
        &[pair],
        &x,
        &mut end,
        &mut vel,
        &mass,
        &mass,
        H,
        8,
        0,
        (!strict).then_some(16),
        &mut st,
        &speed(pre),
        0.,
        Some(&mut warm),
        None,
        None,
        None,
    );
    assert_eq!((st.rigid_projections, st.unresolved), (0, 0));
    assert!(st.dp < 1e-5 && st.dl < 1e-5, "momentum {} {}", st.dp, st.dl);
    let w = if nn == 2 {
        [-0.5, -0.5, 0.5, 0.5]
    } else {
        [-1. / 3., -1. / 3., -1. / 3., 1.]
    };
    let at = |s: &[Vec<Vec3>], j: usize| s[body(j)][index(j)];
    for j in 0..4 {
        // Closest points of unit-sized features round to about 2e-7 m.
        // Over the gap that tilts the fitted normal.
        let tilt = 1e-5 + 2e-7 / gap * free.abs();
        assert!(
            (at(&vel, j) - slide).truncate().length() < tilt,
            "transverse motion changed"
        );
    }
    let normal = |s: &[Vec<Vec3>]| (0..4).map(|j| w[j] * at(s, j).z).sum::<f32>();
    Out {
        speed: normal(&vel),
        gap: normal(&end),
        work: st.work_rows,
    }
}

#[test]
fn returning_inside_clearance_does_no_work() {
    let (xi, gap, u) = (0.05909, 0.05216, 1.64);
    for nn in [2, 3] {
        for one_body in [false, true] {
            let got = run(nn, one_body, xi, gap, u, -23.7, true);
            assert!(
                (got.speed + u).abs() < 1e-4,
                "{nn} {one_body} speed {}",
                got.speed
            );
            assert!(
                (got.gap - (gap - u * H)).abs() < 1e-6,
                "{nn} {one_body} gap {}",
                got.gap
            );
            assert!(got.work.abs() < 2e-3, "{nn} {one_body} work {} J", got.work);
            // The next step starts from there, now closing at u. No further
            // return is available. The inelastic hit removes mu u^2 / 2.
            let next = run(nn, one_body, xi, got.gap, got.speed, -23.7, true);
            assert!(next.speed.abs() < 1e-4 && (next.gap - got.gap).abs() < 1e-6);
            assert!(next.work < -1., "{nn} {one_body} work {} J", next.work);
        }
    }
}

#[test]
fn return_is_no_deeper_than_the_free_motion_or_the_previous_gap() {
    let (xi, gap) = (0.05909, 0.05216);
    for nn in [2, 3] {
        // A weak pull (slower than -u) is free flight, no impulse at all.
        let got = run(nn, false, xi, gap, 1.64, -1., true);
        assert!((got.speed + 1.).abs() < 1e-5 && got.work == 0.);
        // Approaching or resting before the kick. Nothing to return to.
        for pre in [0., -1.64] {
            let got = run(nn, false, xi, gap, pre, -23.7, true);
            assert!(
                got.speed.abs() < 1e-4 && got.work <= 2e-5,
                "{nn} {pre}: speed {} work {}",
                got.speed,
                got.work
            );
        }
        // Outside the clearance a step ago. The ordinary gap law binds at
        // (gap - xi) / h = 4 m/s and removes energy at u = 2 m/s.
        let got = run(nn, false, xi, xi + 0.002, 2., -23.7, true);
        assert!((got.speed + 4.).abs() < 1e-3 && got.work < 0.);
        // A speed the previous gap could not have produced without
        // crossing is not a previous position.
        let got = run(nn, false, xi, 0.001, 4., -23.7, true);
        assert!(got.gap >= 0.00099 && got.speed.abs() < 0.02);
    }
}
