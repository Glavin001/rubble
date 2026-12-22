use super::*;
use crate::explicit_contact::ccd::{CcdPair, CcdStats};

#[test]
fn sustained_shared_face_load_preserves_slide_and_fixed_fraction() {
    // N independent sliders of unit mass pressing on a common face. One
    // fixed vertex accepts 1/4 of the reaction, the others have unit mass.
    // With a common approach speed U, symmetry gives impulse J per slider
    // and common end speed U-J=N J (1/4²+1/2²). The tangents are unconstrained.
    for n in [1usize, 8, 12, 32] {
        let pairs: Vec<_> = (0..n)
            .map(|i| CcdPair {
                k: [(0, 0), (0, 1), (0, 2), (1, i as u32)],
                nn: 3,
                xi: 0.0005,
                covered: 0,
            })
            .collect();
        let rows: Vec<_> = pairs
            .iter()
            .enumerate()
            .map(|(q, p)| VRow {
                q,
                k: p.k,
                w: [-0.25, -0.25, -0.5, 1.],
                n: Vec3::Z,
                b: 0.,
                l: 0.,
                s0: p.xi,
                imp: false,
            })
            .collect();
        let ctx = Ctx {
            pairs: &pairs,
            x0: &[],
            im: &[vec![0., 1., 1.], vec![1.; n]],
            h: 0.0005,
            iters: 32,
            newton_e: 0.,
            pressure: false,
            precise: false,
            first_sphere: None,
        };
        let u = 5.;
        let initial = vec![vec![Vec3::ZERO; 3], vec![Vec3::new(3., 0., -u); n]];
        let mut v = initial.clone();
        let mut l = vec![0.; n];
        let mut stats = CcdStats::default();
        assert!(ctx.solve_stalled(&rows, &mut l, &v, &mut stats, Scope::Mixed));
        assert_eq!(stats.exact_rows, n as u64);
        ctx.velocities(&rows, &l, 1., &initial, &mut v);
        let j = u / (1. + n as f32 * 5. / 16.);
        let total = j * n as f32;
        assert!(ctx.settled(&rows, &l, &v));
        assert!(l.iter().all(|x| (x - j).abs() < 1e-6));
        assert!(v[1]
            .iter()
            .all(|x| x.distance(Vec3::new(3., 0., j - u)) < 1e-6));
        assert_eq!(v[0][0], Vec3::ZERO);
        assert!((v[0][1].z + total / 4.).abs() < 1e-5);
        assert!((v[0][2].z + total / 2.).abs() < 1e-5);
        let ke = |a: &[Vec<Vec3>]| {
            0.5 * a
                .iter()
                .flatten()
                .map(|v| v.as_dvec3().length_squared())
                .sum::<f64>()
        };
        let loss = ke(&initial) - ke(&v);
        assert!((loss - 0.5 * f64::from(total * u)).abs() < 1e-4);
    }
}

#[test]
fn nearer_constraint_wins_in_both_orders() {
    // Two witnesses share the same moving degrees of freedom and normal.
    // The looser one allows 1 m/s of closure; the pressed one allows none.
    // Dropping the second dependent row regardless of gap is wrong when it
    // is the tighter one. Begin with both multipliers positive as in APGD.
    for tight in [0, 1] {
        let pairs = [0u32, 3].map(|i| CcdPair {
            k: [(0, i), (0, 1), (0, 2), (1, 0)],
            nn: 3,
            xi: 0.0005,
            covered: 0,
        });
        let rows = [0, 1].map(|q| {
            let b = if q == tight { 0. } else { 1. };
            VRow {
                q,
                k: pairs[q].k,
                w: [-0.25, -0.25, -0.5, 1.],
                n: Vec3::Z,
                b,
                l: 1.,
                s0: 0.0005 * (1. + b),
                imp: false,
            }
        });
        let ctx = Ctx {
            pairs: &pairs,
            x0: &[],
            im: &[vec![0., 1., 1., 0.], vec![1.]],
            h: 0.0005,
            iters: 32,
            newton_e: 0.,
            pressure: false,
            precise: false,
            first_sphere: None,
        };
        let base = vec![vec![Vec3::ZERO; 4], vec![Vec3::new(3., 0., -5.)]];
        let mut v = base.clone();
        let mut l = [1., 1.];
        ctx.velocities(&rows, &l, 1., &base, &mut v);
        let mut stats = CcdStats::default();
        assert!(ctx.solve_stalled(&rows, &mut l, &v, &mut stats, Scope::MixedPivot));
        assert!((l[tight] - 5. / (1. + 5. / 16.)).abs() < 1e-6);
        assert_eq!(l[1 - tight], 0.);
        ctx.velocities(&rows, &l, 1., &base, &mut v);
        assert!(ctx.settled(&rows, &l, &v));
        assert_eq!(v[1][0].x, 3.);
    }
}

#[test]
fn dependent_pivot_checks_objective_change_and_nonnegative_impulses() {
    // An exact average of two independent constraints. Its extra impulse
    // transfers half from each, stopping when the smaller one empties.
    let a = [1., 0., 0.5, 0., 1., 0.5, 0.5, 0.5, 0.5];
    let mut l = [1., 3., 0.];
    assert_eq!(
        pivot::exchange(&a, &[0, 1, 2], 2, &[0., 0., -1.], &mut l, 1e-12),
        Some(0)
    );
    assert_eq!(l, [0., 2., 2.]);
    let mut near = a;
    near[8] += 1e-7;
    let mut l = [1., 3., 0.];
    // This nearly dependent direction starts downhill but would increase
    // the objective by the time a multiplier reaches zero.
    assert_eq!(
        pivot::exchange(&near, &[0, 1, 2], 2, &[0., 0., -1e-9], &mut l, 1e-12),
        None
    );
    assert_eq!(l, [1., 3., 0.]);
}

#[test]
fn loose_diagonal_cannot_displace_either_wall_of_a_corner() {
    // A 1 kg slider arrives at (-4,-4,3). The oblique face allows
    // (vx+vy)/sqrt(2) >= -1, the two walls require vx,vy >= 0.
    // The oblique row is initially the most violated. At the solution
    // it must carry zero impulse, even if factored ahead of both walls.
    let base = vec![vec![Vec3::ZERO; 3], vec![Vec3::new(-4., -4., 3.)]];
    let pairs = [0, 1, 2].map(|_| CcdPair {
        k: [(0, 0), (0, 1), (0, 2), (1, 0)],
        nn: 3,
        xi: 0.0005,
        covered: 0,
    });
    let ctx = Ctx {
        pairs: &pairs,
        x0: &[],
        im: &[vec![0.; 3], vec![1.]],
        h: 0.0005,
        iters: 32,
        newton_e: 0.,
        pressure: false,
        precise: false,
        first_sphere: None,
    };
    for diagonal in 0..3 {
        for sign in [1., -1.] {
            let mut normals = [Vec3::X, Vec3::Y, (Vec3::X + Vec3::Y).normalize()];
            if sign < 0. {
                normals.swap(0, 1);
            }
            normals.swap(diagonal, 2);
            let rows = [0, 1, 2].map(|q| VRow {
                q,
                k: pairs[q].k,
                w: [-0.25, -0.25, -0.5, 1.],
                n: normals[q],
                b: if q == diagonal { 1. } else { 0. },
                l: 0.,
                s0: 0.0005,
                imp: false,
            });
            let mut l = [1.; 3];
            let mut v = base.clone();
            let mut stats = CcdStats::default();
            assert!(ctx.exact(&rows, &mut l, &v, &mut stats, Some(&base)));
            ctx.velocities(&rows, &l, 1., &base, &mut v);
            assert_eq!(v[1][0], 3. * Vec3::Z);
            assert_eq!(l[diagonal], 0.);
            assert_eq!(l.iter().sum::<f32>(), 8.);
            assert!(ctx.settled(&rows, &l, &v));
        }
    }
}
