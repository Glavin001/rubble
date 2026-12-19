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
