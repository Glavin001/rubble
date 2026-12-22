//! A frictionless, stationary support cannot arrest tangential recoil.
use crate::explicit_contact::{ccd, ccd_vel};
use glam::{DVec3, Vec3};

const H: f32 = 0.0005;
const GAP: f32 = 1. / 512.;

// Use the actual detector, force a residual with zero row sweeps, and
// compare to the ordinary row solve. No flags needed in the solver.
#[test]
fn fixed_plane_kick_separates_contact_work_from_strain() {
    for rounds in [0, 8] {
        for n in [Vec3::Z, -Vec3::X, Vec3::Y] {
            let t = if n.x == 0. { Vec3::X } else { Vec3::Y };
            let s = n.cross(t);
            let x = [vec![-t - s, t - s, s], vec![n * GAP]];
            for kick in [0., 8.] {
                let pre = vec![vec![Vec3::ZERO; 3], vec![(4. - kick) * t - 3. * n]];
                let free = vec![vec![Vec3::ZERO; 3], vec![4. * t - 3. * n]];
                let mut post = free.clone();
                let mut end = x.clone();
                end[1][0] += H * free[1][0];
                let mut warm = ccd_vel::Warm {
                    vf: free.clone(),
                    measure_rows: true,
                    zone_trace: Some(vec![]),
                    ..Default::default()
                };
                let mut stats = ccd::CcdStats::default();
                let p = ccd::CcdPair {
                    nn: 3,
                    k: [(0, 0), (0, 1), (0, 2), (1, 0)],
                    xi: GAP,
                    covered: 0,
                };
                ccd::resolve(
                    &[p],
                    &x,
                    &mut end,
                    &mut post,
                    &[vec![2.; 3], vec![2.]],
                    &[vec![0.; 3], vec![0.5]],
                    H,
                    rounds,
                    0,
                    Some(16),
                    &mut stats,
                    &pre,
                    0.,
                    Some(&mut warm),
                    None,
                    None,
                    None,
                );
                // 2 kg, normal speed -3. Impulse +6 N s. Tangential
                // kick reverses velocity but does no centred work.
                let out = post[1][0];
                let impulse = 2. * (out - free[1][0]);
                let work = impulse.dot((out + pre[1][0]) * 0.5);
                assert_eq!(
                    impulse,
                    6. * n,
                    "rounds={rounds} kick={kick} work={work} stats={stats:?}"
                );
                assert_eq!(stats.fixed_row_impulse, -6. * n.as_dvec3());
                assert_eq!(impulse.as_dvec3() + stats.fixed_row_impulse, DVec3::ZERO);
                assert_eq!(end[0], x[0]);
                assert_eq!(post[0], pre[0]);
                assert_eq!(end[1][0], x[1][0] + H * 4. * t);
                assert_eq!(
                    (work, stats.ke, stats.work_rows + stats.work_zones),
                    (-9., -9., -9.)
                );
                assert_eq!(stats.unresolved, 0);
                assert!(warm.zone_trace.unwrap().is_empty());
            }
        }
    }
}
