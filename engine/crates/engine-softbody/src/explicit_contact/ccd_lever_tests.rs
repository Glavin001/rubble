//! Angular momentum of a hit while the pair slides. The step moves every node from its start
//! position with its new velocity, so an impulse acts at the start: it turns the pair unless it
//! lies along the start gap. Reduced from the generated sedans head on at 100 km/h, where a node
//! slid 17 mm over a panel in the step it hit: 1.5 N m s from that row, 2.8 from the step.
use crate::explicit_contact::ccd::{resolve, CcdPair, CcdStats};
use crate::explicit_contact::ccd_vel::Warm;
use glam::{DVec3, Vec3};

const H: f32 = 0.0005;
const XI: f32 = 0.002;

/// Two 1 kg-a-node features 8 mm apart, meeting at 20 m/s while they slide at 35 m/s, `side`
/// along the slide from the middle. The step's change of angular and linear momentum and energy,
/// and the end gap.
fn hit(nn: usize, side: f32, strict: bool) -> (f64, f64, f64, f32) {
    let x = if nn == 3 {
        vec![vec![Vec3::new(-0.1, -0.1, 0.), Vec3::new(0.1, -0.1, 0.), Vec3::new(0., 0.2, 0.)], vec![Vec3::new(side, 0., 0.008)]]
    } else {
        vec![vec![Vec3::new(-0.1, 0., 0.), Vec3::new(0.1, 0., 0.)], vec![Vec3::new(side, -0.1, 0.008), Vec3::new(side, 0.1, 0.008)]]
    };
    let k = if nn == 3 { [(0, 0), (0, 1), (0, 2), (1, 0)] } else { [(0, 0), (0, 1), (1, 0), (1, 1)] };
    let mut v = vec![vec![Vec3::ZERO; x[0].len()], vec![Vec3::new(35., 0., -20.); x[1].len()]];
    let pre = v.clone();
    let mut end: Vec<Vec<Vec3>> = x.iter().zip(&v).map(|(x, v)| x.iter().zip(v).map(|(x, v)| *x + H * *v).collect()).collect();
    let m: Vec<Vec<f32>> = x.iter().map(|b| vec![1.; b.len()]).collect();
    let sums = |x: &[Vec<Vec3>], v: &[Vec<Vec3>]| {
        x.iter().flatten().zip(v.iter().flatten()).fold((DVec3::ZERO, DVec3::ZERO, 0.), |(l, p, e), (x, v)| {
            let v = v.as_dvec3();
            (l + x.as_dvec3().cross(v), p + v, e + 0.5 * v.length_squared())
        })
    };
    let before = sums(&end, &v);
    let mut warm = Warm { vf: v.clone(), ..Default::default() };
    let mut st = CcdStats::default();
    resolve(&[CcdPair { covered: 0, k, nn, xi: XI }], &x, &mut end, &mut v, &m, &m, H, 8, 0, (!strict).then_some(16), &mut st, &pre, 0., Some(&mut warm), None, None, None);
    assert_eq!((st.zones, st.unresolved), (0, 0));
    let after = sums(&end, &v);
    let gap = crate::explicit_contact::ccd::closest(nn, k.map(|(b, i): (usize, u32)| end[b][i as usize])).1.length();
    ((after.0 - before.0).length(), (after.1 - before.1).length(), after.2 - before.2, gap)
}

#[test]
fn a_sliding_hit_does_not_turn_the_pair() {
    for (nn, side) in [(3, 0.), (3, -0.03), (2, 0.), (2, -0.03)] {
        let (turn, push, gain, gap) = hit(nn, side, true);
        assert!(turn < 1e-4 && push < 1e-4, "nn {nn} from {side} m: {turn} N m s, {push} N s");
        assert!(gain < 0. && gap > 0.9 * XI, "nn {nn}: {gain} J, {} mm", gap * 1e3);
        // The control: ordinary contact takes the point at the hit, 10 mm along the slide, for
        // about 6 N s (8 m/s taken from 0.75 kg): 0.06 N m s.
        let (turn, ..) = hit(nn, side, false);
        assert!(turn > 0.02, "control, nn {nn}: {turn} N m s");
    }
}

/// At a face's edge the shift is left out: the pair settles at its own closest point.
#[test]
fn a_hit_over_a_faces_edge_still_settles() {
    let (turn, push, gain, gap) = hit(3, 0.049, true);
    assert!(push < 1e-4 && gain < 0. && gap > 0.9 * XI, "{turn} N m s, {push} N s, {gain} J, {} mm", gap * 1e3);
}
