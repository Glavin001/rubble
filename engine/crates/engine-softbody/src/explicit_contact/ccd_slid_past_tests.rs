//! An edge that slides past another's end while it is held. Contact below its clearance keeps the
//! gap it has. The pair's end was read along the old normal and refused though the two were
//! further apart than before; the refits then alternated until the rounds ran out and rigid blocks
//! took the step. Reduced from the legacy sedan's own hood edges, in reverse after 100 km/h head on.
use super::super::active::lever_arm;
use crate::explicit_contact::ccd::{closest, resolve, CcdPair, CcdStats};
use crate::explicit_contact::ccd_vel::Warm;
use glam::Vec3;

const H: f32 = 0.0005;
const XI: f32 = 0.002;
const K: [(usize, u32); 4] = [(0, 0), (0, 1), (1, 0), (1, 1)];
const M: [f32; 2] = [1.; 2];

/// Edges A and B of 1 kg nodes from `x`, `pre` a step ago and `v` now, solved with no rigid blocks
/// allowed: the end positions and velocities, or why contact gave up.
fn solve(x: [Vec3; 4], pre: [Vec3; 4], v: [Vec3; 4]) -> Result<([Vec3; 4], [Vec3; 4]), String> {
    let split = |x: [Vec3; 4]| [x[..2].to_vec(), x[2..].to_vec()];
    let (x0, mut vel, m) = (split(x), split(v), [M.to_vec(), M.to_vec()]);
    let mut end = split([0, 1, 2, 3].map(|j| x[j] + H * v[j]));
    std::panic::catch_unwind(move || {
        let mut warm = Warm { vf: vel.to_vec(), ..Default::default() };
        let pairs = [CcdPair { covered: 0, k: K, nn: 2, xi: XI }];
        resolve(&pairs, &x0, &mut end, &mut vel, &m, &m, H, 8, 0, None, &mut CcdStats::default(), &split(pre), 0., Some(&mut warm), None, None, None);
        ([end[0][0], end[0][1], end[1][0], end[1][1]], [vel[0][0], vel[0][1], vel[1][0], vel[1][1]])
    })
    .map_err(|e| e.downcast_ref::<String>().cloned().unwrap_or_default())
}

/// A lies along x from its end at 0 to 0.2 m, and its far node falls at 6 m/s. B crosses it 0.3 mm
/// above, 1.5 mm inside the end (0.75% of A), falling at 3 m/s and sliding out at 6 m/s: by the end
/// of the step it is 1.5 mm past. They close at 3 - 0.045 m/s over 1/2 + 0.9925² + 0.0075² per kg,
/// so 1.98975 N s holds the gap between the points that met. A turns under it, so its end comes
/// 0.015 mm nearer B's height (5% of the gap), but it is hypot(1.5, 0.285) = 1.527 mm from B.
#[test]
fn an_edge_that_slid_past_the_others_end_is_apart() {
    let x = [Vec3::ZERO, Vec3::X * 0.2, Vec3::new(0.0015, -0.1, 0.0003), Vec3::new(0.0015, 0.1, 0.0003)];
    let fall = Vec3::new(-6., 0., -3.);
    let v = [Vec3::ZERO, Vec3::Z * -6., fall, fall];
    let (end, vel) = solve(x, v, v).expect("held without rigid blocks");
    let push = 1.98975f32;
    for (v, z) in vel.iter().zip([-0.9925 * push, -6. - 0.0075 * push, -3. + 0.5 * push, -3. + 0.5 * push]) {
        assert!((v.z - z).abs() < 2e-3, "{vel:?}, expected {z}");
    }
    let gap = closest(2, end).1.length();
    assert!((gap - 0.001527).abs() < 2e-6, "{} mm", gap * 1e3);
}

/// B lies `gap` over A and slides from 5/30 of it inside A's end to 10/30 past. The end is then
/// the closest point, and the line to it leans by 10 in 30. The point of A under B along that line
/// at the start is 15/30 of the gap from the end. Taking it would misread the gap at the end by
/// 15/30 · 10/31.6 = 16%: far past the sweep's 2%, so the point must stay. A pair that keeps
/// 2 mm of clearance and slides as far leans by 10 in 2,000, reads it 0.004% wrong and may take it.
#[test]
fn a_shifted_point_may_not_spend_the_gap_a_pair_keeps() {
    let um = 1e-6;
    let edges = |x: f32, z: f32| [Vec3::ZERO, Vec3::X * 0.1, Vec3::new(x, -0.05, z), Vec3::new(x, 0.05, z)];
    for (gap, moves) in [(30. * um, false), (XI, true)] {
        let (start, end) = (edges(5. * um, gap), edges(-10. * um, gap));
        let (w, line) = closest(2, end);
        let (shifted, _) = lever_arm(2, start, w, line.normalize(), Some((end, XI)), &mut CcdStats::default());
        assert_eq!(shifted != w, moves, "{gap}: {w:?} to {shifted:?}");
    }
}

/// Edges near an end, held at 0.3 and 0.1 mm and hit at up to 8 m/s any way they like, after any
/// step that did not cross them. One pair alone always has an answer. Contact found none for 79 of
/// these, all at 0.1 mm.
#[test]
fn one_pair_of_edges_always_resolves() {
    let hook = std::panic::take_hook();
    std::panic::set_hook(Box::new(|_| {}));
    let mut seed = 1u64;
    let mut any = |s: f32| {
        let mut next = || {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (seed >> 40) as f32 / (1u64 << 24) as f32 - 0.5
        };
        s * Vec3::new(next(), next(), next())
    };
    let mut failed = Vec::new();
    for hold in [3e-4, 1e-4] {
        for _ in 0..20_000 {
            let a = any(0.01);
            let along = Vec3::X * 0.2 + any(0.1);
            let across = Vec3::Y + any(1.);
            let on = a + along * 0.05 * (any(1.).x + 0.45) + across.cross(along).normalize() * hold;
            let x = [a, a + along, on - 0.1 * across, on + 0.15 * across];
            let (pre, v) = ([0; 4].map(|_| any(0.2)), [0; 4].map(|_| any(8.)));
            let pair = CcdPair { covered: 0, k: K, nn: 2, xi: XI };
            if pair.crossing([0, 1, 2, 3].map(|j| x[j] - H * pre[j]), x).is_some() {
                continue;
            }
            match solve(x, pre, v) {
                Err(e) => failed.push(format!("{hold}: {e}")),
                Ok((end, _)) => assert!(pair.crossing(x, end).is_none(), "{hold}: crossed"),
            }
        }
    }
    std::panic::set_hook(hook);
    assert!(failed.is_empty(), "{} unresolved, first {}", failed.len(), failed[0]);
}
