//! An edge that slides past another's end while it is held. Contact below its clearance keeps the
//! gap it has. The pair's end was read along the old normal and refused though the two were
//! further apart than before; the refits then alternated until the rounds ran out and rigid blocks
//! took the step. Reduced from the legacy sedan's own hood edges, in reverse after 100 km/h head on.
//! A node over a panel alternated too, between its fit and the one a step ago, which is the same
//! row each time (the legacy sedan, 60 km/h offset). That one is now tried once.
use super::super::active::lever_arm;
use crate::explicit_contact::ccd::{closest, resolve, CcdPair, CcdStats};
use crate::explicit_contact::ccd_vel::Warm;
use glam::Vec3;

const H: f32 = 0.0005;
const XI: f32 = 0.002;
const K: [(usize, u32); 4] = [(0, 0), (0, 1), (1, 0), (1, 1)];
/// A panel of three nodes, and the node over it.
const PANEL: [(usize, u32); 4] = [(0, 0), (0, 1), (0, 2), (1, 0)];

/// Two edges, or a panel and a node, of 1 kg nodes from `x`, `pre` a step ago and `v` now, solved
/// with no rigid blocks allowed: the end positions and velocities, or why contact gave up.
fn solve_pair(nn: usize, k: [(usize, u32); 4], x: [Vec3; 4], pre: [Vec3; 4], v: [Vec3; 4]) -> Result<([Vec3; 4], [Vec3; 4]), String> {
    let split = |x: [Vec3; 4]| [x[..nn].to_vec(), x[nn..].to_vec()];
    let (x0, mut vel, m) = (split(x), split(v), split([Vec3::ONE; 4]).map(|x| vec![1f32; x.len()]));
    let mut end = split([0, 1, 2, 3].map(|j| x[j] + H * v[j]));
    std::panic::catch_unwind(move || {
        let mut warm = Warm { vf: vel.to_vec(), ..Default::default() };
        let pairs = [CcdPair { covered: 0, k, nn, xi: XI }];
        resolve(&pairs, &x0, &mut end, &mut vel, &m, &m, H, if nn == 2 { 8 } else { 64 }, 0, None, &mut CcdStats::default(), &split(pre), 0., Some(&mut warm), None, None, None);
        let all = |x: &[Vec<Vec3>; 2]| { let x = x.concat(); [x[0], x[1], x[2], x[3]] };
        (all(&end), all(&vel))
    })
    .map_err(|e| e.downcast_ref::<String>().cloned().unwrap_or_default())
}

fn solve(x: [Vec3; 4], pre: [Vec3; 4], v: [Vec3; 4]) -> Result<([Vec3; 4], [Vec3; 4]), String> {
    solve_pair(2, K, x, pre, v)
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
    assert!(failed.is_empty(), "{} unresolved, first {}", failed.len(), failed[0]);
}

/// A node 1 mm above a panel and 1 mm outside its edge slides in over it at 7 m/s. A step ago they
/// were turning apart; now the panel falls flat at 9 m/s and the node at 7. So it ends 2.5 mm in and
/// 1 + 2 x 0.5 = 2 mm above: at its clearance, never crossed, and contact has nothing to push.
/// Contact gave up on it, and rigid blocks stopped the slide.
#[test]
fn a_node_sliding_in_over_a_panels_edge_is_left_alone() {
    let x = [Vec3::ZERO, Vec3::X * 0.1, Vec3::Y * 0.1, Vec3::new(-0.001, 0.03, 0.001)];
    let pre = [Vec3::Z * -8., Vec3::Z * -6., Vec3::Z * 5., Vec3::new(7., 0., 7.)];
    let v = [Vec3::Z * -9., Vec3::Z * -9., Vec3::Z * -9., Vec3::new(7., 0., -7.)];
    let (end, vel) = solve_pair(3, PANEL, x, pre, v).expect("no rigid blocks");
    assert!(vel.iter().zip(v).all(|(a, b)| (*a - b).length() < 1e-4), "{vel:?}");
    assert!((closest(3, end).1.length() - XI).abs() < 1e-6, "{end:?}");
}

/// A node held 0.3 mm over a panel, each moving and kicked up to 6 m/s along every axis, after any
/// step that did not cross them. Contact found no answer for 5 of these.
#[test]
fn a_node_and_a_panel_always_resolve() {
    let mut seed = 7u64;
    let mut whole = |s: f32| -> f32 {
        seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        (((seed >> 40) as f32 / (1u64 << 24) as f32 - 0.5) * 2. * s).round()
    };
    let (mut tried, mut failed) = (0, Vec::new());
    for _ in 0..60_000 {
        let (p, q) = (0.1 * (whole(5.) + 5.), 0.1 * (whole(5.) + 5.));
        if p + q > 1.001 {
            continue;
        }
        let x = [Vec3::ZERO, Vec3::X * 0.1, Vec3::Y * 0.1, Vec3::new(0.1 * p, 0.1 * q, 3e-4)];
        let mut any = || [0; 4].map(|_| Vec3::new(whole(6.), whole(6.), whole(6.)));
        let (pre, kick) = (any(), any());
        let pair = CcdPair { covered: 0, k: PANEL, nn: 3, xi: XI };
        let before = [0, 1, 2, 3].map(|j| x[j] - H * pre[j]);
        if pair.crossing(before, x).is_some() || closest(3, before).1.length() < 6e-5 {
            continue;
        }
        tried += 1;
        match solve_pair(3, PANEL, x, pre, [0, 1, 2, 3].map(|j| pre[j] + kick[j])) {
            Err(e) => failed.push(e),
            Ok((end, _)) => assert!(pair.crossing(x, end).is_none(), "crossed"),
        }
    }
    assert!(tried > 20_000 && failed.is_empty(), "{} of {tried} unresolved, first {:?}", failed.len(), failed.first());
}

/// A spins about its middle, its far end falling at 20 m/s, while B slides out over it at 10 m/s,
/// 0.2 mm above. Under B, 5 mm out after a step, A is 20/0.1 x 10 x 0.0005² = 0.5 mm lower, and so
/// it was a step ago, on the other side. B was leaving at 1 m/s: a step ago they were
/// 0.2 - 0.5 + 0.5 mm apart, though not the points now opposite. Kicked back at 3 m/s, B may return
/// as it left and keep its 0.2 mm: 2 N s, half of it on each edge's two nodes, and no work.
/// Contact stopped it dead with 3 N s, which adds 3 x (1 + 0)/2 = 1.5 J.
#[test]
fn a_pair_that_turns_may_go_back_as_it_left() {
    let (gap, slide) = (2e-4, Vec3::X * 10.);
    let x = [Vec3::X * -0.1, Vec3::X * 0.1, Vec3::new(0., -0.1, gap), Vec3::new(0., 0.1, gap)];
    let edges = |up: f32| [Vec3::Z * 20., Vec3::Z * -20., slide + Vec3::Z * up, slide + Vec3::Z * up];
    let (pre, v) = (edges(1.), edges(-3.));
    let (end, vel) = solve(x, pre, v).expect("no rigid blocks");
    let work: f32 = (0..4).map(|j| (vel[j] - v[j]).dot(0.5 * (vel[j] + pre[j]))).sum();
    assert!(work.abs() < 1e-3, "contact did {work} J");
    assert!((vel[2].z + 2.).abs() < 1e-3 && (vel[0].z - 19.).abs() < 1e-3, "{vel:?}");
    let apart = closest(2, end).1.length();
    assert!((apart - gap).abs() < 0.01 * gap, "{} mm", apart * 1e3);
}
