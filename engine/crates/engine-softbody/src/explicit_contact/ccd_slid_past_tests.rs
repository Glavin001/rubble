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
    solve_masses(nn, k, [1.; 4], x, pre, v)
}

fn solve_masses(nn: usize, k: [(usize, u32); 4], mass: [f32; 4], x: [Vec3; 4], pre: [Vec3; 4], v: [Vec3; 4]) -> Result<([Vec3; 4], [Vec3; 4]), String> {
    solve_gap(XI, nn, k, mass, x, pre, v)
}

fn solve_gap(xi: f32, nn: usize, k: [(usize, u32); 4], mass: [f32; 4], x: [Vec3; 4], pre: [Vec3; 4], v: [Vec3; 4]) -> Result<([Vec3; 4], [Vec3; 4]), String> {
    let split = |x: [Vec3; 4]| [x[..nn].to_vec(), x[nn..].to_vec()];
    let (x0, mut vel) = (split(x), split(v));
    let m = [mass[..nn].to_vec(), mass[nn..].to_vec()];
    let im = m.clone().map(|m| m.iter().map(|m| 1. / m).collect::<Vec<f32>>());
    let mut end = split([0, 1, 2, 3].map(|j| x[j] + H * v[j]));
    std::panic::catch_unwind(move || {
        let mut warm = Warm { vf: vel.to_vec(), ..Default::default() };
        let pairs = [CcdPair { covered: 0, k, nn, xi }];
        resolve(&pairs, &x0, &mut end, &mut vel, &m, &im, H, if nn == 2 { 8 } else { 64 }, 0, None, &mut CcdStats::default(), &split(pre), 0., Some(&mut warm), None, None, None);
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

/// A node 1.9 mm over the middle of a panel, or an edge over another's, slides up to 9 mm across it
/// each way while the lower one turns, both kicked together. The push acts where the pair was, along
/// its own line, so it turns nothing: the two together keep their angular momentum. A step's first
/// guesses can leave the pair a few micrometres apart, and three things then put the push off its
/// line: its place was read against that gap and not the 1.9 mm it keeps, the gap's direction was
/// rounding, and a fit at a crossing never moved its place at all. Pushed 15 mm off its line, an
/// engine's node turned the head-on's car by 5.6 N m s.
#[test]
fn a_push_on_a_sliding_pair_turns_nothing() {
    let mut seed = 11u64;
    let mut any = |s: f32| {
        seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        ((seed >> 40) as f32 / (1u64 << 24) as f32 - 0.5) * 2. * s
    };
    let up = Vec3::Z * 1.9e-3;
    let panel = [Vec3::new(-0.1, -0.1, 0.), Vec3::new(0.1, -0.1, 0.), Vec3::new(0., 0.1, 0.), up - Vec3::Y * 0.03];
    let edges = [Vec3::X * -0.1, Vec3::X * 0.1, up - Vec3::Y * 0.1, up + Vec3::Y * 0.1];
    for (nn, k, x) in [(3, PANEL, panel), (2, K, edges)] {
        let (mut pushed, mut worst, mut turned, mut stuck) = (0, 0f32, 0, 0);
        for _ in 0..20_000 {
            let slide = Vec3::new(any(18.), any(18.), any(1.));
            let pre = [0, 1, 2, 3].map(|j| if j < nn { Vec3::Z * any(9.) } else { slide });
            let v = [0, 1, 2, 3].map(|j| pre[j] + Vec3::Z * if j < nn { any(15.) } else { -9. });
            let Ok((_, vel)) = solve_pair(nn, k, x, pre, v) else {
                stuck += 1;
                continue;
            };
            let push: f32 = (nn..4).map(|j| (vel[j] - v[j]).length()).sum();
            let turn = (0..4).map(|j| x[j].cross(vel[j] - v[j])).sum::<Vec3>().length();
            pushed += usize::from(push > 0.1);
            turned += usize::from(turn > 1e-5 * push.max(1.));
            worst = worst.max(turn);
        }
        assert!(pushed > 5_000 && turned == 0 && stuck == 0, "nn {nn}: {turned} of {pushed} turned, by up to {worst} N m s; {stuck} stuck");
    }
}

/// A light node leaves over the side of a narrow panel: over the face contact points straight up,
/// past the side it points out. Each fit ended where the other one holds, 19 degrees apart, and the
/// rounds ran out: 4,732 of these 20,000, the legacy offset crash's own pair with each velocity up
/// to 1 m/s off. Halving the way between two fits, as edges do, settles them all.
#[test]
fn a_node_leaving_over_a_panels_side_settles() {
    let x = [Vec3::new(0.3406, 0.4914, 0.1787), Vec3::new(0.3566, 0.5544, 0.1568), Vec3::new(0.427, 1.0123, 0.0121), Vec3::new(0.3909, 0.7924, 0.08005)];
    let pre = [Vec3::new(-4.5, 2.8, 12.4), Vec3::new(-2.2, -0.4, 12.6), Vec3::new(-11.9, 2.1, 6.9), Vec3::new(-7.7, -0.9, 9.7)];
    let v = [Vec3::new(-5.5, -0.6, 5.), Vec3::new(-5., -3., 12.2), Vec3::new(-12.7, 2., -0.1), Vec3::new(-7.8, -0.3, 12.3)];
    let mass = [0.38, 0.27, 0.61, 3.24];
    let mut seed = 5u64;
    let mut any = || {
        seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        ((seed >> 40) as f32 / (1u64 << 24) as f32 - 0.5) * 2.
    };
    let pair = CcdPair { covered: 0, k: PANEL, nn: 3, xi: XI };
    let mut failed = 0;
    for _ in 0..20_000 {
        let v = v.map(|v| v + Vec3::new(any(), any(), any()));
        match solve_masses(3, PANEL, mass, x, pre, v) {
            Err(_) => failed += 1,
            Ok((end, _)) => assert!(pair.crossing(x, end).is_none(), "crossed"),
        }
    }
    assert!(failed == 0, "{failed} of 20000 unresolved");
}

/// How many of `runs` cases fail to settle, with each velocity up to `kick` m/s off `v`.
/// Two bars 0.13 m long, of 0.2 kg nodes, nearly parallel, in the Kit's 100 km/h head-on.
fn unsettled(runs: usize, kick: f32, x: [Vec3; 4], pre: [Vec3; 4], v: [Vec3; 4]) -> usize {
    let mut seed = 5u64;
    let mut any = || {
        seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        ((seed >> 40) as f32 / (1u64 << 24) as f32 - 0.5) * 2. * kick
    };
    (0..runs).filter(|_| solve_gap(0.0005, 2, K, [0.2; 4], x, pre, v.map(|v| v + Vec3::new(any(), any(), any()))).is_err()).count()
}

/// Bars 4 degrees apart: when a fit moves, the closest points of the motion it allows move three
/// times as far the other way. Halving the way between two fits settles only less than that. Up to
/// 1,000 of these 1,000 swung until the rounds ran out.
#[test]
fn near_parallel_edges_settle() {
    let cases = [
        ([Vec3::new(0.0651769, 0.7616996, -0.002226), Vec3::new(-0.0649147, 0.7622293, 0.0018089), Vec3::new(-0.0547608, 0.7615764, 0.0019767), Vec3::new(0.0753274, 0.7624259, -0.0020263)],
         [Vec3::new(0.1564, -0.2931, 0.4309), Vec3::new(0.1075, -0.4706, -0.9007), Vec3::new(0.1072, -0.4567, -0.7968), Vec3::new(0.1539, -0.2793, 0.5349)],
         [Vec3::new(11.9364, -8.8446, 28.5314), Vec3::new(-12.981, -6.1441, 30.1198), Vec3::new(-11.8042, -3.4666, -31.3528), Vec3::new(12.6599, -8.9902, -27.2797)]),
        ([Vec3::new(0.0651769, 0.7616996, -0.002226), Vec3::new(-0.0649147, 0.7622293, 0.0018089), Vec3::new(-0.0547608, 0.7615764, 0.0019767), Vec3::new(0.0753274, 0.7624259, -0.0020263)],
         [Vec3::new(0.1564, -0.2931, 0.4309), Vec3::new(0.1075, -0.4706, -0.9007), Vec3::new(0.1072, -0.4567, -0.7968), Vec3::new(0.1539, -0.2793, 0.5349)],
         [Vec3::new(12.7003, -5.3064, 27.7578), Vec3::new(-10.4414, -5.7834, 26.701), Vec3::new(-12.8042, -3.8275, -29.4871), Vec3::new(11.926, -6.4147, -24.8739)]),
        ([Vec3::new(0.0649967, 0.7615331, -0.002038), Vec3::new(-0.0650974, 0.7620144, 0.0019222), Vec3::new(-0.0549433, 0.7613651, 0.0020956), Vec3::new(0.0751468, 0.7622631, -0.0018322)],
         [Vec3::new(-0.3604, -0.3328, 0.376), Vec3::new(-0.3654, -0.4297, 0.2267), Vec3::new(-0.3651, -0.4225, 0.2379), Vec3::new(-0.3611, -0.3256, 0.3882)],
         [Vec3::new(14.686, -6.1943, 25.0302), Vec3::new(-13.1817, -6.4762, 27.8995), Vec3::new(-14.1059, -3.8189, -26.8329), Vec3::new(12.633, -6.3501, -24.965)]),
    ];
    for (x, pre, v) in cases {
        assert_eq!(unsettled(1000, 0.02, x, pre, v), 0);
    }
}

/// The motion a round tries takes the bars through each other. Read off its far side the contact
/// finds a gap and carries nothing, so the next round tries the same: 458 of these 1,000 never
/// settled. The moment they met says which side they came from.
#[test]
fn edges_that_passed_through_are_held_where_they_met() {
    let x = [Vec3::new(0.0649967, 0.7615331, -0.002038), Vec3::new(-0.0650974, 0.7620144, 0.0019222), Vec3::new(-0.0549433, 0.7613651, 0.0020956), Vec3::new(0.0751468, 0.7622631, -0.0018322)];
    let pre = [Vec3::new(-0.3604, -0.3328, 0.376), Vec3::new(-0.3654, -0.4297, 0.2267), Vec3::new(-0.3651, -0.4225, 0.2379), Vec3::new(-0.3611, -0.3256, 0.3882)];
    let v = [Vec3::new(15.684, -6.365, 25.293), Vec3::new(-14.100, -6.268, 28.173), Vec3::new(-15.019, -4.663, -27.262), Vec3::new(13.534, -5.728, -24.626)];
    assert_eq!(unsettled(1000, 0.002, x, pre, v), 0);
}
