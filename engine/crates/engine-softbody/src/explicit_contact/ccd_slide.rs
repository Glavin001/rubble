//! Position CCD checks interior edge recrossings inside the initial gap.
//! DAT_TURN=1 also checks second approaches and enables the experiment
//! for velocity CCD. DAT_SLIDE=N tries N sequential normal sweeps on
//! residual impacts before the rigid fallback. Both default off.
//! They change different parts of the solve and can run independently.
//! A normal impulse rounded to zero in world space must
//! not tie a moving panel to every corner of its opposing triangle. Resolve
//! the remaining closings sequentially, then run the ordinary CCD test
//! again. No relaxation of the collision test or change of contact width.
use super::{accd, closest, CcdPair, Vec3};

// Edges can rotate into each other after separating. When the start
// gap is already tiny, the conservative advance can run out of iterations
// before the turning point. For opposite signed end volumes, bracket a
// plane crossing and test that its two line parameters are inside.
fn recross(a: [Vec3; 4], b: [Vec3; 4]) -> Option<f32> {
    let a = a.map(|p| p.as_dvec3());
    let b = b.map(|p| p.as_dvec3());
    let lines = |t| {
        let [p, q, r, s] = [0, 1, 2, 3].map(|i| a[i].lerp(b[i], t));
        (q - p, s - r, r - p)
    };
    let volume = |t| {
        let (u, v, w) = lines(t);
        u.cross(v).dot(w)
    };
    let initial = volume(0.);
    if initial * volume(1.) >= 0. {
        return None;
    }
    let (mut start, mut end) = (0., 1.);
    for _ in 0..32 {
        let mid = (start + end) * 0.5;
        if initial * volume(mid) > 0. {
            start = mid;
        } else {
            end = mid;
        }
    }
    let (u, v, w) = lines(end);
    let n = u.cross(v);
    let d = n.length_squared();
    let inside = |q| q > 0. && q < d;
    if !inside(w.cross(v).dot(n)) || !inside(w.cross(u).dot(n)) {
        return None;
    }
    // Stay on the initial side and evaluate the normal shortly before
    // contact. No extra thickness or separation speed.
    Some((start * 0.95) as f32)
}

// For interior edge contact, subtracting the two near-coincident closest
// points loses the normal. Use the oriented cross product in f64.
pub(in super::super) fn frame(
    pair: &CcdPair,
    a: [Vec3; 4],
    b: [Vec3; 4],
    t: f32,
    turn: bool,
) -> ([f32; 4], Vec3) {
    if turn && t > 0. && pair.nn == 2 && closest(pair.nn, a).1.length() <= pair.xi {
        let [p, q, r, s] =
            [0, 1, 2, 3].map(|i| a[i].as_dvec3().lerp(b[i].as_dvec3(), f64::from(t)));
        let (u, v, w) = (q - p, s - r, r - p);
        let n = u.cross(v);
        let d = n.length_squared();
        let (i, j) = (w.cross(v).dot(n) / d, w.cross(u).dot(n) / d);
        if i > 0. && i < 1. && j > 0. && j < 1. && n.dot(w) != 0. {
            let (i, j) = (i as f32, j as f32);
            return (
                [i - 1., -i, 1. - j, j],
                (n.normalize() * n.dot(w).signum()).as_vec3(),
            );
        }
    }
    let (weights, gap) = closest(pair.nn, [0, 1, 2, 3].map(|j| a[j] + (b[j] - a[j]) * t));
    (weights, gap.normalize_or_zero())
}

// A single separating axis at both ends certifies every convex
// combination on each side during linear drift. Closest supplies only
// a candidate direction. The support test itself uses f64 throughout.
fn clear_on_axis(nn: usize, a: [Vec3; 4], b: [Vec3; 4], gap: f32, at: [Vec3; 4]) -> bool {
    let axis = closest(nn, at).1.as_dvec3().normalize_or_zero();
    let clear = |p: [Vec3; 4]| {
        (0..nn).all(|i| {
            (nn..4).all(|j| (p[j].as_dvec3() - p[i].as_dvec3()).dot(axis) > f64::from(gap))
        })
    };
    clear(a) && clear(b)
}

/// Projecting the two offsets on the bare closest normal discards
/// tangential displacement. On a tilted crease this can report a hit
/// even when both surfaces miss. Require proof for the bare supports
/// AND the offset vertices with the step's held offsets. The proposed
/// end positions can change in each round, so never cache this result.
pub(super) fn clear_offset_pair(
    pair: &CcdPair,
    a: [Vec3; 4],
    b: [Vec3; 4],
    offsets: &[Vec<Vec3>],
    gap: f32,
) -> bool {
    if pair.xi <= gap || pair.k[0].0 == pair.k[pair.nn].0 {
        return false;
    }
    let mut x = a;
    let mut y = b;
    for (j, &(v, i)) in pair.k.iter().enumerate() {
        // Rigid sphere proxies have no offset array.
        let Some(&o) = offsets.get(v).and_then(|body| body.get(i as usize)) else {
            return false;
        };
        x[j] += o;
        y[j] += o;
    }
    // The same plane must also separate the entire thickness between
    // the two representations, including cross terms (bare vs offset).
    [x, y].into_iter().any(|at| {
        let axis = closest(pair.nn, at).1.as_dvec3().normalize_or_zero();
        [(a, x), (b, y)].into_iter().all(|(bare, skin)| {
            (0..pair.nn).all(|i| {
                (pair.nn..4).all(|j| {
                    [bare[i], skin[i]].into_iter().all(|p| {
                        [bare[j], skin[j]]
                            .into_iter()
                            .all(|q| (q.as_dvec3() - p.as_dvec3()).dot(axis) > f64::from(gap))
                    })
                })
            })
        })
    })
}

pub(super) fn detect(
    pr: &CcdPair,
    a: [Vec3; 4],
    b: [Vec3; 4],
    velocity: bool,
    check_turn: bool,
) -> Option<f32> {
    detect_surface(pr, a, b, velocity, check_turn, false)
}

pub(super) fn detect_surface(
    pr: &CcdPair,
    a: [Vec3; 4],
    b: [Vec3; 4],
    velocity: bool,
    check_turn: bool,
    projected_shell: bool,
) -> Option<f32> {
    let dp = [0, 1, 2, 3].map(|j| b[j] - a[j]);
    // An impact only while the pair still closes there (one inside its gap and
    // parting is not).
    let closing = |t: &f32| {
        let at = [0, 1, 2, 3].map(|j| a[j] + dp[j] * *t);
        let (w, gv) = closest(pr.nn, at);
        let n = gv.normalize_or_zero();
        (0..4).map(|j| w[j] * dp[j].dot(n)).sum::<f32>() < 0.0
    };
    // ACCD can stop early on its safety margin or iteration limit. The
    // pressure from even one such false hit can launch a spurious wave.
    // Project every cross-pair of vertices onto ONE fixed axis. Each
    // projected gap is affine over the step. If positive beyond xi at
    // both ends, every convex combination stays clear over the sweep.
    // Test this only on prospective hits, with f64 differences and dots.
    let touch = accd(pr.nn, a, dp, pr.xi);
    touch
        .filter(closing)
        // Bare supports do not certify the whole projected envelope.
        // Retain its conservative advance, including for its own folds.
        .filter(|_| projected_shell || !clear_on_axis(pr.nn, a, b, pr.xi, a))
        .or_else(|| {
            // A pair that starts inside its gap and parts there can
            // still turn and pass through later in the step; it is an impact when it
            // comes within half its start distance (head 100: a node 0.05 mm from its
            // own triangle ended 0.1 mm through it, 2026-11-27).
            let d0 = closest(pr.nn, a).1.length();
            // A separating derivative at zero only rules out the first
            // approach. The two finite edges can still exchange sides.
            if (!velocity || check_turn) && pr.nn == 2 && d0 <= pr.xi {
                if let Some(t) = recross(a, b) {
                    return Some(t);
                }
            }
            ((velocity || check_turn) && d0 <= pr.xi && d0 > 0.0)
                .then(|| accd(pr.nn, a, dp, 0.5 * d0).filter(closing))
                .flatten()
                // One that starts a rounding outside its gap and parts there: the advance
                // stopped at once, so only the exact sweep has seen the rest of its path.
                .or_else(|| (velocity && d0 > pr.xi && touch.is_some()).then(|| pr.crossing(a, b)).flatten())
        })
}

/// If all four proposed endpoints round back to themselves, advance the
/// least representable component along the impulse. Never apply this
/// quantisation to velocities. Returning false leaves the rigid fallback.
#[allow(clippy::too_many_arguments)]
fn normal_step(
    pair: &CcdPair,
    a: [Vec3; 4],
    t: f32,
    end: &mut [Vec<Vec3>],
    velocity: &mut [Vec<Vec3>],
    im: &[Vec<f32>],
    h: f32,
    turn: bool,
) -> bool {
    let b = pair.k.map(|(v, i)| end[v][i as usize]);
    let dp: [Vec3; 4] = std::array::from_fn(|j| b[j] - a[j]);
    let (w, n) = frame(pair, a, b, t, turn);
    let wm: [f32; 4] = std::array::from_fn(|j| {
        let (v, i) = pair.k[j];
        w[j] * im[v][i as usize]
    });
    let denom = (0..4).map(|j| w[j] * wm[j]).sum::<f32>();
    let path = (0..4).map(|j| w[j] * dp[j].dot(n)).sum::<f32>();
    if denom <= 0. || path >= 0. {
        return false;
    }
    let closing = (0..4)
        .map(|j| {
            let (v, i) = pair.k[j];
            w[j] * velocity[v][i as usize].dot(n)
        })
        .sum::<f32>();
    let dx = -path / denom;
    let dv = (-closing / denom).clamp(0., dx / h);
    let mut next: [Vec3; 4] = std::array::from_fn(|j| b[j] + n * (wm[j] * dx));
    if next == b {
        // Find the component which would round first if the same
        // mass-weighted normal displacement could increase continuously.
        let mut best = f64::INFINITY;
        let mut choice = None;
        for j in 0..4 {
            for axis in 0..3 {
                let rate = n[axis] * wm[j];
                if rate == 0. {
                    continue;
                }
                let x = b[j][axis];
                let y = if rate > 0. {
                    x.next_up()
                } else {
                    x.next_down()
                };
                let scale = f64::from(y - x) / f64::from(rate);
                if scale < best {
                    best = scale;
                    choice = Some((j, axis, y));
                }
            }
        }
        let Some((j, axis, y)) = choice else {
            return false;
        };
        next[j][axis] = y;
    }
    for (j, &(v, i)) in pair.k.iter().enumerate() {
        end[v][i as usize] = next[j];
        velocity[v][i as usize] += n * (wm[j] * dv);
    }
    true
}

#[allow(clippy::too_many_arguments)]
pub(super) fn refine(
    pairs: &[CcdPair],
    x0: &[Vec<Vec3>],
    x1: &mut [Vec<Vec3>],
    vel: &mut [Vec<Vec3>],
    im: &[Vec<f32>],
    h: f32,
    sweeps: u32,
    turn: bool,
    impact: impl Fn(&[Vec<Vec3>], &CcdPair) -> Option<f32>,
) {
    for _ in 0..sweeps {
        let mut changed = false;
        for pair in pairs {
            if let Some(t) = impact(x1, pair) {
                let a = pair.k.map(|(v, i)| x0[v][i as usize]);
                changed |= normal_step(pair, a, t, x1, vel, im, h, turn);
            }
        }
        if !changed {
            break;
        }
    }
}

/// A separating plane must work for the entire drift. A strict
/// projection for every corner at BOTH endpoints proves the same
/// inequality for their affine paths. Recheck after each redirection.
pub(super) fn clear_face_flight(a: [Vec3; 4], b: [Vec3; 4]) -> bool {
    [a, b].iter().any(|x| {
        let y = x.map(|p| p.as_dvec3());
        let n = (y[1] - y[0]).cross(y[2] - y[0]);
        let axis = n * (y[3] - y[0]).dot(n).signum();
        [a, b].iter().all(|end| {
            end[..3].iter().all(|p| {
                let d = end[3].as_dvec3() - p.as_dvec3();
                // Reject unresolved coplanarity in the projected dot product.
                d.dot(axis) > 8. * f64::EPSILON * d.abs().dot(axis.abs())
            })
        })
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn flight_must_be_clear_on_one_axis_for_the_whole_step() {
        let (_, a) = patch();
        let mut b = a;
        b[3].y = 4.0001;
        assert!(clear_face_flight(a, b));
        b[3].y = 4.;
        assert!(!clear_face_flight(a, b));
        b[3].y = 3.999;
        assert!(!clear_face_flight(a, b));
        // Both endpoints are on the same oriented side after a flip,
        // but the vertex crosses the sheet halfway through the step.
        b.swap(0, 1);
        assert!(!clear_face_flight(a, b));
        b.fill(Vec3::ZERO);
        assert!(!clear_face_flight(a, b));
    }

    fn impact(p: &CcdPair, a: [Vec3; 4], b: [Vec3; 4], turn: bool) -> Option<f32> {
        detect(p, a, b, false, turn)
    }

    fn patch() -> (CcdPair, [Vec3; 4]) {
        let p = CcdPair {
            covered: 0,
            k: [(0, 0), (0, 1), (0, 2), (1, 0)],
            nn: 3,
            xi: 0.002,
        };
        (
            p,
            [
                Vec3::new(-1., 4., -1.),
                Vec3::new(1., 4., -1.),
                Vec3::new(0., 4., 1.),
                Vec3::new(0., 4.001, 0.),
            ],
        )
    }

    #[test]
    fn conservative_advance_cannot_stop_a_certifiably_clear_slide() {
        let (p, mut a) = patch();
        a[3].y = 4.003;
        let mut b = a;
        b[3] += Vec3::new(0.25, -0.0009, 0.);
        let motion = [0, 1, 2, 3].map(|j| b[j] - a[j]);
        assert!(accd(p.nn, a, motion, p.xi).is_some());
        for vel in [false, true] {
            assert!(detect(&p, a, b, vel, false).is_none());
            let mut hit = b;
            hit[3].y = 3.999;
            assert!(detect(&p, a, hit, vel, false).is_some());
        }
    }

    #[test]
    fn rotating_edges_cross_after_initially_opening() {
        let pair = CcdPair {
            covered: 0,
            k: [(0, 0), (0, 1), (0, 2), (0, 3)],
            nn: 2,
            xi: 0.001,
        };
        // At y=0 the moving edge is at z = (0.5 + 0.5t - 3t²) mm.
        // It starts opening, then crosses the x axis at t = 1/2.
        let start = [
            -Vec3::X,
            Vec3::X,
            Vec3::new(0., -1., 0.0005),
            Vec3::new(0., 1., 0.0005),
        ];
        let mut end = start;
        end[2] += Vec3::new(0., 0.5, -0.0055);
        end[3] += Vec3::new(0., 0.5, 0.0065);
        let t = impact(&pair, start, end, false).expect("interior crossing");
        assert!(t > 0.45 && t <= 0.5, "{t}");
        // Same rotation but no slide. The height at the axis only increases.
        end[2].y = -1.;
        end[3].y = 1.;
        assert!(impact(&pair, start, end, false).is_none());
        // The supporting lines cross outside the finite edge.
        let beyond = |mut p: [Vec3; 4]| {
            p[2].x = 1.1;
            p[3].x = 1.1;
            p
        };
        end[2].y += 0.5;
        end[3].y += 0.5;
        assert!(impact(&pair, beyond(start), beyond(end), false).is_none());
    }

    #[test]
    fn sliding_point_can_start_parting_and_cross_a_rotating_triangle() {
        let (p, a) = patch();
        let mut b = a;
        // Initially the triangle is horizontal. The point drifts up,
        // but the right corner rises as the point slides toward it.
        b[3] += Vec3::new(0.08, 0.00001, 0.);
        assert!(impact(&p, a, b, true).is_none());
        b[0].y -= 0.04;
        b[1].y += 0.04;
        assert!(closest(3, b).1.y < 0.);
        assert!(impact(&p, a, b, false).is_none());
        let t = impact(&p, a, b, true).expect("a second approach in the same step");
        assert!(t > 0. && t < 1.);
    }

    #[test]
    fn only_removes_normal_closing_and_preserves_total_momentum() {
        let (p, a) = patch();
        let v = Vec3::new(15., -4., 12.);
        let mut vel = vec![vec![Vec3::ZERO; 3], vec![v]];
        let mut end = vec![a[..3].to_vec(), vec![a[3] + v * 0.0005]];
        let im = vec![vec![1.; 3], vec![0.5]];
        assert!(normal_step(
            &p, a, 0., &mut end, &mut vel, &im, 0.0005, true
        ));
        assert_eq!(vel[1][0].x, v.x);
        assert_eq!(vel[1][0].z, v.z);
        assert!(vel[0].iter().all(|u| u.x == 0. && u.z == 0.));
        let total = vel[0].iter().sum::<Vec3>() + vel[1][0] * 2.;
        assert!(total.distance(v * 2.) < 1e-5);
        assert!(
            vel[0].iter().map(|u| u.length_squared()).sum::<f32>()
                + 2. * vel[1][0].length_squared()
                < 2. * v.length_squared()
        );
        let next = p.k.map(|(v, i)| end[v][i as usize]);
        assert!(closest(3, next).1.y > 0.);
    }

    #[test]
    fn grazing_or_parting_contact_preserves_the_entire_proposal() {
        let (p, a) = patch();
        for y in [0., 1.] {
            let v = Vec3::new(8., y, 0.);
            let mut vel = vec![vec![Vec3::ZERO; 3], vec![v]];
            let mut end = vec![a[..3].to_vec(), vec![a[3] + v * 0.0005]];
            let before = (end.clone(), vel.clone());
            assert!(!normal_step(
                &p,
                a,
                0.,
                &mut end,
                &mut vel,
                &[vec![1.; 3], vec![1.]],
                0.0005,
                true
            ));
            assert_eq!((end, vel), before);
        }
    }

    #[test]
    fn a_single_rounding_residual_does_not_lock_a_sliding_panel() {
        let (p, a) = patch();
        let mut end = vec![a[..3].to_vec(), vec![a[3]]];
        end[0][0].y = end[0][0].y.next_up();
        let mut vel = vec![vec![Vec3::ZERO; 3], vec![Vec3::X * 20.]];
        let before = vel.clone();
        let im = vec![vec![1.; 3], vec![1.]];
        assert!(normal_step(
            &p, a, 0., &mut end, &mut vel, &im, 0.0005, true
        ));
        assert_eq!(vel, before);
        // The first representable move is downward on the triangle.
        // Below 4.0, one ULP is half the size of one above it.
        assert_eq!(end[0][2].y, a[2].y.next_down());
        assert_eq!(end[1][0], a[3]);
        assert!(!normal_step(
            &p, a, 0., &mut end, &mut vel, &im, 0.0005, true
        ));
    }
    // Two generated vehicles at +161.5 to +162 ms. The striker hood
    // crosses a left lamp while the nearest features are edge interiors.
    #[test]
    fn sliding_hood_does_not_pass_through_the_other_lamp() {
        let pair = CcdPair {
            covered: 0,
            k: [(0, 0), (0, 1), (1, 0), (1, 1)],
            nn: 2,
            xi: 0.0005,
        };
        let before = [
            Vec3::new(0.489148587, 0.569022059, 0.512063742),
            Vec3::new(0.340969801, 0.798801064, 0.246286765),
            Vec3::new(0.436437726, 0.652994812, 0.459397584),
            Vec3::new(0.492964715, 0.556890488, 0.402922928),
        ];
        let after = [
            Vec3::new(0.487328559, 0.569634199, 0.517875075),
            Vec3::new(0.341964692, 0.799537778, 0.253357828),
            Vec3::new(0.435432583, 0.652951658, 0.469266057),
            Vec3::new(0.492864877, 0.558023751, 0.41212818),
        ];

        let hit = impact(&pair, before, after, false).expect("re-closing edges");
        assert_eq!(Some(hit), impact(&pair, before, after, true));
        assert!(hit > 0. && hit < 0.31);
        let signed = |x: [Vec3; 4]| {
            let [a, b, c, d] = x.map(|v| v.as_dvec3());
            (b - a).cross(d - c).normalize().dot(c - a)
        };
        assert!(signed(before) * signed(after) < 0.);
        let mut end = vec![after[..2].to_vec(), after[2..].to_vec()];
        let mut vel = end.clone();
        for j in 0..4 {
            vel[j / 2][j % 2] = (after[j] - before[j]) / 0.0005;
        }
        let im = vec![vec![1.; 2]; 2];
        refine(
            &[pair.clone()],
            &[before[..2].to_vec(), before[2..].to_vec()],
            &mut end,
            &mut vel,
            &im,
            0.0005,
            8,
            true,
            |x, p| impact(p, before, p.k.map(|(v, i)| x[v][i as usize]), true),
        );
        let final_pos = pair.k.map(|(v, i)| end[v][i as usize]);
        assert!(signed(before) * signed(final_pos) > 0.);
    }
}

/// One edge tilts by ±`TILT` at its ends while the other, `gap` above it, slides `SLIDE` along it
/// and rises `RISE`: the gap is gap + RISE·t − (SLIDE·TILT/L)·t², parting at the start and
/// crossed at that parabola's root. Reduced from two Kits head on at 100 km/h, whose hood edges sat
/// 0.00008 mm outside their 0.5 mm, passed through each other and stayed hooked.
#[cfg(test)]
mod turn_through_tests {
    use super::*;
    const L: f32 = 0.2;
    const SLIDE: f32 = 0.01;
    const TILT: f32 = 0.02;
    const RISE: f32 = 0.00001;

    #[test]
    fn an_edge_held_at_its_gap_does_not_turn_through() {
        for gap in [0.0004, 0.0005, 0.00050008, 0.0006] {
            let sweep = |tilt: f32| {
                let a = [Vec3::new(-L, 0., 0.), Vec3::new(L, 0., 0.), Vec3::new(0., -L, gap), Vec3::new(0., L, gap)];
                let up = Vec3::new(SLIDE, 0., RISE);
                let d = [Vec3::Z * -tilt, Vec3::Z * tilt, up, up];
                (CcdPair { covered: 0, k: [(0, 0), (0, 1), (1, 0), (1, 1)], nn: 2, xi: 0.0005 }, a, std::array::from_fn(|j| a[j] + d[j]))
            };
            let bend = SLIDE * TILT / L;
            let through = (RISE + (RISE * RISE + 4. * bend * gap).sqrt()) / (2. * bend);
            let (p, a, b) = sweep(TILT);
            // It answers a little early, never late.
            let t = p.crossing(a, b).expect("the exact sweep");
            assert!(t <= through + 1e-4 && t > 0.9 * through, "{gap}: crossed at {t}, not {through}");
            let hit = detect(&p, a, b, true, false);
            assert!(hit.is_some_and(|t| t <= through), "gap {gap}: {hit:?}, crossed at {through}");
            // The control: tilted the other way the gap only grows.
            let (p, a, b) = sweep(-TILT);
            assert!(p.crossing(a, b).is_none(), "control {gap}");
        }
    }
}
