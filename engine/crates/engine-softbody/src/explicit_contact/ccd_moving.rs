//! Unilateral contact on the moving, offset surface. Only a velocity
//! proposal is changed. Keep the original drift start throughout.
//! Only handle a sign change with both witnesses inside the same
//! finite primitives. Tangencies, double crossings and changes of
//! closest feature require a separate swept test. Isolated impulses
//! are bracketed on the actual f32 endpoint. The iteration limits
//! bound work for coupled contacts, they do not certify separation.
use super::*;

fn frame(nn: usize, [a, b, c, p]: [DVec3; 4]) -> Option<(DVec3, f64, [f32; 4])> {
    let (u, v, r) = if nn == 3 {
        (b - a, c - a, p - a)
    } else {
        (b - a, p - c, c - a)
    };
    let axis = u.cross(v);
    let n = axis.try_normalize()?;
    let s = r.cross(v).dot(axis) / axis.length_squared();
    let t = u.cross(r).dot(axis) / axis.length_squared();
    let weights = if nn == 3 {
        if s < 0. || t < 0. || s + t > 1. {
            return None;
        }
        [s + t - 1., -s, -t, 1.]
    } else {
        if !(0.0..=1.).contains(&s) || !(-1.0..=0.).contains(&t) {
            return None;
        }
        [s - 1., -s, 1. + t, -t]
    };
    Some((n, n.dot(r), weights.map(|w| w as f32)))
}

// Match the actual local-coordinate write, including the fact that
// unaltered nodes retain their original f32 representation.
fn surface(
    geo: &Geometry<'_>,
    ring: &Fans,
    key: Node,
    at_end: impl Fn(Node) -> (Vec3, Vec3),
) -> DVec3 {
    let cars = geo.rotating.unwrap();
    let pos = |key @ (v, i): Node| {
        let car = &cars[v];
        let node = &car.nodes[i as usize];
        let (x, v) = at_end(key);
        if x == car.origin + node.pos && v == node.vel {
            node.pos
        } else {
            x - car.origin
        }
    };
    let car = &cars[key.0];
    let mut d = Vec3::ZERO;
    let scale = car
        .contact_offset
        .get(key.1 as usize)
        .copied()
        .unwrap_or(0.);
    if scale != 0. {
        for ids in ring.get(&key).into_iter().flatten() {
            let [a, b, c] = ids.map(pos);
            d += (b - a).cross(c - a).normalize_or_zero();
        }
    }
    (car.origin + (pos(key) + d.normalize_or_zero() * scale)).as_dvec3()
}

// The finite gradient includes rotation of the face normal as well as
// the offset itself. Match its centred rate by a couple along live edges.
fn centered(
    ctx: &Ctx<'_>,
    geo: &Geometry<'_>,
    ring: &Fans,
    r: &VRow,
    pre: &State,
    post: &State,
    tangent: &Column,
) -> Option<Column> {
    let nn = ctx.pairs[r.q].nn;
    let x = |id| at(ctx.x0, id).as_dvec3();
    let dt = f64::from(ctx.h);
    let gap = |vel: &State, h: f64| -> Option<f64> {
        let y = |id| x(id) + h * at(vel, id).as_dvec3();
        let mut points = [DVec3::ZERO; 4];
        for (p, &id) in points.iter_mut().zip(&r.k) {
            *p = y(id);
            let scale = f64::from(
                *geo.rotating?[id.0]
                    .contact_offset
                    .get(id.1 as usize)
                    .unwrap_or(&0.),
            );
            if scale != 0. {
                let mut sum = DVec3::ZERO;
                for tri in ring.get(&id)? {
                    let [a, b, c] = tri.map(y);
                    sum += (b - a).cross(c - a).try_normalize()?;
                }
                *p += scale * sum.try_normalize()?;
            }
        }
        let (axis, d, _) = frame(nn, points)?;
        Some(d * axis.dot(r.n.as_dvec3()).signum())
    };
    let target = (gap(post, dt)? - gap(pre, -dt)?) / dt;
    let delta = target - speed(tangent, pre) - speed(tangent, post);
    let mut corr = Column::new();
    let mut norm = 0.;
    let v = |id| at(pre, id).as_dvec3() + at(post, id).as_dvec3();
    for tri in r.k.iter().flat_map(|id| ring.get(id).into_iter().flatten()) {
        let [a, b, c] = *tri;
        for (i, j) in [(a, b), (b, c), (c, a)] {
            let dir = (x(i) - x(j)).try_normalize()?;
            let strain = dir.dot(v(i) - v(j));
            norm += strain * strain;
            *corr.entry(i).or_default() += dir * strain;
            *corr.entry(j).or_default() -= dir * strain;
        }
    }
    if norm <= f64::EPSILON {
        return None;
    }
    let scale = delta / norm;
    if corr.values().map(|c| c.length_squared()).sum::<f64>() * scale * scale
        > tangent.values().map(|c| c.length_squared()).sum::<f64>()
    {
        return None;
    }
    let mut grad = tangent.clone();
    for (k, c) in corr {
        *grad.entry(k).or_default() += scale * c;
    }
    Some(grad)
}

#[allow(clippy::too_many_arguments)]
pub(in crate::explicit_contact) fn constrain(
    pairs: &[CcdPair],
    geo: Geometry<'_>,
    x0: &State,
    end: &mut State,
    vel: &mut State,
    im: &[Vec<f32>],
    h: f32,
    pre: &State,
    warm: &mut Warm,
    st: &mut CcdStats,
) {
    let ctx = Ctx {
        pairs,
        x0,
        im,
        h,
        iters: 0,
        newton_e: 0.,
        pressure: false,
    };
    if pairs.is_empty() {
        return;
    }
    let keys = pairs.iter().flat_map(|p| p.k).collect();
    let Some(ring) = fans(&geo, &keys) else {
        return;
    };
    for _ in 0..12 {
        let mut any = false;
        for (q, pair) in pairs.iter().enumerate() {
            if pair.k.iter().all(|&k| at(geo.off, k) == Vec3::ZERO) {
                continue;
            }
            let start = pair.k.map(|k| at(&warm.moving_start, k).as_dvec3());
            let Some((axis, initial, w)) = frame(pair.nn, start) else {
                continue;
            };
            let finish = pair
                .k
                .map(|k| surface(&geo, &ring, k, |i| (at(end, i), at(vel, i))));
            let Some((normal, final_gap, _)) = frame(pair.nn, finish) else {
                continue;
            };
            if initial == 0. || initial * final_gap >= 0. || normal.dot(axis) <= 0. {
                continue;
            }
            let n = (initial.signum() * axis).as_vec3();
            let mut row = VRow {
                q,
                k: pair.k,
                n,
                w,
                l: 0.,
                b: initial.abs() as f32 / h,
                s0: initial.abs() as f32,
                imp: true,
            };
            let Some(tangent) = column(&ctx, &geo, &row, &ring) else {
                continue;
            };
            let mut col = tangent.clone();
            for attempt in 0..6 {
                let inv: f64 = col
                    .iter()
                    .map(|(&k, g)| f64::from(ctx.mi(k)) * g.length_squared())
                    .sum();
                if inv <= 0. {
                    break;
                }
                let proposal = |k: Node, j: f64| {
                    let before = at(vel, k);
                    let g = col.get(&k).copied().unwrap_or_default();
                    let after = (before.as_dvec3() + g * (j * f64::from(ctx.mi(k)))).as_vec3();
                    (at(end, k) + (after - before) * h, after)
                };
                let clear = |j: f64| {
                    let x = pair.k.map(|k| surface(&geo, &ring, k, |i| proposal(i, j)));
                    frame(pair.nn, x).is_some_and(|(n, d, _)| n.dot(axis) > 0. && initial * d >= 0.)
                };
                let mut hi = final_gap.abs() / (f64::from(h) * inv);
                let mut lo = 0.;
                for _ in 0..12 {
                    if clear(hi) {
                        break;
                    }
                    lo = hi;
                    hi *= 2.;
                }
                if !clear(hi) {
                    break;
                }
                for _ in 0..24 {
                    let mid = (lo + hi) * 0.5;
                    if clear(mid) {
                        hi = mid;
                    } else {
                        lo = mid;
                    }
                }
                let j = hi;
                // Include earlier impulses connected through loaded nodes.
                // A separate collision cannot fund this one's work.
                let mut island = col
                    .iter()
                    .filter(|(k, d)| ctx.mi(**k) > 0. && d.length_squared() > 0.)
                    .map(|(&k, _)| k)
                    .collect::<std::collections::BTreeSet<_>>();
                loop {
                    let len = island.len();
                    for keys in warm
                        .touched_next
                        .iter()
                        .map(|k| k.as_slice())
                        .chain(warm.moving_rows.iter().map(Vec::as_slice))
                    {
                        if keys.iter().any(|k| island.contains(k)) {
                            island.extend(
                                keys.iter()
                                    .copied()
                                    .filter(|&k| ctx.mi(k) > 0. && at(vel, k) != at(&warm.vf, k)),
                            );
                        }
                    }
                    if len == island.len() {
                        break;
                    }
                }
                let work = |j: f64, kinetic: bool| {
                    island
                        .iter()
                        .filter(|&&k| ctx.mi(k) > 0.)
                        .map(|&k| {
                            let y = proposal(k, j).1.as_dvec3();
                            let vf = at(&warm.vf, k).as_dvec3();
                            let before = if kinetic { vf } else { at(pre, k).as_dvec3() };
                            0.5 * (y - vf).dot(before + y) / f64::from(ctx.mi(k))
                        })
                        .sum::<f64>()
                };
                let before = work(0., false);
                let after = work(j, false);
                let ke = work(j, true);
                let delta_ke = ke - work(0., true);
                if after > 0. || attempt > 0 {
                    let mut post = vel.to_vec();
                    for &k in col.keys() {
                        post[k.0][k.1 as usize] = proposal(k, j).1;
                    }
                    let Some(grad) = centered(&ctx, &geo, &ring, &row, pre, &post, &tangent) else {
                        break;
                    };
                    let change = grad
                        .iter()
                        .map(|(k, d)| (*d - col.get(k).copied().unwrap_or_default()).length())
                        .fold(0., f64::max);
                    if change > f64::from(f32::EPSILON) {
                        col = grad;
                        continue;
                    }
                }
                if !after.is_finite() || !ke.is_finite() || after > 0. || ke > 0. {
                    break;
                }
                let next: Vec<_> = col.keys().map(|&k| (k, proposal(k, j))).collect();
                for ((v, i), (x, y)) in next {
                    end[v][i as usize] = x;
                    vel[v][i as usize] = y;
                }
                warm.moving_rows.push(
                    col.iter()
                        .filter(|(k, d)| ctx.mi(**k) > 0. && d.length_squared() > 0.)
                        .map(|(&k, _)| k)
                        .collect(),
                );
                row.l = j as f32;
                st.work_rows += after - before;
                st.ke += delta_ke;
                Ctx::keep(&[row], warm, true);
                any = true;
                break;
            }
        }
        if !any {
            break;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::explicit_beams::{ExplicitBeams, ExplicitBeamsSettings, Node, Triangle};

    // A unit XY triangle turns its +Z offset towards a free YZ plate.
    // A -X impulse J on the point at z=1/4 gives a -Y moment J/4.
    // The two unit masses on the X edge take -J/4 and +J/4 in Z.
    // The plate receives +J/3 per corner. Place the plate so J=1/4
    // just reaches contact, by direct rotation of the resulting edge.
    #[test]
    fn turning_point_loads_free_face() {
        let h = 0.0005_f32;
        // The fourth trial has the same forward drift but the opposite
        // incoming half-step. An impulse would add centred work.
        for (rate, prior, hit) in [
            (8., 8., true),
            (-8., -8., false),
            (2., 2., false),
            (8., -8., false),
        ] {
            for reverse in [false, true] {
                let j = 0.25;
                let dx = 1. + h * j;
                let dz = h * (8. - 0.5 * j);
                let gap = 0.25 * dz / dx.hypot(dz) - h * j * (1. + 1. / 3.);
                let center = Vec3::new(gap, 0., 0.25);
                let x = vec![
                    vec![Vec3::ZERO, Vec3::X, Vec3::Y],
                    vec![
                        center - Vec3::Y - Vec3::Z,
                        center + Vec3::Y - Vec3::Z,
                        center + 2. * Vec3::Z,
                    ],
                ];
                let mut cars = vec![ExplicitBeams::empty(ExplicitBeamsSettings::default()); 2];
                let mut free = vec![vec![Vec3::ZERO; 3]; 2];
                free[0][1].z = -rate;
                let mut pre = free.clone();
                pre[0][1].z = -prior;
                let mut end = x.clone();
                for (i, c) in cars.iter_mut().enumerate() {
                    for k in 0..3 {
                        end[i][k] += h * free[i][k];
                        c.nodes.push(Node {
                            pos: end[i][k],
                            vel: free[i][k],
                            mass: 1.,
                            force: Vec3::ZERO,
                            flags: 0,
                            friction: 0.,
                        });
                    }
                    c.triangles.push(Triangle {
                        nodes: [0, 1, 2],
                        wait: 0,
                        idle: 0,
                    });
                }
                cars[0].contact_offset = vec![0.25, 0., 0.];
                let mut off = vec![vec![Vec3::ZERO; 3]; 2];
                off[0][0].z = 0.25;
                let mut warm = Warm {
                    vf: free.clone(),
                    moving_start: x.clone(),
                    ..Default::default()
                };
                warm.moving_start[0][0] += off[0][0];
                let mut v = free.clone();
                let mut pair = CcdPair {
                    nn: 3,
                    k: [(1, 0), (1, 1), (1, 2), (0, 0)],
                    covered: 0,
                    xi: 0.,
                };
                if reverse {
                    pair.k.swap(1, 2);
                }
                let mut stats = CcdStats::default();
                constrain(
                    &[pair],
                    Geometry {
                        off: &off,
                        gap: 0.,
                        rotating: Some(&cars),
                        fresh_only: false,
                    },
                    &x,
                    &mut end,
                    &mut v,
                    &[vec![1.; 3], vec![1.; 3]],
                    h,
                    &pre,
                    &mut warm,
                    &mut stats,
                );
                if !hit {
                    assert_eq!(v, free);
                    assert_eq!(stats.work_rows, 0.);
                    assert_eq!(stats.ke, 0.);
                    assert!(warm.touched_next.is_empty());
                    continue;
                }
                let mut expected = free.clone();
                expected[0][0] = Vec3::new(-j, 0., -j / 4.);
                expected[0][1].z += j / 4.;
                expected[1].fill(Vec3::X * (j / 3.));
                let mut work = 0.;
                for i in 0..2 {
                    for k in 0..3 {
                        assert!((v[i][k] - expected[i][k]).length() < 1e-6, "{v:?}");
                        assert!((end[i][k] - x[i][k] - h * v[i][k]).length() < 1e-7);
                        work +=
                            0.5 * (expected[i][k].length_squared() - free[i][k].length_squared());
                    }
                }
                assert!((stats.ke - f64::from(work)).abs() < 2e-6);
                assert!(work < 0. && (stats.work_rows - f64::from(work)).abs() < 2e-6);
            }
        }
    }

    #[test]
    fn finite_witnesses() {
        let [x, y, z] = [DVec3::X, DVec3::Y, DVec3::Z];
        for d in [-0.125, 0.125] {
            let a = d * z;
            let (n, g, w) = frame(2, [-x, x, a - y, a + y]).unwrap();
            assert_eq!((n, g, w), (z, d, [-0.5, -0.5, 0.5, 0.5]));
            assert!(frame(2, [-x, x, a + y, a + 2. * y]).is_none());
            assert!(frame(2, [x, 2. * x, a - y, a + y]).is_none());
            assert!(frame(2, [-x, x, a - x, a + x]).is_none());
            assert!(frame(3, [DVec3::ZERO, x, y, x + y + a]).is_none());
        }
    }
}
