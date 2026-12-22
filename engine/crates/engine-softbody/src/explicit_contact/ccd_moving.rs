//! Unilateral contact on the moving, offset surface. Only a velocity
//! proposal is changed. Keep the original drift start throughout.
//! The entry experiment also brackets finite contacts whose projection
//! starts or ends outside. Tangencies and double crossings without a
//! sign change still require a separate swept test. Isolated impulses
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

// An impact can enter a finite feature during the drift. A change
// in plane side is only a bracket. The root itself must be on the
// triangle or both finite segments, even if the endpoint lies inside.
fn plane(nn: usize, [a, b, c, d]: [DVec3; 4]) -> Option<(DVec3, f64)> {
    let (v, r) = if nn == 3 {
        (c - a, d - a)
    } else {
        (d - c, c - a)
    };
    let n = (b - a).cross(v).try_normalize()?;
    Some((n, n.dot(r)))
}

struct Entry {
    axis: DVec3,
    initial: f64,
    final_gap: f64,
    n: Vec3,
    w: [f32; 4],
}

impl Entry {
    fn row(&self, q: usize, k: [Node; 4], h: f32) -> VRow {
        let s0 = self.initial.abs() as f32;
        VRow {
            q,
            k,
            n: self.n,
            w: self.w,
            l: 0.,
            b: s0 / h,
            s0,
            imp: true,
        }
    }
}

// This tests the root itself, including the case where neither
// endpoint projects onto the finite feature. It is a witness for a
// closing constraint, not a no-crossing proof for multiple roots.
fn entry(
    nn: usize,
    start: [DVec3; 4],
    finish: [DVec3; 4],
    normal_at_hit: bool,
    at: impl Fn(f32) -> [DVec3; 4],
) -> Option<Entry> {
    let (axis, initial) = plane(nn, start)?;
    let (normal, last) = plane(nn, finish)?;
    if initial * last >= 0. || axis.dot(normal) <= 0. {
        return None;
    }
    let (mut lo, mut hi) = (0., 1.);
    for _ in 0..24 {
        let t = (lo + hi) * 0.5;
        let (n, d) = plane(nn, at(t))?;
        if n.dot(axis) <= 0. {
            return None;
        }
        if initial * d > 0. {
            lo = t;
        } else {
            hi = t;
        }
    }
    // Both sides of the final bracket must have a finite witness.
    // A near miss entering just after the crossing must not count.
    frame(nn, at(lo))?;
    let (hit_axis, _, toi_w) = frame(nn, at(hi))?;
    let (w, n) = if nn == 2 && normal_at_hit {
        (toi_w, (initial.signum() * hit_axis).as_vec3())
    } else {
        // The line between the closest finite points at the kick
        // preserves angular momentum without a compensating couple.
        let (w, sep) = crate::explicit_contact::ccd::closest(nn, start.map(|v| v.as_vec3()));
        (w, sep.try_normalize()?)
    };
    if n.dot((axis * initial.signum()).as_vec3()) <= 0. {
        return None;
    }
    Some(Entry {
        axis,
        initial,
        final_gap: last,
        n,
        w,
    })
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
    if let Some(binding) = car.skin_binding(key.1) {
        if let Some(d) = binding.offset(|k| pos((key.0, k)).as_dvec3()) {
            return (car.origin + (pos(key) + d.as_vec3())).as_dvec3();
        }
    }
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
            if let Some(binding) = geo.rotating?[id.0].skin_binding(id.1) {
                *p += binding.offset(|k| y((id.0, k)))?;
                continue;
            }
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

#[path = "ccd_edge_couple.rs"]
mod couple;
use couple::balance;

fn work_island(
    ctx: &Ctx<'_>,
    warm: &Warm,
    col: &Column,
    vel: &State,
) -> std::collections::BTreeSet<Node> {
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
    island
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
        precise: warm.precise,
        first_sphere: None,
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
            // A sliding edge can have a valid witness at both ends
            // but a different material point at contact.
            let normal_at_hit = warm.feature_entry && warm.normal_edge_impulse && pair.nn == 2;
            let first = if normal_at_hit {
                None
            } else {
                frame(pair.nn, start)
            };
            if first.is_none() && !warm.feature_entry {
                continue;
            }
            let finish = pair
                .k
                .map(|k| surface(&geo, &ring, k, |i| (at(end, i), at(vel, i))));
            let last = frame(pair.nn, finish);
            let bracket = first.is_none() || last.is_none();
            let event =
                if let (Some((axis, initial, w)), Some((normal, final_gap, _))) = (first, last) {
                    if initial == 0. || initial * final_gap >= 0. || normal.dot(axis) <= 0. {
                        continue;
                    }
                    Entry {
                        axis,
                        initial,
                        n: (initial.signum() * axis).as_vec3(),
                        w,
                        final_gap,
                    }
                } else if warm.feature_entry {
                    let Some(hit) = entry(pair.nn, start, finish, warm.normal_edge_impulse, |t| {
                        pair.k.map(|k| {
                            surface(&geo, &ring, k, |i| {
                                (at(x0, i).lerp(at(end, i), t), at(vel, i))
                            })
                        })
                    }) else {
                        continue;
                    };
                    hit
                } else {
                    continue;
                };
            let mut row = event.row(q, pair.k, h);
            let Entry {
                axis,
                initial,
                final_gap,
                ..
            } = event;
            let Some(mut tangent) = column(&ctx, &geo, &row, &ring) else {
                continue;
            };
            if normal_at_hit && !balance(&ctx, &mut tangent) {
                continue;
            }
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
                    plane(pair.nn, x).is_some_and(|(n, d)| {
                        n.dot(axis) > 0.
                            && initial * d >= 0.
                            && (bracket || frame(pair.nn, x).is_some())
                    })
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
                let island = work_island(&ctx, warm, &col, vel);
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
                warm.moving_work += after - before;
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
#[path = "ccd_moving_tests.rs"]
mod tests;
