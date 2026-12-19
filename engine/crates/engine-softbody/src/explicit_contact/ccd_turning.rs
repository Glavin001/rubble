//! A node can be receding while its attached skin is closing.
//! A force on the surface does work on all vertices that turn it.
//! Pull the normal impulse back through the same unit face normals
//! and normalized sum used by edge::contact_offsets_at. Evaluate at
//! the beginning of the drift so the moment arm is the impact offset.
use super::*;
use glam::DVec3;
use std::collections::BTreeMap;

type Column = BTreeMap<Node, DVec3>;

fn pull(x: DVec3, g: DVec3) -> Option<DVec3> {
    let n = x.try_normalize()?;
    Some((g - n * n.dot(g)) / x.length())
}

#[path = "ccd_moving.rs"]
pub(in crate::explicit_contact) mod moving;
#[path = "ccd_sweep.rs"]
mod sweep;
pub(super) use sweep::swept;

// Visit the live outer faces once for the whole group of contacts.
type Fans = BTreeMap<Node, Vec<[Node; 3]>>;
fn fans(geo: &Geometry<'_>, used: &HashSet<Node>) -> Option<Fans> {
    let mut fans = Fans::new();
    for (v, car) in geo.rotating?.iter().enumerate() {
        if car.contact_offset.is_empty() {
            continue;
        }
        for (t, tri) in car.triangles.iter().enumerate() {
            if car.tri_dead.get(t).copied().unwrap_or(false)
                || car.tri_anti_only(t)
                || !car.tri_outer.get(t).copied().unwrap_or(true)
            {
                continue;
            }
            let ids = tri.nodes.map(|k| (v, k));
            for id in ids {
                if used.contains(&id) {
                    fans.entry(id).or_default().push(ids);
                }
            }
        }
    }
    Some(fans)
}

fn column(ctx: &Ctx<'_>, geo: &Geometry<'_>, r: &VRow, fans: &Fans) -> Option<Column> {
    let mut col = Column::new();
    for (&key @ (v, i), w) in r.k.iter().zip(r.w) {
        if w == 0. || ctx.mi(key) == 0. {
            continue;
        }
        let axis = r.n.as_dvec3() * f64::from(w);
        *col.entry(key).or_default() += axis;
        let car = &geo.rotating?[v];
        if let Some(binding) = car.skin_binding(i) {
            let reaction = binding.reaction(|k| at(ctx.x0, (v, k)).as_dvec3(), axis)?;
            for (id, d) in binding.nodes.into_iter().zip(reaction) {
                *col.entry((v, id)).or_default() += d;
            }
            continue;
        }
        let offset = f64::from(*car.contact_offset.get(i as usize).unwrap_or(&0.));
        if offset == 0. {
            continue;
        }
        let mut sum = DVec3::ZERO;
        let mut star = Vec::new();
        for &ids in fans.get(&key)? {
            let [a, b, c] = ids.map(|k| at(ctx.x0, k).as_dvec3());
            let u = b - a;
            let v = c - a;
            let area = u.cross(v);
            sum += area.try_normalize()?;
            star.push((ids, u, v, area));
        }
        // A changed fan cannot stand in for the held geometry.
        if (sum.try_normalize()? * offset - at(geo.off, key).as_dvec3()).length()
            > f64::from(f32::EPSILON)
        {
            return None;
        }
        let dn = pull(sum, axis)? * offset;
        for ([a, b, c], u, v, area) in star {
            let k = pull(area, dn)?;
            let f = v.cross(k);
            let g = k.cross(u);
            *col.entry(b).or_default() += f;
            *col.entry(c).or_default() += g;
            *col.entry(a).or_default() -= f + g;
        }
    }
    Some(col)
}

fn speed(col: &Column, vel: &State) -> f64 {
    col.iter().map(|(&k, d)| d.dot(at(vel, k).as_dvec3())).sum()
}

// Finite rotation across both half velocities. A centred tangent can
// report positive work even when the actual surface stayed on the plane.
// Apply a discrete chain rule separately on each fan. Along an edge the
// correction is an equal opposite pair, hence no net force or moment.
fn discrete(
    ctx: &Ctx<'_>,
    geo: &Geometry<'_>,
    fans: &Fans,
    row: &VRow,
    pre: &State,
    post: &State,
    fraction: f64,
) -> Option<Column> {
    let mut result = Column::new();
    let h = f64::from(ctx.h);
    for (i, &key @ (v, k)) in row.k.iter().enumerate() {
        if row.w[i] == 0. || ctx.mi(key) == 0. {
            continue;
        }
        let mut single = VRow { w: [0.; 4], ..*row };
        single.w[i] = row.w[i];
        let col = column(ctx, geo, &single, fans)?;
        for (&id, &d) in &col {
            *result.entry(id).or_default() += d;
        }
        let offset = f64::from(
            *geo.rotating?[v]
                .contact_offset
                .get(k as usize)
                .unwrap_or(&0.),
        );
        if offset == 0. {
            continue;
        }
        let axis = row.n.as_dvec3() * f64::from(row.w[i]);
        let x = |id| at(ctx.x0, id).as_dvec3();
        let d = |id| at(pre, id).as_dvec3() + at(post, id).as_dvec3();
        let faces = fans.get(&key)?;
        let turned = |velocity: &State, dt: f64| -> Option<DVec3> {
            if let Some(binding) = geo.rotating?[v].skin_binding(k) {
                return binding.offset(|i| x((v, i)) + dt * at(velocity, (v, i)).as_dvec3());
            }
            let mut sum = DVec3::ZERO;
            for tri in faces {
                let [a, b, c] = tri.map(|id| x(id) + dt * at(velocity, id).as_dvec3());
                sum += (b - a).cross(c - a).try_normalize()?;
            }
            Some(sum.try_normalize()? * offset)
        };
        // Use the derivative at the active point of the outgoing
        // path. For initial tangency the forward interval tends to
        // zero. The incoming interval still spans the prior step.
        let target = if fraction == 0. {
            axis.dot(at(pre, key).as_dvec3() + (turned(post, 0.)? - turned(pre, -h)?) / h)
                + speed(&col, post)
        } else {
            let origin = turned(post, 0.)?;
            axis.dot(
                d(key)
                    + ((turned(post, h * fraction)? - origin) / fraction
                        + (origin - turned(pre, -h)?))
                        / h,
            )
        };
        let delta = target - speed(&col, pre) - speed(&col, post);
        if !delta.is_finite() {
            return None;
        }
        if delta.abs() <= f64::EPSILON {
            continue;
        }
        // C dot (pre + post) = sum of squared axial speeds. A
        // rigid fan cannot supply a correction. Decline a singular
        // update or one larger than the original reaction.
        let mut corr = Column::new();
        let mut den = 0.;
        for &[a, b, c] in faces {
            for (l, r) in [(a, b), (b, c), (c, a)] {
                let n = (x(l) - x(r)).try_normalize()?;
                let strain = n.dot(d(l) - d(r));
                den += strain * strain;
                *corr.entry(l).or_default() += n * strain;
                *corr.entry(r).or_default() -= n * strain;
            }
        }
        if !den.is_finite() || den <= f64::EPSILON {
            return None;
        }
        let scale = delta / den;
        if corr.values().map(|c| c.length_squared()).sum::<f64>() * scale * scale
            > col.values().map(|c| c.length_squared()).sum::<f64>()
        {
            return None;
        }
        for (id, c) in corr {
            *result.entry(id).or_default() += c * scale;
        }
    }
    Some(result)
}

#[allow(clippy::too_many_arguments)]
pub(super) fn solve(
    ctx: &Ctx<'_>,
    geo: &Geometry<'_>,
    rows: &mut [VRow],
    used: &mut HashSet<Node>,
    base: &State,
    x1: &State,
    pre: &State,
    post: &mut State,
    end: &mut State,
    stats: &mut CcdStats,
) -> Option<Vec<Vec<Vec3>>> {
    let fans = fans(geo, used)?;
    let mut cols = rows
        .iter()
        .map(|r| column(ctx, geo, r, &fans))
        .collect::<Option<Vec<_>>>()?;
    let tangent = cols.clone();
    let mut inv = Vec::new();
    for col in &cols {
        let eff = col
            .iter()
            .map(|(&k, d)| d.length_squared() * f64::from(ctx.mi(k)))
            .sum::<f64>();
        if !eff.is_finite() || eff <= 0. {
            return None;
        }
        inv.push(eff);
        used.extend(col.keys().copied().filter(|&k| ctx.mi(k) > 0.));
    }
    // Solve only velocities. Each trial derives positions from the same
    // original free drift. The caller certifies every redirected pair.
    let mut impulse = vec![0.; rows.len()];
    let h = f64::from(ctx.h);
    let mut withdraw = vec![false; rows.len()];
    let mut interior = vec![false; rows.len()];
    let mut secant = vec![false; rows.len()];
    for _ in 0..24 {
        let mut dv = Column::new();
        for (col, &j) in cols.iter().zip(&impulse) {
            for (&k, d) in col {
                *dv.entry(k).or_default() += *d * (j * f64::from(ctx.mi(k)));
            }
        }
        for (k @ (v, i), d) in dv {
            let y = (at(base, k).as_dvec3() + d).as_vec3();
            post[v][i as usize] = y;
            end[v][i as usize] = at(x1, k) + (y - at(base, k)) * ctx.h;
        }
        let rotated = geo.rotated(end)?;
        let mut converged = true;
        for (j, r) in rows.iter().enumerate() {
            let separation = |off: &State| -> f64 {
                let origin = at(end, r.k[0]).as_dvec3();
                r.k.iter()
                    .zip(r.w)
                    .map(|(&k, w)| {
                        f64::from(w)
                            * r.n
                                .as_dvec3()
                                .dot(at(end, k).as_dvec3() - origin + at(off, k).as_dvec3())
                    })
                    .sum()
            };
            let held = separation(geo.off);
            let turned = separation(&rotated);
            if !held.is_finite() || !turned.is_finite() {
                return None;
            }
            // A held normal can predict closure even when its live fan
            // turns clear. Try releasing that constraint if its discrete
            // reaction would inject energy. The caller must then certify
            // the moving surface throughout the drift, including relists.
            if secant[j]
                && impulse[j] > 0.
                && held < turned
                && turned > 0.
                && speed(&cols[j], pre) + speed(&cols[j], post) > 0.
            {
                withdraw[j] = true;
            }
            // A fan can turn clear at the end while initially closing.
            // The tangent gives the initial contact velocity. Require
            // the resulting path to pass the independent sweep as well.
            let approach = h * (f64::from(r.b) + speed(&tangent[j], post));
            let limit = if withdraw[j] {
                turned
            } else {
                held.min(turned)
            };
            let start = h * f64::from(r.b);
            // In the quadratic model g(t) = start + v t + curve t²,
            // min g(t)/t is interior only if curve > start. Refine
            // against the actual fan. The sweep verifies every case.
            let curve = turned - approach;
            let (probe, t) = if start <= f64::from(f32::EPSILON) {
                (approach, 0.)
            } else if curve > start {
                sweep::interior(ctx, geo, &fans, r, end)?
            } else {
                (limit, 1.)
            };
            let gap = limit.min(probe);
            if impulse[j] == 0. && gap >= 0. {
                continue;
            }
            // Near closure, re-evaluate an apparently active source of
            // energy with finite rotation. Use the new gradient for both
            // the applied reaction and work. Recheck the whole trial.
            let active_source = gap.abs() < f64::from(f32::EPSILON)
                && speed(&cols[j], pre) + speed(&cols[j], post) > 0.;
            if impulse[j] > 0. && (secant[j] || active_source) {
                // If even a full-step secant counts post-contact withdrawal
                // as positive work, limit the outgoing interval to the
                // interior contact. Resolve ties within the gap solver's
                // precision at the endpoint to avoid switching back and forth.
                if secant[j] && active_source && gap + 0.25 * f64::from(f32::EPSILON) < limit {
                    interior[j] = true;
                }
                secant[j] = true;
                let fraction = if (interior[j] || t == 0.) && gap < limit {
                    t
                } else {
                    1.
                };
                let next = discrete(ctx, geo, &fans, r, pre, post, fraction)?;
                // Require gradient convergence below single-precision roundoff.
                let changed = next
                    .iter()
                    .any(|(key, d)| (*d - cols[j][key]).length() > f64::EPSILON.sqrt() / 16.);
                if changed {
                    cols[j] = next;
                    converged = false;
                }
            }
            if gap.abs() > 0.25 * f64::from(f32::EPSILON) {
                converged = false;
                impulse[j] = (impulse[j] - gap / (h * inv[j])).max(0.);
            } else if impulse[j] > 0.
                && secant[j]
                && speed(&cols[j], pre) + speed(&cols[j], post) > 0.
            {
                // Project residual positive work towards zero, with
                // at least one relative f32 spacing so the stored
                // velocity can change.
                // Recheck both geometry and passivity on the next trial.
                let correction = (speed(&cols[j], pre) + speed(&cols[j], post)) / inv[j];
                impulse[j] =
                    (impulse[j] - correction.max(impulse[j] * f64::from(f32::EPSILON))).max(0.);
                converged = false;
            }
        }
        if !converged {
            continue;
        }
        // Check the actual rounded velocity changes as well as each
        // generalized reaction. No credit from earlier passes or rows.
        let work = used
            .iter()
            .map(|&k| {
                let v = at(post, k).as_dvec3();
                (v - at(base, k).as_dvec3()).dot(v + at(pre, k).as_dvec3()) / f64::from(ctx.mi(k))
            })
            .sum::<f64>();
        if !work.is_finite() || work > 0. {
            return None;
        }
        for ((r, col), j) in rows.iter_mut().zip(&cols).zip(impulse) {
            let u = speed(col, pre);
            let v = speed(col, post);
            let work = 0.5 * j * (u + v);
            if j == 0. {
                r.l = 0.;
                continue;
            }
            if !(j > 0. && j.is_finite() && work <= 0. && speed(col, base) + v <= 0.) {
                return None;
            }
            r.l = j as f32;
            if work < stats.largest_loss.map_or(0., |l| l.work) {
                stats.largest_loss = Some(super::super::super::ccd::ContactLoss {
                    nodes: r.k,
                    weights: r.w,
                    split: ctx.pairs[r.q].nn,
                    normal: r.n.to_array(),
                    prior: 0.,
                    pre: u,
                    post: v,
                    impulse: j,
                    work,
                });
            }
        }
        return Some(rotated);
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::explicit_beams::{ExplicitBeams, ExplicitBeamsSettings, Triangle};

    #[test]
    fn offset_impulse_preserves_force_moment_and_work() {
        // A right triangle lying in XY. A +X impulse at (0,0,1/4)
        // requires +Y moment 1/4. On the unit X edge this is the
        // couple +Z/4 at the origin and -Z/4 at the far end.
        let mut car = ExplicitBeams::empty(ExplicitBeamsSettings::default());
        car.contact_offset = vec![0.25, 0., 0.];
        car.triangles.push(Triangle {
            nodes: [0, 1, 2],
            wait: 0,
            idle: 0,
        });
        let x = [vec![Vec3::ZERO, Vec3::X, 2. * Vec3::Y], vec![Vec3::ZERO; 3]];
        let off = [
            vec![0.25 * Vec3::Z, Vec3::ZERO, Vec3::ZERO],
            vec![Vec3::ZERO; 3],
        ];
        let ctx = Ctx {
            pairs: &[],
            x0: &x,
            im: &[vec![1.; 3], vec![0.; 3]],
            h: 0.0005,
            iters: 0,
            newton_e: 0.,
            pressure: false,
            precise: false,
            first_sphere: None,
        };
        let r = VRow {
            q: 0,
            k: [(1, 0), (1, 1), (1, 2), (0, 0)],
            n: Vec3::X,
            w: [-1., 0., 0., 1.],
            s0: 0.,
            b: 0.,
            l: 0.,
            imp: false,
        };
        let used = HashSet::from([(0, 0)]);
        let cars = [car];
        let geo = Geometry {
            off: &off,
            gap: 0.0005,
            fresh_only: false,
            rotating: Some(&cars),
        };
        let ring = fans(&geo, &used).unwrap();
        let col = column(&ctx, &geo, &r, &ring).unwrap();
        assert_eq!(col[&(0, 0)], DVec3::X + 0.25 * DVec3::Z);
        assert_eq!(col[&(0, 1)], -0.25 * DVec3::Z);
        assert_eq!(col[&(0, 2)], DVec3::ZERO);
        // Translation -1 and rotation +8 around Y give +1 m/s at
        // the surface even though the centre is moving away.
        let v = [x[0]
            .iter()
            .map(|&p| -Vec3::X + 8. * Vec3::Y.cross(p))
            .collect()];
        assert_eq!(speed(&col, &v), 1.);
        assert!(column(&ctx, &geo, &r, &Fans::new()).is_none());
        assert!(pull(DVec3::ZERO, DVec3::X).is_none());
    }

    #[test]
    fn finite_rotation_keeps_a_stationary_surface_passive() {
        // A triangle with edges Y and (3,0,z). As z changes from
        // 4 to 9/4, its unit normal's Z component goes from -3/5 to
        // -4/5. Lifting the origin by 1/16 keeps the point 5/16 out
        // on the same plane. The tangent alone gives +0.01 J per N s.
        let mut car = ExplicitBeams::empty(ExplicitBeamsSettings::default());
        car.contact_offset = vec![5. / 16., 0., 0.];
        car.triangles.push(Triangle {
            nodes: [0, 1, 2],
            wait: 0,
            idle: 0,
        });
        let cars = [car];
        let a = Vec3::Z * 3. / 16.;
        let x = [
            vec![a, a + Vec3::Y, a + Vec3::new(3., 0., 4.)],
            vec![Vec3::ZERO; 3],
        ];
        let off = [
            vec![Vec3::new(0.25, 0., -3. / 16.), Vec3::ZERO, Vec3::ZERO],
            vec![Vec3::ZERO; 3],
        ];
        let geo = Geometry {
            off: &off,
            gap: 0.0005,
            fresh_only: false,
            rotating: Some(&cars),
        };
        let ctx = Ctx {
            pairs: &[],
            x0: &x,
            im: &[vec![1.; 3], vec![0.; 3]],
            h: 1.,
            iters: 0,
            newton_e: 0.,
            pressure: false,
            precise: false,
            first_sphere: None,
        };
        let row = VRow {
            q: 0,
            k: [(1, 0), (1, 1), (1, 2), (0, 0)],
            n: Vec3::Z,
            w: [-1., 0., 0., 1.],
            s0: 0.,
            b: 0.,
            l: 0.,
            imp: false,
        };
        let ring = fans(&geo, &HashSet::from([(0, 0)])).unwrap();
        let pre = vec![vec![Vec3::ZERO; 3]; 2];
        let mut post = pre.clone();
        post[0].fill(Vec3::Z / 16.);
        let initial = column(&ctx, &geo, &row, &ring).unwrap();
        assert_eq!(
            discrete(&ctx, &geo, &ring, &row, &pre, &post, 1.).unwrap(),
            initial
        );
        post[0][2].z -= 7. / 4.;
        assert!((speed(&initial, &post) - 0.01).abs() < 1e-14);
        let col = discrete(&ctx, &geo, &ring, &row, &pre, &post, 1.).unwrap();
        assert!(speed(&col, &post).abs() < 1e-14);
        let force: DVec3 = col.values().copied().sum();
        let moment: DVec3 = col
            .iter()
            .map(|(&id, f)| at(&x, id).as_dvec3().cross(*f))
            .sum();
        assert!(force.distance(DVec3::Z) < 1e-14);
        assert!(moment.distance(-0.25 * DVec3::Y) < 1e-14);

        // Double the speeds. At half time the same surface is back on
        // the plane. At the endpoint it has withdrawn: the slanted edge
        // is now (3,0,1/2) and the origin is at 5/16. Averaging the
        // entire drift would incorrectly include that positive work.
        let twice = post
            .iter()
            .map(|v| v.iter().map(|x| 2. * *x).collect())
            .collect::<Vec<_>>();
        let half = discrete(&ctx, &geo, &ring, &row, &pre, &twice, 0.5).unwrap();
        let full = discrete(&ctx, &geo, &ring, &row, &pre, &twice, 1.).unwrap();
        let withdrawal = 5. / 16. - 15. / (16. * 9.25_f64.sqrt());
        assert!((speed(&full, &twice) - withdrawal).abs() < 1e-14);
        assert!(speed(&half, &twice).abs() < 1e-14);
        let half_force: DVec3 = half.values().copied().sum();
        let half_moment: DVec3 = half
            .iter()
            .map(|(&id, f)| at(&x, id).as_dvec3().cross(*f))
            .sum();
        assert!(half_force.distance(force) < 1e-14);
        assert!(half_moment.distance(moment) < 1e-14);

        // Reverse the finite turn, then stop. The incoming offset has
        // zero net normal travel even though its final tangent is closing.
        let incoming = post
            .iter()
            .map(|v| v.iter().map(|x| -*x).collect())
            .collect::<Vec<_>>();
        assert!((speed(&initial, &incoming) + 0.01).abs() < 1e-14);
        let tangent = discrete(&ctx, &geo, &ring, &row, &incoming, &pre, 0.).unwrap();
        assert!(speed(&tangent, &incoming).abs() < 1e-14);
    }
}
