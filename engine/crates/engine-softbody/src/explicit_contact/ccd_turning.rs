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
    let cols = rows
        .iter()
        .map(|r| column(ctx, geo, r, &fans))
        .collect::<Option<Vec<_>>>()?;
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
    for _ in 0..12 {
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
            let gap = held.min(turned);
            if gap.abs() > 0.25 * f64::from(f32::EPSILON) {
                converged = false;
                impulse[j] -= gap / (h * inv[j]);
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
                    pre: u as f32,
                    post: v as f32,
                    impulse: r.l,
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
}
