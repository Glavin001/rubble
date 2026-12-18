//! Independent frictionless impacts on the held collision skin.
//!
//! The projection of the offsets on the *bare* closest normal need not
//! represent the actual contact point. In particular, a diagonal can
//! predict a second, oblique impulse behind a flat supporting face.
//! Try the scalar solution for each independent normal first. Accept it
//! only with a separating plane for each potentially affected pair.
//! No velocity changes until the whole candidate has been certified.
#[path = "ccd_turning.rs"]
mod turning;

use super::{CcdPair, CcdStats, Ctx, VRow, Vec3, Warm};
use std::collections::HashSet;

type Node = (usize, u32);
type State = [Vec<Vec3>];

pub(in super::super) struct Geometry<'a> {
    pub off: &'a State,
    pub gap: f32,
    pub rotating: Option<&'a [crate::explicit_beams::ExplicitBeams]>,
}

impl Geometry<'_> {
    // Use the same local coordinates as the final position write and
    // the same live triangles as the next contact pass. The intermediate
    // iterates do not integrate forces, break links or update any node.
    fn rotated(&self, end: &State) -> Option<Vec<Vec<Vec3>>> {
        Some(
            self.rotating?
                .iter()
                .enumerate()
                .map(|(v, car)| {
                    if car.contact_offset.is_empty() {
                        return self.off[v].clone();
                    }
                    super::super::edge::contact_offsets_at(car, |i| end[v][i] - car.origin)
                })
                .collect(),
        )
    }
}

fn at(x: &State, (v, i): Node) -> Vec3 {
    x[v][i as usize]
}

fn supported(p: &CcdPair, x: &State, off: &State, n: Vec3, gap: f32) -> bool {
    let n = n.as_dvec3();
    p.k[..p.nn].iter().all(|&a| {
        p.k[p.nn..].iter().all(|&b| {
            let d = (at(x, b).as_dvec3() - at(x, a).as_dvec3()).dot(n);
            let thickness =
                at(off, a).as_dvec3().dot(n).max(0.) - at(off, b).as_dvec3().dot(n).min(0.);
            d >= f64::from(gap) && d >= thickness - f64::from(f32::EPSILON)
        })
    })
}

impl Ctx<'_> {
    // Return a row only for a direct vertex impact or a point reaching
    // the interior of a stationary triangle. No arbitrary edge normals.
    fn witness(&self, q: usize, off: &State, base: &State, gap: f32) -> Option<VRow> {
        let p = &self.pairs[q];
        let k = p.k;
        let a = k.map(|i| at(self.x0, i));
        let skin = [0, 1, 2, 3].map(|i| a[i] + at(off, k[i]));
        let v = k.map(|i| at(base, i));
        let (w, n) = if p.nn == 3
            && k[..3]
                .iter()
                .all(|&i| self.mi(i) == 0. && at(base, i) == Vec3::ZERO && at(off, i) == Vec3::ZERO)
        {
            let normal = (a[1] - a[0]).cross(a[2] - a[0]).try_normalize()?;
            // At exact touch the offset point has no side. The bare
            // point must still have a strict supporting plane below.
            let side = (a[3] - a[0]).dot(normal).signum();
            let d = (skin[3] - a[0]).dot(normal);
            let point = skin[3] - v[3] * (d / v[3].dot(normal));
            let (w, miss) = super::closest(3, [a[0], a[1], a[2], point]);
            if !point.is_finite() || miss.length() > 4. * f32::EPSILON {
                return None;
            }
            (w, normal * side)
        } else {
            let (w, _) = super::closest(p.nn, skin);
            let i = w.iter().position(|&x| x == -1.)?;
            let j = w.iter().position(|&x| x == 1.)?;
            let n = (a[j] - a[i]).try_normalize()?;
            let d = skin[j] - skin[i];
            let dv = v[j] - v[i];
            // Both the momentum arm and the approach must be normal.
            if d.cross(n).length() + self.h * dv.cross(n).length() > f32::EPSILON {
                return None;
            }
            // Closest-point arithmetic can leave cancelling residues
            // beside an exact unit weight. They must not reserve those
            // neighbours and prevent their own simultaneous contact.
            let mut vertex = [0.; 4];
            vertex[i] = -1.;
            vertex[j] = 1.;
            (vertex, n)
        };
        let s0 = (0..4).map(|j| w[j] * n.dot(a[j] - a[0])).sum::<f32>();
        let width = -(0..4).map(|j| w[j] * n.dot(at(off, k[j]))).sum::<f32>();
        if width <= gap || !supported(p, self.x0, off, n, gap) {
            return None;
        }
        let mut r = VRow {
            q,
            k,
            w,
            n,
            b: (s0 - width).max(0.) / self.h,
            l: 0.,
            s0,
            imp: true,
        };
        let inv = (0..4).map(|j| self.mi(k[j]) * w[j] * w[j]).sum::<f32>();
        r.l = -(Self::normal(&r, base) + r.b) / inv;
        r.l.is_finite().then_some(r)
    }
}

#[allow(clippy::too_many_arguments)]
pub(in super::super) fn project(
    pairs: &[CcdPair],
    x0: &State,
    x1: &mut State,
    vel: &mut State,
    im: &[Vec<f32>],
    h: f32,
    st: &mut CcdStats,
    collide: &dyn Fn(&State) -> Vec<(usize, f32)>,
    pre: &State,
    warm: &mut Warm,
    geometry: Geometry,
) -> bool {
    let Geometry { off, gap, .. } = geometry;
    if pre.is_empty()
        || pairs.is_empty()
        || !pairs.iter().any(|p| p.xi > gap && p.k[0].0 != p.k[p.nn].0)
    {
        return false;
    }
    let ctx = Ctx {
        pairs,
        x0,
        im,
        h,
        iters: 0,
        newton_e: 0.,
        pressure: false,
    };
    let hits = collide(x1);
    // A response can enlarge the swept bounds. Retest all new candidates
    // on these paths before accepting a relist, including after a wall hit.
    let certified = |q: usize, end: &State, axes: &[Vec3], rotated: Option<&State>| {
        let p = &pairs[q];
        p.k[0].0 != p.k[p.nn].0
            && p.k.iter().all(|&(v, _)| v < off.len())
            && p.xi > gap
            && axes.iter().any(|&axis| {
                [axis, -axis].into_iter().any(|n| {
                    supported(p, x0, off, n, gap)
                        && rotated.is_none_or(|o| supported(p, end, o, n, gap))
                        && (supported(p, end, off, n, gap)
                            || (rotated.is_some() && turning::swept(&geometry, p, x0, end, n)))
                })
            })
    };
    if !warm.support_axes.is_empty() {
        let rotated = geometry.rotated(x1);
        return hits
            .iter()
            .all(|&(q, _)| certified(q, x1, &warm.support_axes, rotated.as_deref()));
    }
    let mut rows = Vec::new();
    let mut used = HashSet::new();
    let mut coupled = false;
    for &(q, _) in &hits {
        let p = &pairs[q];
        if p.k[0].0 == p.k[p.nn].0 || p.k.iter().any(|&(v, _)| v >= off.len()) || p.xi <= gap {
            return false;
        }
        if let Some(mut r) = ctx.witness(q, off, vel, gap).filter(|r| r.l > 0.) {
            let moving = |i: usize| r.w[i] != 0. && ctx.mi(r.k[i]) > 0.;
            if (0..4).any(|i| moving(i) && used.contains(&r.k[i])) {
                continue;
            }
            // A beam may load an already touching point from rest.
            // Never turn a separating approach into a fresh impact.
            let u = Ctx::normal(&r, pre);
            if u > 0. && geometry.rotating.is_some() {
                coupled = true;
            } else if u > 0. || (u == 0. && r.b > 0.) {
                return false;
            }
            r.imp = u < 0. && !warm.touched_prev.contains(&r.k);
            used.extend((0..4).filter(|&i| moving(i)).map(|i| r.k[i]));
            rows.push(r);
        }
    }
    if rows.is_empty() || (coupled && warm.vf != vel) {
        return false;
    }
    let mut post = vel.to_vec();
    let mut end = x1.to_vec();
    let mut attempts = 0;
    let mut trial = *st;
    let rotated = if coupled {
        // The free drift can miss on held offsets but hit as the
        // surrounding fan turns. Add these witnesses to the same solve
        // before applying any impulses. Include them in certification.
        let Some(free) = geometry.rotated(x1) else {
            return false;
        };
        for (q, p) in pairs.iter().enumerate() {
            if p.k[0].0 == p.k[p.nn].0 || p.xi <= gap || p.k.iter().any(|k| k.0 >= off.len()) {
                continue;
            }
            let Some(mut r) = ctx.witness(q, off, vel, gap) else {
                continue;
            };
            let moving = |i: usize| r.w[i] != 0. && ctx.mi(r.k[i]) > 0.;
            if (0..4).any(|i| moving(i) && used.contains(&r.k[i])) {
                continue;
            }
            let sep = (0..4)
                .map(|i| r.w[i] * r.n.dot(at(x1, r.k[i]) - at(x1, r.k[0]) + at(&free, r.k[i])))
                .sum::<f32>();
            if sep >= 0. {
                continue;
            }
            r.imp = Ctx::normal(&r, pre) < 0. && !warm.touched_prev.contains(&r.k);
            used.extend((0..4).filter(|&i| moving(i)).map(|i| r.k[i]));
            rows.push(r);
        }
        let Some(o) = turning::solve(
            &ctx, &geometry, &mut rows, &mut used, vel, x1, pre, &mut post, &mut end, &mut trial,
        ) else {
            return false;
        };
        Some(o)
    } else {
        loop {
            let l = rows.iter().map(|r| r.l).collect::<Vec<_>>();
            ctx.velocities(&rows, &l, 1., vel, &mut post);
            for &(v, i) in &used {
                let key = (v, i);
                end[v][i as usize] = at(x1, key) + (at(&post, key) - at(vel, key)) * h;
            }
            let Some(o) = geometry.rotated(&end) else {
                break None;
            };
            // Include outward rotation before the next step recomputes
            // normals. Retain the held-offset bound. Outward rotation
            // can require a receding *node* to keep the surface stationary.
            // Decline if that would add kinetic energy or centred work.
            let mut converged = true;
            for r in &mut rows {
                let width = |skin: &State| {
                    -(0..4)
                        .map(|j| r.w[j] * r.n.dot(at(skin, r.k[j])))
                        .sum::<f32>()
                };
                let target = width(&o).max(width(off));
                let allowance = r.s0.max(width(off)) - target;
                if allowance < h * Ctx::normal(r, pre).max(Ctx::normal(r, vel)) {
                    return false;
                }
                if (allowance - r.b * h).abs() > f32::EPSILON * 0.25 {
                    let inv = (0..4)
                        .map(|j| ctx.mi(r.k[j]) * r.w[j] * r.w[j])
                        .sum::<f32>();
                    r.b = allowance / h;
                    r.l = -(Ctx::normal(r, vel) + r.b) / inv;
                    if !r.l.is_finite() || r.l <= 0. {
                        return false;
                    }
                    converged = false;
                }
            }
            if converged {
                break Some(o);
            }
            attempts += 1;
            if attempts >= 8 {
                return false;
            }
        }
    };
    // Test the complete drift including all newly redirected paths.
    // Held projections are affine. Certify a retreating fan separately.
    let next = collide(&end);
    let axes = rows.iter().map(|r| r.n).collect::<Vec<_>>();
    if !hits
        .iter()
        .chain(&next)
        .map(|&(q, _)| q)
        .chain(rows.iter().map(|r| r.q))
        .all(|q| certified(q, &end, &axes, rotated.as_deref()))
    {
        return false;
    }
    warm.support_axes = axes;
    if coupled {
        if warm.measure_rows {
            *st = trial;
        }
    } else if warm.measure_rows {
        ctx.record_work(&rows, pre, vel, &post, warm, st);
    }
    st.rounds += 1;
    st.hits += hits.len() as u64;
    for key @ (v, i) in used {
        vel[v][i as usize] = at(&post, key);
        x1[v][i as usize] = at(&end, key);
    }
    Ctx::keep(&rows, warm, true)
}

#[cfg(test)]
mod tests {
    use super::*;

    // Two opposed corners of 1 and 3 kg. The free gap is 1/32 m.
    // In 1/512 s at 32 m/s they would close twice that far. The
    // correction is 16 / (1 + 1/3) = 12 N s. Permuting the axes
    // cannot change the momentum or the removed energy of 288 J.
    fn trial(n: Vec3, tangent: Vec3, slide: bool, obstruction: bool) {
        let p = CcdPair {
            covered: 0,
            k: [(0, 0), (0, 1), (1, 0), (1, 1)],
            nn: 2,
            xi: 1. / 32.,
        };
        let pairs = [p];
        let x = vec![vec![-n / 32., -n + tangent], vec![n / 32., n + tangent]];
        let o = vec![vec![n / 64., Vec3::ZERO], vec![-n / 64., Vec3::ZERO]];
        let im = vec![vec![1.; 2], vec![1. / 3.; 2]];
        let v = 32. * n + if slide { tangent } else { Vec3::ZERO };
        let base = vec![vec![v; 2], vec![Vec3::ZERO; 2]];
        let h = 1. / 512.;
        let mut end = x.clone();
        for a in &mut end[0] {
            *a += h * v;
        }
        if obstruction {
            // Another endpoint sweeps past the proposed contact plane.
            // A solution at the two corners alone cannot certify this edge.
            end[1][1] = -n + tangent;
        }
        let proposed = end.clone();
        let mut vel = base.clone();
        let mut warm = Warm::default();
        let mut st = CcdStats::default();
        let detected = |_: &State| vec![(0, 0.5)];
        let ok = project(
            &pairs,
            &x,
            &mut end,
            &mut vel,
            &im,
            h,
            &mut st,
            &detected,
            &base,
            &mut warm,
            Geometry {
                off: &o,
                gap: 0.0005,
                rotating: None,
            },
        );
        if slide || obstruction {
            assert!(!ok);
            assert_eq!(end, proposed);
            assert_eq!(vel, base);
            assert!(warm.next.is_empty() && warm.support_axes.is_empty());
            return;
        }
        assert!(ok);
        assert_eq!(vel[0], [20. * n, v]);
        assert_eq!(vel[1], [4. * n, Vec3::ZERO]);
        assert_eq!(end[0][0] + o[0][0], end[1][0] + o[1][0]);
        assert_eq!(warm.next[&pairs[0].k], 12.);
        assert_eq!(
            0.5 * (v.length_squared()
                - vel[0][0].length_squared()
                - 3. * vel[1][0].length_squared()),
            288.
        );
        // A changed path on relisting must be tested from scratch.
        end[0][0] += n * 0.001;
        assert!(!project(
            &pairs,
            &x,
            &mut end,
            &mut vel,
            &im,
            h,
            &mut st,
            &detected,
            &base,
            &mut warm,
            Geometry {
                off: &o,
                gap: 0.0005,
                rotating: None
            }
        ));
    }

    // A beam pushes a stationary 1 kg corner against a touching 3 kg
    // corner with a 4 N s kick. Repeated in a moving frame, they gain
    // 1 m/s each per step. The initial relative speed and final relative
    // speed both vanish so pressure does zero centred contact work.
    #[test]
    fn sustained_corner_pressure() {
        let p = CcdPair {
            covered: 0,
            k: [(0, 0), (0, 1), (1, 0), (1, 1)],
            nn: 2,
            xi: 1. / 32.,
        };
        let (n, t) = (Vec3::Z, Vec3::X);
        let mut x = vec![vec![-n / 64., -n + t], vec![n / 64., n + t]];
        let o = vec![vec![n / 64., Vec3::ZERO], vec![-n / 64., Vec3::ZERO]];
        let im = vec![vec![1.; 2], vec![1. / 3.; 2]];
        let h = 1. / 512.;
        let mut pre = vec![vec![t; 2]; 2];
        let mut warm = Warm::default();
        let mut st = CcdStats::default();
        for step in 1..=8 {
            let mut v = pre.clone();
            v[0][0] += 4. * n;
            let mut end = x.clone();
            for i in 0..2 {
                for j in 0..2 {
                    end[i][j] += h * v[i][j];
                }
            }
            warm.vf = v.clone();
            warm.measure_rows = true;
            warm.support_axes.clear();
            warm.touched_prev = std::mem::take(&mut warm.touched_next);
            warm.prev = std::mem::take(&mut warm.next);
            assert!(project(
                std::slice::from_ref(&p),
                &x,
                &mut end,
                &mut v,
                &im,
                h,
                &mut st,
                &|_| vec![(0, 0.)],
                &pre,
                &mut warm,
                Geometry {
                    off: &o,
                    gap: 0.0005,
                    rotating: None
                }
            ));
            assert_eq!(warm.next[&p.k], 3.);
            assert_eq!(v[0], [t + step as f32 * n, t]);
            assert_eq!(v[1], v[0]);
            assert_eq!(end[0][0] + o[0][0], end[1][0] + o[1][0]);
            assert!(st.largest_loss.is_none());
            pre = v;
            x = end;
        }
    }

    #[test]
    fn unequal_masses_and_relisted_paths() {
        for (n, t) in [(Vec3::Y, Vec3::X), (-Vec3::Z, Vec3::Y), (Vec3::X, Vec3::Z)] {
            trial(n, t, false, false);
        }
    }
    #[test]
    fn sliding_or_rotating_features_need_the_coupled_solver() {
        trial(Vec3::X, Vec3::Y, true, false);
        trial(Vec3::X, Vec3::Y, false, true);
    }
}
