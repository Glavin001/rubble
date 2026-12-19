//! Energy-neutral return after a spring reverses separating features.
//! A normal impulse J does centred work J (u + v) / 2. Clamping an
//! outgoing point (u > 0) to the numerical gap can add energy. On a
//! zero-thickness surface allow v = -u only for a proven positive sweep.
//! This changes neither the candidate set nor any material thickness.
use super::super::{closest, relin_share};
use super::{Ctx, VRow, Warm};
use glam::Vec3;

impl Ctx<'_> {
    /// The rows' impulses into the next step's warm starts: pressed contacts only (an impact's
    /// impulse, b < 0, is no guess for the next step: seeded there, a node shared by many such
    /// rows started past 476 m/s and its fixed-point sums overflowed, head-on 100).
    pub(in super::super) fn keep(rows: &[VRow], warm: &mut Warm, done: bool) -> bool {
        // An impulse that only limits travel into the numerical gap
        // seeds the next solve without suppressing impact. Allow travel back
        // to the surface from a separated start, ending old pressure.
        for r in rows.iter().filter(|r| r.l > 0.) {
            if !warm.surface_impacts || r.imp || r.b <= 0. {
                warm.touched_next.insert(r.k);
            }
        }
        // (`DAT_NOWARM=1`: no impulse seeds, independent of impact history.)
        let none = std::env::var("DAT_NOWARM").is_ok();
        for r in rows.iter().filter(|r| !none && r.l > 0.0 && r.b >= 0.0) {
            warm.next.insert(r.k, r.l);
        }
        done
    }

    // An isolated edge hit rotates its own normal under an off-centre
    // impulse. A wider search can rediscover that same hit in this step.
    // Require both a certified sweep and a settled velocity with zero
    // additional impulse before accepting the drift. Always solve new or
    // coupled hits, even if one of their edges was previously loaded.
    pub(in super::super) fn settled_edge(
        &self,
        hits: &[(usize, f32)],
        listed: &std::collections::HashMap<usize, usize>,
        rows: &[VRow],
        x1: &[Vec<Vec3>],
        vel: &[Vec<Vec3>],
        warm: &Warm,
    ) -> bool {
        let [row] = rows else { return false };
        self.pairs[row.q].nn == 2
            && warm.touched_next.len() == 1
            && warm.touched_next.contains(&row.k)
            && self.certified(hits, listed, rows, x1, warm)
            && self.settled(rows, &[0.], vel)
    }

    // A rotating feature may cross even if the original material points
    // stay separated. Test both with the signed normal of the solved row.
    pub(in super::super) fn end_gaps(&self, r: &VRow, b: [Vec3; 4]) -> (f32, Vec3, f32) {
        let end = (0..4).map(|j| r.w[j] * r.n.dot(b[j])).sum();
        let gt = closest(self.pairs[r.q].nn, b).1;
        let signed = gt.dot(r.n);
        // Experimental length criterion on the original side only.
        let actual = if std::env::var("DAT_RELIN_LEN").is_ok_and(|v| v == "1") && signed > 0. {
            gt.length()
        } else {
            signed
        };
        (end, gt, actual)
    }

    // Read-only equivalent of a round with no fresh or relinearised
    // contacts. A redirected hit still requires the fallback.
    pub(in super::super) fn certified(
        &self,
        hits: &[(usize, f32)],
        listed: &std::collections::HashMap<usize, usize>,
        rows: &[VRow],
        x1: &[Vec<Vec3>],
        warm: &Warm,
    ) -> bool {
        hits.iter().all(|&(q, _)| {
            let Some(&i) = listed.get(&q) else {
                return false;
            };
            let r = &rows[i];
            let a = r.k.map(|(b, j)| self.x0[b][j as usize]);
            let b = r.k.map(|(b, j)| x1[b][j as usize]);
            let (end, _, actual) = self.end_gaps(r, b);
            self.sweep_passes(r, a, b, end.min(actual), warm)
        })
    }

    pub(super) fn return_bound(&self, r: &mut VRow, pre: &[Vec<Vec3>], warm: &Warm) -> bool {
        let pair = &self.pairs[r.q];
        if warm.surface_gap == Some(pair.xi)
            && !self.sphere_row(r)
            && matches!(pair.nn, 2 | 3)
            && r.k[..pair.nn]
                .iter()
                .all(|k| r.k[pair.nn..].iter().all(|other| k.0 != other.0))
        {
            // On reversal the same material points must be used for
            // both drifts and all relists. Refitting at each proposed
            // impact can give the same impulse a second time.
            let a = r.k.map(|(b, i)| self.x0[b][i as usize]);
            let (w, gap) = closest(pair.nn, a);
            let n = gap.normalize_or_zero();
            let u: f32 = (0..4)
                .map(|j| w[j] * n.dot(pre[r.k[j].0][r.k[j].1 as usize]))
                .sum();
            let prior = gap.length() - u * self.h;
            if u > 0. && prior > 0. && prior < pair.xi && n.dot(r.n) > 0. {
                r.n = n;
                r.w = w;
                r.s0 = gap.length();
                r.b = u;
                r.imp = false;
                return true;
            }
        }
        false
    }

    // For a zero-thickness surface the target on return is the previous
    // plane gap. Require a common strict separating axis throughout
    // the affine drift in addition to the usual signed endpoint test.
    pub(in super::super) fn sweep_passes(
        &self,
        r: &VRow,
        a: [Vec3; 4],
        b: [Vec3; 4],
        end: f32,
        warm: &Warm,
    ) -> bool {
        let pair = &self.pairs[r.q];
        let limit = r.s0.min(pair.xi);
        if r.b <= (r.s0 - pair.xi).max(0.) / self.h {
            return end > 0. && end >= relin_share() * limit;
        }
        let target = r.s0 - r.b * self.h;
        if warm.surface_gap != Some(pair.xi)
            || self.sphere_row(r)
            || !matches!(pair.nn, 2 | 3)
            || !(target > 0. && target < limit && end >= relin_share() * target)
        {
            return false;
        }
        // A face that tips during the step can remain entirely clear
        // in its final normal even when its far corner sweeps through
        // the initial plane. Either axis must separate ALL corners at
        // BOTH endpoints. Never combine two endpoint-only tests.
        let separates = |axis: Vec3| {
            [a, b].iter().all(|x| {
                x[..pair.nn].iter().all(|p| {
                    x[pair.nn..]
                        .iter()
                        .all(|q| (q.as_dvec3() - p.as_dvec3()).dot(axis.as_dvec3()) > 0.)
                })
            })
        };
        separates(r.n) || separates(closest(pair.nn, b).1)
    }
}

#[cfg(test)]
mod tests {
    use super::super::super::{CcdPair, CcdStats};
    use super::*;

    #[test]
    fn reversal_reuses_one_impulse_and_requires_a_clear_sweep() {
        // A 1 kg probe at 1.75 mm came from 0.25 mm at +3 m/s.
        // A spring kick to -5 m/s needs +2 N s, with zero centred work.
        // Stopping it instead at 0.5 mm would inject 0.625 J.
        let start = [
            Vec3::new(-1., -1., 0.),
            Vec3::new(1., -1., 0.),
            Vec3::Y,
            Vec3::Z * 0.00175,
        ];
        let k = [(0, 0), (0, 1), (0, 2), (1, 0)];
        let pairs = [CcdPair {
            k,
            nn: 3,
            xi: 0.0005,
            covered: 0,
        }];
        let x0 = [start[..3].to_vec(), vec![start[3]]];
        let im = [vec![0.; 3], vec![1.]];
        let ctx = Ctx {
            pairs: &pairs,
            x0: &x0,
            im: &im,
            h: 0.0005,
            iters: 32,
            newton_e: 1.,
            pressure: false,
            precise: false,
            first_sphere: None,
        };
        let speed = |z| vec![vec![Vec3::ZERO; 3], vec![Vec3::Z * z]];
        let mut warm = Warm {
            surface_impacts: true,
            surface_gap: Some(pairs[0].xi),
            ..Default::default()
        };
        let mut row = VRow {
            q: 0,
            k,
            n: Vec3::Z,
            w: [-0.25, -0.25, -0.5, 1.],
            s0: 0.00175,
            b: 2.5,
            l: 0.,
            imp: false,
        };
        let mut end = start;
        end[3].z = 0.00025;
        for (before, j) in [(-5., 2.), (-3., 0.)] {
            let base = speed(before);
            let mut v = base.clone();
            ctx.impact_bound(&mut row, &speed(3.), &base, &warm);
            assert!(ctx.solve(
                std::slice::from_mut(&mut row),
                &base,
                &mut v,
                &mut CcdStats::default()
            ));
            // Normalising the millimetre gap rounds the unit normal.
            assert!((row.l - j).abs() <= 4. * f32::EPSILON, "impulse {}", row.l);
            assert!((v[1][0].z + 3.).abs() <= 4. * f32::EPSILON);
            assert!(ctx.sweep_passes(&row, start, end, end[3].z, &warm));
        }
        // A positive weighted endpoint gap cannot certify a turning corner.
        end[0].z = 0.0003;
        assert!(!ctx.sweep_passes(&row, start, end, 0.000175, &warm));
        // The initial normal misses this safe rotation at the far corner.
        end[3].z = 0.00035;
        end[0].z = 0.00036;
        assert!(ctx.sweep_passes(&row, start, end, 0.00026, &warm));
        // The face now crosses the point at its actual barycentric weights.
        end[3].z = 0.00025;
        end[0].z = 0.0012;
        assert!(!ctx.sweep_passes(&row, start, end, 0.00025, &warm));
        end[0].z = 0.;
        warm.surface_gap = None;
        assert!(!ctx.sweep_passes(&row, start, end, 0.00025, &warm));
        assert!(!ctx.return_bound(&mut row, &speed(3.), &warm));
        warm.surface_gap = Some(pairs[0].xi);
        assert!(!ctx.return_bound(&mut row, &speed(4.), &warm));
    }
}

#[cfg(test)]
#[path = "ccd_edge_return_tests.rs"]
mod edge_return;
