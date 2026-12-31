//! Energy-neutral return after a spring reverses separating features.
//! A normal impulse J does centred work J (u + v) / 2. Clamping an
//! outgoing point (u > 0) to the numerical gap can add energy. On a
//! zero-thickness surface allow v = -u only for a proven positive sweep.
//! Strict contact applies the same law to every clearance, including
//! material thickness and self-contact. Features found inside it may
//! return to the gap they held one step ago, and no closer. A second
//! return is impossible because the next step starts out closing.
//! This changes neither the candidate set nor any material thickness.
use super::super::{closest, precise::gap_slack, relin_share, CcdPair, CcdStats};
use super::{Ctx, VRow, Warm};
use glam::Vec3;

impl CcdPair {
    /// The road's reaction, which moved the pair from `end` to `last`, takes no more of its gap
    /// than the slack strict contact's solve settles to ([`gap_slack`]), and does not cross it. A
    /// pair with all the gap it must keep (what it started with, up to its clearance) lost none.
    pub(crate) fn keeps_gap(&self, start: &[Vec<Vec3>], end: &[Vec<Vec3>], last: &[Vec<Vec3>]) -> bool {
        let at = |x: &[Vec<Vec3>]| self.k.map(|(v, i)| x[v][i as usize]);
        let gap = |x| closest(self.nn, x).1.length();
        let (a, b, c) = (at(start), at(end), at(last));
        let held = gap(a).min(self.xi);
        b == c || (self.crossing(a, c).is_none() && (gap(c) >= held || gap(b) - gap(c) <= gap_slack(held)))
    }

    /// The closest points' weights and the unit direction between them. Between points inside the
    /// two features that is the features' own normal. The difference of two f32 points 20
    /// micrometres apart is up to 0.0005 off it, which reads a point 8 mm along 4 micrometres wrong.
    pub(in super::super) fn line(&self, x: [Vec3; 4]) -> ([f32; 4], Vec3) {
        let (w, gap) = closest(self.nn, x);
        let n = gap.normalize_or_zero();
        if !matches!(self.nn, 2 | 3) || w.contains(&0.) {
            return (w, n);
        }
        let d = |i: usize, j: usize| x[j].as_dvec3() - x[i].as_dvec3();
        let (u, v) = if self.nn == 3 { (d(0, 1), d(0, 2)) } else { (d(0, 1), d(2, 3)) };
        let c = u.cross(v);
        // (Edges within 6 degrees of parallel have no steady normal of their own.)
        if c.length() < 0.1 * u.length() * v.length() {
            return (w, n);
        }
        let own = c.normalize().as_vec3();
        let own = if own.dot(n) < 0. { -own } else { own };
        (w, if own.dot(n) > 0.99 { own } else { n })
    }
}

impl Warm {
    pub(crate) fn laws(&self) -> bool {
        self.require_deformable || self.velocity_laws
    }
}

impl VRow {
    // Near-parallel edges can alternate between two closest points, and a node leaving over a
    // panel's side between the face's normal and the side's. After
    // ordinary refits stall, take half the change in material coordinates and
    // unit normal, then a third, a quarter and so on each time `rounds` are spent: a share 1/k
    // settles closest points that move up to 2k - 1 times as far back as the fit moved.
    // This changes only the next linearization. Solve from the
    // free velocities and certify the actual closest points on the new drift.
    // Without a finite crossing the end normal already points to the side
    // the pair really reached, even if it slid around the other feature.
    pub(in super::super) fn refit(&self, w: [f32; 4], mut n: Vec3, spent: u8, pair: &CcdPair, a: [Vec3; 4], b: [Vec3; 4]) -> ([f32; 4], Vec3) {
        if n.dot(self.n) < 0. {
            if matches!(pair.nn, 2 | 3) && pair.crossing(a, b).is_none() { return (w, n); }
            n = -n;
        }
        if spent == 0 || !matches!(pair.nn, 2 | 3) || n == Vec3::ZERO || self.opposite_end(w) {
            return (w, n);
        }
        let share = 1. / (1. + f32::from(spent));
        let mix = |old: f32, new: f32| (1. - share) * old + share * new;
        n = ((1. - share) * self.n + share * n).normalize_or_zero();
        if pair.nn == 3 {
            return ([0, 1, 2, 3].map(|j| mix(self.w[j], w[j])), n);
        }
        let (s, t) = (-mix(self.w[1], w[1]), mix(self.w[3], w[3]));
        ([s - 1., -s, 1. - t, t], n)
    }

    /// The gap along the row at the step's start and end (`end`: the least the pair measured).
    /// Differences in f64: at 2.5 m an f32 dot product is off by 0.2 micrometres, 2% of a gap
    /// pressed to 10. No f32 position holds a gap closer than its own last place either, so the
    /// end is read at the open side of that rounding. The caller has excluded any crossing.
    fn kept(&self, a: [Vec3; 4], b: [Vec3; 4], end: f32) -> (f32, f32) {
        let n = self.n.as_dvec3();
        let along = |x: [Vec3; 4]| (1..4).map(|j| f64::from(self.w[j]) * n.dot(x[j].as_dvec3() - x[0].as_dvec3())).sum::<f64>();
        let ulp = |x: f32| f64::from(f32::from_bits(x.abs().to_bits() + 1) - x.abs());
        let place = |x: Vec3| n.abs().dot(glam::DVec3::new(ulp(x.x), ulp(x.y), ulp(x.z)));
        let rounding: f64 = (0..4).map(|j| 0.5 * f64::from(self.w[j].abs()) * place(b[j])).sum();
        let measured = (0..4).map(|j| self.w[j] * self.n.dot(b[j])).sum::<f32>();
        // (A closest gap below the row's own is a turned pair's, not rounding.)
        let end = if end < measured { f64::from(end).min(along(b)) } else { along(b) };
        (self.s0.min(along(a) as f32), if end > 0. { (end + rounding) as f32 } else { end as f32 })
    }

    pub(in super::super) fn opposite_end(&self, w: [f32; 4]) -> bool {
        (self.w[0] - w[0]).abs() > 0.5 && (self.w[2] - w[2]).abs() > 0.5
    }
}

// The separating axis may turn even when neither endpoint axis
// separates the entire sweep. Interpolate the two unit axes. Their
// convex combination has norm at most one. For each vertex pair
// d(t)·n(t) is quadratic with Bernstein coefficients d0·n0,
// (d0·n1 + d1·n0)/2 and d1·n1. All three above the clearance prove
// the bound for every time and hence every convex combination on
// the segments. Failure to prove it leaves the collision active.
fn separated_edges(a: [Vec3; 4], b: [Vec3; 4], gap: f32) -> bool {
    let n0 = closest(2, a).1.as_dvec3().normalize_or_zero();
    let n1 = closest(2, b).1.as_dvec3().normalize_or_zero();
    (0..2).all(|i| {
        (2..4).all(|j| {
            let d0 = a[j].as_dvec3() - a[i].as_dvec3();
            let d1 = b[j].as_dvec3() - b[i].as_dvec3();
            // Bound dot-product cancellation even for long, nearly parallel edges.
            let bound = f64::from(gap) + 16. * f64::EPSILON * (d0.length() + d1.length());
            d0.dot(n0) > bound && d1.dot(n1) > bound && d0.dot(n1) + d1.dot(n0) > 2. * bound
        })
    })
}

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

    // The same under strict contact's laws, whose sweep excludes every
    // crossing itself: the closest points are then as far apart as they are.
    // An edge that slid past the other's end is on the open side however far
    // the line between the two turned, and that line's share along the row's
    // normal says nothing about the gap.
    pub(in super::super) fn held_gaps(&self, r: &VRow, b: [Vec3; 4], laws: bool) -> (f32, Vec3, f32) {
        let (end, gap, along) = self.end_gaps(r, b);
        (end, gap, if laws && !self.sphere_row(r) { gap.length() } else { along })
    }

    /// Measurements (`DAT_CORNERS=1`, `DAT_RELINWHY=1`): why a row is fitted again.
    pub(in super::super) fn refit_dbg(&self, r: &VRow, a: [Vec3; 4], b: [Vec3; 4], (s_end, s_true): (f32, f32)) {
        let pr = &self.pairs[r.q];
        if std::env::var("DAT_CORNERS").is_ok() && s_end > 0.0 && s_end >= relin_share() * r.s0.min(pr.xi) {
            // (A measurement: a pair the true gap alone sends back; its corner pairs'
            // separations along the row's normal at the start and the end, over ξ,
            // and the true gap's length over ξ.)
            let (a0, a1) = (a, b);
            let nn = pr.nn;
            let corners = |x: &[Vec3; 4]| -> Vec<f32> { let mut v = Vec::new(); for i in 0..nn { for j in nn..4 { v.push(r.n.dot(x[j] - x[i])); } } v };
            let c0 = corners(&a0).iter().fold(f32::MAX, |m, &x| m.min(x));
            let c1 = corners(&a1).iter().fold(f32::MAX, |m, &x| m.min(x));
            eprintln!("CORNERS nn {nn} start-min/xi {:.3} end-min/xi {:.3} s_true/xi {:.3} |true|/xi {:.3} limit/xi {:.3}", c0 / pr.xi, c1 / pr.xi, s_true / pr.xi, closest(nn, a1).1.length() / pr.xi, relin_share() * r.s0.min(pr.xi) / pr.xi);
        }
        if std::env::var("DAT_RELINWHY").is_ok() {
            let lim = relin_share() * r.s0.min(pr.xi);
            eprintln!("RELINWHY end {} true {} | s_end/lim {:.4} s_true/lim {:.4} s0/xi {:.3}", s_end <= 0.0 || s_end < lim, s_true <= 0.0 || s_true < lim, s_end / lim, s_true / lim, r.s0 / pr.xi);
        }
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
            let (end, _, actual) = self.held_gaps(r, b, warm.laws());
            self.sweep_passes(r, a, b, end.min(actual), warm)
        })
    }

    // Only called when the last velocity pass failed. The candidate
    // count includes settled rows, so the first hit need not be a cause.
    pub(in super::super) fn failed_pass(
        &self,
        rows: &[VRow],
        vel: &[Vec<Vec3>],
        end: &[Vec<Vec3>],
        hits: &[(usize, f32)],
        listed: &std::collections::HashMap<usize, usize>,
        warm: &Warm,
    ) -> String {
        let loads: Vec<_> = rows.iter().map(|r| r.l).collect();
        let prec = self.precision(rows, &loads, vel);
        if let Some(r) = rows.iter().find(|r| !self.row_settled(r, r.l, vel, &prec)) {
            return format!(
                "velocity row {:?}, residual {} m/s, impulse {} N s",
                r.k,
                Self::normal(r, vel) + r.b,
                r.l
            );
        }
        for &(q, t) in hits {
            let pair = &self.pairs[q];
            let Some(&i) = listed.get(&q) else {
                return format!("new hit {:?}, sweep fraction {t}", pair.k);
            };
            let r = &rows[i];
            let a = r.k.map(|(b, j)| self.x0[b][j as usize]);
            let b = r.k.map(|(v, j)| end[v][j as usize]);
            let (material, _, closest) = self.held_gaps(r, b, warm.laws());
            if !self.sweep_passes(r, a, b, material.min(closest), warm) {
                let crossing = (!self.sphere_row(r)).then(|| pair.crossing(a, b)).flatten();
                return format!("sweep {:?}, signed start {} m, material end {material} m, closest end {closest} m, incoming crossing sample {crossing:?}",pair.k,r.s0);
            }
        }
        "no certified velocity solution".into()
    }

    // A closest pair fitted at the proposed end can start on the
    // wrong side. In that case use the material coordinates and normal
    // just before the first finite crossing. Keep the existing load too.
    // The next sweep must still certify all pairs before any drift.
    pub(in super::super) fn event_row(&self, r: &mut VRow, a: [Vec3; 4], b: [Vec3; 4]) -> bool {
        let p = &self.pairs[r.q];
        if self.sphere_row(r) || !matches!(p.nn, 2 | 3) {
            return false;
        }
        if let Some(t) = p.crossing(a, b) {
            let (weights, n) = if p.nn == 3 {
                // Near contact the two f32 closest points can round to
                // the same point. Project onto the incoming face in f64.
                let [x, y, z, probe] =
                    [0, 1, 2, 3].map(|j| a[j].as_dvec3().lerp(b[j].as_dvec3(), f64::from(t)));
                let (u, v, w) = (y - x, z - x, probe - x);
                let n = u.cross(v);
                let d = n.length_squared();
                let (i, j) = (w.cross(v).dot(n) / d, u.cross(w).dot(n) / d);
                if !(i >= 0. && j >= 0. && i + j <= 1. && n.dot(w) != 0.) {
                    return false;
                }
                let (i, j) = (i as f32, j as f32);
                (
                    [i + j - 1., -i, -j, 1.],
                    (n.normalize() * n.dot(w).signum()).as_vec3(),
                )
            } else {
                crate::explicit_contact::ccd::slide::frame(p, a, b, t, true)
            };
            let s: f32 = (0..4).map(|j| weights[j] * n.dot(a[j] - a[0])).sum();
            if s > 0. {
                r.w = weights;
                r.n = n;
                r.s0 = s;
                r.b = (r.s0 - p.xi).max(0.) / self.h;
                return true;
            }
        }
        false
    }

    // Metal pressed for many steps ends within a rounding of its positions (0.1 um a metre from
    // the origin). The closest points' difference then points anywhere, and no row along it
    // settles. The features' own normal does not depend on the gap: use it there, towards the
    // side the pair started on.
    pub(in super::super) fn touching_row(&self, r: &mut VRow, a: [Vec3; 4], at: [Vec3; 4]) {
        const TOUCHING: f32 = 1e-5;
        let nn = self.pairs[r.q].nn;
        if self.sphere_row(r) || !matches!(nn, 2 | 3) || r.w.contains(&0.) || closest(nn, a).1.length() >= TOUCHING {
            return;
        }
        let normal = |p: [Vec3; 4]| {
            let [x, y, z, w] = p.map(|v| v.as_dvec3());
            if nn == 3 { ((y - x).cross(z - x), w - x) } else { ((y - x).cross(w - z), z - x) }
        };
        let (first, d) = normal(a);
        let n = normal(at).0.normalize_or_zero() * first.dot(d).signum();
        if n == glam::DVec3::ZERO || first.dot(d) == 0. {
            return;
        }
        r.n = n.as_vec3();
        r.s0 = (0..4).map(|j| r.w[j] * r.n.dot(a[j] - a[0])).sum::<f32>().max(0.);
        r.b = (r.s0 - self.pairs[r.q].xi).max(0.) / self.h;
    }

    /// [`Self::event_row`], its impulse acting where the pair starts, as in every other fit.
    pub(in super::super) fn event_fit(&self, r: &mut VRow, a: [Vec3; 4], b: [Vec3; 4], st: &mut CcdStats) -> bool {
        if !self.event_row(r, a, b) {
            return false;
        }
        let p = &self.pairs[r.q];
        if let Some(t) = p.crossing(a, b) {
            let at = [0, 1, 2, 3].map(|j| a[j].lerp(b[j], t));
            let held = p.xi.min(closest(p.nn, a).1.length());
            let (w, n) = crate::explicit_contact::ccd_vel::active::lever_arm(p.nn, a, r.w, r.n, Some((at, held)), st);
            let s: f32 = (0..4).map(|j| w[j] * n.dot(a[j] - a[0])).sum();
            if s > 0. {
                (r.w, r.n, r.s0, r.b) = (w, n, s, (s - p.xi).max(0.) / self.h);
            }
        }
        true
    }

    // A corner can swing in front of a face within the last step. Its own
    // material points were then not opposed before, so return_bound cannot
    // send them back. The closest points of the previous configuration
    // were. Returning to their gap needs no work either. Try this once per
    // pair. If the sweep rejects it, keep the ordinary bound.
    fn previous_fit(&self, r: &mut VRow, pre: &[Vec<Vec3>], old: Option<&VRow>, st: &mut CcdStats) -> bool {
        let pair = &self.pairs[r.q];
        if pre.is_empty() || self.sphere_row(r) || !matches!(pair.nn, 2 | 3) || Self::normal(r, pre) <= r.b {
            return false;
        }
        let start = r.k.map(|(b, i)| self.x0[b][i as usize]);
        let before = r.k.map(|(b, i)| self.x0[b][i as usize] - pre[b][i as usize] * self.h);
        let (w, n) = pair.line(before);
        let gap = closest(pair.nn, before).1.length();
        // The impulse acts at the start of this step, after the pair slid on.
        let (w, n) = crate::explicit_contact::ccd_vel::active::lever_arm(pair.nn, start, w, n, Some((before, pair.xi.min(gap))), st);
        let s0: f32 = (0..4).map(|j| w[j] * n.dot(start[j])).sum();
        if n == Vec3::ZERO || s0 <= 0. || old.is_some_and(|o| o.w == w && o.n == n)
            || pair.crossing(before, start).is_some()
        {
            return false;
        }
        let fit = VRow { w, n, s0, b: 0., ..*r };
        r.b = Self::normal(&fit, pre).max((s0 - pair.xi) / self.h).max(0.);
        (r.w, r.n, r.s0, r.imp) = (w, n, s0, false);
        true
    }

    /// The row's bound; true when the row is now [`Self::previous_fit`]'s.
    pub(in super::super) fn fit_bound(&self, r: &mut VRow, pre: &[Vec<Vec3>], vb: &[Vec<Vec3>], warm: &Warm, old: Option<&VRow>, st: &mut CcdStats) -> bool {
        self.impact_bound(r, pre, vb, warm);
        if !warm.laws() || self.previous_fit(r, pre, old, st) {
            return warm.laws();
        }
        if old.is_none() {
            self.turned_return(r, pre);
        }
        false
    }

    /// A parting pair that turns can have been apart a step earlier though its own material points,
    /// carried straight back along the row, were not ([`Self::return_bound`]). Going back as fast as
    /// it left still needs no work. Only a pair's first row in a pass proposes it, and
    /// [`Self::sweep_passes`] takes it only with the pair's whole gap kept.
    fn turned_return(&self, r: &mut VRow, pre: &[Vec<Vec3>]) {
        if pre.is_empty() || self.sphere_row(r) || !matches!(self.pairs[r.q].nn, 2 | 3) {
            return;
        }
        let u = Self::normal(r, pre);
        if u > r.b && r.s0 - u * self.h <= 0. {
            (r.b, r.imp) = (u, false);
        }
    }

    pub(super) fn return_bound(&self, r: &mut VRow, pre: &[Vec<Vec3>], warm: &Warm) -> bool {
        let pair = &self.pairs[r.q];
        if warm.laws() {
            // The row's own material points were u h closer a step ago.
            // Its share of centred work, J (u - b) / 2, is then zero for
            // any refit. The exact finite sweep certifies the drift.
            let u = Self::normal(r, pre);
            if self.sphere_row(r) || !matches!(pair.nn, 2 | 3) || u <= r.b || r.s0 - u * self.h <= 0. {
                return false;
            }
            r.b = u;
            r.imp = false;
            return true;
        }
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
        // An endpoint can be on the original side after two crossings.
        // A settled complementarity solve alone cannot certify the drift.
        if !self.sphere_row(r) && pair.crossing(a, b).is_some() {
            return false;
        }
        // A nonbinding row may point away from both closest vectors
        // after a refit. Never certify an impulse using a no-hit proof.
        if warm.laws()
            && pair.nn == 2
            && !self.sphere_row(r)
            && r.l == 0.
            && end <= 0.
            && separated_edges(a, b, pair.xi)
        {
            return true;
        }
        // The same holds for a feature that left past the other's end. No
        // crossing and an unspent gap certify it without any load, and are all that can certify a
        // `turned_return`.
        if warm.laws() && matches!(pair.nn, 2 | 3) && !self.sphere_row(r) && (r.l == 0. || r.s0 - r.b * self.h <= 0.) {
            let gap = |x| closest(pair.nn, x).1.length();
            if gap(b) >= relin_share() * gap(a).min(pair.xi) {
                return true;
            }
        }
        let (start, end) = if warm.laws() { r.kept(a, b, end) } else { (r.s0, end) };
        let limit = start.min(pair.xi);
        if r.b <= (r.s0 - pair.xi).max(0.) / self.h {
            return end > 0. && end >= relin_share() * limit;
        }
        let target = r.s0 - r.b * self.h;
        // Every finite crossing in the drift was excluded above.
        if warm.laws() {
            return target > 0. && end >= relin_share() * target.min(limit);
        }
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

    /// Two edges crossed at right angles, 0.3 um apart at 1 m from the origin, their common normal
    /// tilted: the closest points' difference is a few roundings long and often far off it.
    #[test]
    fn a_touching_pair_pushes_along_its_features_normal() {
        let (n, u) = (Vec3::new(0.6, 0.64, 0.48), Vec3::new(0.8, -0.48, -0.36));
        let v = n.cross(u);
        let mut fitted = 0;
        for i in 0..40 {
            let c = Vec3::new(0.91, 0.73, 1.13) + (u * 0.37 + v * 0.21) * i as f32 * 0.01;
            let a = [c - u * 0.31, c + u * 0.23, c + n * 3e-7 - v * 0.17, c + n * 3e-7 + v * 0.29];
            // (rounding may have put them on the other side: that is where they started then)
            let ((x, y, d), side) = {
                let p = a.map(|x| x.as_dvec3());
                ((p[1] - p[0], p[3] - p[2], p[2] - p[0]), n.as_dvec3())
            };
            let side = n * x.cross(y).dot(d).signum() as f32 * x.cross(y).dot(side).signum() as f32;
            let k = [(0, 0), (0, 1), (1, 0), (1, 1)];
            let (x0, im) = (vec![a[..2].to_vec(), a[2..].to_vec()], vec![vec![1.; 2]; 2]);
            let ctx = Ctx { pairs: &[CcdPair { k, nn: 2, xi: 0.002, covered: 0 }], x0: &x0, im: &im, h: 0.0005, iters: 32, newton_e: 0., pressure: false, precise: false, first_sphere: None };
            let (w, gap) = closest(2, a);
            let mut row = VRow { q: 0, k, w, n: gap.normalize_or_zero(), b: 0., l: 0., s0: 0., imp: false };
            fitted += usize::from(row.n.dot(side) > 0.999);
            ctx.touching_row(&mut row, a, a);
            assert!(row.n.dot(side) > 0.99999, "{i}: {} against {side}", row.n);
            assert!(row.b == 0. && (0. ..1e-6).contains(&row.s0));
        }
        assert!(fitted < 20, "the closest points alone were right {fitted} times of 40");
    }

    /// Kit, 100 km/h head on: a pressed fold 65.5 micrometres apart opened to 65.8, and the road took
    /// it back to 65.7. That is still more than it started with. Back to 65.4 it would have lost some.
    #[test]
    fn a_road_reaction_that_leaves_a_pair_its_gap_took_none() {
        let pair = CcdPair { covered: 0, k: [(0, 0), (0, 1), (1, 0), (1, 1)], nn: 2, xi: 0.002 };
        let at = |um: f32| {
            let z = um * 1e-6;
            vec![vec![Vec3::ZERO, Vec3::X], vec![Vec3::new(0.5, -0.5, z), Vec3::new(0.5, 0.5, z)]]
        };
        for (last, kept) in [(65.8, true), (65.7, true), (65.5, true), (65.4, false), (-65.7, false)] {
            assert_eq!(pair.keeps_gap(&at(65.5), &at(65.8), &at(last)), kept, "{last}");
        }
        // Beyond its clearance a pair may close, up to it.
        assert!(pair.keeps_gap(&at(2500.), &at(2400.), &at(2001.)) && !pair.keeps_gap(&at(2500.), &at(2400.), &at(1990.)));
    }

    #[test]
    fn separation_requires_a_bound_between_the_endpoints() {
        // A 3-4-5 rotation. Both rods turn together. The separation
        // coefficients are 1.5, 1.2, 1.5 m even though an endpoint
        // projects behind the opposing rod on either fixed normal.
        let rods = |u: Vec3, n: Vec3| [-2. * u, 2. * u, 1.5 * n - 2. * u, 1.5 * n + 2. * u];
        let a = rods(Vec3::X, Vec3::Z);
        let b = rods(Vec3::new(0.8, 0., -0.6), Vec3::new(0.6, 0., 0.8));
        assert!((b[3] - b[0]).z < 0.);
        assert!((a[2] - a[1]).dot(Vec3::new(0.6, 0., 0.8)) < 0.);
        assert!(separated_edges(a, b, 1.));
        assert!(separated_edges(b, a, 1.));
        // Opposite sides at either end. At t=1/2 both rods coincide.
        assert!(!separated_edges(a, rods(Vec3::X, -Vec3::Z), 1.));
        assert!(!separated_edges(a, a, 1.5));
    }

    #[test]
    fn refit_uses_the_incoming_side_when_end_weights_start_behind() {
        // A tilts to z = -t*x/128. B slides along x=t/2 at
        // z=(1-6t)/2048. The gap (1-6t+8t²)/2048 vanishes at
        // 1/4 and 1/2. An end-plane test alone accepts this drift.
        let a = [
            -Vec3::X,
            Vec3::X,
            -Vec3::Y + Vec3::Z / 2048.,
            Vec3::Y + Vec3::Z / 2048.,
        ];
        let b = [
            a[0] + Vec3::Z / 128.,
            a[1] - Vec3::Z / 128.,
            a[2] + 0.5 * Vec3::X - 6. * Vec3::Z / 2048.,
            a[3] + 0.5 * Vec3::X - 6. * Vec3::Z / 2048.,
        ];
        let k = [(0, 0), (0, 1), (1, 0), (1, 1)];
        let pairs = [CcdPair {
            k,
            nn: 2,
            xi: 0.0005,
            covered: 0,
        }];
        let ctx = Ctx {
            pairs: &pairs,
            x0: &[],
            im: &[],
            h: 0.0005,
            iters: 32,
            newton_e: 0.,
            pressure: false,
            precise: false,
            first_sphere: None,
        };
        let mut r = VRow {
            k,
            q: 0,
            w: [-0.25, -0.75, 0.5, 0.5],
            n: Vec3::new(1. / 128., 0., 1.).normalize(),
            s0: -7. / 2048.,
            l: 0.,
            b: 0.,
            imp: false,
        };
        let warm = Warm {
            require_deformable: true,
            ..Default::default()
        };
        assert!(!ctx.sweep_passes(&r, a, b, 1. / 2048., &warm));
        assert!(!ctx.event_row(&mut r, a, a));
        assert!(ctx.event_row(&mut r, a, b));
        let t = 0.95 * 0.25;
        let normal = Vec3::new(t / 128., 0., 1.).normalize();
        assert!(r.n.distance(normal) < 2. * f32::EPSILON);
        assert!(r.s0 > 0. && r.b == 0.);
        // Project x=t/2 onto the tilted line before contact.
        let slope = t / 128.;
        let x = (t / 2. - slope * (1. - 6. * t) / 2048.) / (1. + slope * slope);
        assert!((r.w[0] - r.w[1] - x).abs() < 2. * f32::EPSILON);
        assert_eq!(r.w[2..], [0.5; 2]);

        // The same relative height on a triangle. The point stays
        // inside the finite face at both roots, in either winding.
        let mut face = [
            -Vec3::X - Vec3::Y,
            Vec3::X - Vec3::Y,
            Vec3::Y,
            Vec3::Z / 2048.,
        ];
        for _ in 0..2 {
            let mut end = face.map(|p| p - Vec3::Z * (p.x / 128.));
            end[3] += 0.5 * Vec3::X - 6. * Vec3::Z / 2048.;
            let mut tri = pairs.clone();
            tri[0].nn = 3;
            tri[0].k[2] = (0, 2);
            let ctx = Ctx { pairs: &tri, ..ctx };
            r.k = tri[0].k;
            assert!(!ctx.sweep_passes(&r, face, end, 1. / 2048., &warm));
            assert!(ctx.event_row(&mut r, face, end));
            assert!(r.n.distance(normal) < 2. * f32::EPSILON && r.s0 > 0.);
            assert_eq!(r.w[3], 1.);
            face.swap(0, 1);
        }
    }

    /// A Kit headlamp pressed until two of its own faces are 10 micrometres apart, 2.5 m from the
    /// origin (two Kits at 60 km/h, 0.9 m offset and 2 mm over). The step takes 0.2% of the gap.
    /// The f32 dot products read 2.4% and strict contact stopped there.
    #[test]
    fn a_gap_near_a_coordinates_last_place_is_not_lost_to_rounding() {
        let v = Vec3::new;
        let a = [v(1.6745596, 0.19438525, 2.4407282), v(1.6374356, 0.13356793, 2.3716476), v(1.6050901, 0.22968209, 2.6898372), v(1.6320496, 0.20878571, 2.5749319)];
        let b = [v(1.6742215, 0.19267526, 2.4420614), v(1.6372092, 0.13166223, 2.373117), v(1.605092, 0.22786887, 2.691256), v(1.6319642, 0.20705183, 2.5763395)];
        let k = [(0, 452), (0, 451), (0, 458), (0, 454)];
        let n = v(0.64462316, -0.7087871, 0.2864992);
        let row = VRow { q: 0, k, n, w: [-0.3459413, -0.09029555, -0.56376314, 1.], s0: 0.00001001358, b: 0., l: 0.11306798, imp: false };
        let pairs = [CcdPair { k, nn: 3, xi: 0.0005, covered: 0 }];
        let ctx = Ctx { pairs: &pairs, x0: &[], im: &[], h: 0.0005, iters: 32, newton_e: 0., pressure: false, precise: false, first_sphere: None };
        let mut warm = Warm { require_deformable: true, ..Default::default() };
        let passes = |warm: &Warm, b| { let (end, _, actual) = ctx.end_gaps(&row, b); ctx.sweep_passes(&row, a, b, end.min(actual), warm) };
        assert!(passes(&warm, b));
        // The controls: the point moved toward the face by 5% and 50% of the gap, and through it.
        for closer in [5e-7, 5e-6, 1.2e-5] {
            let mut b = b;
            b[3] -= closer * n;
            assert!(!passes(&warm, b), "{closer} m closer");
        }
        warm.require_deformable = false;
        assert!(!passes(&warm, b), "the replaced contact keeps its own test");
    }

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

#[cfg(test)]
#[path = "ccd_material_return_tests.rs"]
mod material_return;
