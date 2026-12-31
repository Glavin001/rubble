//! APGD with the step taken from the rows that can move (`DAT_PRECOND=active`, a measurement;
//! `docs/continuous-contact-design.md`, "A step from the rows that can move").
//!
//! The hard passes stall on rows with small weights at crowded nodes: Gershgorin's bound counts
//! every row at a node, so such a row's step is hundreds of times too small. But a row at λ = 0
//! whose constraint holds (g ≥ 0) does not move under any step: the projection keeps it at 0.
//! So each iteration takes the moving set S = {i : yᵢ > 0 or gᵢ < 0}, known before the step,
//! and Gershgorin over S alone: dᵢ = Σⱼ |wᵢⱼ|/mⱼ · Σ_{k∈S} |wₖⱼ|. The change δ lies in S, and
//! diag(d)_S ⪰ A_SS, so the descent lemma holds for that step as for the full bound.
//! (`DAT_ACTIVE_PLAIN=1`: no momentum, the plain projected step, monotone in the objective.)

use super::{Ctx, VRow, APGD_BETA_BITS, APGD_RESTART, GERSH_FIXED};
use crate::explicit_contact::ccd::CcdStats;
use glam::Vec3;

impl Ctx<'_> {
    /// Gershgorin's diagonal over the rows marked in `s` (others 0), sums in fixed point.
    fn gersh_on(&self, rows: &[VRow], s: &[bool], base: &[Vec<Vec3>]) -> Vec<f32> {
        let mut sum: Vec<Vec<i32>> = base.iter().map(|x| vec![0; x.len()]).collect();
        for (r, _) in rows.iter().zip(s).filter(|x| *x.1) {
            for j in 0..4 {
                if self.mi(r.k[j]) > 0.0 {
                    sum[r.k[j].0][r.k[j].1 as usize] += (r.w[j].abs() * GERSH_FIXED).round_ties_even() as i32;
                }
            }
        }
        rows.iter().zip(s).map(|(r, &on)| if !on { 0.0 } else { (0..4).map(|j| r.w[j].abs() * self.mi(r.k[j]) * (sum[r.k[j].0][r.k[j].1 as usize] as f32 / GERSH_FIXED)).sum() }).collect()
    }

    pub(super) fn solve_active(&self, rows: &mut [VRow], base: &[Vec<Vec3>], vel: &mut [Vec<Vec3>], st: &mut CcdStats) -> bool {
        let plain = std::env::var("DAT_ACTIVE_PLAIN").is_ok_and(|v| v == "1");
        let mut l: Vec<f32> = rows.iter().map(|r| r.l).collect();
        let mut y = l.clone();
        let mut vy = base.to_vec();
        self.velocities(rows, &l, 1.0, base, vel);
        let mut ok = self.settled(rows, &l, vel);
        let mut used = 0u32;
        while !ok && used < self.iters {
            used += 1;
            self.velocities(rows, &y, 1.0, base, &mut vy);
            let g: Vec<f32> = rows.iter().map(|r| Self::normal(r, &vy) + r.b).collect();
            let s: Vec<bool> = y.iter().zip(&g).map(|(&y, &g)| y > 0.0 || g < 0.0).collect();
            let d = self.gersh_on(rows, &s, base);
            let next: Vec<f32> = y.iter().zip(&g).zip(&d).map(|((&y, &g), &d)| if d > 0.0 { (y - g / d).max(0.0) } else { 0.0 }).collect();
            if plain || used % APGD_RESTART == 0 {
                y.clone_from(&next);
            } else {
                let beta = f32::from_bits(APGD_BETA_BITS[(used % APGD_RESTART) as usize - 1]);
                for ((y, &n), &o) in y.iter_mut().zip(&next).zip(&l) {
                    *y = n + beta * (n - o);
                }
            }
            l = next;
            self.velocities(rows, &l, 1.0, base, vel);
            ok = self.settled(rows, &l, vel);
        }
        st.row_iters += used as u64;
        for (r, l) in rows.iter_mut().zip(l) {
            r.l = l;
        }
        ok
    }
}

/// MPRGP (`DAT_SOLVER=mprgp`, a measurement): Dostál and Schöberl's modified proportioning with
/// reduced gradient projections (2005), the bound-constrained QP's method with conjugate
/// gradients' rate on the free face. On the Jacobi-scaled problem (λ = D^-½ μ, D = Σ w²/m, so
/// the bounds stay μ ≥ 0): conjugate-gradient steps while the free gradient dominates the chopped
/// one (Γ = 1), a step to the bound and a projected expansion (ᾱ from the scaled matrix's
/// Gershgorin bound) when a CG step would leave the feasible set, a proportioning step along the
/// chopped gradient otherwise. Its dot products are one workgroup's reductions on the GPU.
/// Iterations counted as matrix products (an expansion costs two).
impl Ctx<'_> {
    /// Ã p for the scaled matrix, in f64 (a measurement: no fixed point).
    fn apply_scaled(&self, rows: &[VRow], s: &[f64], p: &[f64], base: &[Vec<Vec3>]) -> Vec<f64> {
        let mut dv: Vec<Vec<[f64; 3]>> = base.iter().map(|x| vec![[0.0; 3]; x.len()]).collect();
        for ((r, &s), &p) in rows.iter().zip(s).zip(p) {
            if p == 0.0 {
                continue;
            }
            for j in 0..4 {
                let m = self.mi(r.k[j]) as f64;
                let c = r.w[j] as f64 * m * p * s;
                let e = &mut dv[r.k[j].0][r.k[j].1 as usize];
                for (k, n) in r.n.to_array().into_iter().enumerate() {
                    e[k] += c * n as f64;
                }
            }
        }
        rows.iter().zip(s).map(|(r, &s)| s * (0..4).map(|j| { let e = dv[r.k[j].0][r.k[j].1 as usize]; r.w[j] as f64 * (e[0] * r.n.x as f64 + e[1] * r.n.y as f64 + e[2] * r.n.z as f64) }).sum::<f64>()).collect()
    }

    pub(super) fn solve_mprgp(&self, rows: &mut [VRow], base: &[Vec<Vec3>], vel: &mut [Vec<Vec3>], st: &mut CcdStats) -> bool {
        let n = rows.len();
        let dg: Vec<f64> = rows.iter().map(|r| (0..4).map(|j| (r.w[j] * r.w[j] * self.mi(r.k[j])) as f64).sum()).collect();
        let full: Vec<f64> = dg.iter().map(|&d| if d > 0.0 { 1.0 / d.sqrt() } else { 0.0 }).collect();
        // (`DAT_GROUP=c`: rows whose mass-scaled directions are within cos c of a group's (a
        // node against a node through every pair of their edges, a node near a crease) start
        // off, but the group's most closing row; an off row joins the solve when it closes past
        // its slack. Every row is still tested: the answer solves the whole problem.)
        let on = match std::env::var("DAT_GROUP").ok().and_then(|v| v.parse::<f32>().ok()) {
            Some(c) => self.group_reps(rows, base, c),
            None => vec![true; n],
        };
        let s: Vec<f64> = full.iter().zip(&on).map(|(&f, &o)| if o { f } else { 0.0 }).collect();
        let sd = self.scaled_diag(rows, base, &vec![false; n]);
        let lmax = (0..n).filter(|&i| dg[i] > 0.0).map(|i| sd[i] as f64 / dg[i]).fold(0.0f64, f64::max);
        let abar = 1.9 / lmax.max(1e-30);
        let long = std::env::var("DAT_MPRGP_LONG").is_ok_and(|v| v == "1");
        let mut mu: Vec<f64> = rows.iter().zip(&s).map(|(r, &s)| if s > 0.0 { r.l as f64 / s } else { 0.0 }).collect();
        let mut s = s;
        let lam = |mu: &[f64], s: &[f64]| -> Vec<f32> { mu.iter().zip(s).map(|(m, s)| (m * s) as f32).collect() };
        // The scaled gradient at μ from the true velocities (fixed point, as the settle test's).
        let grad = |mu: &[f64], s: &[f64], vel: &mut [Vec<Vec3>]| -> Vec<f64> {
            self.velocities(rows, &lam(mu, s), 1.0, base, vel);
            rows.iter().zip(s).map(|(r, &s)| s * (Self::normal(r, vel) + r.b) as f64).collect()
        };
        let dot = |a: &[f64], b: &[f64]| a.iter().zip(b).map(|(a, b)| a * b).sum::<f64>();
        let phi = |mu: &[f64], g: &[f64], s: &[f64]| -> Vec<f64> { mu.iter().zip(g).zip(s).map(|((&m, &g), &s)| if m > 0.0 && s > 0.0 { g } else { 0.0 }).collect() };
        let beta = |mu: &[f64], g: &[f64], s: &[f64]| -> Vec<f64> { mu.iter().zip(g).zip(s).map(|((&m, &g), &s)| if m <= 0.0 && s > 0.0 { g.min(0.0) } else { 0.0 }).collect() };
        let mut g = grad(&mu, &s, vel);
        let mut ok = self.settled(rows, &lam(&mu, &s), vel);
        let mut p = phi(&mu, &g, &s);
        let mut used = 0u32;
        // (`DAT_MPRGP_TRACE=n`: the n-th solve the cap leaves unsettled runs on to 4,096
        // products, printing at each power of two its unsettled rows and push work.)
        static CAPPED: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
        let trace_at: Option<usize> = std::env::var("DAT_MPRGP_TRACE").ok().and_then(|v| v.parse().ok());
        let mut cap = self.iters;
        let mut tracing = false;
        loop {
            if ok {
                break;
            }
            if used >= cap {
                if !tracing && trace_at.is_some_and(|t| CAPPED.fetch_add(1, std::sync::atomic::Ordering::Relaxed) == t) {
                    tracing = true;
                    cap = 4096;
                } else {
                    break;
                }
            }
            if tracing && used.is_power_of_two() {
                let l = lam(&mu, &s);
                let prec = self.precision(rows, &l, vel);
                let un = rows.iter().zip(&l).filter(|(r, &l)| !self.row_settled(r, l, vel, &prec)).count();
                let w: Vec<f64> = rows.iter().zip(&l).map(|(r, &l)| (l * (Self::normal(r, vel) + r.b)).max(0.0) as f64).collect();
                let free = mu.iter().filter(|&&m| m > 0.0).count();
                let closing = rows.iter().filter(|r| -(Self::normal(r, vel) + r.b) * self.h > super::gap_share() * self.pairs[r.q].xi.min(r.s0.max(0.0))).count();
                let signed: f64 = rows.iter().zip(&l).map(|(r, &l)| 0.5 * l as f64 * (Self::normal(r, vel) + r.b) as f64).sum();
                eprintln!("MPRGP it {used} rows {} free {free} unsettled {un} closing {closing} signed work {signed:.3e} J push work sum {:.3e} max {:.3e} J", rows.len(), w.iter().sum::<f64>(), w.iter().cloned().fold(0.0, f64::max));
            }
            // Off rows closing past their slack join (μ = 0), and the direction restarts.
            let mut joined = false;
            for (i, r) in rows.iter().enumerate() {
                if s[i] == 0.0 && full[i] > 0.0 && -(Self::normal(r, vel) + r.b) * self.h > super::gap_share() * self.pairs[r.q].xi.min(r.s0.max(0.0)) {
                    s[i] = full[i];
                    joined = true;
                }
            }
            if joined {
                st.group_joined += 1;
                g = grad(&mu, &s, vel);
                p = phi(&mu, &g, &s);
            }
            let ph = phi(&mu, &g, &s);
            let be = beta(&mu, &g, &s);
            let phit: f64 = mu.iter().zip(&ph).map(|(&m, &f)| if f > 0.0 { (m / abar).min(f) * f } else { f * f }).sum();
            if dot(&be, &be) <= phit {
                if p.iter().all(|&x| x == 0.0) {
                    p = ph.clone();
                }
                let ap = self.apply_scaled(rows, &s, &p, base);
                used += 1;
                let pap = dot(&p, &ap);
                let acg = if pap > 0.0 { dot(&g, &p) / pap } else { f64::INFINITY };
                let (af, hit) = p.iter().zip(&mu).enumerate().filter(|(_, (&p, _))| p > 0.0).map(|(i, (&p, &m))| (m / p, i)).fold((f64::INFINITY, usize::MAX), |a, b| if b.0 < a.0 { b } else { a });
                if acg <= af {
                    for (m, &p) in mu.iter_mut().zip(&p) {
                        *m = (*m - acg * p).max(0.0);
                    }
                    g = grad(&mu, &s, vel);
                    let ph = phi(&mu, &g, &s);
                    let gamma = if pap > 0.0 { dot(&ph, &ap) / pap } else { 0.0 };
                    p = ph.iter().zip(&p).map(|(f, p)| f - gamma * p).collect();
                } else {
                    for (m, &p) in mu.iter_mut().zip(&p) {
                        *m = (*m - af * p).max(0.0);
                    }
                    if hit != usize::MAX {
                        mu[hit] = 0.0;
                    }
                    g = grad(&mu, &s, vel);
                    let ph = phi(&mu, &g, &s);
                    // (`DAT_MPRGP_LONG=1`: the expansion's step from the Cauchy step along the
                    // free gradient, halved until the projected step lowers the objective, never
                    // below ᾱ.)
                    let mut a = abar;
                    if long {
                        let aph = self.apply_scaled(rows, &s, &ph, base);
                        used += 1;
                        let fa = dot(&ph, &aph);
                        a = if fa > 0.0 { (dot(&ph, &ph) / fa).max(abar) } else { abar };
                        while a > abar && used < cap {
                            let d: Vec<f64> = mu.iter().zip(&ph).map(|(&m, &f)| (m - a * f).max(0.0) - m).collect();
                            let ad = self.apply_scaled(rows, &s, &d, base);
                            used += 1;
                            if dot(&g, &d) + 0.5 * dot(&d, &ad) <= 0.0 {
                                break;
                            }
                            a = (0.5 * a).max(abar);
                        }
                    }
                    for (m, f) in mu.iter_mut().zip(&ph) {
                        *m = (*m - a * f).max(0.0);
                    }
                    used += 1;
                    g = grad(&mu, &s, vel);
                    p = phi(&mu, &g, &s);
                }
            } else {
                let ad = self.apply_scaled(rows, &s, &be, base);
                used += 1;
                let dad = dot(&be, &ad);
                let a = if dad > 0.0 { dot(&g, &be) / dad } else { 0.0 };
                for (m, &d) in mu.iter_mut().zip(&be) {
                    *m = (*m - a * d).max(0.0);
                }
                g = grad(&mu, &s, vel);
                p = phi(&mu, &g, &s);
            }
            ok = self.settled(rows, &lam(&mu, &s), vel);
        }
        st.row_iters += used as u64;
        for (r, l) in rows.iter_mut().zip(lam(&mu, &s)) {
            r.l = l;
        }
        self.velocities(rows, &rows.iter().map(|r| r.l).collect::<Vec<_>>(), 1.0, base, vel);
        ok
    }
}

impl Ctx<'_> {
    /// One row on a group (`DAT_GROUP`): rows keyed by the nodes they weigh (|w| over 1e-3 of the
    /// row's largest), grouped within a key while their mass-scaled directions are within cos
    /// `c` of the group's first; on, the row of each group closing most at the base velocities.
    fn group_reps(&self, rows: &[VRow], base: &[Vec<Vec3>], c: f32) -> Vec<bool> {
        let dir = |r: &VRow| -> Vec<((usize, u32), Vec3)> {
            let wm = r.w.iter().fold(0f32, |a, w| a.max(w.abs()));
            let mut v: Vec<((usize, u32), Vec3)> = Vec::new();
            for j in 0..4 {
                if r.w[j].abs() > 1e-3 * wm && self.mi(r.k[j]) > 0.0 {
                    let d = r.n * (r.w[j] * self.mi(r.k[j]).sqrt());
                    match v.iter_mut().find(|e| e.0 == r.k[j]) {
                        Some(e) => e.1 += d,
                        None => v.push((r.k[j], d)),
                    }
                }
            }
            v.sort_by_key(|e| e.0);
            v
        };
        let dirs: Vec<_> = rows.iter().map(dir).collect();
        let norm = |d: &[((usize, u32), Vec3)]| d.iter().map(|e| e.1.length_squared()).sum::<f32>().sqrt();
        let mut by_key: std::collections::BTreeMap<Vec<(usize, u32)>, Vec<usize>> = std::collections::BTreeMap::new();
        for (i, d) in dirs.iter().enumerate() {
            by_key.entry(d.iter().map(|e| e.0).collect()).or_default().push(i);
        }
        let mut on = vec![false; rows.len()];
        for members in by_key.values() {
            let mut left: Vec<usize> = members.clone();
            while let Some(&first) = left.first() {
                let nf = norm(&dirs[first]);
                let (grp, rest): (Vec<usize>, Vec<usize>) = left.iter().partition(|&&j| {
                    let dot: f32 = dirs[first].iter().zip(&dirs[j]).map(|(a, b)| a.1.dot(b.1)).sum();
                    dot >= c * nf * norm(&dirs[j])
                });
                let close = |i: usize| -(Self::normal(&rows[i], base) + rows[i].b) / norm(&dirs[i]).max(1e-30);
                let rep = grp.iter().copied().fold(grp[0], |a, b| if close(b) > close(a) { b } else { a });
                on[rep] = true;
                left = rest;
            }
        }
        on
    }
}

/// The weights of a torque-free row with normal `n` (`DAT_LEVER=2`): the point of the start
/// feature under the node along `n`, so the start gap Σ wⱼ·x0ⱼ = α·n with α > 0. Node against
/// triangle (`nn` 3, the node last): x₀ − a − u·e₁ − v·e₂ = α·n; edge against edge (`nn` 2):
/// P₂(t) − P₁(s) = α·n. None where the system is near singular, α ≤ 0, or the point lies more
/// than 10 % outside its feature.
pub(super) fn shift_weights(nn: usize, x: [Vec3; 4], n: Vec3) -> Option<[f32; 4]> {
    let d = |v: Vec3| glam::DVec3::new(v.x as f64, v.y as f64, v.z as f64);
    let nd = d(n);
    // Solve [c0 c1 c2]·(p, q, r) = rhs by Cramer's rule.
    let solve = |c0: glam::DVec3, c1: glam::DVec3, c2: glam::DVec3, rhs: glam::DVec3| -> Option<(f64, f64, f64)> {
        let det = c0.dot(c1.cross(c2));
        let scale = c0.length() * c1.length() * c2.length();
        if !(det.abs() > 1e-3 * scale) {
            return None;
        }
        Some((rhs.dot(c1.cross(c2)) / det, c0.dot(rhs.cross(c2)) / det, c0.dot(c1.cross(rhs)) / det))
    };
    let inside = |t: f64| (-0.1..=1.1).contains(&t);
    if nn == 3 {
        let (a, e1, e2) = (d(x[0]), d(x[1] - x[0]), d(x[2] - x[0]));
        let (u, v, al) = solve(e1, e2, nd, d(x[3]) - a)?;
        (al > 0.0 && inside(u) && inside(v) && inside(1.0 - u - v)).then(|| [-(1.0 - u - v) as f32, -u as f32, -v as f32, 1.0])
    } else {
        let (d1, d2) = (d(x[1] - x[0]), d(x[3] - x[2]));
        // −s·d1 + t·d2 − α·n = x0 − x2
        let (s, t, mal) = solve(-d1, d2, -nd, d(x[0]) - d(x[2]))?;
        (mal > 0.0 && inside(s) && inside(t)).then(|| [-(1.0 - s) as f32, -s as f32, (1.0 - t) as f32, t as f32])
    }
}

impl Ctx<'_> {
    /// The pass's work past the bounds as a whole (`DAT_SETTLE=sum`, a measurement): every row
    /// closes to within its slack as [`Self::row_settled`], and ½Σ λ·g ≤ [`PUSH_TOL`], g taken
    /// as 0 on a parting row within its rounding or push share. Near-copies of one contact (a
    /// node against adjacent triangles) share an impulse in any split; their pushes past and
    /// short of the bound cancel in the energy, which the per-row test does not see.
    pub(super) fn settled_sum(&self, rows: &[VRow], l: &[f32], vel: &[Vec<Vec3>], prec: &[Vec<f32>]) -> bool {
        let mut work = 0.0f64;
        for (r, &l) in rows.iter().zip(l) {
            let g = Self::normal(r, vel) + r.b;
            if -g * self.h > super::gap_share() * self.pairs[r.q].xi.min(r.s0.max(0.0)) {
                return false;
            }
            let rounding: f32 = (0..4).map(|j| r.w[j].abs() * prec[r.k[j].0][r.k[j].1 as usize]).sum();
            if self.sphere_row(r) && !self.row_settled(r, l, vel, prec) {
                return false;
            }
            if g < 0.0 || (g > super::push_share() * r.b.abs() && g > rounding) {
                work += 0.5 * l as f64 * g as f64;
            }
        }
        work <= super::push_tol() as f64
    }
}

pub(super) fn lever_arm(nn: usize, a: [Vec3; 4], mut w: [f32; 4], mut n: Vec3, fit: Option<([Vec3; 4], f32)>, st: &mut CcdStats) -> ([f32; 4], Vec3) {
    // Torque-free rows (`DAT_LEVER=1`, a measurement): the step applies an impulse
    // from the start positions (x1 = x0 + h·v), so a row's torque is its start gap
    // g₀ = Σ wⱼ·x0ⱼ crossed with λn; along g₀ it is none (frictionless contact's line
    // of action through both points), taken where g₀ is within 60° of the impact's n.
    // Torque-free by the weights (`DAT_LEVER=2`, a measurement; Fable's design,
    // 2026-11-28, `active::shift_weights`): the natural normal kept, the weights moved
    // to the start feature's point under the node along it, so Σ wⱼ·x0ⱼ ∥ n (the
    // discrete Noether condition); the turned normal where that point does not exist.
    // Strict contact's laws (`fit`: the positions the pair was fitted at and the gap it keeps)
    // shift the weights only to a point inside the feature with the same gap along n there, to
    // the sweep's tolerance. At a feature's end the normal is not the feature's and the gaps
    // differ: the pair was fitted again every round (95 to 555 rigid zones in head 100 against
    // none, 2026-12-22). Nor may the point move over ten times the arm it removes: along nearly
    // parallel edges it moved 5 mm for 0.01 mm of slide (`skew_edge_balanced_impact`).
    let shifted = if super::lever_shift() {
        shift_weights(nn, a, n)
    } else if let Some((at, xi)) = fit {
        shift_weights(nn, a, n).filter(|s| {
            let gap: Vec3 = (0..4).map(|j| a[j] * w[j]).sum();
            let step: Vec3 = (0..nn).map(|j| (a[j] - a[0]) * (s[j] - w[j])).sum();
            let moved: f32 = (0..4).map(|j| (s[j] - w[j]) * n.dot(at[j] - at[0])).sum();
            (0..4).all(|j| if j < nn { s[j] <= 0. } else { s[j] >= 0. })
                && moved.abs() <= (1. - super::relin_share()) * xi.min(n.dot(gap))
                && step.length() <= 10. * gap.cross(n).length()
        })
    } else {
        None
    };
    if let Some(ws) = shifted {
        w = ws;
        st.lever_shifted += 1;
    } else if super::lever() || super::lever_shift() {
        let g0: Vec3 = (0..4).map(|j| a[j] * w[j]).sum();
        let d = g0.normalize_or_zero();
        if d.dot(n) > 0.5 {
            n = d;
        }
    }
    (w, n)
}

#[cfg(test)]
#[path = "ccd_lever_tests.rs"]
mod lever_tests;

#[cfg(test)]
#[path = "ccd_slid_past_tests.rs"]
mod slid_past_tests;
