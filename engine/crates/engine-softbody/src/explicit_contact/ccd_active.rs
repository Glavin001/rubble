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
        let s: Vec<f64> = dg.iter().map(|&d| if d > 0.0 { 1.0 / d.sqrt() } else { 0.0 }).collect();
        let sd = self.scaled_diag(rows, base, &vec![false; n]);
        let lmax = (0..n).filter(|&i| dg[i] > 0.0).map(|i| sd[i] as f64 / dg[i]).fold(0.0f64, f64::max);
        let abar = 1.9 / lmax.max(1e-30);
        let long = std::env::var("DAT_MPRGP_LONG").is_ok_and(|v| v == "1");
        let mut mu: Vec<f64> = rows.iter().zip(&s).map(|(r, &s)| if s > 0.0 { r.l as f64 / s } else { 0.0 }).collect();
        let lam = |mu: &[f64]| -> Vec<f32> { mu.iter().zip(&s).map(|(m, s)| (m * s) as f32).collect() };
        // The scaled gradient at μ from the true velocities (fixed point, as the settle test's).
        let grad = |mu: &[f64], vel: &mut [Vec<Vec3>]| -> Vec<f64> {
            self.velocities(rows, &lam(mu), 1.0, base, vel);
            rows.iter().zip(&s).map(|(r, &s)| s * (Self::normal(r, vel) + r.b) as f64).collect()
        };
        let dot = |a: &[f64], b: &[f64]| a.iter().zip(b).map(|(a, b)| a * b).sum::<f64>();
        let phi = |mu: &[f64], g: &[f64]| -> Vec<f64> { mu.iter().zip(g).zip(&s).map(|((&m, &g), &s)| if m > 0.0 && s > 0.0 { g } else { 0.0 }).collect() };
        let beta = |mu: &[f64], g: &[f64]| -> Vec<f64> { mu.iter().zip(g).zip(&s).map(|((&m, &g), &s)| if m <= 0.0 && s > 0.0 { g.min(0.0) } else { 0.0 }).collect() };
        let mut g = grad(&mu, vel);
        let mut ok = self.settled(rows, &lam(&mu), vel);
        let mut p = phi(&mu, &g);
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
                let l = lam(&mu);
                let prec = self.precision(rows, &l, vel);
                let un = rows.iter().zip(&l).filter(|(r, &l)| !self.row_settled(r, l, vel, &prec)).count();
                let w: Vec<f64> = rows.iter().zip(&l).map(|(r, &l)| (l * (Self::normal(r, vel) + r.b)).max(0.0) as f64).collect();
                let free = mu.iter().filter(|&&m| m > 0.0).count();
                eprintln!("MPRGP it {used} rows {} free {free} unsettled {un} push work sum {:.3e} max {:.3e} J", rows.len(), w.iter().sum::<f64>(), w.iter().cloned().fold(0.0, f64::max));
            }
            let ph = phi(&mu, &g);
            let be = beta(&mu, &g);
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
                    g = grad(&mu, vel);
                    let ph = phi(&mu, &g);
                    let gamma = if pap > 0.0 { dot(&ph, &ap) / pap } else { 0.0 };
                    p = ph.iter().zip(&p).map(|(f, p)| f - gamma * p).collect();
                } else {
                    for (m, &p) in mu.iter_mut().zip(&p) {
                        *m = (*m - af * p).max(0.0);
                    }
                    if hit != usize::MAX {
                        mu[hit] = 0.0;
                    }
                    g = grad(&mu, vel);
                    let ph = phi(&mu, &g);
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
                    g = grad(&mu, vel);
                    p = phi(&mu, &g);
                }
            } else {
                let ad = self.apply_scaled(rows, &s, &be, base);
                used += 1;
                let dad = dot(&be, &ad);
                let a = if dad > 0.0 { dot(&g, &be) / dad } else { 0.0 };
                for (m, &d) in mu.iter_mut().zip(&be) {
                    *m = (*m - a * d).max(0.0);
                }
                g = grad(&mu, vel);
                p = phi(&mu, &g);
            }
            ok = self.settled(rows, &lam(&mu), vel);
        }
        st.row_iters += used as u64;
        for (r, l) in rows.iter_mut().zip(lam(&mu)) {
            r.l = l;
        }
        self.velocities(rows, &rows.iter().map(|r| r.l).collect::<Vec<_>>(), 1.0, base, vel);
        ok
    }
}
