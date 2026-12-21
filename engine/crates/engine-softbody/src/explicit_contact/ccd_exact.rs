//! The exact solve of a cluster of velocity-contact rows (`ccd_vel`) that APGD left unsettled.
//!
//! A cluster is the set of rows joined through the nodes they share. When the iterations end
//! with a row of a cluster unsettled, the whole cluster is solved exactly. That is the LCP
//! λ ≥ 0 ⟂ Aλ + c ≥ 0, with A = J M⁻¹ Jᵀ dense in f64 and the other rows' impulses held. Every
//! row that APGD failed on in a head-on crush (2026-11-27, head 100) already kept its gap. What
//! failed was a small over-push past the bound, about 1e-3 J a row, on rows that are nearly
//! parallel and share nodes. A is near singular there, and the first-order iterations crawl.
//! Before this, such a step fell to rigid impact zones, which took about 114 kJ of head 100's
//! 1,117 kJ.
//!
//! The method is Lawson–Hanson's active set (the NNLS algorithm, here on a convex QP): the free
//! set's equations solved by Cholesky; a step back to the boundary when a free row's impulse
//! would turn negative; the most violated bound row freed next. The strict solve starts
//! from the pre-impulse velocity, so the right-hand side contains no rounded APGD impulses.
//! The legacy diagnostics start from APGD's free set.
//! A near-dependent row whose pivot vanishes is normally kept at zero impulse. Its
//! bound can still be tighter. DAT_EXACT=support-pivot tries an improving exchange in
//! mixed-support clusters. All rows must still meet the original settlement criteria.

use super::{Ctx, VRow};
use glam::Vec3;
use std::collections::HashMap;

/// The largest cluster solved exactly (rows; a dense p×p matrix and its Cholesky factor). A
/// larger one is left to the zones and counted (`CcdStats::exact_big`).
pub(super) const EXACT_MAX_ROWS: usize = crate::normal_system::DENSE_LIMIT;

/// A free row whose Cholesky pivot is below this share of its diagonal is dependent on the free
/// rows before it, and is held bound. (At 1e-12, nearly parallel rows stayed free with impulses of
/// ±10 N·s against one another where 0.4 settles; their rounding and lever arms then moved the
/// cars, 2026-11-27.)
pub(super) const EXACT_PIVOT: f64 = 1e-6;

#[derive(Clone, Copy, PartialEq)]
enum Scope<'a> { Deformable(&'a [Vec<Vec3>]), FreshSupport, Mixed, MixedPivot, Anchored, Pressure, All }

impl Ctx<'_> {
    // A rigid zone containing a fixed support arrests every moving
    // member. Try a bounded normal-only solve before that fallback.
    // A fresh hit on a partly supported face has a unique lever arm.
    // It must not transfer all of a mobile corner's reaction to one
    // immovable vertex. Keep pressing and separating pairs on the normal
    // iterative path for DAT_EXACT=impact. DAT_EXACT=support applies
    // the same principle throughout a press. These are trials until all hits
    // also preserve the clearance and work bounds.
    pub(super) fn try_anchored(&self, rows: &[VRow]) -> bool {
        match std::env::var("DAT_EXACT").as_deref() {
            Ok("anchored") => rows.iter().any(|r| self.anchored(r)),
            Ok("impact") => rows.iter().any(|r| self.fresh_support(r)),
            Ok("support" | "support-pivot") => rows.iter().any(|r| self.mixed_support(r)),
            _ => false,
        }
    }

    fn fresh_support(&self, r: &VRow) -> bool {
        r.imp && r.b > 0. && self.mixed_support(r)
    }

    fn mixed_support(&self, r: &VRow) -> bool {
        let nn = self.pairs[r.q].nn;
        [0..nn, nn..4].into_iter().any(|side| {
            side.clone().any(|j| r.w[j] != 0. && self.mi(r.k[j]) == 0.)
                && side.into_iter().any(|j| r.w[j] != 0. && self.mi(r.k[j]) > 0.)
        })
    }

    fn anchored(&self, r: &VRow) -> bool {
        (0..4).any(|j| r.w[j] != 0. && self.mi(r.k[j]) == 0.)
    }

    /// Each row's cluster id: rows joined through a shared moving node.
    pub(super) fn clusters(&self, rows: &[VRow]) -> Vec<usize> {
        let mut parent: Vec<usize> = (0..rows.len()).collect();
        fn find(p: &mut [usize], mut i: usize) -> usize {
            while p[i] != i {
                p[i] = p[p[i]];
                i = p[i];
            }
            i
        }
        let mut at: HashMap<(usize, u32), usize> = HashMap::new();
        for (i, r) in rows.iter().enumerate() {
            for j in 0..4 {
                if self.mi(r.k[j]) > 0.0 && r.w[j] != 0.0 {
                    if let Some(&o) = at.get(&r.k[j]) {
                        let (a, b) = (find(&mut parent, i), find(&mut parent, o));
                        parent[a] = b;
                    } else {
                        at.insert(r.k[j], i);
                    }
                }
            }
        }
        (0..rows.len()).map(|i| find(&mut parent, i)).collect()
    }

    /// Solves every cluster that holds an unsettled row exactly, in place in `l`. Returns false
    /// when a cluster was past [`EXACT_MAX_ROWS`] (left as it was).
    pub(super) fn exact(&self, rows: &[VRow], l: &mut [f32], vel: &[Vec<Vec3>], st: &mut super::CcdStats, base: Option<&[Vec<Vec3>]>) -> bool {
        if let Some(base) = base {
            return self.solve_stalled(rows, l, vel, st, Scope::Deformable(base));
        }
        let scope = match std::env::var("DAT_EXACT").as_deref() {
            Ok("1") => Scope::All,
            _ if self.pressure => Scope::Pressure,
            Ok("impact") => Scope::FreshSupport,
            Ok("support") => Scope::Mixed,
            Ok("support-pivot") => Scope::MixedPivot,
            _ => Scope::Anchored,
        };
        self.solve_stalled(rows, l, vel, st, scope)
    }

    fn solve_stalled(&self, rows: &[VRow], l: &mut [f32], vel: &[Vec<Vec3>], st: &mut super::CcdStats, scope: Scope<'_>) -> bool {
        let comp = self.clusters(rows);
        let prec = self.precision(rows, l, vel);
        let bad: Vec<usize> = (0..rows.len()).filter(|&i| !self.row_settled(&rows[i], l[i], vel, &prec)).map(|i| comp[i]).collect();
        let mut done: Vec<usize> = Vec::new();
        let mut all = true;
        for c in bad {
            if done.contains(&c) {
                continue;
            }
            done.push(c);
            let idx: Vec<usize> = (0..rows.len()).filter(|&i| comp[i] == c).collect();
            // Bound the dense solve per connected cluster. Unrelated
            // simultaneous hits must not decide whether this one fits.
            let eligible = match scope {
                Scope::FreshSupport => idx.iter().any(|&i| self.fresh_support(&rows[i])),
                Scope::Mixed | Scope::MixedPivot => idx.iter().any(|&i| self.mixed_support(&rows[i])),
                Scope::Anchored => idx.iter().any(|&i| self.anchored(&rows[i])),
                Scope::Pressure | Scope::All | Scope::Deformable(_) => true,
            };
            // Adjacent contacts share compliance through a moving corner.
            // A large row count does not turn that corner into a fixed one.
            // Apply the same storage bound as the full reference solve.
            if !eligible || (!matches!(scope, Scope::Deformable(_) | Scope::All | Scope::Mixed | Scope::MixedPivot) && idx.len() > 8) {
                all = false;
                continue;
            }
            if idx.len() > EXACT_MAX_ROWS {
                st.exact_big += 1;
                all = false;
                continue;
            }
            st.exact += 1;
            st.exact_rows += idx.len() as u64;
            // A cluster includes every row sharing a mobile degree of freedom.
            // Reset only this cluster, leaving disjoint settled impulses alone.
            let pivots = if let Scope::Deformable(base) = scope {
                for &i in &idx { l[i] = 0.; }
                self.solve_cluster(rows, &idx, l, base, true)
            } else {
                self.solve_cluster(rows, &idx, l, vel, scope == Scope::MixedPivot)
            };
            st.exact_pivots += pivots as u64;
        }
        all
    }

    /// One cluster's LCP by Lawson–Hanson; returns the pivots it took.
    pub(super) fn exact_cluster(&self, rows: &[VRow], idx: &[usize], l: &mut [f32], vel: &[Vec<Vec3>]) -> usize {
        self.solve_cluster(rows, idx, l, vel, false)
    }

    fn solve_cluster(&self, rows: &[VRow], idx: &[usize], l: &mut [f32], vel: &[Vec<Vec3>], exchange: bool) -> usize {
        let p = idx.len();
        // A = J M⁻¹ Jᵀ over the cluster, from each node's rows.
        let mut at: std::collections::BTreeMap<(usize, u32), Vec<(usize, glam::DVec3)>> = Default::default();
        for (a, &i) in idx.iter().enumerate() {
            let r = &rows[i];
            for j in 0..4 {
                let m = self.mi(r.k[j]);
                if m > 0.0 && r.w[j] != 0.0 {
                    at.entry(r.k[j]).or_default().push((a, (r.n * r.w[j]).as_dvec3() * (m as f64).sqrt()));
                }
            }
        }
        let mut am = vec![0.0f64; p * p];
        for list in at.values() {
            for &(a, u) in list {
                for &(b, v) in list {
                    am[a * p + b] += u.dot(v);
                }
            }
        }
        // c = g − Aλ: the gaps with the cluster's own impulses taken out (vel holds them).
        let mut lam: Vec<f64> = idx.iter().map(|&i| l[i] as f64).collect();
        let g: Vec<f64> = idx.iter().map(|&i| {
            let r = &rows[i];
            (0..4).map(|j| r.w[j] as f64 * r.n.as_dvec3().dot(vel[r.k[j].0][r.k[j].1 as usize].as_dvec3())).sum::<f64>() + r.b as f64
        }).collect();
        let c: Vec<f64> = (0..p).map(|a| g[a] - (0..p).map(|b| am[a * p + b] * lam[b]).sum::<f64>()).collect();
        let w = |lam: &[f64]| -> Vec<f64> { (0..p).map(|a| c[a] + (0..p).map(|b| am[a * p + b] * lam[b]).sum::<f64>()).collect() };
        // A row's violation worth freeing: closing past its bound by more than f64 rounding of
        // the speeds involved.
        let scale = g.iter().fold(1.0f64, |s, x| s.max(x.abs())) + c.iter().fold(0.0f64, |s, x| s.max(x.abs()));
        let tol = 1e-12 * scale;
        let mut free: Vec<bool> = lam.iter().map(|&x| x > 0.0).collect();
        let mut stuck: Vec<bool> = vec![false; p];
        let mut pivots = 0usize;
        for _ in 0..4 * p + 8 {
            // Inner loop: the free set's equations, stepping back while an impulse turns negative.
            for _ in 0..p + 1 {
                let mut f: Vec<usize> = (0..p).filter(|&a| free[a]).collect();
                // Factor the existing basis first. A dependent newcomer
                // must compete with the whole basis, regardless of row ID.
                if exchange { f.sort_by_key(|&i| lam[i] == 0.); }
                let z = match chol_solve(&am, p, &f, &c) {
                    Ok(z) => z,
                    Err(k) => {
                        if exchange {
                            if let Some(leaving) = pivot::exchange(&am, &f, k, &w(&lam), &mut lam, tol) {
                                free[leaving] = false;
                                // Dependence was established only on the old basis.
                                stuck.fill(false);
                                pivots += 1;
                                continue;
                            }
                        }
                        // No improving exchange. Keep the dependent multiplier at zero.
                        free[f[k]] = false;
                        stuck[f[k]] = true;
                        lam[f[k]] = 0.0;
                        continue;
                    }
                };
                if z.iter().all(|&x| x > 0.0) {
                    for (k, &a) in f.iter().enumerate() {
                        lam[a] = z[k];
                    }
                    break;
                }
                let mut alpha = 1.0f64;
                for (k, &a) in f.iter().enumerate() {
                    if z[k] <= 0.0 {
                        alpha = alpha.min(lam[a] / (lam[a] - z[k]));
                    }
                }
                let top = lam.iter().fold(0.0f64, |m, &x| m.max(x));
                for (k, &a) in f.iter().enumerate() {
                    lam[a] += alpha * (z[k] - lam[a]);
                    if lam[a] <= 1e-14 * top {
                        lam[a] = 0.0;
                        free[a] = false;
                        if exchange { stuck.fill(false); }
                    }
                }
            }
            let wv = w(&lam);
            let next = (0..p).filter(|&a| !free[a] && !stuck[a] && wv[a] < -tol).min_by(|&a, &b| wv[a].total_cmp(&wv[b]));
            let Some(j) = next else { break };
            free[j] = true;
            pivots += 1;
        }
        for (k, &i) in idx.iter().enumerate() {
            l[i] = lam[k].max(0.0) as f32;
        }
        pivots
    }
}

/// Solves A_FF z = −c_F by Cholesky (f64). Err(k) when the k-th free row's pivot is not
/// positive past rounding (that row is a combination of the ones before it).
fn chol_solve(am: &[f64], p: usize, f: &[usize], c: &[f64]) -> Result<Vec<f64>, usize> {
    let n = f.len();
    let mut lo = vec![0.0f64; n * n];
    for i in 0..n {
        for j in 0..=i {
            let mut s = am[f[i] * p + f[j]];
            for k in 0..j {
                s -= lo[i * n + k] * lo[j * n + k];
            }
            if i == j {
                if s <= EXACT_PIVOT * am[f[i] * p + f[i]].max(1e-300) {
                    return Err(i);
                }
                lo[i * n + i] = s.sqrt();
            } else {
                lo[i * n + j] = s / lo[j * n + j];
            }
        }
    }
    let mut y = vec![0.0f64; n];
    for i in 0..n {
        let mut s = -c[f[i]];
        for k in 0..i {
            s -= lo[i * n + k] * y[k];
        }
        y[i] = s / lo[i * n + i];
    }
    for i in (0..n).rev() {
        let mut s = y[i];
        for k in i + 1..n {
            s -= lo[k * n + i] * y[k];
        }
        y[i] = s / lo[i * n + i];
    }
    Ok(y)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::explicit_contact::ccd::{CcdPair, CcdStats};

    #[test]
    fn mixed_support_leaves_disjoint_free_rows_unchanged() {
        // Two disjoint 1 kg probes enter with 4 m/s excess normal speed.
        // Only the first face transfers 1/4 of its reaction to a footing.
        let pairs = [0u32,3].map(|i| CcdPair {
            k: [(0,i),(0,i+1),(0,i+2),(1,i/3)], nn:3, xi:0.0005, covered:0,
        });
        let rows = [0,1].map(|q| VRow {
            q, k:pairs[q].k, w:[-0.25,-0.25,-0.5,1.], n:Vec3::Z,
            b:1., l:0., s0:0.001, imp:true,
        });
        let ctx = Ctx {pairs:&pairs, x0:&[], im:&[vec![0.,1.,1.,1.,1.,1.],vec![1.,1.]],
            h:0.0005, iters:32, newton_e:0., pressure:false, precise:false, first_sphere:None};
        let mut v = vec![vec![Vec3::ZERO;6],vec![Vec3::new(3.,0.,-5.);2]];
        let mut l = [0.,0.];
        let mut stats = CcdStats::default();
        assert!(ctx.fresh_support(&rows[0]));
        assert!(!ctx.fresh_support(&rows[1]));
        assert!(!ctx.fresh_support(&VRow {imp:false,..rows[0]}));
        assert!(!ctx.fresh_support(&VRow {b:0.,..rows[0]}));
        assert!(!ctx.fresh_support(&VRow {w:[0.,-0.5,-0.5,1.],..rows[0]}));
        assert!(!ctx.solve_stalled(&rows,&mut l,&v,&mut stats,Scope::FreshSupport));
        assert_eq!(stats.exact_rows,1);
        let impulse = 4./(1.+0.25*0.25+0.5*0.5);
        assert!((l[0]-impulse).abs()<1e-6);
        assert_eq!(l[1],0.);
        let before = v.clone();
        ctx.velocities(&rows,&l,1.,&before,&mut v);
        assert_eq!(v[1][0].x,3.);
        assert_eq!(v[1][1],before[1][1]);
        assert_eq!(v[0][0],Vec3::ZERO);
        assert_eq!(&v[0][3..],&before[0][3..]);
        assert!((v[0][1].z+v[0][2].z+0.75*impulse).abs()<1e-6);
    }

    #[test]
    fn supported_crease_preserves_tangent_and_splits_normal_impulse() {
        // A 1 kg slider closes on two frictionless faces. Their normals
        // (±3,4,0)/5 require equal impulses 5/(2·4/5) = 3.125 N s.
        // The shared tangent speed is unconstrained. Rigid arrest would
        // incorrectly remove its 4.5 J along with the 12.5 J of closing.
        for order in [1., -1.] {
            let pairs = [0u32,3].map(|i| CcdPair {
                k: [(0,i),(0,i+1),(0,i+2),(1,0)], nn:3, xi:0.0005, covered:0,
            });
            let mut rows = [0,1].map(|q| VRow {
                q, k:pairs[q].k, w:[-0.25,-0.25,-0.5,1.],
                n:Vec3::new([order,-order][q]*0.6,0.8,0.),
                b:0., l:0., s0:0.0005, imp:true,
            });
            let ctx = Ctx {pairs:&pairs, x0:&[], im:&[vec![0.;6],vec![1.]],
                h:0.0005, iters:32, newton_e:0., pressure:false, precise:false, first_sphere:None};
            let mut v = vec![vec![Vec3::ZERO;6],vec![Vec3::new(0.,-5.,3.)]];
            let mut l = [0.,0.];
            let mut stats = CcdStats::default();
            assert!(ctx.solve_stalled(&rows, &mut l, &v, &mut stats, Scope::Anchored));
            assert_eq!(stats.exact_rows,2);
            assert!(l.iter().all(|x| (x-3.125).abs()<1e-6));
            ctx.velocities(&rows, &l, 1., &v.clone(), &mut v);
            assert!(ctx.settled(&rows,&l,&v));
            assert!(v[1][0].distance(3.*Vec3::Z) < 1e-6);
            assert!(v[0].iter().all(|&u| u == Vec3::ZERO));
            rows[0].w = [0.,0.,0.,1.];
            assert!(!ctx.anchored(&rows[0]));
        }
    }
}

#[cfg(test)]
#[path = "ccd_support_tests.rs"]
mod support_tests;

#[path = "ccd_support_pivot.rs"]
mod pivot;
