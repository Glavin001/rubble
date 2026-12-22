//! Higher precision CPU reference. Keep mass splitting and the ordinary
//! contact law, changing only the arithmetic of row accumulation.
use super::{Ctx, VRow, Vec3};
use glam::DVec3;

/// Inverse mass (1/kg) under which a node's fixed-point sum is of its impulses, divided by the
/// mass afterwards: a wall's corner never moves a whole unit, and would lose its reaction.
pub const HEAVY: f32 = 1e-9;

// A 2^-36 m/s unit is below one f32 ULP at ordinary impact speeds and
// leaves 26 whole magnitude bits in the old 62-bit term range. Use checked
// i128 sums on CPU to avoid reducing the supported velocity range.
pub(super) const SCALE: f64 = (1u64 << 36) as f64;

impl crate::explicit_contact::Dat {
    /// CPU only, opt in. Increase velocity-row fixed-point precision and
    /// compute free rigid-zone moments in f64. Node storage remains f32.
    pub fn precise_velocity(&mut self, on: bool) {
        self.warm.precise = on;
    }
}

fn delta(r: &VRow, w: f32, mi: f32, l: f32, s: f32) -> DVec3 {
    r.n.as_dvec3() * (f64::from(w) * f64::from(mi) * f64::from(l) * f64::from(s))
}

/// The gap strict contact's laws may lose in one step, of the gap a pair holds.
pub(super) fn gap_slack(gap: f32) -> f32 {
    0.1 * super::ROW_GAP_SHARE * gap
}

impl Ctx<'_> {
    pub(super) fn settled(&self, rows: &[VRow], l: &[f32], vel: &[Vec<Vec3>]) -> bool {
        let prec = self.precision(rows, l, vel);
        if super::settle_sum() {
            return self.settled_sum(rows, l, vel, &prec);
        }
        rows.iter()
            .zip(l)
            .all(|(r, &l)| self.row_settled(r, l, vel, &prec))
    }

    // Strict contact's laws aim for a tenth of that closing slack ([`gap_slack`]). A held load
    // spends the slack again every step: at 1% a pressed 0.5 mm gap wore to 0.03 in 0.2 s, where
    // no solve could settle. A solve that cannot reach it keeps the ordinary test.
    pub(super) fn held(&self, rows: &[VRow], l: &[f32], vel: &[Vec<Vec3>], strict: bool) -> bool {
        self.settled(rows, l, vel) && (!strict || {
            let prec = self.precision(rows, l, vel);
            rows.iter().all(|r| {
                let rounding: f32 = (0..4).map(|j| r.w[j].abs() * prec[r.k[j].0][r.k[j].1 as usize]).sum();
                let closing = -(Self::normal(r, vel) + r.b);
                closing <= rounding || closing * self.h <= gap_slack(self.pairs[r.q].xi.min(r.s0.max(0.)))
            })
        })
    }

    // The ordinary closing allowance is a share of the start gap. A refit
    // can leave that gap at zero or slightly negative along the new normal,
    // which asks an f32 velocity for an exact zero. Accept a dense solution
    // that closes by no more than its nodes' velocity rounding. The finite
    // sweep still decides whether the drift crosses. Strict contact only.
    pub(super) fn settled_to_rounding(&self, rows: &[VRow], l: &[f32], vel: &[Vec<Vec3>]) -> bool {
        let prec = self.precision(rows, l, vel);
        rows.iter().zip(l).all(|(r, &l)| {
            let g = Self::normal(r, vel) + r.b;
            let rounding: f32 = (0..4)
                .map(|j| r.w[j].abs() * prec[r.k[j].0][r.k[j].1 as usize])
                .sum();
            self.row_settled(r, l, vel, &prec) || (g < 0. && g >= -rounding)
        })
    }

    // Opposing row impulses can lose their small resultant before the
    // sum. Re-evaluate the same multipliers from free motion, widening
    // products and final addition at the original fixed-point scale.
    // Keep the original settlement test and record the actual rounding.
    pub(super) fn refine_sum(
        &self,
        rows: &[VRow],
        lambda: &[f32],
        base: &[Vec<Vec3>],
        vel: &mut [Vec<Vec3>],
    ) -> bool {
        self.wide_velocities(rows, lambda, 1., base, vel);
        self.settled(rows, lambda, vel)
    }

    // Casting the dense solution back to stored multipliers can leave
    // a loaded row pushing. Make one projected coordinate sweep on the
    // same quadratic, then certify EVERY row again from free motion.
    pub(super) fn refine_dense(
        &self,
        rows: &[VRow],
        lambda: &mut [f32],
        base: &[Vec<Vec3>],
        vel: &mut [Vec<Vec3>],
    ) -> bool {
        if self.refine_sum(rows, lambda, base, vel) {
            return true;
        }
        let prec = self.precision(rows, lambda, vel);
        for (i, r) in rows.iter().enumerate() {
            if self.row_settled(r, lambda[i], vel, &prec) {
                continue;
            }
            let inv: f64 = (0..4)
                .map(|j| f64::from(self.mi(r.k[j])) * f64::from(r.w[j]).powi(2))
                .sum();
            let n = r.n.as_dvec3();
            let diag = inv * n.length_squared();
            if diag <= 0. {
                return false;
            }
            let g = (0..4).fold(f64::from(r.b), |g, j| {
                let (b, k) = r.k[j];
                g + f64::from(r.w[j]) * n.dot(vel[b][k as usize].as_dvec3())
            });
            lambda[i] = (f64::from(lambda[i]) - g / diag).max(0.) as f32;
            self.wide_velocities(rows, lambda, 1., base, vel);
        }
        self.settled(rows, lambda, vel)
    }

    pub(super) fn wide_velocities(
        &self,
        rows: &[VRow],
        lambda: &[f32],
        s: f32,
        base: &[Vec<Vec3>],
        vel: &mut [Vec<Vec3>],
    ) {
        let scale = if self.precise {
            SCALE
        } else {
            f64::from(super::VEL_FIXED)
        };
        let mut sums: Vec<_> = base.iter().map(|v| vec![[0i128; 3]; v.len()]).collect();
        for (r, &l) in rows.iter().zip(lambda) {
            if l == 0. {
                continue;
            }
            for (&k, &w) in r.k.iter().zip(&r.w) {
                let mi = self.mi(k);
                if mi <= 0. || w == 0. {
                    continue;
                }
                let dv = delta(r, w, if mi < HEAVY { 1. } else { mi }, l, s);
                for (a, q) in sums[k.0][k.1 as usize].iter_mut().zip(dv.to_array()) {
                    let f = (q * scale).round_ties_even();
                    assert!(
                        f.abs() < (1u128 << 127) as f64,
                        "reference contact impulse outside fixed point range"
                    );
                    *a = a
                        .checked_add(f as i128)
                        .expect("reference impulse sum overflow");
                }
            }
        }
        for (b, body) in sums.iter().enumerate() {
            for (i, s) in body.iter().enumerate() {
                let mut dv = DVec3::from_array(s.map(|x| x as f64 / scale));
                if self.im[b][i] < HEAVY {
                    dv *= f64::from(self.im[b][i]);
                }
                vel[b][i] = (base[b][i].as_dvec3() + dv).as_vec3();
            }
        }
    }

    pub(super) fn measure_impulse(&self, r: &VRow, st: &mut super::CcdStats, wide: bool) {
        // Fixed nodes receive their Jacobian share even though they
        // cannot accelerate. Sum accepted rows, including relists.
        for (&k, &w) in r.k.iter().zip(&r.w) {
            if w == 0. {
                continue;
            }
            let mi = match self.mi(k) {
                m if m > 0. && m < HEAVY => 1.,
                m => m,
            };
            if mi == 0. {
                st.fixed_row_impulse += r.n.as_dvec3() * f64::from(w) * f64::from(r.l);
            } else if wide {
                let scale = if self.precise {
                    SCALE
                } else {
                    f64::from(super::VEL_FIXED)
                };
                st.measure_rounding(delta(r, w, mi, r.l, 1.), mi, scale);
            } else {
                st.measure_rounding(
                    (r.n * (w * mi * r.l)).as_dvec3(),
                    mi,
                    f64::from(super::VEL_FIXED),
                );
            }
        }
    }
}

/// Eight 1 kg tips come to the same speed as a 256 kg vertex. Each
/// contribution to the plate is 2^-24 m/s, below half the 2^-22 unit.
/// Losing all eight leaves 2^-13 N s unbalanced. Exercise only the
/// accumulation of the exact impulses, independent of solver convergence.
#[test]
fn many_small_hits_transfer_their_full_momentum() {
    let lambda = 1. / 65536.;
    let final_speed = -8. * lambda / 256.;
    let u = final_speed - lambda;
    let im = [vec![1. / 256.; 3], vec![1.; 8]];
    let ctx = Ctx {
        pairs: &[],
        x0: &[],
        im: &im,
        h: 0.0005,
        iters: 0,
        pressure: false,
        newton_e: 0.,
        first_sphere: None,
        precise: true,
    };
    let mut rows: Vec<_> = (0..8)
        .map(|i| VRow {
            q: i,
            k: [(0, 0), (0, 1), (0, 2), (1, i as u32)],
            w: [-1., 0., 0., 1.],
            n: Vec3::Z,
            b: 0.,
            l: lambda,
            s0: 0.,
            imp: true,
        })
        .collect();
    let mut stats = super::CcdStats::default();
    for row in &rows {
        ctx.measure_impulse(row, &mut stats, ctx.precise);
    }
    assert_eq!(stats.row_rounding, DVec3::ZERO);
    assert_eq!(stats.fixed_row_impulse, DVec3::ZERO);
    let base = [vec![Vec3::ZERO; 3], vec![Vec3::Z * u; 8]];
    let mut output = base.clone();
    for _ in 0..2 {
        ctx.velocities(&rows, &[lambda; 8], 1., &base, &mut output);
        assert_eq!(output[0], [Vec3::Z * final_speed, Vec3::ZERO, Vec3::ZERO]);
        assert_eq!(output[1], [Vec3::Z * final_speed; 8]);
        assert_eq!(
            256. * output[0][0].z + output[1].iter().map(|v| v.z).sum::<f32>(),
            8. * u
        );
        rows.reverse();
    }
}

#[test]
fn opposing_impulses_preserve_the_exact_small_resultant() {
    // An edge is pressed by opposite loads. On the 1 kg vertex the
    // net impulse is 3/4 (1024 + 2^-13) - 768 = 3/32768 N s.
    // Rounding that first product to f32 changes the result to 4/32768.
    let k = [(0, 0), (0, 1), (1, 0), (1, 1)];
    let pairs = [super::CcdPair {
        k,
        nn: 2,
        xi: 0.0005,
        covered: 0,
    }];
    let ctx = Ctx {
        pairs: &pairs,
        x0: &[],
        im: &[vec![0.; 2], vec![1., 0.]],
        h: 0.0005,
        iters: 0,
        pressure: true,
        newton_e: 0.,
        first_sphere: None,
        precise: false,
    };
    let row = |n, u| VRow {
        q: 0,
        k,
        w: [-1., 0., u, 1. - u],
        n,
        b: 0.,
        l: 0.,
        s0: 0.0005,
        imp: false,
    };
    let rows = [row(Vec3::Z, 0.75), row(-Vec3::Z, 1.)];
    let lambda = [1024. + 1. / 8192., 768.];
    let base = [
        vec![Vec3::ZERO; 2],
        vec![-Vec3::Z * (3. / 32768.), Vec3::ZERO],
    ];
    let mut v = base.clone();
    ctx.velocities(&rows, &lambda, 1., &base, &mut v);
    assert_eq!(v[1][0].z, 1. / 32768.);
    assert!(!ctx.settled(&rows, &lambda, &v));
    assert!(ctx.refine_sum(&rows, &lambda, &base, &mut v));
    assert_eq!(v[1][0], Vec3::ZERO);
    // An actual excess impulse must still fail.
    assert!(!ctx.refine_sum(&rows, &[lambda[0], 767.], &base, &mut v));
}

#[test]
fn projected_refinement_rechecks_coupled_rows() {
    // A unit mass against two stationary planes. The unique sticking
    // solution cancels -(4 n1 + 2 n2) with reactions 4 and 2 N s.
    let k = [(0, 0), (0, 1), (1, 0), (1, 1)];
    let pairs = [super::CcdPair {
        k,
        nn: 2,
        xi: 0.0005,
        covered: 0,
    }];
    let ctx = Ctx {
        pairs: &pairs,
        x0: &[],
        im: &[vec![0.; 2], vec![1., 0.]],
        h: 0.0005,
        iters: 0,
        pressure: true,
        newton_e: 0.,
        first_sphere: None,
        precise: false,
    };
    let row = |n| VRow {
        q: 0,
        k,
        w: [-1., 0., 1., 0.],
        n,
        b: 0.,
        l: 0.,
        s0: 0.0005,
        imp: false,
    };
    let n = Vec3::new(0.6, 0., 0.8);
    let rows = [row(Vec3::X), row(n)];
    let base = [
        vec![Vec3::ZERO; 2],
        vec![-4. * Vec3::X - 2. * n, Vec3::ZERO],
    ];
    let mut v = base.clone();
    let mut lambda = [4.01, 2.];
    assert!(!ctx.refine_sum(&rows, &lambda, &base, &mut v));
    assert!(ctx.refine_dense(&rows, &mut lambda, &base, &mut v));
    assert!((lambda[0] - 4.).abs() <= 4. * f32::EPSILON);
    assert_eq!(lambda[1], 2.);
    assert!(v[1][0].length() <= 4. * f32::EPSILON);

    // Correcting the second load can reopen the first. One sweep is
    // insufficient here and must never be accepted as a converged solve.
    let mut bad = [4., 2.25];
    assert!(!ctx.refine_dense(&rows, &mut bad, &base, &mut v));
    assert!(v[1][0].x < -0.01);
}

/// Reduced from step 50 of the generated sedan at 100 km/h. A refitted
/// row started 0.0958 mm behind its own normal, so its closing allowance
/// was zero. The dense solution missed zero by one f32 step at 9.8 m/s.
/// One step is 2^-20 m/s, below any f32 correction at this speed.
#[test]
fn a_closed_start_gap_allows_velocity_rounding_only() {
    let k = [(0, 0), (0, 1), (0, 2), (1, 0)];
    let ctx = Ctx {
        pairs: &[super::CcdPair { k, nn: 3, xi: 0.002, covered: 0 }],
        x0: &[],
        im: &[vec![0.5; 3], vec![0.5]],
        h: 0.0005,
        iters: 32,
        newton_e: 0.,
        pressure: false,
        precise: false,
        first_sphere: None,
    };
    let row = |s0| VRow { q: 0, k, w: [-0.25, 0., -0.75, 1.], n: Vec3::Z, b: 0., l: 3., s0, imp: false };
    let ulp = 2f32.powi(-20);
    let speed = |close: f32| [vec![-9.8125 * Vec3::Z; 3], vec![(-9.8125 - close) * Vec3::Z]];
    for s0 in [-0.0000958, 0.] {
        let test = |close| ctx.settled_to_rounding(&[row(s0)], &[3.], &speed(close));
        assert!(!ctx.settled(&[row(s0)], &[3.], &speed(ulp)));
        assert!(test(0.) && test(ulp));
        // 0.0005 m/s would close 0.25 micrometres in a step.
        assert!(!test(0.0005) && !test(0.01));
        // Pushing apart under load is not covered by this allowance.
        assert!(!test(-0.01));
    }
}
