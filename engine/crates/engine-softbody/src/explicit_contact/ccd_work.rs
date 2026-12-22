//! Impact classification and work attribution for velocity contact.
use super::super::ccd::ContactLoss;
use super::{velocity_rounds, CcdPair, CcdStats, Ctx, VRow, Warm};
use glam::Vec3;

#[path = "ccd_surface.rs"]
mod surface;

fn crosses_surface(pre: f32, free: f32, h: f32, separation: f32) -> bool {
    pre < 0. && free * h < -separation.max(0.)
}

impl Ctx<'_> {
    pub(super) fn record_unsettled(&self, rows: &[VRow], vel: &[Vec<Vec3>], warm: &mut Warm) {
        let impulses: Vec<_> = rows.iter().map(|r| r.l).collect();
        let prec = self.precision(rows, &impulses, vel);
        for r in rows {
            if !self.row_settled(r, r.l, vel, &prec) {
                warm.unsettled.push(super::UnsettledRow {
                    nodes: r.k,
                    impulse_ns: r.l,
                    residual_mps: Self::normal(r, vel) + r.b,
                });
            }
        }
    }

    // A row sharing no moving node has a scalar complementarity
    // solution. Warm impulses are guesses, even if their error falls
    // inside the iterative solver's stopping window. Static anchors
    // cannot transmit impulses between rows.
    pub(super) fn initialize_rows(
        &self,
        rows: &mut [VRow],
        dup: &[bool],
        base: &[Vec<Vec3>],
    ) -> Vec<f32> {
        use super::GERSH_FIXED;
        // Count nonzero coefficients separately from the fixed-point
        // sum. Even a weight below one quantization unit couples rows.
        let mut sums: Vec<_> = base.iter().map(|x| vec![(0i32, 0u32); x.len()]).collect();
        for (r, &skip) in rows.iter().zip(dup) {
            if skip {
                continue;
            }
            for (&k, &w) in r.k.iter().zip(&r.w) {
                if w != 0. && self.mi(k) > 0. {
                    let node = &mut sums[k.0][k.1 as usize];
                    node.0 += (w.abs() * GERSH_FIXED).round_ties_even() as i32;
                    node.1 += 1;
                }
            }
        }
        rows.iter_mut()
            .zip(dup)
            .map(|(r, &skip)| {
                if skip {
                    return 0.;
                }
                // The scalar solution also holds when both features are
                // mobile. The sum below includes both inverse masses.
                let mut independent = true;
                let mut inv_mass = 0.;
                let mut diagonal = 0.;
                for (&k, &w) in r.k.iter().zip(&r.w) {
                    let (sum, uses) = sums[k.0][k.1 as usize];
                    let mi = self.mi(k);
                    independent &= w == 0. || uses <= 1;
                    inv_mass += w * w * mi;
                    diagonal += w.abs() * mi * (sum as f32 / GERSH_FIXED);
                }
                if independent && inv_mass > 0. {
                    r.l = (-(Self::normal(r, base) + r.b) / inv_mass).max(0.);
                }
                diagonal
            })
            .collect()
    }

    // g(after)-g(base) = Σ λᵢ Jᵢ·(pre + after + base - vf)/2.
    // The last two terms cancel on the first pass. On a relist, include
    // the previous impulses exactly once. A face sharing moving nodes
    // with another row needs the final velocity of the whole solve.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn record_work(
        &self,
        rows: &[VRow],
        pre: &[Vec<Vec3>],
        base: &[Vec<Vec3>],
        post: &[Vec<Vec3>],
        warm: &Warm,
        st: &mut CcdStats,
        wide: bool,
    ) {
        if warm.vf.len() != base.len() {
            return;
        }
        for r in rows.iter().filter(|r| r.l > 0.) {
            self.measure_impulse(r, st, wide);
            let u = Self::normal(r, pre);
            let v = Self::normal(r, post);
            let prior = Self::normal(r, base) as f64 - Self::normal(r, &warm.vf) as f64;
            let work = 0.5 * r.l as f64 * (u as f64 + v as f64 + prior);
            if work < st.largest_loss.map_or(0., |l| l.work)
                || work > st.largest_row_gain.map_or(0., |g| g.row.work)
            {
                let row = ContactLoss {
                    nodes: r.k,
                    weights: r.w,
                    split: self.pairs[r.q].nn,
                    normal: r.n.to_array(),
                    prior,
                    pre: f64::from(u),
                    post: f64::from(v),
                    impulse: f64::from(r.l),
                    work,
                };
                if work < 0. {
                    st.largest_loss = Some(row);
                } else {
                    st.largest_row_gain = Some(super::super::ccd::RowGain {
                        row,
                        free_speed: Self::normal(r, &warm.vf),
                        start_gap: r.s0,
                        clearance: self.pairs[r.q].xi,
                    });
                }
            }
        }
    }

    // DAT_RESTITUTE=surface is experimental. Only use Newton's bound if
    // the free end crosses the row plane, not just the numerical gap.
    // Reflect the incoming speed, never the increment from a pressing beam.
    pub(super) fn impact_bound(
        &self,
        r: &mut VRow,
        pre: &[Vec<Vec3>],
        free: &[Vec<Vec3>],
        warm: &Warm,
    ) {
        if pre.is_empty() {
            return;
        }
        if self.return_bound(r, pre, warm) {
            return;
        }
        let u = Self::normal(r, pre);
        r.imp = u < 0. && !warm.touched_prev.contains(&r.k);
        // Extra bodies are rigid spheres. Their centre never reaches
        // the panel plane. Once the swept surface hits, compression must
        // stop relative closing before Poisson returns the impulse.
        let sphere = self.sphere_row(r);
        if sphere {
            r.imp &= !warm.touched_next.contains(&r.k);
            if r.imp {
                r.b = 0.;
            }
        } else if warm.surface_impacts {
            // Keep the impact classification even if the energy guard
            // reduces restitution to zero on this pass.
            // A loaded pair can separate and return within consecutive
            // steps. Require a resolved flight interval. The bound is
            // formed by four weighted dot products and a subtraction.
            // A rounded positive bound alone cannot rearm restitution.
            let flight = r.s0 - self.pairs[r.q].xi;
            let scale: f32 =
                r.k.iter()
                    .zip(r.w)
                    .map(|(&(b, i), w)| w.abs() * r.n.abs().dot(self.x0[b][i as usize].abs()))
                    .sum();
            let clear = flight > 8. * f32::EPSILON * (scale + self.pairs[r.q].xi);
            r.imp = (r.imp || clear)
                && !warm.touched_next.contains(&r.k)
                && crosses_surface(u, Self::normal(r, free), self.h, r.s0);
        }
        if self.newton_e == 0. {
            return;
        }
        if !sphere
            && !warm.surface_impacts
            && std::env::var("DAT_RESTITUTE").as_deref() == Ok("surface")
        {
            r.imp = crosses_surface(u, Self::normal(r, free), self.h, r.s0);
        }
        if r.imp && (std::env::var("DAT_E_SELF").is_err() || r.k.iter().all(|k| k.0 == r.k[0].0)) {
            r.b = r.b.min(self.newton_e * u);
        }
    }
}

/// [`velocity_rounds`] under the impact law's guard (the owner's rule: e never above the energy
/// before the pass): a pass whose rows did positive work (`g`'s change past
/// [`super::super::ccd::E_GUARD_TOL`]) is solved again from its start with e halved, then with e = 0.
/// (Coupled rows' Newton laws did +591 kJ over a head 100 run at e = 1, 2026-11-27.)
#[allow(clippy::too_many_arguments)]
pub(in super::super) fn guarded_rounds(
    pairs: &[CcdPair],
    x0: &[Vec<Vec3>],
    x1: &mut [Vec<Vec3>],
    vel: &mut [Vec<Vec3>],
    im: &[Vec<f32>],
    h: f32,
    rounds: u32,
    st: &mut CcdStats,
    collide: &dyn Fn(&[Vec<Vec3>]) -> Vec<(usize, f32)>,
    vpre: &[Vec<Vec3>],
    e: f32,
    warm: &mut Warm,
    g: &dyn Fn(&[Vec<Vec3>]) -> f64,
    g_in: f64,
) -> bool {
    let (x1s, vels) = (x1.to_vec(), vel.to_vec());
    let saved = (e > 0.).then(|| {
        (
            warm.next.clone(),
            warm.touched_next.clone(),
            (st.largest_loss, st.largest_row_gain),
            (st.fixed_row_impulse, st.row_rounding, st.row_rounding_bound),
        )
    });
    // The general pass guard allows 1 mJ. A light surface hit can be
    // smaller than that. Reserve an order of magnitude below the lab's
    // 0.1 mJ whole-step bound for relists and ledger summation.
    let guard = if warm.surface_impacts {
        1e-5
    } else {
        super::super::ccd::E_GUARD_TOL
    };
    let mut e_now = e;
    loop {
        let done = velocity_rounds(
            pairs, x0, x1, vel, im, h, rounds, st, collide, vpre, e_now, warm,
        );
        if e_now == 0.0 || warm.vf.is_empty() || g(vel) - g_in <= guard {
            return done;
        }
        if let Some((next, touched, extremes, fixed)) = &saved {
            (st.fixed_row_impulse, st.row_rounding, st.row_rounding_bound) = *fixed;
            (st.largest_loss, st.largest_row_gain) = *extremes;
            warm.next.clone_from(next);
            warm.touched_next.clone_from(touched);
        }
        st.e_scaled += 1;
        e_now = if e_now > 0.5 * e { 0.5 * e } else { 0.0 };
        x1.clone_from_slice(&x1s);
        vel.clone_from_slice(&vels);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn face() -> (CcdPair, VRow) {
        let k = [(0, 0), (0, 1), (0, 2), (1, 0)];
        (
            CcdPair {
                k,
                nn: 3,
                xi: 0.0005,
                covered: 0,
            },
            VRow {
                k,
                q: 0,
                n: Vec3::Z,
                w: [-0.25, -0.25, -0.5, 1.],
                s0: 0.001,
                b: 1.,
                l: 0.,
                imp: false,
            },
        )
    }

    fn speed(z: f32) -> Vec<Vec<Vec3>> {
        vec![vec![Vec3::ZERO; 3], vec![Vec3::Z * z]]
    }

    #[test]
    fn trace_identifies_excess_closing_and_overpush() {
        let (pair, mut row) = face();
        let ctx = Ctx {
            pairs: &[pair],
            x0: &[],
            im: &[vec![0.; 3], vec![1.]],
            h: 0.0005,
            iters: 32,
            newton_e: 0.,
            pressure: false,
            precise: false,
            first_sphere: None,
        };
        let mut warm = Warm::default();
        // The bound permits closing at 1 m/s. A freely separating
        // point with zero impulse is admissible.
        ctx.record_unsettled(std::slice::from_ref(&row), &speed(1.), &mut warm);
        row.l = 2.;
        for v in [-1., -3., 1.] {
            ctx.record_unsettled(std::slice::from_ref(&row), &speed(v), &mut warm);
        }
        assert_eq!(warm.unsettled.len(), 2);
        for (r, signed) in warm.unsettled.iter().zip([-2., 2.]) {
            assert_eq!((r.nodes, r.impulse_ns, r.residual_mps), (row.k, 2., signed));
        }
    }

    #[test]
    fn pressure_impulse_cannot_launch_a_resting_point() {
        let (pair, mut r) = face();
        let im = [vec![0.; 3], vec![1.]];
        let ctx = Ctx {
            pairs: &[pair],
            x0: &[],
            im: &im,
            h: 0.0005,
            iters: 32,
            newton_e: 0.,
            pressure: false,
            precise: false,
            first_sphere: None,
        };
        r.s0 = ctx.pairs[0].xi;
        r.b = 0.;
        // Resting 1 kg point against a fixed plane. A 1.953125 N
        // load for 0.5 ms needs exactly 1/1024 N s. An outdated
        // reaction twice that big passes a 10 μJ stopping test.
        let kick = 1. / 1024.;
        for old in [0., kick, 2. * kick] {
            r.l = old;
            let mut v = speed(-kick);
            let free = v.clone();
            let mut st = CcdStats::default();
            assert!(ctx.solve(std::slice::from_mut(&mut r), &free, &mut v, &mut st));
            assert_eq!(v[1][0], Vec3::ZERO, "stale reaction {old}");
            assert_eq!(r.l, kick);
        }
    }

    #[test]
    fn pressure_clamps_three_free_masses_without_drag_or_launch() {
        // Equal and opposite external kicks on three touching 1 kg
        // masses. With zero incoming normal speed both reactions must
        // equal the kick. No change to the three tangential velocities.
        // The entire kick fits inside 1% of the 32 mm surface offset.
        let kick = 1. / 1024.;
        let pairs = [0, 1].map(|i| CcdPair {
            k: [(i, 0), (i, 1), (i, 2), (i + 1, 0)],
            nn: 3,
            xi: 0.032,
            covered: 0,
        });
        let ctx = Ctx {
            pairs: &pairs,
            x0: &[],
            im: &[vec![1.; 3], vec![1.; 3], vec![1.; 3]],
            h: 0.0005,
            iters: 1, // exercise the local coupled solve
            newton_e: 0.,
            pressure: true,
            precise: false,
            first_sphere: None,
        };
        let initial: Vec<_> = [-1., 2., 4.].map(|x| vec![Vec3::X * x; 3]).into();
        for order in [[0, 1], [1, 0]] {
            for old in [0., 2. * kick] {
                let mut rows = order.map(|q| VRow {
                    q,
                    k: pairs[q].k,
                    w: [-1., 0., 0., 1.],
                    n: Vec3::Z,
                    b: 0.,
                    l: old,
                    s0: pairs[q].xi,
                    imp: false,
                });
                let mut free = initial.clone();
                free[0][0].z = kick;
                free[2][0].z = -kick;
                let mut v = free.clone();
                let mut st = CcdStats::default();
                assert!(ctx.solve(&mut rows, &free, &mut v, &mut st));
                assert_eq!(v, initial);
                assert_eq!(st.exact_rows, 2);
                assert!(rows
                    .iter()
                    .all(|r| (r.l - kick).abs() <= 1. / super::super::VEL_FIXED));
                // Reverse the load without clearing the pressure guess.
                free[0][0].z = -kick;
                free[2][0].z = kick;
                assert!(ctx.solve(&mut rows, &free, &mut v, &mut st));
                assert_eq!(v, free);
                assert!(rows.iter().all(|r| r.l == 0.));
            }
        }
    }

    #[test]
    fn independent_pressures_share_only_a_fixed_support() {
        let (pair, mut a) = face();
        let (_, mut b) = face();
        let im = [vec![0.; 3], vec![1., 0.5]];
        let ctx = Ctx {
            pairs: &[pair],
            x0: &[],
            im: &im,
            h: 0.0005,
            iters: 32,
            newton_e: 0.,
            pressure: false,
            precise: false,
            first_sphere: None,
        };
        let free = vec![vec![Vec3::ZERO; 3], vec![-Vec3::Z, -Vec3::Z]];
        // Two separate points approaching at 1 m/s. One stops.
        // The heavier point may close by 0.25 mm, so loses 0.5 m/s.
        a.b = 0.;
        b.b = 0.5;
        b.k[3] = (1, 1);
        let mut rows = [a, b];
        ctx.initialize_rows(&mut rows, &[false, false], &free);
        assert_eq!([rows[0].l, rows[1].l], [1., 1.]);

        // A shared moving point makes the scalar solution invalid.
        // Preserve the coupled solver's initial guesses in that case.
        rows[1].k[3] = (1, 0);
        rows[0].l = 0.25;
        rows[1].l = 0.75;
        ctx.initialize_rows(&mut rows, &[false, false], &free);
        assert_eq!([rows[0].l, rows[1].l], [0.25, 0.75]);

        // Release both points. No residual pressure may remain.
        rows[1].k[3] = (1, 1);
        let separating = vec![vec![Vec3::ZERO; 3], vec![Vec3::Z; 2]];
        ctx.initialize_rows(&mut rows, &[false, false], &separating);
        assert_eq!([rows[0].l, rows[1].l], [0., 0.]);
    }

    #[test]
    fn surface_trial_excludes_clearance_and_static_pressure() {
        // 1 mm away at 2 kHz. 1.5 m/s enters the last half-millimetre
        // without reaching the plane. Even a kick through the plane
        // cannot reflect speed the point didn't have before the kick.
        assert!(!crosses_surface(-1.5, -1.5, 0.0005, 0.001));
        assert!(!crosses_surface(0., -3., 0.0005, 0.001));
        assert!(!crosses_surface(-3., 1., 0.0005, 0.001));
        assert!(crosses_surface(-3., -3., 0.0005, 0.001));
    }

    #[test]
    fn surface_impact_never_rebounds_twice_on_the_same_load() {
        let (pair, r) = face();
        let ctx = Ctx {
            pairs: &[pair],
            x0: &[vec![Vec3::ZERO; 3], vec![Vec3::Z * 0.001]],
            im: &[],
            h: 0.0005,
            iters: 32,
            newton_e: 1.,
            pressure: false,
            precise: false,
            first_sphere: None,
        };
        let mut warm = Warm {
            surface_impacts: true,
            ..Default::default()
        };
        let bound = |warm: &Warm, kicked| {
            let mut row = face().1;
            ctx.impact_bound(&mut row, &speed(-3.), &speed(kicked), warm);
            row.b
        };
        assert_eq!(bound(&warm, -1.5), r.b);
        assert_eq!(bound(&warm, -4.), -3.);
        warm.touched_next.insert(r.k);
        assert_eq!(bound(&warm, -4.), r.b);
        warm.touched_prev = std::mem::take(&mut warm.touched_next);
        // A separated start allows return after a bounce.
        assert_eq!(bound(&warm, -4.), -3.);
        let mut pressed = face().1;
        pressed.s0 = ctx.pairs[0].xi.next_up();
        pressed.b = (pressed.s0 - ctx.pairs[0].xi) / ctx.h;
        let previous = pressed.b;
        ctx.impact_bound(&mut pressed, &speed(-3.), &speed(-4.), &warm);
        assert!(!pressed.imp);
        assert_eq!(pressed.b, previous);
    }

    #[test]
    fn candidate_without_load_cannot_suppress_next_impact() {
        let (pair, mut r) = face();
        let ctx = Ctx {
            pairs: &[pair],
            x0: &[],
            im: &[],
            h: 0.0005,
            iters: 32,
            newton_e: 0.,
            pressure: false,
            precise: false,
            first_sphere: None,
        };
        let mut warm = Warm::default();
        Ctx::keep(std::slice::from_ref(&r), &mut warm, true);
        warm.touched_prev = std::mem::take(&mut warm.touched_next);
        ctx.impact_bound(&mut r, &speed(-3.), &speed(-3.), &warm);
        assert!(r.imp);
        r.l = 2.;
        Ctx::keep(std::slice::from_ref(&r), &mut warm, true);
        warm.touched_prev = std::mem::take(&mut warm.touched_next);
        ctx.impact_bound(&mut r, &speed(-3.), &speed(-3.), &warm);
        assert!(!r.imp);
    }

    #[test]
    fn relisted_impulse_charges_only_its_own_work() {
        let (pair, mut r) = face();
        let ctx = Ctx {
            pairs: &[pair],
            x0: &[],
            im: &[vec![0.; 3], vec![0.5]],
            h: 0.0005,
            iters: 32,
            newton_e: 0.,
            pressure: false,
            precise: false,
            first_sphere: None,
        };
        let warm = Warm {
            vf: speed(-3.),
            ..Default::default()
        };
        let mut st = CcdStats::default();
        // A 2 kg particle starts at -3 m/s. An earlier pass already
        // slowed it to -2. The next impulse takes it to -1, costing
        // (2² - 1²) J. Charging against -3 again would double count.
        r.l = 2.;
        ctx.record_work(std::slice::from_ref(&r), &speed(-3.), &speed(-2.), &speed(-1.), &warm, &mut st, ctx.precise);
        assert_eq!(st.fixed_row_impulse, -2. * glam::DVec3::Z);
        let loss = st.largest_loss.unwrap();
        assert_eq!(
            (loss.pre, loss.post, loss.impulse, loss.work),
            (-3., -1., 2., -3.)
        );
        assert!(st.largest_row_gain.is_none());
        // The same mass separates at +2, then a force kick takes it
        // to -3. Arresting it with +6 N s contributes +6 J despite
        // removing 9 J of kinetic energy. Preserve both witnesses.
        r.l = 6.;
        ctx.record_work(&[r], &speed(2.), &speed(-3.), &speed(0.), &warm, &mut st, ctx.precise);
        let mut total = CcdStats::default();
        total.include_extremes(&st);
        let gain = total.largest_row_gain.unwrap();
        assert_eq!((gain.row.pre, gain.free_speed, gain.row.post), (2., -3., 0.));
        assert_eq!(gain.row.work, 6.);
        assert_eq!(total.largest_loss.unwrap().work, -3.);
    }
}
