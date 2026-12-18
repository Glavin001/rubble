//! Impact classification and work attribution for velocity contact.
use super::super::ccd::ContactLoss;
use super::{velocity_rounds, CcdPair, CcdStats, Ctx, VRow, Warm};
use glam::Vec3;

fn crosses_surface(pre: f32, free: f32, h: f32, separation: f32) -> bool {
    pre < 0. && free * h < -separation.max(0.)
}

impl Ctx<'_> {
    // g(after)-g(base) = Σ λᵢ Jᵢ·(pre + after + base - vf)/2.
    // The last two terms cancel on the first pass. On a relist, include
    // the previous impulses exactly once. A face sharing moving nodes
    // with another row needs the final velocity of the whole solve.
    pub(super) fn record_work(
        &self,
        rows: &[VRow],
        pre: &[Vec<Vec3>],
        base: &[Vec<Vec3>],
        post: &[Vec<Vec3>],
        warm: &Warm,
        st: &mut CcdStats,
    ) {
        if warm.vf.len() != base.len() {
            return;
        }
        for r in rows.iter().filter(|r| r.l > 0.) {
            let u = Self::normal(r, pre);
            let v = Self::normal(r, post);
            let prior = Self::normal(r, base) as f64 - Self::normal(r, &warm.vf) as f64;
            let work = 0.5 * r.l as f64 * (u as f64 + v as f64 + prior);
            if work < st.largest_loss.map_or(0., |l| l.work) {
                st.largest_loss = Some(ContactLoss {
                    nodes: r.k,
                    weights: r.w,
                    split: self.pairs[r.q].nn,
                    normal: r.n.to_array(),
                    prior,
                    pre: u,
                    post: v,
                    impulse: r.l,
                    work,
                });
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
        let u = Self::normal(r, pre);
        r.imp = u < 0. && !warm.touched_prev.contains(&r.k);
        if self.newton_e == 0. {
            return;
        }
        if std::env::var("DAT_RESTITUTE").as_deref() == Ok("surface") {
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
            st.largest_loss,
        )
    });
    let mut e_now = e;
    loop {
        let done = velocity_rounds(
            pairs, x0, x1, vel, im, h, rounds, st, collide, vpre, e_now, warm,
        );
        if e_now == 0.0 || warm.vf.is_empty() || g(vel) - g_in <= super::super::ccd::E_GUARD_TOL {
            return done;
        }
        if let Some((next, touched, loss)) = &saved {
            st.largest_loss = *loss;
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
    fn candidate_without_load_cannot_suppress_next_impact() {
        let (pair, mut r) = face();
        let ctx = Ctx {
            pairs: &[pair],
            x0: &[],
            im: &[],
            h: 0.0005,
            iters: 32,
            newton_e: 0.,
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
            im: &[],
            h: 0.0005,
            iters: 32,
            newton_e: 0.,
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
        ctx.record_work(&[r], &speed(-3.), &speed(-2.), &speed(-1.), &warm, &mut st);
        let loss = st.largest_loss.unwrap();
        assert_eq!(
            (loss.pre, loss.post, loss.impulse, loss.work),
            (-3., -1., 2., -3.)
        );
    }
}
