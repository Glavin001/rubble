//! A force kick against an already closed contact should not be allowed
//! to spend a fraction of the geometric gap every step. Resolve the
//! coupled normal load before using a rigid zone for the whole component.
use super::{exact::EXACT_MAX_ROWS, CcdStats, Ctx, VRow, Vec3, Warm, ROUND_ULPS, VEL_FIXED};
use std::collections::{BTreeMap, BTreeSet};

#[path = "ccd_exchange.rs"]
mod exchange;

type State = [Vec<Vec3>];

impl crate::explicit_contact::Dat {
    /// Experimental CPU control. Before the rigid fallback, solve stalled
    /// contact groups directly even if all rows still have travel available.
    /// Verify the resulting sweep. Does not enable pressure or restitution.
    pub fn refine_stalled_contacts(&mut self, enabled: bool) {
        self.warm.refine_stalled = enabled;
    }
}

impl Warm {
    // A relist after a load solves only for the *increment* of impulse.
    // Its small impulse times slack cannot bound work on the full drift.
    // For the refined solve require complementarity to velocity precision
    // throughout the coupled system, including newly discovered rows.
    // Contact history is independent of whether we seed warm starts.
    pub(super) fn pressure_required(&self) -> bool {
        self.pressure || (self.refine_pressed && !self.touched_next.is_empty())
    }

    pub(super) fn refine_rows(&self, settled: bool, last: bool) -> bool {
        (self.refine_pressed && (settled || last))
            || (self.refine_stalled && !settled && last)
            || (self.exchange && !settled)
    }

    // Strict solves may relinearize moving geometry past the budget, only
    // while the velocity rows converge. Keep the final clearance test. Two
    // Kits 1 mm off centre at 100 km/h have one pair of near-parallel edges
    // whose closest points were still moving after 16 rounds. A step that
    // settles sooner never gets here.
    pub(super) fn sweep_limit(&self, rounds: u32) -> u32 {
        if self.laws() { rounds.saturating_mul(8) } else { rounds }
    }

    pub(super) fn check_last(&self) -> bool {
        self.laws() || self.verify_last || self.refine_pressed || self.refine_stalled || self.exchange
    }
}

impl Ctx<'_> {
    /// Each node's velocity as far as its storage and sums can tell it (m/s): [`ROUND_ULPS`] units
    /// in the last place of its largest component and the fixed point's unit for each row added.
    /// (Not the impulses' own rounding, f32's ε of Σ|λ·w/m|: it grows with λ, so a solve of huge
    /// opposing impulses passed by its own size, and their lever arms turned head 100's cars by
    /// 16 N·m·s in a step, 2026-11-27.) A row pushing past its bound by
    /// less than its nodes' share of this is rounding: no solve in f32 settles it. (Head 100's
    /// exact cluster solves left λ ≈ 9 N·s at g = 1.7e-6 m/s, one unit at 28 m/s: 1.6e-5 J
    /// against [`PUSH_TOL`]; and near-parallel rows' large opposing impulses, 3–14e-6 m/s,
    /// 2026-11-27.)
    pub(super) fn precision(&self, rows: &[VRow], l: &[f32], vel: &[Vec<Vec3>]) -> Vec<Vec<f32>> {
        let scale = if self.precise {
            super::precise::SCALE as f32
        } else {
            VEL_FIXED
        };
        let mut sum: Vec<Vec<(f32, u32)>> = vel.iter().map(|v| vec![(0.0, 0); v.len()]).collect();
        for (r, &l) in rows.iter().zip(l) {
            for j in 0..4 {
                let m = self.mi(r.k[j]);
                if m > 0.0 && r.w[j] != 0.0 {
                    let e = &mut sum[r.k[j].0][r.k[j].1 as usize];
                    e.0 += (r.w[j] * m * l).abs();
                    e.1 += 1;
                }
            }
        }
        vel.iter()
            .zip(sum)
            .map(|(v, s)| {
                v.iter()
                    .zip(s)
                    .map(|(v, (a, n))| {
                        let x = v.abs().max_element().max(f32::MIN_POSITIVE);
                        let _ = a;
                        ROUND_ULPS * ((f32::from_bits(x.to_bits() + 1) - x) + n as f32 / scale)
                    })
                    .collect()
            })
            .collect()
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn pressed(
        &self,
        rows: &mut [VRow],
        base: &State,
        vel: &mut State,
        pre: &State,
        warm: &Warm,
        st: &mut CcdStats,
    ) -> bool {
        if pre.len() != base.len() || warm.vf.len() != base.len() {
            return false;
        }
        let mut impulses: Vec<_> = rows.iter().map(|r| r.l).collect();
        let precision = self.precision(rows, &impulses, vel);
        let bad = |r: &VRow| {
            if !self.row_settled(r, r.l, vel, &precision) {
                return true;
            }
            let err: f32 =
                r.k.iter()
                    .zip(r.w)
                    .map(|(&(v, i), w)| w.abs() * precision[v][i as usize])
                    .sum();
            let gap = Self::normal(r, vel) + r.b;
            r.b == 0. && (gap < -err || (r.l > 0. && gap > err))
        };
        let roots = self.clusters(rows);
        let mut parts = BTreeMap::<usize, Vec<usize>>::new();
        for (i, &root) in roots.iter().enumerate() {
            parts.entry(root).or_default().push(i);
        }
        let mut solved = false;
        for ids in parts.values() {
            if (!ids.iter().any(|&i| rows[i].b == 0.) && !warm.refine_stalled && !warm.exchange)
                || !ids.iter().any(|&i| bad(&rows[i]))
            {
                continue;
            }
            if warm.exchange {
                solved |= self.exchange(rows, ids, &mut impulses, base);
                continue;
            }
            if ids.len() > EXACT_MAX_ROWS {
                st.exact_big += 1;
                continue;
            }
            // Use the original velocities. Subtracting an approximate A·λ
            // from a fixed-point reduction leaves a false right-hand side.
            for &i in ids {
                impulses[i] = 0.;
            }
            st.exact += 1;
            st.exact_rows += ids.len() as u64;
            st.exact_pivots += self.exact_cluster(rows, ids, &mut impulses, base) as u64;
            solved = true;
        }
        if !solved {
            return false;
        }
        let mut candidate = base.to_vec();
        self.velocities(rows, &impulses, 1., base, &mut candidate);
        if !self.settled(rows, &impulses, &candidate) {
            if !warm.exchange {
                st.exact_left += 1;
            }
            return false;
        }
        for ids in parts.values() {
            if ids.iter().all(|&i| rows[i].l == impulses[i]) {
                continue;
            }
            let mut nodes = BTreeSet::new();
            for &i in ids {
                let r = &rows[i];
                for (&k, w) in r.k.iter().zip(r.w) {
                    if w != 0. && self.mi(k) > 0. {
                        nodes.insert(k);
                    }
                }
            }
            let (mut ke, mut work) = (0., 0.);
            for (b, i) in nodes {
                let i = i as usize;
                let v = candidate[b][i].as_dvec3();
                let u = base[b][i].as_dvec3();
                let dp = (v - u) / f64::from(self.im[b][i]);
                ke += dp.dot(v + u);
                work += dp.dot(v + u + pre[b][i].as_dvec3() - warm.vf[b][i].as_dvec3());
            }
            if !(ke <= 0. && work <= 0.) {
                return false;
            }
        }
        vel.clone_from_slice(&candidate);
        for (r, j) in rows.iter_mut().zip(impulses) {
            r.l = j;
        }
        true
    }
}

/// Two independent pairs of 2 kg rods. Each pair stops with a 4 N·s
/// impulse and loses 8 J of kinetic energy. If the second pair reversed
/// during the kick, its +8 J centred work cancels the first pair's −8 J.
/// The zero total must not hide the local gain, in either row order.
#[test]
fn reject_local_gain_before_committing_any_impulses() {
    use super::CcdPair;
    let pairs = [0, 4].map(|offset| CcdPair {
        k: [0, 1, 2, 3].map(|i| (0, offset + i)),
        nn: 2,
        xi: 0.001,
        covered: 0,
    });
    let ctx = Ctx {
        pairs: &pairs,
        x0: &[],
        im: &[vec![1.; 8]],
        h: 0.0005,
        iters: 32,
        newton_e: 0.,
        pressure: false,
        precise: false,
        first_sphere: None,
    };
    let base = [[2. * Vec3::Z, 2. * Vec3::Z, -2. * Vec3::Z, -2. * Vec3::Z].repeat(2)];
    let warm = Warm {
        vf: base.to_vec(),
        ..Default::default()
    };
    for order in [[0, 1], [1, 0]] {
        let mut rows = order.map(|q| VRow {
            q,
            k: pairs[q].k,
            w: [-0.5, -0.5, 0.5, 0.5],
            n: Vec3::Z,
            b: 0.,
            l: 0.,
            s0: 0.001,
            imp: false,
        });
        let mut pre = base.clone();
        for v in &mut pre[0][4..] {
            *v = -*v;
        }
        let mut vel = base.clone();
        let mut st = CcdStats::default();
        assert!(!ctx.pressed(&mut rows, &base, &mut vel, &pre, &warm, &mut st));
        assert_eq!(st.exact, 2);
        assert_eq!(vel, base);
        assert!(rows.iter().all(|r| r.l == 0.));
        assert!(ctx.pressed(&mut rows, &base, &mut vel, &base, &warm, &mut st));
        assert_eq!(vel, [vec![Vec3::ZERO; 8]]);
        assert!(rows.iter().all(|r| r.l == 4.));
    }
}

/// Two parallel bounds on the same two 2 kg rods. Closing at 4 m/s,
/// 0.5 mm of flight in 0.5 ms allows 1 m/s. The tighter constraint
/// needs (4-1)/(1/2+1/2) = 3 N·s. The other must unload completely.
/// Tangential motion survives. The rods lose 8 - 0.5 = 7.5 J.
/// A reversed pre-kick velocity would create 4.5 J of centred work.
#[test]
fn stalled_open_bounds_preserve_flight_and_forbid_local_gain() {
    use super::CcdPair;
    let pairs = [0.001, 0.0005].map(|xi| CcdPair {
        k: [0, 1, 2, 3].map(|i| (0, i)),
        nn: 2,
        xi,
        covered: 0,
    });
    let ctx = Ctx {
        pairs: &pairs,
        x0: &[],
        im: &[vec![1.; 4]],
        h: 0.0005,
        iters: 32,
        newton_e: 0.,
        pressure: false,
        precise: false,
        first_sphere: None,
    };
    let rods = |v: f32| [[v, v, -v, -v].map(|z| Vec3::new(7., 0., z)).to_vec()];
    let base = rods(2.);
    for order in [[0, 1], [1, 0]] {
        let mut rows = order.map(|q| VRow {
            q,
            k: pairs[q].k,
            w: [-0.5, -0.5, 0.5, 0.5],
            n: Vec3::Z,
            b: [1., 2.][q],
            l: 1.,
            s0: 0.0015,
            imp: false,
        });
        let mut warm = Warm {
            vf: base.to_vec(),
            ..Default::default()
        };
        let mut vel = rods(1.);
        let mut st = CcdStats::default();
        assert!(!ctx.pressed(&mut rows, &base, &mut vel, &base, &warm, &mut st));
        assert_eq!(st.exact, 0);
        warm.refine_stalled = true;
        assert!(warm.refine_rows(false, true) && warm.check_last());
        assert!(!warm.refine_rows(false, false) && !warm.refine_rows(true, true));
        assert!(!ctx.pressed(&mut rows, &base, &mut vel, &rods(-2.), &warm, &mut st));
        assert_eq!(vel, rods(1.));
        assert!(rows.iter().all(|r| r.l == 1.));
        assert!(ctx.pressed(&mut rows, &base, &mut vel, &base, &warm, &mut st));
        assert_eq!(vel, rods(0.5));
        for r in rows {
            assert_eq!(r.l, [3., 0.][r.q]);
        }
    }
}

#[test]
fn relisted_pressure_rejects_a_small_redundant_impulse() {
    // Two midpoints on four unit masses have unit inverse effective mass.
    // A kick from rest to -5 m/s has already been stopped by 5 N s.
    // A newly listed row with 0.5 micrometres to spare needs zero impulse.
    let k = [(0, 0), (0, 1), (0, 2), (0, 3)];
    let pairs = [super::CcdPair {
        k,
        nn: 2,
        xi: 0.001,
        covered: 0,
    }];
    let r = VRow {
        q: 0,
        k,
        w: [-0.5, -0.5, 0.5, 0.5],
        n: Vec3::Z,
        b: 0.001,
        l: 0.,
        s0: 0.0010005,
        imp: false,
    };
    let mut warm = Warm {
        refine_pressed: true,
        ..Default::default()
    };
    assert!(!warm.pressure_required());
    warm.touched_next.insert([(0, 0), (0, 1), (0, 2), (0, 4)]);
    let ctx = Ctx {
        pairs: &pairs,
        x0: &[],
        im: &[],
        h: 0.0005,
        iters: 1,
        newton_e: 0.,
        pressure: warm.pressure_required(),
        precise: false,
        first_sphere: None,
    };
    let settled = |j: f32| {
        let v = [r.w.map(|w| w * j * r.n).to_vec()];
        ctx.row_settled(&r, j, &v, &[vec![f32::EPSILON; 4]])
    };
    // Incremental slack product looks negligible, but centred work
    // (total impulse times the mean of pre- and post-step speeds) is positive.
    let j = 0.00004;
    assert!(j * (r.b + j) < super::PUSH_TOL);
    assert!(0.5 * (5. + j) * j > 0.0001);
    assert!(!settled(j));
    assert!(settled(0.));
    warm.refine_pressed = false;
    assert!(!warm.pressure_required());
}
