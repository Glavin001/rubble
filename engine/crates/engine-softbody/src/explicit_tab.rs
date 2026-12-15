//! CPU reference for a sacrificial tab joining two initially coincident
//! material points. Opening and slip consume a shared stroke measured by
//! their distance q. There is no preferred direction, compression spring,
//! damping or friction. This describes a ductile tie, not a compression
//! stop. The panels still need contact.
//!
//! The stretched tab retains a permanent extension p and goes slack when
//! q ≤ p. While taut its tension is k(q − p). It flows at a resistance
//! Y(p) rising linearly from proof to ultimate over the allowed plastic
//! stroke. A constant plateau is the equal-rating case. Damage tracks
//! consumed stroke, with elastic unloading at the original stiffness.
//! The force ratings alone do not specify stiffness loss or fatigue.
//!
//! In a taut tab, F dq = d(F² / 2k) + Y dp. The first term is recoverable
//! and the second is dissipated. Because p never decreases, neither turning
//! the load nor unloading and reloading can refund plastic work. Rupture
//! consumes the remaining elastic energy once. These are constitutive
//! energies. A time integrator still needs to resolve the loading path.

use glam::DVec3;

#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Response {
    /// Apply the negative of this force to B.
    pub force_on_a_n: DVec3,
    pub stored_j: f64,
    /// Cumulative irreversible work in permanent extension.
    pub plastic_j: f64,
    /// Cumulative elastic energy spent at release.
    pub fracture_j: f64,
    pub plastic_m: f64,
    /// Fraction of plastic stroke consumed while attached, one after release.
    pub damage: f64,
    pub failed: bool,
}

impl Response {
    pub fn force_on_b_n(&self) -> DVec3 {
        -self.force_on_a_n
    }
}

#[derive(Clone, Debug)]
pub struct Tab {
    proof_n: f64,
    ultimate_n: f64,
    stiffness_n_m: f64,
    plastic_travel_m: f64,
    state: Response,
}

impl Tab {
    /// The specified plastic travel excludes recoverable elastic extension.
    /// The opening at failure is travel + ultimate / stiffness.
    pub fn new(
        proof_n: f64,
        ultimate_n: f64,
        stiffness_n_m: f64,
        plastic_travel_m: f64,
    ) -> Result<Self, String> {
        if [proof_n, ultimate_n, stiffness_n_m, plastic_travel_m]
            .iter()
            .any(|v| !v.is_finite() || *v <= 0.)
            || ultimate_n < proof_n
        {
            return Err("tab needs finite positive proof, ultimate, stiffness and plastic travel with ultimate >= proof".into());
        }
        let tab = Self {
            proof_n,
            ultimate_n,
            stiffness_n_m,
            plastic_travel_m,
            state: Response::default(),
        };
        let elastic = ultimate_n / stiffness_n_m;
        let work = 0.5 * ultimate_n * elastic + tab.plastic_work(ultimate_n, plastic_travel_m);
        if !tab.failure_opening_m().is_finite()
            || tab.failure_opening_m() <= elastic
            || proof_n / stiffness_n_m == 0.
            || !work.is_finite()
            || work == 0.
        {
            return Err("tab stroke or work outside numerical range".into());
        }
        Ok(tab)
    }

    pub fn failure_opening_m(&self) -> f64 {
        self.plastic_travel_m + self.ultimate_n / self.stiffness_n_m
    }

    pub fn response(&self) -> Response {
        self.state
    }

    fn plastic_work(&self, resistance_n: f64, plastic_m: f64) -> f64 {
        (0.5 * self.proof_n + 0.5 * resistance_n) * plastic_m
    }

    /// Advance once per sampled material separation in metres. The force
    /// pair is central, hence zero net force and moment at the two points.
    pub fn update(&mut self, b_minus_a: DVec3) -> Response {
        if self.state.failed {
            return self.state;
        }
        let q = b_minus_a.length();
        assert!(q.is_finite(), "nonfinite tab opening");
        let limit = self.failure_opening_m();
        if q >= limit {
            // A single step can pass both yield and rupture. Integrate only
            // to the opening at failure. Travel after release is force-free.
            self.state.plastic_m = self.plastic_travel_m;
            self.state.plastic_j = self.plastic_work(self.ultimate_n, self.plastic_travel_m);
            self.state.stored_j = 0.5 * self.ultimate_n * (self.ultimate_n / self.stiffness_n_m);
            return self.release();
        }
        let yield_m = self.proof_n / self.stiffness_n_m;
        // Solve k(q − p) = Y(p) on the loading envelope. Keep permanent
        // extension on unloading and elastic reload up to the previous peak.
        let fraction = (q - yield_m) / (limit - yield_m);
        let damage = self.state.damage.max(fraction);
        let plastic_m = damage * self.plastic_travel_m;
        let resistance = self.proof_n + damage * (self.ultimate_n - self.proof_n);
        let tension = if q >= yield_m && fraction >= self.state.damage {
            resistance
        } else {
            self.stiffness_n_m * (q - plastic_m).max(0.)
        };
        self.state = Response {
            force_on_a_n: if tension > 0. {
                (b_minus_a / q) * tension
            } else {
                DVec3::ZERO
            },
            stored_j: 0.5 * tension * (tension / self.stiffness_n_m),
            plastic_j: self.plastic_work(resistance, plastic_m),
            plastic_m,
            damage,
            ..Response::default()
        };
        self.state
    }

    /// A lost supporting face releases the tab without inventing any
    /// additional plastic travel. Repeated calls cannot spend energy twice.
    pub fn release(&mut self) -> Response {
        if !self.state.failed {
            self.state.failed = true;
            self.state.damage = 1.;
            self.state.force_on_a_n = DVec3::ZERO;
            self.state.fracture_j = self.state.stored_j;
            self.state.stored_j = 0.;
        }
        self.state
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    // Binary fractions put the transitions exactly on the test grid.
    // Yield at 1/16 m, then a 1/8 m plastic stroke to rupture at 1/4 m.
    fn tab() -> Tab {
        Tab::new(64., 128., 1024., 0.125).unwrap()
    }

    #[test]
    fn disallow_unsupported_ratings() {
        for bad in [-1., 0., f64::NAN, f64::INFINITY] {
            assert!(Tab::new(bad, 128., 1024., 0.125).is_err());
            assert!(Tab::new(64., bad, 1024., 0.125).is_err());
            assert!(Tab::new(64., 128., bad, 0.125).is_err());
            assert!(Tab::new(64., 128., 1024., bad).is_err());
        }
        assert!(Tab::new(128., 64., 1024., 0.125).is_err());
        assert!(Tab::new(1., f64::MAX, 1., 1.).is_err());
    }

    #[test]
    fn analytic_proof_half_stroke_and_failure() {
        let mut t = tab();
        assert_eq!(t.failure_opening_m(), 0.25);
        assert_eq!(t.update(DVec3::ZERO), Response::default());
        let proof = t.update(DVec3::X / 16.);
        assert_eq!(proof.force_on_a_n, DVec3::X * 64.);
        assert_eq!(proof.stored_j, 2.);
        assert_eq!(proof.plastic_j, 0.);
        let mid = t.update(DVec3::X * (5. / 32.));
        assert_eq!(mid.force_on_a_n, DVec3::X * 96.);
        assert_eq!(mid.damage, 0.5);
        assert_eq!(mid.plastic_m, 0.0625);
        assert_eq!(mid.stored_j, 4.5);
        assert_eq!(mid.plastic_j, 5.);
        assert_eq!(mid.fracture_j, 0.);
        let broken = t.update(DVec3::X / 4.);
        assert!(broken.failed);
        assert_eq!(broken.damage, 1.);
        assert_eq!(broken.force_on_a_n, DVec3::ZERO);
        assert_eq!(broken.stored_j, 0.);
        assert_eq!(broken.plastic_j, 12.);
        assert_eq!(broken.fracture_j, 8.);
        // Area under the bilinear curve to failure: 2 + (64+128)/2 * 3/16.
        assert_eq!(broken.plastic_j + broken.fracture_j, 20.);
        assert_eq!(t.update(DVec3::ZERO), broken);
        assert_eq!(t.update(DVec3::Y * 0.1), broken);
        assert_eq!(t.release(), broken);
        assert_eq!(tab().update(DVec3::Z * 10.), broken);
    }

    #[test]
    fn constant_resistance_is_supported() {
        let mut t = Tab::new(64., 64., 1024., 0.125).unwrap();
        for i in 0..8 {
            let q = 0.0625 + i as f64 / 64.;
            let r = t.update(DVec3::X * q);
            assert_eq!(r.force_on_a_n.x, 64.);
            assert_eq!(r.stored_j, 2.);
            assert_eq!(r.plastic_j, i as f64);
        }
        let r = t.update(DVec3::X * 0.1875);
        assert!(r.failed);
        assert_eq!(r.plastic_j + r.fracture_j, 10.);
    }

    #[test]
    fn repeated_cycles_integrate_to_the_ledger_without_ratcheting() {
        let mut t = tab();
        let mut previous = 0.;
        let mut work = 0.;
        for (peak, expected) in [(40, 5.), (40, 5.), (32, 5.), (52, 8.25), (40, 8.25)] {
            for i in (1..=peak).chain((0..peak).rev()) {
                let q = i as f64 / 256.;
                let before = t.response();
                let now = t.update(DVec3::Z * q);
                assert!(now.damage >= before.damage && now.plastic_j >= before.plastic_j);
                work += 0.5 * (before.force_on_a_n.z + now.force_on_a_n.z) * (q - previous);
                assert!((work - now.stored_j - now.plastic_j).abs() < 1e-12);
                previous = q;
            }
            assert_eq!(t.response().stored_j, 0.);
            assert!((work - expected).abs() < 1e-12);
        }
    }

    #[test]
    fn rotation_does_no_work_or_damage_and_the_pair_is_central() {
        let mut t = tab();
        let a = DVec3::new(3., -2., 1.);
        let first = t.update(DVec3::X * (5. / 32.));
        for dir in [DVec3::Y, DVec3::NEG_X, DVec3::new(0., -0.6, 0.8)] {
            let separation = dir * (5. / 32.);
            let r = t.update(separation);
            assert_eq!(r.damage, first.damage);
            assert_eq!(r.stored_j, first.stored_j);
            assert_eq!(r.plastic_j, first.plastic_j);
            assert_eq!(r.force_on_a_n, dir * 96.);
            assert!(r.force_on_a_n.dot(dir.cross(DVec3::X)).abs() < 1e-12);
            let b = a + separation;
            assert_eq!(r.force_on_a_n + r.force_on_b_n(), DVec3::ZERO);
            assert!((a.cross(r.force_on_a_n) + b.cross(r.force_on_b_n())).length() < 1e-12);
        }
    }

    #[test]
    fn support_loss_spends_only_what_remains_elastic() {
        let mut t = tab();
        t.update(DVec3::Y * (5. / 32.));
        let partial = t.update(DVec3::Y * (3. / 32.));
        assert_eq!(partial.stored_j, 0.5);
        let r = t.release();
        assert!(r.failed);
        assert_eq!(r.force_on_a_n, DVec3::ZERO);
        assert_eq!(r.plastic_m, partial.plastic_m);
        assert_eq!(r.plastic_j, partial.plastic_j);
        assert_eq!(r.stored_j, 0.);
        assert_eq!(r.fracture_j, partial.stored_j);
        assert_eq!(t.release(), r);
        assert_eq!(t.update(DVec3::Y), r);
        assert_eq!(tab().release().fracture_j, 0.);
    }
}
