//! A strike's force from the struck structure's own response (a measurement option, not
//! run by any profile; engine/stress-oracle/findings/strike-force-from-structure-response.md).
//!
//! The load path's in-step strike takes the striker against a rigid structure: the Hertz
//! peak `pi J / (2 tau)` of the striker's whole momentum `J = m v` on a half-space, solved
//! as a static load. A structure that gives way under the point struck takes less: its
//! compliance and its inertia set the force. Here the structure is one spring and one mass
//! at the point struck, both from the static solve the load path already makes (the peak
//! `F0` at the contact along `u`, its solution `x`):
//!   - the point's stiffness `k = F0 / x_hit` (`x_hit` the contact point's displacement
//!     along `u`);
//!   - the shape's modal mass `m_e = (x . M x) / x_hit^2` (translation by the chunks'
//!     masses, rotation by their inertia: Rayleigh-Ritz with the static shape as the one
//!     trial vector; its frequency `sqrt(k / m_e)` is Rayleigh's quotient).
//!
//! The striker (mass `m`, speed `v`) meets that mass through the local contact, a spring
//! `k_c` in series (the Hertz contact linearised to the same duration: `k_c = mu (pi /
//! t_H)^2`, `t_H` Hertz's duration for the reduced mass `mu = m m_e / (m + m_e)`). The
//! contact is perfectly inelastic, as the load path's strike already assumes (`J = m v`:
//! the striker does not rebound; the struck concrete fails under the contact): the contact
//! spring loads until the two masses close at the same speed (its largest compression),
//! then they move as one, `m + m_e` on the spring `k`. The structure's largest spring
//! force `F_s = k max|x_e|` is the far field's equivalent static load.
//!
//! Closed forms: the contact phase is the linear two-mass chain (two modes, from rest
//! with the striker's speed), the lock its relative speed's first zero, the free phase a
//! harmonic oscillator (amplitude from the lock's state). Limits:
//!   `k_c >> k` (the contact far shorter than the structure's period, every strike here):
//!     the masses lock at once at `v_L = m v / (m + m_e)`, `F_s = m v sqrt(k / (m + m_e))`;
//!   `m << m_e` (a light fast shot): `F_s = J omega`, `omega = sqrt(k / m_e)` (the impulse
//!     on the structure's own period: the dynamic load factor's short-pulse limit);
//!   `m >> m_e` (a heavy slow ram): `F_s = v sqrt(k m)` (the ram on the spring).
//! The series contact matters when `k_c` is not large against `k`: it lowers the force by
//! about `sqrt(k_c / (k + k_c))`.

use std::f64::consts::PI;

/// The structure as one spring and mass at the point struck.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PointResponse {
    /// `F0 / x_hit`, N/m.
    pub stiffness: f64,
    /// `(x . M x) / x_hit^2`, kg.
    pub modal_mass: f64,
}

impl PointResponse {
    /// From a static solve: the load `force` (N) at the point struck along the strike, the
    /// point's displacement along it `x_hit` (m), the shape's `x . M x` (kg m^2). `None`
    /// when the shape says nothing (no displacement or no mass moved).
    pub fn from_shape(force: f64, x_hit: f64, inertia: f64) -> Option<PointResponse> {
        if force > 0.0 && x_hit > 0.0 && inertia > 0.0 {
            Some(PointResponse { stiffness: force / x_hit, modal_mass: inertia / (x_hit * x_hit) })
        } else {
            None
        }
    }

    /// Rayleigh's frequency of the shape, rad/s.
    pub fn omega(&self) -> f64 {
        (self.stiffness / self.modal_mass).sqrt()
    }
}

/// The contact spring: Hertz's contact of the reduced mass `mu` at `v` (sphere radius
/// `radius`, contact modulus `e_star`) as a linear spring of the same duration.
pub fn contact_stiffness(mu: f64, radius: f64, e_star: f64, v: f64) -> f64 {
    let t = crate::api::hertz_duration(mu, radius, e_star, v);
    mu * (PI / t) * (PI / t)
}

/// What `strike_force` found.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct StrikeForce {
    /// The structure's largest spring force, N (the far field's equivalent static load).
    pub structure_peak: f64,
    /// The contact spring's force at its largest compression, N.
    pub contact_peak: f64,
    /// When the striker and the struck point lock (the contact's duration to its largest
    /// compression), s.
    pub lock_time: f64,
    /// Their common speed then, m/s.
    pub locked_speed: f64,
    /// The locked pair's frequency `sqrt(k / (m + m_e))`, rad/s: the structure's force
    /// rises over a quarter of its period.
    pub ring_omega: f64,
    /// The rigid-contact limit `m v sqrt(k / (m + m_e))`, N.
    pub rigid_contact: f64,
}

/// The most samples of the contact phase's scan (`strike_force`).
pub const SCAN_STEPS: usize = 1 << 16;

/// The striker of mass `m` at `v` against `p` through the contact spring `k_c` (N/m;
/// infinite: the rigid-contact limit). See the module docs.
pub fn strike_force(m: f64, v: f64, p: PointResponse, k_c: f64) -> StrikeForce {
    let (k, me) = (p.stiffness, p.modal_mass);
    let ring = (k / (m + me)).sqrt();
    let rigid = m * v * ring;
    let free = |x: f64, vl: f64| k * (x * x + (vl / ring) * (vl / ring)).sqrt();
    if !k_c.is_finite() {
        let vl = m * v / (m + me);
        return StrikeForce { structure_peak: free(0.0, vl), contact_peak: f64::INFINITY, lock_time: 0.0, locked_speed: vl, ring_omega: ring, rigid_contact: rigid };
    }
    // The chain's two modes: det(K - w^2 M) = 0, K = [[kc, -kc], [-kc, kc + k]].
    let a = m * me;
    let b = -(k_c * me + (k_c + k) * m);
    let c = k_c * k;
    let disc = (b * b - 4.0 * a * c).max(0.0).sqrt();
    // The smaller root without cancellation.
    let w2_hi = (-b + disc) / (2.0 * a);
    let w2_lo = c / (a * w2_hi);
    let modes = [w2_lo, w2_hi].map(|w2| {
        let phi = (k_c - w2 * m) / k_c;
        let part = m * v / (m + me * phi * phi);
        (w2.sqrt(), phi, part)
    });
    let at = |t: f64| {
        let (mut x1, mut x2, mut v1, mut v2) = (0.0, 0.0, 0.0, 0.0);
        for &(w, phi, q) in &modes {
            let (s, co) = (w * t).sin_cos();
            x1 += q * s / w;
            x2 += q * phi * s / w;
            v1 += q * co;
            v2 += q * phi * co;
        }
        (x1, x2, v1, v2)
    };
    let dt = PI / modes[1].0 / 64.0;
    let mut peak: f64 = 0.0;
    let (mut lo, mut hi) = (0.0, f64::NAN);
    for i in 1..=SCAN_STEPS {
        let t = i as f64 * dt;
        let (_, x2, v1, v2) = at(t);
        peak = peak.max(x2.abs());
        if v1 - v2 <= 0.0 {
            hi = t;
            break;
        }
        lo = t;
    }
    if hi.is_nan() {
        // No lock within the scan (a contact far softer than the structure): the largest
        // spring force seen.
        return StrikeForce { structure_peak: k * peak, contact_peak: f64::NAN, lock_time: f64::NAN, locked_speed: f64::NAN, ring_omega: ring, rigid_contact: rigid };
    }
    for _ in 0..60 {
        let mid = 0.5 * (lo + hi);
        let (_, _, v1, v2) = at(mid);
        if v1 - v2 > 0.0 {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    let (x1, x2, v1, v2) = at(hi);
    let vl = 0.5 * (v1 + v2);
    StrikeForce { structure_peak: (k * peak).max(free(x2, vl)), contact_peak: k_c * (x1 - x2), lock_time: hi, locked_speed: vl, ring_omega: ring, rigid_contact: rigid }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The two masses and the springs integrated directly (velocity Verlet, a tiny step),
    /// the contact locking at the relative speed's first zero: the largest spring force.
    fn integrated(m: f64, v: f64, p: PointResponse, k_c: f64) -> f64 {
        let (k, me) = (p.stiffness, p.modal_mass);
        let w = ((k_c + k) / me.min(m)).sqrt();
        let dt = 2e-4 / w;
        let (mut x1, mut x2, mut v1, mut v2) = (0.0f64, 0.0f64, v, 0.0f64);
        let mut locked = false;
        let mut best: f64 = 0.0;
        let end = 2.0 * PI / (k / (m + me)).sqrt();
        let mut t = 0.0;
        while t < end {
            if !locked {
                let acc = |x1: f64, x2: f64| ((-k_c * (x1 - x2)) / m, (k_c * (x1 - x2) - k * x2) / me);
                let (a1, a2) = acc(x1, x2);
                x1 += v1 * dt + 0.5 * a1 * dt * dt;
                x2 += v2 * dt + 0.5 * a2 * dt * dt;
                let (b1, b2) = acc(x1, x2);
                v1 += 0.5 * (a1 + b1) * dt;
                v2 += 0.5 * (a2 + b2) * dt;
                if v1 - v2 <= 0.0 {
                    locked = true;
                    let vl = 0.5 * (v1 + v2);
                    v1 = vl;
                    v2 = vl;
                }
            } else {
                let a = -k * x2 / (m + me);
                x2 += v2 * dt + 0.5 * a * dt * dt;
                let b = -k * x2 / (m + me);
                v2 += 0.5 * (a + b) * dt;
            }
            best = best.max(k * x2.abs());
            t += dt;
        }
        best
    }

    #[test]
    fn the_closed_form_matches_the_integrated_strike() {
        // A light shot on a stiff point, a ram near its modal mass, a heavy ram; contacts
        // from much stiffer than the structure to as stiff.
        let p = PointResponse { stiffness: 6.0e7, modal_mass: 100.0 };
        for (m, v) in [(4.0, 250.0), (100.0, 20.0), (2000.0, 5.0)] {
            for ratio in [1e3, 30.0, 3.0, 1.0] {
                let kc = ratio * p.stiffness;
                let s = strike_force(m, v, p, kc);
                let n = integrated(m, v, p, kc);
                println!("m {m} v {v} kc/k {ratio}: closed {:.5e}, integrated {n:.5e}, rigid {:.5e}", s.structure_peak, s.rigid_contact);
                assert!((s.structure_peak / n - 1.0).abs() < 2e-3, "m {m} kc/k {ratio}: {} vs {n}", s.structure_peak);
                // Softer contact, less force; never more energy than the striker had.
                assert!(s.structure_peak <= s.rigid_contact * (1.0 + 1e-9));
                assert!(0.5 * s.structure_peak * s.structure_peak / p.stiffness <= 0.5 * m * v * v * (1.0 + 1e-9));
            }
        }
    }

    #[test]
    fn the_limits() {
        let p = PointResponse { stiffness: 8.7e7, modal_mass: 2394.0 };
        // The rigid contact: the inelastic meeting's spring force.
        let r = strike_force(1000.0, 10.0, p, f64::INFINITY);
        assert!((r.structure_peak - 1000.0 * 10.0 * (8.7e7f64 / 3394.0).sqrt()).abs() < 1e-6 * r.structure_peak);
        // A stiff contact tends to it.
        let s = strike_force(1000.0, 10.0, p, 1e6 * p.stiffness);
        assert!((s.structure_peak / r.structure_peak - 1.0).abs() < 1e-3);
        // A light shot: J omega.
        let l = strike_force(1e-3, 100.0, p, f64::INFINITY);
        assert!((l.structure_peak / (0.1 * p.omega()) - 1.0).abs() < 1e-5);
        // A heavy ram: v sqrt(k m).
        let h = strike_force(1e7, 1.0, p, f64::INFINITY);
        assert!((h.structure_peak / (1e7 * p.stiffness).sqrt() - 1.0).abs() < 1e-3);
        // The shape's own numbers.
        let q = PointResponse::from_shape(2.0e6, 0.01, 50.0).unwrap();
        assert!((q.stiffness - 2.0e8).abs() < 1e-3 && (q.modal_mass - 5.0e5).abs() < 1e-6);
        assert!(PointResponse::from_shape(1.0, 0.0, 1.0).is_none());
    }
}
