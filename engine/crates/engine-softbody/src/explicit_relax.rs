//! A yielded beam's unloading (a measurement; off by default; CPU reference only).
//!
//! At 2 kHz a beam's spring comes from its nodes' mass, 24 to 76 times softer than the steel it
//! stands for, so at its (real) yield force it holds that many times the steel's elastic
//! energy, ½F²/k, and gives it back when the load comes off: a converted Camry's wall crash
//! returns 11 kJ of rebound where the tests show 0.7 to 1.9 (restitution 0.23 against
//! 0.06-0.10; `docs/handoff/fe-import.md`, "Strength at 2 kHz and what is left to remap").
//!
//! The rule: a beam that has yielded and then unloads below `alpha` of its yield force turns
//! the share `r` of its elastic stretch into permanent set, once (its rest length moves toward
//! its length by `r` of the stretch). It then returns (1 − r)² of the energy it held. Nothing
//! is added: the force only falls, both ends by the same amount (momentum is the beam's own),
//! and the stored energy falls by (1 − (1 − r)²) of what was there. While the beam stays at
//! its yield force nothing changes, so the crush force is the section's as before.
//!
//! `RUBBLE_YIELD_RELAX=r,alpha` (for example `0.8,0.5`) turns it on for the CPU tools.

use crate::explicit_beams::{Beam, ExplicitBeams, ExplicitType};

/// The rule's settings and each beam's state.
#[derive(Clone, Debug, Default)]
pub struct Relax {
    /// The share of a yielded beam's elastic stretch that becomes permanent set as it unloads
    /// (0: off).
    pub r: f32,
    /// It unloads when its force falls under this share of its yield force.
    pub alpha: f32,
    /// Per beam: it has yielded since it last unloaded.
    yielded: Vec<bool>,
    /// Per beam: its rest length at the last look (NaN: not looked at yet).
    seen: Vec<f32>,
    /// The elastic energy turned into permanent set so far (J).
    pub removed_j: f64,
}

impl Relax {
    /// The rule with share `r` and threshold `alpha` (both clamped to 0..1).
    pub fn new(r: f32, alpha: f32) -> Relax {
        Relax { r: r.clamp(0.0, 1.0), alpha: alpha.clamp(0.0, 1.0), ..Default::default() }
    }

    /// From `RUBBLE_YIELD_RELAX=r,alpha` (off without it).
    pub fn from_env() -> Relax {
        let v = std::env::var("RUBBLE_YIELD_RELAX").unwrap_or_default();
        let mut it = v.split(',').filter_map(|x| x.trim().parse::<f32>().ok());
        let r = it.next().unwrap_or(0.0);
        Relax::new(r, it.next().unwrap_or(0.5))
    }

    /// Before beam `j`'s force this step, its ends `len` apart. A rest length that moved since
    /// the last look is a yield. A yielded beam under `alpha` of its yield force gives up the
    /// share `r` of its stretch here, before the force, so the force and the energy of this
    /// step are the shortened stretch's: at these positions the stored energy only falls.
    /// (After the force, with a stretch one step old, a beam whose stretch more than halved in
    /// the step ended past its new rest length holding more than it had: 0.7 to 1.8 J in one
    /// step on a converted Yaris at a wheel's landing.)
    pub fn before(&mut self, j: usize, len: f32, beam: &mut Beam) {
        if self.r <= 0.0 || beam.broken || beam.ty != ExplicitType::Deformable || beam.k <= 0.0 {
            return;
        }
        if self.yielded.len() <= j {
            self.yielded.resize(j + 1, false);
            self.seen.resize(j + 1, f32::NAN);
        }
        if self.seen[j].is_nan() {
            self.seen[j] = beam.rest;
        }
        if beam.rest != self.seen[j] {
            self.yielded[j] = true;
            self.seen[j] = beam.rest;
        }
        let e = len - beam.rest;
        let limit = if e < 0.0 { beam.tc } else { beam.tt };
        if self.yielded[j] && (beam.k * e).abs() < self.alpha * limit {
            self.yielded[j] = false;
            let keep = 1.0 - self.r;
            self.removed_j += 0.5 * f64::from(beam.k) * f64::from(e).powi(2) * f64::from(1.0 - keep * keep);
            beam.rest += self.r * e;
            self.seen[j] = beam.rest;
        }
    }
}

/// Refuse a GPU upload of a fleet with the rule on: the CPU reference only.
pub fn assert_cpu_only(vehicles: &[ExplicitBeams]) {
    for (i, v) in vehicles.iter().enumerate() {
        assert!(v.relax.r <= 0.0, "explicit vehicles: vehicle {i} has the yielded-beam unloading rule on (RUBBLE_YIELD_RELAX; engine-softbody explicit_relax.rs): a measurement on the CPU reference only");
    }
}
