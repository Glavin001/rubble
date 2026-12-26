//! What a mount loses as it is worked to and fro, beside a damper's drag.
//!
//! **Rubber** loses about the same share of what it holds in every swing, however fast that is. A
//! damper cannot do that: one that suits a hopping wheel, 12 swings a second, takes a fifth as much
//! from a car that rocks on its tyres twice a second. So rubber has four arms beside its spring,
//! each a spring with a damper behind it (Maxwell's model), that let go at four paces, [`PACES`].
//! Held still they let go of everything: they carry no weight.
//!
//! **Seals and guides** stick, and slip at a load that does not go by speed: a strut that is
//! pushed by less stands still.

use crate::model::Mount;

type Six = [f64; 6];

/// How fast the arms let go (1/s).
const PACES: [f64; 4] = [3.0, 18.0, 110.0, 700.0];
/// How stiff each arm is beside its spring, for a loss factor of 1: the loss, ARM · Σ r / (1 + r²)
/// with r the pace of the swing over an arm's, is then within 12 % of what is asked for from half a
/// swing a second to a hundred.
const ARM: f64 = 1.25;
/// How far a seal gives before it slips (m, rad).
const GIVE: f64 = 3e-4;

#[derive(Clone, Debug, Default)]
pub struct Lag {
    /// What each arm carries, and what the seals do.
    arms: [Six; 4],
    stuck: Six,
    /// How stiff the arms are, and the seals until they slip.
    arm: Six,
    seal: Six,
}

impl Lag {
    /// How much stiffer than its spring rubber is when it is worked fast.
    pub fn stiffer(what: &Mount) -> f64 {
        1.0 + PACES.len() as f64 * ARM * what.loss
    }
    /// How stiff the seals are until they slip.
    pub fn seals(what: &Mount, k: usize) -> f64 {
        what.rubs[k] / GIVE
    }
    pub fn sealed(&self, k: usize) -> f64 {
        self.seal[k]
    }
    /// How much stiffer it all is than the spring.
    pub fn more(&self, k: usize) -> f64 {
        PACES.len() as f64 * self.arm[k] + self.seal[k]
    }

    /// Suit a spring as stiff as this, with seals so stiff. What they hold stays.
    pub fn firm(&mut self, what: &Mount, k: usize, stiff: f64, seal: f64) {
        let keep = |was: f64, new: f64| if was > 0.0 { (new / was).sqrt() } else { 0.0 };
        let arm = ARM * what.loss * stiff;
        self.arms
            .iter_mut()
            .for_each(|a| a[k] *= keep(self.arm[k], arm));
        self.stuck[k] *= keep(self.seal[k], seal);
        (self.arm[k], self.seal[k]) = (arm, seal);
    }

    /// The energy in them (J).
    pub fn holds(&self) -> f64 {
        let mut sum = 0.0;
        for k in 0..6 {
            if self.arm[k] > 0.0 {
                let all: f64 = self.arms.iter().map(|a| a[k] * a[k]).sum();
                sum += 0.5 * all / self.arm[k];
            }
            if self.seal[k] > 0.0 {
                sum += 0.5 * self.stuck[k] * self.stuck[k] / self.seal[k];
            }
        }
        sum
    }

    /// Go on by a step in which the mount moved so far: what they push with, and the heat (J).
    pub fn go(&mut self, what: &Mount, moved: &Six, dt: f64) -> (Six, f64) {
        let (mut push, mut heat) = ([0.0; 6], 0.0);
        for k in 0..6 {
            if self.arm[k] > 0.0 {
                for (arm, pace) in self.arms.iter_mut().zip(PACES) {
                    // Halfway between its two ends, so that what is lost is never less than nothing.
                    let half = 0.5 * pace * dt;
                    let was = arm[k];
                    let now = ((1.0 - half) * was + self.arm[k] * moved[k]) / (1.0 + half);
                    heat += half * 0.5 * (was + now) * (was + now) / self.arm[k];
                    arm[k] = now;
                    push[k] += now;
                }
            }
            if self.seal[k] > 0.0 {
                let (was, most) = (self.stuck[k], what.rubs[k]);
                let now = (was + self.seal[k] * moved[k]).clamp(-most, most);
                let slipped = moved[k] - (now - was) / self.seal[k];
                heat += 0.5 * (was + now) * slipped;
                self.stuck[k] = now;
                push[k] += now;
            }
        }
        (push, heat)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::Anchor;
    use std::f64::consts::TAU;

    /// Worked at one pace after another, rubber loses the share that was asked for, and the books
    /// are right to rounding.
    #[test]
    fn rubber_loses_as_much_at_any_speed() {
        let ends = [Anchor::Body(0), Anchor::Body(1)];
        let loss = 0.15;
        let what = Mount {
            loss,
            ..Mount::rubber(ends, [0.0; 3], 1.0, Mount::FIRM, Mount::FIRM)
        };
        for hertz in [0.5, 1.0, 2.0, 4.0, 8.0, 16.0, 32.0, 64.0, 100.0] {
            let mut lag = Lag::default();
            lag.firm(&what, 0, 1.0, 0.0);
            let steps = 4000;
            let dt = 1.0 / hertz / steps as f64;
            let at = |n: usize| (TAU * n as f64 / steps as f64).sin();
            let (mut work, mut heat, mut held, mut was) = (0.0, 0.0, 0.0, 0.0);
            for n in 0..20 * steps {
                if n == 19 * steps {
                    (work, heat, held) = (0.0, 0.0, lag.holds());
                }
                let moved = [at(n + 1) - at(n), 0.0, 0.0, 0.0, 0.0, 0.0];
                let (push, hot) = lag.go(&what, &moved, dt);
                work += 0.5 * (was + push[0]) * moved[0];
                heat += hot;
                was = push[0];
            }
            // What a swing loses is π · loss · stiffness · reach².
            let got = work / (0.5 * TAU) / loss;
            println!("{hertz} Hz: {got:.3} of the loss asked for");
            assert!((got - 1.0).abs() < 0.13, "{hertz} Hz: {got}");
            assert!((work - heat - (lag.holds() - held)).abs() < 1e-9);
        }
    }
}
