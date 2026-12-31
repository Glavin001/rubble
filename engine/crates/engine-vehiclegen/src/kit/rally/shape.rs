//! The rally car's outer shape: every surface a formula. x is to the car's left, y up from the
//! ground, z ahead (m). Only the left half is written; the middle of the car is at x = 0.
//!
//! What gives it its look: a wedge from the nose to a high tail, square arches that stand out of the
//! doors as blisters with a flat top, a short upright cabin, and a black band across the nose that
//! holds the lamps.

use crate::curves::{smoothstep, Pchip};
use glam::DVec3;

pub const AXLE: f64 = 1.275;
pub const TYRE: f64 = 0.325;
/// Where the fenders and the quarters end and the bumpers go on.
pub const SEAM: f64 = 1.665;
/// The doors, from their hinges to their latches.
pub const DOOR: [f64; 2] = [0.665, -0.52];
/// How far out the arches stand.
const FLARE: f64 = 0.93;
/// The bonnet's half width.
pub const HOOD: f64 = 0.64;

fn mix(a: DVec3, b: DVec3, t: f64) -> DVec3 {
    a + (b - a) * t
}
/// A curve that leaves `a` for `b` and arrives at `c` from it.
pub fn bend(a: DVec3, b: DVec3, c: DVec3, t: f64) -> DVec3 {
    mix(mix(a, b, t), mix(b, c, t), t)
}

pub struct Body {
    side: Pchip,
    plan: Pchip,
    hood: Pchip,
    nose: [Pchip; 2],
    tail: [Pchip; 2],
    front_in: Pchip,
    rear_in: Pchip,
}

impl Default for Body {
    fn default() -> Self {
        Self::new()
    }
}

impl Body {
    pub fn new() -> Self {
        let c = Pchip::new;
        Body {
            // Half as wide as the car is at each height, half way along.
            side: c(&[(0.18, 0.752), (0.27, 0.790), (0.36, 0.806), (0.50, 0.818), (0.66, 0.829), (0.775, 0.838), (0.79, 0.838), (0.808, 0.829), (0.88, 0.800), (0.93, 0.768), (0.97, 0.735)]),
            plan: c(&[(-2.0, 0.92), (-1.7, 0.965), (-1.3, 0.99), (-0.6, 1.0), (0.6, 1.0), (1.3, 0.985), (1.7, 0.95), (2.0, 0.90)]),
            hood: c(&[(0.60, 0.995), (0.75, 0.980), (1.0, 0.953), (1.4, 0.902), (1.7, 0.850), (1.88, 0.808)]),
            nose: [
                c(&[(0.0, 0.0), (0.34, 0.36), (0.58, 0.62), (0.74, 0.78), (0.86, 0.875), (0.95, 0.922), (1.0, FLARE)]),
                c(&[(0.0, 1.990), (0.34, 1.975), (0.58, 1.925), (0.74, 1.860), (0.86, 1.785), (0.95, 1.710), (1.0, SEAM)]),
            ],
            tail: [
                c(&[(0.0, 0.0), (0.40, 0.43), (0.62, 0.66), (0.78, 0.82), (0.88, 0.90), (0.95, 0.924), (1.0, FLARE)]),
                c(&[(0.0, -1.985), (0.40, -1.975), (0.62, -1.945), (0.78, -1.880), (0.88, -1.790), (0.95, -1.715), (1.0, -SEAM)]),
            ],
            front_in: c(&[(0.20, 0.050), (0.27, 0.010), (0.36, 0.0), (0.50, 0.0), (0.585, 0.010), (0.60, 0.022), (0.70, 0.034), (0.76, 0.060)]),
            rear_in: c(&[(0.24, 0.045), (0.32, 0.008), (0.42, 0.0), (0.58, 0.008), (0.62, 0.020), (0.66, 0.045), (0.80, 0.080), (0.95, 0.130)]),
        }
    }

    /// The top of the bonnet at its middle, and at its sides.
    fn hood_mid(&self, z: f64) -> f64 {
        self.hood.eval(z)
    }
    pub fn hood_y(&self, x: f64, z: f64) -> f64 {
        let u = x / HOOD;
        // A raised middle with a crease along each side of it, that opens towards the screen.
        let wide = 0.36 + 0.10 * (1.8 - z);
        let rise = 0.013 * (1.0 - smoothstep(wide - 0.045, wide + 0.045, x.abs()));
        self.hood_mid(z) - 0.034 * u * u - 0.012 * u.powi(6) + rise - 0.013
    }
    /// The bonnet's ends, ahead and at the screen.
    pub fn hood_front(&self, x: f64) -> f64 {
        1.868 - 0.065 * (x / HOOD).powi(2)
    }
    pub fn hood_back(&self, x: f64) -> f64 {
        0.765 + 0.135 * (1.0 - (x / 0.66).powi(2)).max(0.0)
    }

    /// Where the side stops being a side and turns over to the top.
    pub fn shoulder(&self, z: f64) -> f64 {
        if z > DOOR[0] {
            self.hood_y(HOOD, z) - 0.052
        } else {
            self.belt(z)
        }
    }
    pub fn belt(&self, z: f64) -> f64 {
        0.930 + 0.018 * (0.66 - z)
    }

    /// Half the car's width.
    pub fn side(&self, y: f64, z: f64) -> f64 {
        let plain = self.side.eval(y) * self.plan.eval(z);
        let d = (z.abs() - AXLE).abs();
        let along = 1.0 - smoothstep(0.435, 0.535, d);
        let top = 0.805f64.min(self.shoulder(z) - 0.006);
        let up = 1.0 - smoothstep(top - 0.055, top, y);
        let out = FLARE - 0.030 * ((y - 0.45) / 0.30).max(0.0).powi(2) - 0.05 * ((0.34 - y) / 0.16).max(0.0).powi(2);
        plain + (out - plain).max(0.0) * along * up
    }
    pub fn on_side(&self, y: f64, z: f64) -> DVec3 {
        DVec3::new(self.side(y, z), y, z)
    }

    /// The edge of a wheel's opening at `z`: a circle pressed towards a square.
    pub fn arch(&self, z: f64) -> f64 {
        let d = ((z.abs() - AXLE).abs() / 0.405).min(1.0);
        TYRE + 0.392 * (1.0 - d.powf(2.7)).powf(1.0 / 2.7)
    }

    /// The front fender at `z`, from the arch or its foot (0) up its side (to `TURN`) and over to
    /// the bonnet (1).
    pub const TURN: f64 = 0.8;
    pub fn fender(&self, z: f64, v: f64) -> DVec3 {
        let foot = if (z - AXLE).abs() < 0.404 { self.arch(z).max(0.365) } else { 0.365 };
        let up = self.shoulder(z);
        if v <= Self::TURN {
            return self.on_side(foot + (up - foot) * v / Self::TURN, z);
        }
        let a = self.on_side(up, z);
        let c = DVec3::new(HOOD + 0.003, self.hood_y(HOOD, z), z);
        let b = DVec3::new(a.x - 0.012, c.y + 0.004, z);
        bend(a, b, c, (v - Self::TURN) / (1.0 - Self::TURN))
    }

    /// The nose: `t` from the middle (0) to the seam at the arch (1), and how high.
    pub fn nose(&self, t: f64, y: f64) -> DVec3 {
        self.round(&self.nose, &self.front_in, t, y)
    }
    /// The tail, as the nose.
    pub fn tail(&self, t: f64, y: f64) -> DVec3 {
        self.round(&self.tail, &self.rear_in, t, y)
    }
    fn round(&self, plan: &[Pchip; 2], inset: &Pchip, t: f64, y: f64) -> DVec3 {
        let s = t.abs();
        let at = |s: f64| DVec3::new(plan[0].eval(s), 0.0, plan[1].eval(s));
        let (p, q) = (at((s - 0.01).max(0.0)), at((s + 0.01).min(1.0)));
        let along = q - p;
        let ahead = plan[1].eval(0.0).signum();
        let out = DVec3::new(-along.z * ahead, 0.0, along.x * ahead).normalize();
        // It ends at the seam as the side does there, whatever it does before.
        let near = smoothstep(0.80, 1.0, s);
        let mut x = at(s) - out * inset.eval(y) * (1.0 - near);
        let seam = plan[1].eval(1.0);
        x.x += (self.side(y, seam) - FLARE) * near;
        DVec3::new(x.x * t.signum(), y, x.z)
    }
    /// Where the nose turns over to the bonnet.
    pub fn brow(&self, t: f64) -> f64 {
        let near = smoothstep(0.55, 1.0, t.abs());
        0.735 + (self.shoulder(SEAM) - 0.735) * near
    }
    /// The nose's upper end: round the bonnet and the fender.
    pub fn lip(&self, t: f64) -> DVec3 {
        let s = t.abs();
        let (x, z) = if s < 0.70 {
            let x = HOOD * s / 0.70;
            (x, self.hood_front(x) + 0.004)
        } else {
            (HOOD + 0.003, 1.807 + (SEAM - 1.807) * (s - 0.70) / 0.30)
        };
        DVec3::new(x * t.signum(), self.hood_y(x, z), z)
    }
    /// The nose from its foot (0) up its face (to `TURN`) and over (1).
    pub fn front(&self, t: f64, v: f64) -> DVec3 {
        let (foot, up) = (self.front_foot(t), self.brow(t));
        if v <= Self::TURN {
            return self.nose(t, foot + (up - foot) * v / Self::TURN);
        }
        let (a, c) = (self.nose(t, up), self.lip(t));
        let b = DVec3::new(a.x + (c.x - a.x) * 0.08, c.y + 0.004, a.z + (c.z - a.z) * 0.08);
        bend(a, b, c, (v - Self::TURN) / (1.0 - Self::TURN))
    }
    /// The nose's foot, and the arch it ends at.
    pub fn front_foot(&self, _t: f64) -> f64 {
        0.215
    }

    /// The screen's pillar, from its foot (0) to the roof (1).
    pub fn pillar(&self, t: f64) -> DVec3 {
        bend(DVec3::new(0.728, 0.945, 0.690), DVec3::new(0.672, 1.165, 0.335), DVec3::new(0.572, 1.330, 0.020), t)
    }
    /// The rear edge of the roof's side, down to the tail.
    pub fn last(&self, t: f64) -> DVec3 {
        bend(DVec3::new(0.712, 0.970, -1.735), DVec3::new(0.655, 1.180, -1.560), DVec3::new(0.552, 1.318, -1.330), t)
    }
    /// The roof's side edge from the screen (0) to the back (1).
    pub fn eave(&self, t: f64) -> DVec3 {
        let (a, c) = (self.pillar(1.0), self.last(1.0));
        let up = 0.030 * (1.0 - (2.0 * t - 0.9).powi(2)).max(0.0);
        mix(a, c, t) + DVec3::Y * up
    }
    /// Across the screen (-1 to 1) and up it (0 to 1).
    pub fn screen(&self, u: f64, v: f64) -> DVec3 {
        let e = self.pillar(v);
        let bow = 1.0 - u * u;
        DVec3::new(e.x * u, e.y + bow * (0.034 + 0.008 * v), e.z + bow * (0.150 - 0.105 * v))
    }
    /// Across the roof (-1 to 1) and back along it (0 to 1).
    pub fn roof(&self, u: f64, v: f64) -> DVec3 {
        let e = self.eave(v);
        let bow = 1.0 - u * u;
        let end = 0.045 * (1.0 - v) - 0.035 * v;
        DVec3::new(e.x * u, e.y + 0.042 * bow, e.z + bow * end)
    }
    /// Across the hatch (-1 to 1), and up it: its lower half is metal (0 to 0.5), its upper glass.
    pub fn hatch(&self, u: f64, v: f64) -> DVec3 {
        let bow = 1.0 - u * u;
        if v >= 0.5 {
            let t = 2.0 * v - 1.0;
            let e = self.last(t);
            return DVec3::new((e.x - 0.035) * u, e.y + bow * 0.042 * t, e.z - 0.004 - bow * (0.055 - 0.020 * t));
        }
        let t = 2.0 * v;
        let top = self.hatch(u, 0.5);
        let foot = self.tail(0.585 * u, 0.645);
        // A lip under the glass, and a hollow below that for the plate.
        let mut p = bend(foot, DVec3::new(0.5 * (foot.x + top.x), 0.86, foot.z.min(top.z) - 0.035 * bow), top, t);
        p.z += 0.016 * bow.sqrt() * smoothstep(0.05, 0.16, t) * (1.0 - smoothstep(0.55, 0.72, t));
        p
    }

    /// The side of the cabin at `z` along the belt and `v` up it (0 to 1), between the two pillars:
    /// `s` from the screen's (0) to the last (1).
    pub fn cabin(&self, s: f64, v: f64) -> DVec3 {
        let on = |v: f64| mix(self.pillar(v), self.last(v), s);
        let (mut p, low, high) = (on(v), on(0.0), on(1.0));
        let foot = self.side(self.belt(low.z), low.z) - 0.012;
        let inside = smoothstep(0.0, 0.12, s) * smoothstep(1.0, 0.86, s);
        p.x += (foot - low.x) * (1.0 - v).powi(2) * inside + 0.014 * 4.0 * v * (1.0 - v) * inside;
        p.y += (self.belt(low.z) - low.y) * (1.0 - v) + (self.eave(s).y - high.y) * v;
        p
    }
    /// How far along the cabin's side `z` is at height `v`.
    pub fn along(&self, z: f64, v: f64) -> f64 {
        let (a, b) = (self.pillar(v), self.last(v));
        (z - a.z) / (b.z - a.z)
    }

    /// The panel behind the door: `s` from the door (0) to the tail (1), `v` from the arch or the
    /// sill up to the belt (0.5) and on to the roof (1).
    pub fn quarter(&self, s: f64, v: f64) -> DVec3 {
        let front = DOOR[1] - 0.006;
        if v <= 0.5 {
            let z = front + (-1.752 - front) * s;
            let foot = if z < -SEAM { 0.645 } else if (z + AXLE).abs() < 0.404 { self.arch(z).max(0.365) } else { 0.365 };
            let up = self.belt(z);
            let y = foot + (up - foot) * 2.0 * v;
            let mut p = self.on_side(y, z);
            // Behind the seam it goes round with the tail.
            let turn = smoothstep(-SEAM + 0.05, -1.76, z);
            p.x -= 0.055 * turn * turn;
            return p;
        }
        let t = 2.0 * v - 1.0;
        let a = self.along(front, t);
        let mut p = self.cabin(a + (1.0 - a) * s, t);
        // Its foot is the side's own edge.
        if t < 0.12 {
            let k = smoothstep(0.0, 0.12, t);
            p = mix(self.quarter(s, 0.5) + DVec3::Y * (p.y - self.belt(p.z)).max(0.0), p, k);
        }
        p
    }
}
