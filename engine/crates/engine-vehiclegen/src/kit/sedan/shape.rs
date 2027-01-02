//! The sedan's outer shape: every surface a formula. x is to the car's left, y up from the ground,
//! z ahead (m). Only the left half is written; the middle of the car is at x = 0.
//!
//! An ordinary family car of three boxes: a bonnet that falls to a round nose, a screen and a rear
//! window that lean as far as such cars' do, four doors under one line of glass, and a boot with a
//! short deck. One surface each for the nose, the flank, the cabin's side, the deck and the tail; the
//! panels are cut from these, so that their shut lines follow.

use crate::curves::{smoothstep, Pchip};
use crate::kit::written::curve::{bend, mix};
use glam::DVec3;

/// The two axles, and the wheels on them.
pub const FRONT: f64 = 1.400;
pub const REAR: f64 = -1.360;
pub const TYRE: f64 = 0.332;
/// The radius of a wheel's opening, from the axle.
pub const ARCH: f64 = 0.374;
/// Where the flank starts to turn round to the nose and to the tail.
const SEAM: [f64; 2] = [FRONT + 0.382, REAR - 0.390];
/// How high the covers of the nose and the tail go up the wheels' openings: there the fender and the quarter begin.
pub const JOIN: f64 = 0.560;
/// The front door, from its hinges to the pillar between the doors; the rear one ends by [`Body::last_door`].
pub const DOOR: [f64; 2] = [0.860, -0.200];
/// How high the doors' feet are, and the top of the cover behind.
pub const FOOT: f64 = 0.345;
pub const BUMPER: f64 = 0.655;
/// How far round the tail, from its middle (0) to the seam (1), the boot's lid ends.
pub const LID: f64 = 0.600;
/// Half the car's width at the seams.
const HALF: f64 = 0.908;
/// How far up a panel's side goes before it turns over to the top.
pub const TURN: f64 = 0.8;

pub struct Body {
    side: Pchip,
    plan: Pchip,
    hood: Pchip,
    hood_half: Pchip,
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
            // Half as wide as the car is at each height, half way along: a crease under the glass.
            side: c(&[(0.18, 0.835), (0.24, 0.866), (0.34, 0.886), (0.50, 0.905), (0.64, 0.915), (0.735, 0.919), (0.770, 0.917), (0.81, 0.906), (0.86, 0.887), (0.92, 0.859), (0.96, 0.836), (1.00, 0.810)]),
            plan: c(&[(-2.45, 0.86), (-2.1, 0.930), (-1.7, 0.968), (-1.0, 0.993), (-0.2, 1.0), (0.8, 0.995), (1.4, 0.976), (1.78, 0.950), (2.3, 0.86)]),
            hood: c(&[(0.95, 1.012), (1.15, 0.999), (1.40, 0.973), (1.70, 0.928), (1.95, 0.873), (2.10, 0.828), (2.20, 0.790)]),
            hood_half: c(&[(0.90, 0.752), (1.20, 0.742), (1.60, 0.718), (1.95, 0.668), (2.10, 0.632), (2.20, 0.600)]),
            nose: [
                c(&[(0.0, 0.0), (0.34, 0.36), (0.58, 0.61), (0.74, 0.755), (0.86, 0.838), (0.95, 0.886), (1.0, HALF)]),
                c(&[(0.0, 2.300), (0.34, 2.284), (0.58, 2.232), (0.74, 2.158), (0.86, 2.046), (0.95, 1.900), (1.0, SEAM[0])]),
            ],
            tail: [
                c(&[(0.0, 0.0), (0.40, 0.43), (0.62, 0.655), (0.78, 0.800), (0.88, 0.862), (0.95, 0.892), (1.0, HALF)]),
                c(&[(0.0, -2.430), (0.40, -2.416), (0.62, -2.378), (0.78, -2.290), (0.88, -2.140), (0.95, -1.945), (1.0, SEAM[1])]),
            ],
            front_in: c(&[(0.19, 0.070), (0.24, 0.022), (0.30, 0.002), (0.36, 0.0), (0.48, 0.0), (0.54, 0.012), (0.60, 0.028), (0.70, 0.050), (0.78, 0.082)]),
            rear_in: c(&[(0.22, 0.060), (0.28, 0.016), (0.36, 0.0), (0.50, 0.0), (0.60, 0.006), (0.655, 0.022), (0.68, 0.032), (0.80, 0.046), (0.90, 0.040), (0.98, 0.030), (1.08, 0.034)]),
        }
    }

    // ---- The bonnet.
    /// Half the bonnet's width.
    pub fn hood_half(&self, z: f64) -> f64 {
        self.hood_half.eval(z)
    }
    pub fn hood_y(&self, x: f64, z: f64) -> f64 {
        let u = x / self.hood_half(z);
        // A raised middle with a soft crease along each side of it, that opens towards the screen.
        let wide = 0.34 + 0.16 * (2.15 - z);
        let rise = 0.009 * (1.0 - smoothstep(wide - 0.060, wide + 0.060, x.abs()));
        self.hood.eval(z) - 0.026 * u * u - 0.012 * u.powi(6) + rise - 0.009
    }
    /// The bonnet's ends, ahead and at the screen.
    pub fn hood_front(&self, x: f64) -> f64 {
        2.182 - 0.100 * (x / 0.62).powi(2)
    }
    pub fn hood_back(&self, x: f64) -> f64 {
        0.985 + 0.155 * (1.0 - (x / 0.78).powi(2)).max(0.0)
    }

    // ---- The flank.
    /// Where the side stops being a side and turns over to the bonnet or the deck, and the foot of the glass.
    pub fn shoulder(&self, z: f64) -> f64 {
        if z > DOOR[0] {
            let t = smoothstep(DOOR[0], DOOR[0] + 0.25, z);
            return self.belt(z) * (1.0 - t) + (self.hood_y(self.hood_half(z), z) - 0.046) * t;
        }
        self.belt(z)
    }
    pub fn belt(&self, z: f64) -> f64 {
        0.926 + 0.020 * (DOOR[0] - z)
    }
    /// Half the car's width, with the nose and the tail rounded.
    pub fn side(&self, y: f64, z: f64) -> f64 {
        if z > SEAM[0] {
            return self.wrap(true, self.around(true, y, z), y).x;
        }
        if z < SEAM[1] {
            return self.wrap(false, self.around(false, y, z), y).x;
        }
        self.flank(y, z)
    }
    fn flank(&self, y: f64, z: f64) -> f64 {
        let plain = self.side.eval(y) * self.plan.eval(z);
        let axle = if z > 0.0 { FRONT } else { REAR };
        let along = 1.0 - smoothstep(0.34, 0.66, (z - axle).abs());
        let up = 1.0 - smoothstep(0.66, 0.80, y);
        let out = HALF + 0.006 - 0.05 * ((0.34 - y) / 0.16).max(0.0).powi(2);
        plain + (out - plain).max(0.0) * along * up
    }
    pub fn on_side(&self, y: f64, z: f64) -> DVec3 {
        DVec3::new(self.side(y, z), y, z)
    }
    /// The edge of a wheel's opening at `z`.
    pub fn arch(&self, z: f64) -> f64 {
        let axle = if z > 0.0 { FRONT } else { REAR };
        TYRE + (ARCH * ARCH - (z - axle).powi(2)).max(0.0).sqrt()
    }
    /// The foot of the flank at `z`: an arch, or the line along the doors' feet.
    fn foot(&self, z: f64) -> f64 {
        self.arch(z).max(FOOT)
    }
    /// The rear door's rear edge at a height: round the wheel's opening, then up and back to the glass.
    pub fn last_door(&self, y: f64) -> f64 {
        const TOP: f64 = 0.545;
        let round = |y: f64| REAR + ((ARCH + 0.010).powi(2) - (y - TYRE).powi(2)).max(0.0).sqrt();
        if y < TOP { round(y) } else { round(TOP) + (-1.175 - round(TOP)) * (y - TOP) / (0.966 - TOP) }
    }

    /// How far ahead of an axle (or behind it, below 0) a wheel's opening is at a height.
    fn opening(y: f64) -> f64 {
        (ARCH * ARCH - (y - TYRE).powi(2)).max(0.0).sqrt()
    }
    /// The fender's front edge at a height: it goes from the wheel's opening to the lamp's corner, and up along the lamp.
    fn front_end(y: f64) -> f64 {
        let low = FRONT + Self::opening(y.min(JOIN));
        let t = ((y - JOIN) / (0.750 - JOIN)).clamp(0.0, 1.0);
        low + (LAMP - low) * (0.6 * t + 0.4 * smoothstep(0.0, 1.0, t))
    }

    /// The front fender from the door (0) to the wheel's opening (1), and round that to the lamp (2); from its foot (0)
    /// up its side (to [`TURN`]) and over to the bonnet (1).
    pub fn fender(&self, a: f64, v: f64) -> DVec3 {
        let back = DOOR[0] + 0.0044;
        let low = Self::past_arch([back, FRONT, FRONT + Self::opening(JOIN + 0.004)], a);
        let t = (low - back) / (FRONT + Self::opening(JOIN + 0.004) - back);
        let foot = self.foot(low);
        let at = |y: f64| low + (Self::front_end(y) - Self::front_end(foot)) * t;
        let high = at(1.0);
        let up = self.shoulder(high);
        if v <= TURN {
            let y = foot + (up - foot) * v / TURN;
            return self.on_side(y, at(y));
        }
        let a = self.on_side(up, high);
        let half = self.hood_half(high);
        let c = DVec3::new(half + 0.003, self.hood_y(half, high), high);
        bend(a, DVec3::new(a.x - 0.016, c.y + 0.002, high), c, (v - TURN) / (1.0 - TURN))
    }
    /// Along a panel's foot: from `first` to the wheel's opening (0 to 1), and round that by its angle to `last` (2).
    /// The opening's edge is upright where it begins, and even steps along the car would leave it one long side there.
    fn past_arch([first, axle, last]: [f64; 3], a: f64) -> f64 {
        let way = (last - first).signum();
        let edge = axle - way * Self::opening(FOOT);
        let angle = |z: f64| (way * (axle - z) / ARCH).clamp(-1.0, 1.0).acos();
        if a < 1.0 && way * (edge - first) > 0.0 {
            return first + (edge - first) * a;
        }
        let from = if way * (edge - first) > 0.0 { edge } else { first };
        axle - way * ARCH * (angle(from) + (angle(last) - angle(from)) * (a - 1.0).max(0.0)).cos()
    }

    // ---- The ends.
    /// Round an end from its middle (0) to where the flank starts (1), and on along that.
    fn wrap(&self, front: bool, t: f64, y: f64) -> DVec3 {
        let (plan, inset, seam) = if front { (&self.nose, &self.front_in, SEAM[0]) } else { (&self.tail, &self.rear_in, SEAM[1]) };
        let s = t.abs();
        if s > 1.0 {
            let z = seam * (1.0 - (s - 1.0) * ON);
            return DVec3::new(self.flank(y, z) * t.signum(), y, z);
        }
        let at = |s: f64| DVec3::new(plan[0].eval(s), 0.0, plan[1].eval(s));
        let (p, q) = (at((s - 0.01).max(0.0)), at((s + 0.01).min(1.0)));
        let along = q - p;
        let ahead = seam.signum();
        let out = DVec3::new(-along.z * ahead, 0.0, along.x * ahead).normalize();
        // It ends at the seam as the side does there, whatever it does before.
        let near = smoothstep(0.70, 1.0, s);
        let mut x = at(s) - out * inset.eval(y) * (1.0 - near);
        x.x += (self.flank(y, seam) - HALF) * near;
        DVec3::new(x.x * t.signum(), y, x.z)
    }
    /// How far round an end `z` is, at a height.
    fn around(&self, front: bool, y: f64, z: f64) -> f64 {
        let seam = if front { SEAM[0] } else { SEAM[1] };
        if z.abs() <= seam.abs() {
            return 1.0 + (1.0 - z / seam) / ON;
        }
        let (mut a, mut b) = (0.3, 1.0);
        for _ in 0..40 {
            let m = 0.5 * (a + b);
            if self.wrap(front, m, y).z.abs() > z.abs() { a = m } else { b = m }
        }
        0.5 * (a + b)
    }
    /// The nose: from its middle (0) to its edge at the fender (1, left), and how high.
    pub fn nose(&self, t: f64, y: f64) -> DVec3 {
        self.wrap(true, t * self.around(true, y, Self::front_end(y)), y)
    }
    /// The tail: from its middle (0) round to where the flank starts (1, left), and how high.
    pub fn tail(&self, t: f64, y: f64) -> DVec3 {
        self.wrap(false, t, y)
    }
    /// The cover behind: from its middle (0) to its edge at the wheel's opening (1, left), and how high.
    pub fn rear(&self, t: f64, y: f64) -> DVec3 {
        self.wrap(false, t * self.around(false, y, REAR - Self::opening(y)), y)
    }
    /// The nose from its foot (0) up its face (to [`TURN`]) and over to the bonnet (1).
    pub fn front(&self, t: f64, v: f64) -> DVec3 {
        let up = 0.768 + (self.shoulder(LAMP) - 0.768) * smoothstep(0.55, 1.0, t.abs());
        if v <= TURN {
            return self.nose(t, CHIN + (up - CHIN) * v / TURN);
        }
        let (a, c) = (self.nose(t, up), self.lip(t));
        let b = DVec3::new(a.x + (c.x - a.x) * 0.08, c.y + 0.003, a.z + (c.z - a.z) * 0.08);
        bend(a, b, c, (v - TURN) / (1.0 - TURN))
    }
    /// The nose's upper end: round the bonnet to the fender.
    fn lip(&self, t: f64) -> DVec3 {
        const CORNER: f64 = 0.74;
        let s = t.abs();
        let at = self.hood_corner();
        let (x, z) = if s < CORNER {
            let x = at.x * s / CORNER;
            (x, self.hood_front(x) + 0.0045)
        } else {
            let z = at.z + 0.0045 + (LAMP - at.z - 0.0045) * (s - CORNER) / (1.0 - CORNER);
            (self.hood_half(z) + 0.003, z)
        };
        DVec3::new(x * t.signum(), self.hood_y(x, z), z)
    }
    /// The bonnet's front corner.
    fn hood_corner(&self) -> DVec3 {
        let mut z = 2.09;
        for _ in 0..30 {
            z = self.hood_front(self.hood_half(z));
        }
        DVec3::new(self.hood_half(z), 0.0, z)
    }

    // ---- The cabin.
    /// The screen's pillar, from its foot (0) to the roof (1).
    pub fn pillar(&self, t: f64) -> DVec3 {
        bend(DVec3::new(0.772, 0.962, 0.930), DVec3::new(0.722, 1.215, 0.545), DVec3::new(0.590, 1.376, 0.190), t)
    }
    /// The rear edge of the cabin's side, from the deck (0) up to the roof (1).
    pub fn last(&self, t: f64) -> DVec3 {
        bend(DVec3::new(0.752, 1.014, -1.830), DVec3::new(0.690, 1.225, -1.520), DVec3::new(0.566, 1.360, -1.060), t)
    }
    /// The roof's side edge from the screen (0) to the back (1).
    pub fn eave(&self, t: f64) -> DVec3 {
        let (a, c) = (self.pillar(1.0), self.last(1.0));
        mix(a, c, t) + DVec3::new(0.014, 0.034, 0.0) * (1.0 - (2.0 * t - 0.95).powi(2)).max(0.0)
    }
    /// Across the screen (-1 to 1) and up it (0 to 1).
    pub fn screen(&self, u: f64, v: f64) -> DVec3 {
        let e = self.pillar(v);
        let bow = 1.0 - u * u;
        DVec3::new(e.x * u, e.y + bow * (0.030 + 0.008 * v), e.z + bow * (0.165 - 0.105 * v))
    }
    /// Across the roof (-1 to 1) and back along it (0 to 1).
    pub fn roof(&self, u: f64, v: f64) -> DVec3 {
        let e = self.eave(v);
        let bow = 1.0 - u * u;
        DVec3::new(e.x * u, e.y + 0.038 * bow, e.z + bow * (0.060 * (1.0 - v) - 0.040 * v))
    }
    /// Across the rear window (-1 to 1) and up it (0 to 1).
    pub fn back(&self, u: f64, v: f64) -> DVec3 {
        let e = self.last(v);
        let bow = 1.0 - u * u;
        DVec3::new(e.x * u, e.y + bow * (0.026 + 0.012 * v), e.z - bow * (0.090 - 0.050 * v))
    }
    /// The cabin's side: `s` from the screen's pillar (0) to the last (1), `v` up from the belt (0) to the roof (1).
    pub fn cabin(&self, s: f64, v: f64) -> DVec3 {
        let on = |v: f64| mix(self.pillar(v), self.last(v), s);
        let (mut p, low, high) = (on(v), on(0.0), on(1.0));
        let inside = smoothstep(0.0, 0.14, s) * smoothstep(1.0, 0.72, s);
        let foot = self.side(self.belt(low.z), low.z) - 0.010;
        p.x += (foot - low.x) * (1.0 - v).powi(2) * inside + 0.012 * 4.0 * v * (1.0 - v) * inside;
        p.y += (self.belt(low.z) - low.y) * (1.0 - v) * inside + (self.eave(s).y - high.y) * v;
        p.x += (self.eave(s).x - high.x) * v;
        p
    }
    /// How far along the cabin's side `z` is at height `v`.
    pub fn along(&self, z: f64, v: f64) -> f64 {
        let (a, b) = (self.pillar(v), self.last(v));
        (z - a.z) / (b.z - a.z)
    }
    /// The rear door's rear edge up the cabin's side.
    pub fn last_frame(&self, v: f64) -> f64 {
        let low = self.along(self.last_door(self.belt(-1.17)), 0.0);
        low + (self.along(-0.935, 1.0) - low) * v
    }

    // ---- The deck and the tail.
    pub fn deck_y(&self, x: f64, z: f64) -> f64 {
        1.036 + 0.014 * smoothstep(-1.95, -2.30, z) - 0.026 * (x / 0.75).powi(2)
    }
    /// The edge of the boot's opening: along the deck (0 to 1), and round to the tail's face (to 2).
    pub fn deck_edge(&self, t: f64) -> DVec3 {
        let (a, c) = (self.last(0.0), self.tail(LID, 1.0) + DVec3::Z * LIP);
        let corner = DVec3::new(0.690, 0.0, -2.215);
        let p = if t < 1.0 { mix(a, corner, t) } else { bend(corner, DVec3::new(0.680, 0.0, -2.300), c, t - 1.0) };
        let y = self.deck_y(p.x, p.z);
        DVec3::new(p.x, a.y + (y - a.y) * smoothstep(0.0, 0.25, t), p.z)
    }
    /// The boot's lid across (-1 to 1), along the deck from the window (0) to its edge (0.6) and down the face (1).
    pub fn lid(&self, u: f64, v: f64) -> DVec3 {
        const EDGE: f64 = 0.6;
        let s = u.abs();
        // Its outline: the deck's edge at the sides, and the face between the lamps.
        let face = |y: f64| self.tail(LID * s, y);
        if v <= EDGE {
            let t = v / EDGE;
            let side = self.deck_edge(1.9 * t);
            let first = self.back(s * 0.985, 0.0) - DVec3::Z * 0.014;
            let end = face(1.0) + DVec3::Z * LIP;
            let bow = 1.0 - s * s;
            let z = side.z + (first.z - side.z) * (1.0 - t) * f64::from(u8::from(s < 1.0)) * bow.sqrt() + (end.z - side.z) * t * bow;
            let x = (side.x - 0.0045) * s;
            return DVec3::new(x * u.signum(), self.deck_y(x, z), z);
        }
        let t = (v - EDGE) / (1.0 - EDGE);
        let a = self.lid(s, EDGE);
        let (top, foot) = (0.975, BUMPER + 0.008);
        let p = if t < 0.2 {
            bend(a, DVec3::new(face(top).x, a.y, face(top).z), face(top), t / 0.2)
        } else {
            face(top + (foot - top) * (t - 0.2) / 0.8)
        };
        DVec3::new((p.x - 0.0045 * s) * u.signum(), p.y, p.z)
    }

    /// The panel behind the doors: `w` from the door (0) round the wheel's opening to the cover behind it (1), on to
    /// where the flank ends (2) and round the corner to the boot's lid (3); `v` from its foot up the side (to 0.5) and
    /// on to the roof or the deck (1).
    pub fn quarter(&self, w: f64, v: f64) -> DVec3 {
        let first = self.last_door(0.545) - 0.0044;
        let joint = REAR - Self::opening(BUMPER + 0.004);
        let pillar = 2.0 + (1.0 - self.around(false, 1.0, self.last(0.0).z)) / (1.0 - LID);
        let foot_z = if w < 1.0 { Self::past_arch([first, REAR, joint], 1.0 + w) } else { joint + (SEAM[1] - joint) * (w - 1.0).min(1.0) };
        let foot = if w >= 1.0 { BUMPER + 0.004 } else { self.foot(foot_z) };
        // How far along the top edge, past the pillar's foot.
        let past = ((w - pillar) / (3.0 - pillar)).max(0.0);
        let round = |y: f64| {
            if w > 2.0 {
                return self.tail(1.0 - (1.0 - LID) * (w - 2.0), y);
            }
            let lean = (self.last_door(y.max(0.545)) - 0.0044 - first) * (1.0 - 0.5 * w).powi(2);
            self.on_side(y, foot_z + lean)
        };
        let edge = self.deck_edge(2.0 * past.powf(0.9));
        let belt = {
            let plain = self.belt(round(0.95).z);
            plain + (edge.y - 0.050 - plain) * smoothstep(pillar - 0.25, pillar + 0.08, w)
        };
        if v <= 0.5 {
            return round(foot + (belt - foot) * 2.0 * v);
        }
        let (a, t) = (round(belt), 2.0 * v - 1.0);
        if w >= pillar {
            // Rounded over to the deck, more and more from the pillar's foot on.
            let over = bend(a, DVec3::new(a.x + (edge.x - a.x) * 0.15, edge.y + 0.002, a.z + (edge.z - a.z) * 0.15), edge, t);
            return mix(mix(a, edge, t), over, smoothstep(pillar, pillar + 0.30, w));
        }
        // On the cabin's side, each line goes straight to its place on the edge: the roof's, then the pillar's.
        let k = w / pillar;
        let low = self.along(a.z, 0.0);
        let (s, up) = if k < 0.28 {
            let s = self.last_frame(1.0) + 0.0016;
            (s + (1.0 - s) * k / 0.28, 1.0)
        } else {
            (1.0, 1.0 - (k - 0.28) / 0.72)
        };
        let p = self.cabin(low + (s - low) * t, up * t);
        mix(a, p, smoothstep(0.0, 0.16, t))
    }
}

/// The nose's foot, and how far forward the fender goes over the lamp.
pub const CHIN: f64 = 0.200;
const LAMP: f64 = 1.990;
/// How far ahead of the tail's face the deck starts to turn down to it.
const LIP: f64 = 0.055;
/// How far along the flank one more of an end's measure goes, as a share of the seam's distance.
const ON: f64 = 0.2;
