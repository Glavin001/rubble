//! What a crash test's instruments would have read: a car's speed where they sit in it, filtered
//! as SAE J211 has it, and what follows from that.

use engine_crash::{Model, Sim};
use glam::DVec3;
use std::f64::consts::PI;

const G: f64 = 9.81;

/// One car's speed the way it came.
#[derive(Clone, Debug)]
pub struct Pulse {
    bodies: Vec<u32>,
    way: DVec3,
    /// How far apart its readings are (s), and its last speed and when that was.
    dt: f64,
    last: Option<(f64, f64)>,
    pub speed: Vec<f64>,
}

/// What comes of it, from the first touch.
#[derive(Clone, Copy, Debug)]
pub struct Reading {
    /// How far the seat still went (m), and when it stopped (s).
    pub crush: f64,
    pub stop: f64,
    /// The fastest it came back, as a share of the speed it came at.
    pub rebound: f64,
    /// The most it was slowed (g), and when (s).
    pub peak: f64,
    pub peak_at: f64,
}

impl Pulse {
    /// Of the first car in a model, which has them on the part called `seat` and goes this `way`,
    /// read every `dt`.
    pub fn new(m: &Model, seat: &str, way: DVec3, dt: f64) -> Option<Pulse> {
        let seat = m.parts.iter().position(|p| p == seat)?;
        let own = m.members.iter().filter(|b| b.part as usize == seat);
        let mut bodies: Vec<u32> = own.flat_map(|b| b.ends).collect();
        bodies.sort_unstable();
        bodies.dedup();
        Some(Pulse::on(bodies, way, dt))
    }
    /// Of these bodies.
    pub fn on(bodies: Vec<u32>, way: DVec3, dt: f64) -> Pulse {
        Pulse {
            bodies,
            way,
            dt,
            last: None,
            speed: Vec::new(),
        }
    }
    /// Notes its speed now, and at each `dt` since it last did as if it had changed evenly.
    pub fn read(&mut self, s: &Sim) {
        let v = |&b: &u32| {
            s.frames.all[s.frames.parts[b as usize].frame as usize]
                .v
                .dot(self.way)
        };
        let sum: f64 = self.bodies.iter().map(v).sum();
        let now = sum / self.bodies.len() as f64;
        let (was, had) = self.last.unwrap_or((now, s.time));
        self.last = Some((now, s.time));
        // Those up to now, give or take what adding up steps is off by.
        while self.speed.len() as f64 * self.dt < s.time + 0.01 * self.dt {
            let after = s.time - self.speed.len() as f64 * self.dt;
            let part = (after / (s.time - had).max(self.dt)).clamp(0.0, 1.0);
            self.speed.push(now + (was - now) * part);
        }
    }
    /// How much faster it goes than it did at first, so long (s) after the first touch, or at the
    /// last (m/s).
    pub fn gained(&self, touch: f64, after: f64) -> f64 {
        let k = ((touch + after) / self.dt) as usize;
        self.speed[k.min(self.speed.len() - 1)] - self.speed[0]
    }
    /// How fast it is slowed (g) at each step, filtered.
    pub fn slowing(&self) -> Vec<f64> {
        let each = self.speed.windows(2);
        smooth(each.map(|v| (v[0] - v[1]) / self.dt / G).collect(), self.dt)
    }
    /// `touch` (s): when it first met something.
    pub fn reading(&self, touch: f64) -> Reading {
        let slow = self.slowing();
        let v0 = self.speed[0].abs();
        let (mut v, mut crush, mut most, mut stop) = (v0, 0.0, 0.0, f64::NAN);
        let (mut back, mut peak, mut peak_at) = (0.0f64, 0.0, 0.0);
        for (k, g) in slow.iter().enumerate() {
            let t = (k + 1) as f64 * self.dt - touch;
            if t < 0.0 {
                continue;
            }
            v -= g * G * self.dt;
            crush += v * self.dt;
            if crush > most {
                (most, stop) = (crush, t);
            }
            back = back.max(-v);
            if *g > peak {
                (peak, peak_at) = (*g, t);
            }
        }
        Reading {
            crush: most,
            stop,
            rebound: back / v0,
            peak,
            peak_at,
        }
    }
}

/// What an instrument reads every `dt`, through a CFC 60 filter: two poles, once forwards and once
/// backwards.
pub fn smooth(mut x: Vec<f64>, dt: f64) -> Vec<f64> {
    let wd = 2.0 * PI * 60.0 * 2.0775;
    let wa = (wd * dt / 2.0).tan();
    let r2 = 2f64.sqrt();
    let d = 1.0 + r2 * wa + wa * wa;
    let (a0, b1, b2) = (
        wa * wa / d,
        -2.0 * (wa * wa - 1.0) / d,
        (-1.0 + r2 * wa - wa * wa) / d,
    );
    for _ in 0..2 {
        let (mut x1, mut x2, mut y1, mut y2) = (0.0, 0.0, 0.0, 0.0);
        for v in x.iter_mut() {
            let y = a0 * (*v + 2.0 * x1 + x2) + b1 * y1 + b2 * y2;
            (x2, x1, y2, y1) = (x1, *v, y1, y);
            *v = y;
        }
        x.reverse();
    }
    x
}

/// The same, read from real cars: NHTSA's 56 km/h rigid-wall tests of nine sedans, mean and
/// scatter (`docs/crash-reference`).
pub const REAL_56: [(&str, f64, f64); 4] = [
    ("crush (m)", 0.670, 0.045),
    ("stops at (ms)", 70.1, 4.5),
    ("comes back at (share)", 0.142, 0.043),
    ("slowed most (g)", 43.6, 3.7),
];

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_half_sine_reads_as_itself() {
        // Stops a car from 15 m/s in 80 ms: ∫ = 2/π·peak·time.
        let (v, time, dt) = (15.0, 0.08, 1.0 / 16000.0);
        let peak = v * PI / (2.0 * time) / G;
        let speed = (0..2400)
            .map(|k| {
                let t = (k as f64 * dt / time).min(1.0);
                v * 0.5 * (1.0 + (PI * t).cos())
            })
            .collect();
        let p = Pulse {
            bodies: vec![],
            way: DVec3::Z,
            dt,
            last: None,
            speed,
        };
        let r = p.reading(0.0);
        assert!((r.peak / peak - 1.0).abs() < 0.02, "{r:?} against {peak}");
        assert!((r.crush - 0.5 * v * time).abs() < 0.01, "{r:?}");
        assert!(
            r.rebound < 0.02 && (r.peak_at - 0.04).abs() < 0.002,
            "{r:?}"
        );
    }
}
