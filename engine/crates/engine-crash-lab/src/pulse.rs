//! What a crash test's instruments would have read: a car's speed at its rear-seat crossmember,
//! filtered as SAE J211 has it, and what follows from that.

use engine_crash::{Model, Sim};
use std::f64::consts::PI;

/// Where test cars carry their accelerometers, as the Kit calls that part.
const SEAT: &str = "heel_kick_c";
const G: f64 = 9.81;

/// One car's forward speed, step by step.
#[derive(Clone, Debug)]
pub struct Pulse {
    bodies: Vec<u32>,
    dt: f64,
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
    /// Of the `car`th car in a model, stepped by `dt`.
    pub fn new(m: &Model, car: usize, dt: f64) -> Option<Pulse> {
        let mut seats = (0..m.parts.len()).filter(|&p| m.parts[p] == SEAT);
        let seat = seats.nth(car)?;
        let own = m.members.iter().filter(|b| b.part as usize == seat);
        let mut bodies: Vec<u32> = own.flat_map(|b| b.ends).collect();
        bodies.sort_unstable();
        bodies.dedup();
        Some(Pulse {
            bodies,
            dt,
            speed: Vec::new(),
        })
    }
    /// Notes its speed now.
    pub fn read(&mut self, s: &Sim) {
        let v = |&b: &u32| s.frames.all[s.frames.parts[b as usize].frame as usize].v.z;
        let sum: f64 = self.bodies.iter().map(v).sum();
        self.speed.push(sum / self.bodies.len() as f64);
    }
    /// How fast it is slowed (g) at each step, through a CFC 60 filter: two poles, once
    /// forwards and once backwards.
    pub fn slowing(&self) -> Vec<f64> {
        let ahead = self.speed[0].signum();
        let raw: Vec<f64> = self
            .speed
            .windows(2)
            .map(|v| ahead * (v[0] - v[1]) / self.dt / G)
            .collect();
        let wd = 2.0 * PI * 60.0 * 2.0775;
        let wa = (wd * self.dt / 2.0).tan();
        let r2 = 2f64.sqrt();
        let d = 1.0 + r2 * wa + wa * wa;
        let (a0, b1, b2) = (
            wa * wa / d,
            -2.0 * (wa * wa - 1.0) / d,
            (-1.0 + r2 * wa - wa * wa) / d,
        );
        let once = |x: &mut Vec<f64>| {
            let (mut x1, mut x2, mut y1, mut y2) = (0.0, 0.0, 0.0, 0.0);
            for v in x.iter_mut() {
                let y = a0 * (*v + 2.0 * x1 + x2) + b1 * y1 + b2 * y2;
                (x2, x1, y2, y1) = (x1, *v, y1, y);
                *v = y;
            }
            x.reverse();
        };
        let mut x = raw;
        once(&mut x);
        once(&mut x);
        x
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
            dt,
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
