//! What is left of a car after a crash: all that still hangs together, without the wheels and
//! doors that came off. When it lies still, and how to drag it away.

use crate::crash::Car;
use engine_crash::frame::groups;
use engine_crash::model::{Anchor, Model, SKIN};
use engine_crash::Sim;
use glam::{DMat3, DVec3};
use std::collections::BTreeSet;

#[derive(Clone, Debug)]
pub struct Wreck {
    points: Vec<u32>,
    bodies: BTreeSet<u32>,
    /// Its mass, and that of all that came off (kg).
    pub kg: f64,
    pub lost: f64,
    /// The way the car came from.
    pub back: DVec3,
}

impl Wreck {
    /// The heaviest of the pieces that a car is in now.
    pub fn of(s: &Sim, m: &Model, car: &Car) -> Wreck {
        // Everything has a number: points, then frames.
        let n = s.x.len() as u32;
        let frame = |b: u32| n + s.frames.parts[b as usize].frame;
        let points = car.points.start as u32..car.points.end as u32;
        let sheet = m.tris.iter().filter(|t| t.material != SKIN);
        let mut pairs: Vec<[u32; 2]> = sheet
            .filter(|t| points.contains(&t.v[0]))
            .flat_map(|t| [[t.v[0], t.v[1]], [t.v[1], t.v[2]]])
            .collect();
        let on = |i: u32| Some(s.frames.on[i as usize]).filter(|&f| f < s.frames.all.len() as u32);
        pairs.extend(points.clone().filter_map(|i| on(i).map(|f| [i, n + f])));
        let own = |b: &u32| car.bodies.contains(b);
        let lengths = m.members.iter().map(|l| l.ends).filter(|e| own(&e[0]));
        pairs.extend(lengths.map(|e| e.map(frame)));
        let webs = m.webs.iter().map(|w| w.bodies).filter(|e| own(&e[0]));
        pairs.extend(webs.map(|e| e.map(frame)));
        let end = |a: Anchor| match a {
            Anchor::Point(i) => i,
            Anchor::Body(b) => frame(b),
        };
        let mine = |a: &Anchor| match a {
            Anchor::Point(i) => points.contains(i),
            Anchor::Body(b) => own(b),
        };
        let held = s
            .mounts
            .iter()
            .filter(|h| !h.broken && mine(&h.what.ends[0]));
        pairs.extend(held.map(|h| h.what.ends.map(end)));
        let frames = car.bodies.clone().map(frame);
        let all = points.chain(frames);
        let weigh = |g: &Vec<u32>| {
            let of = |&i: &u32| match i.checked_sub(n) {
                Some(f) => s.frames.all[f as usize].mass,
                None if s.inv[i as usize] > 0.0 => s.mass[i as usize],
                None => 0.0,
            };
            g.iter().map(of).sum::<f64>()
        };
        let pieces: Vec<(f64, Vec<u32>)> = groups(all, pairs.into_iter())
            .into_iter()
            .map(|g| (weigh(&g), g))
            .collect();
        let whole: f64 = pieces.iter().map(|p| p.0).sum();
        let main = pieces.into_iter().max_by(|a, b| a.0.total_cmp(&b.0));
        let (kg, main) = main.expect("a car has points");
        let (points, frames): (Vec<u32>, Vec<u32>) = main.into_iter().partition(|&i| i < n);
        let of = |f: &u32| s.frames.all[(f - n) as usize].bodies.clone();
        Wreck {
            points,
            bodies: frames.iter().flat_map(of).collect(),
            kg,
            lost: whole - kg,
            back: car.back,
        }
    }
    /// Whether it has this body.
    pub fn has(&self, body: u32) -> bool {
        self.bodies.contains(&body)
    }
    /// How far its middle is along the way it came from (m).
    pub fn backed(&self, s: &Sim) -> f64 {
        let sum: DVec3 = self.points.iter().map(|&i| s.x[i as usize]).sum();
        sum.dot(self.back) / self.points.len() as f64
    }
    /// How deep its side is dented that looked `out`, between two heights (m), and where: how far
    /// its skin there has come in, as seen from the half of the car behind it. `home` is where the
    /// points were as the car stood whole. As laboratories measure it, but for doors that came off.
    pub fn dent(&self, s: &Sim, home: &[[f64; 3]], out: DVec3, high: [f64; 2]) -> (f64, DVec3) {
        /// How far in what is still its skin begins (m).
        const SKIN: f64 = 0.2;
        let all = self.points.iter().map(|&i| i as usize);
        let all: Vec<(DVec3, DVec3)> = all.map(|i| (home[i].into(), s.x[i])).collect();
        let edge = |i: f64, p: &(DVec3, DVec3)| i.max(p.0.dot(out));
        let edge = all.iter().fold(f64::MIN, edge);
        let mean = all.iter().map(|p| p.0.dot(out)).sum::<f64>() / all.len() as f64;
        let far: Vec<_> = all.iter().filter(|p| p.0.dot(out) < mean).collect();
        let (from, turn, to) = laid(&far);
        let skin = all
            .iter()
            .filter(|(h, _)| h.dot(out) > edge - SKIN && (high[0]..high[1]).contains(&h.y));
        let deep = skin.map(|&(h, x)| (out.dot(h - from - turn.transpose() * (x - to)), h));
        deep.max_by(|a, b| a.0.total_cmp(&b.0)).unwrap_or_default()
    }
    /// How fast it goes back the way it came as a whole (m/s).
    pub fn leaving(&self, s: &Sim) -> f64 {
        let loose = self.points.iter().map(|&i| i as usize);
        let loose = loose
            .filter(|&i| s.inv[i] > 0.0)
            .map(|i| (s.mass[i], s.v[i]));
        let of = |f: &&engine_crash::frame::Frame| f.bodies.iter().any(|b| self.bodies.contains(b));
        let framed = s.frames.all.iter().filter(of).map(|f| (f.mass, f.v));
        let (kg, p) = loose.chain(framed).fold((0.0, 0.0), |(m, p), (kg, v)| {
            (m + kg, p + kg * v.dot(self.back))
        });
        p / kg
    }
}

/// The turn that lays one set of points on another best, and the middles of both.
fn laid(pairs: &[&(DVec3, DVec3)]) -> (DVec3, DMat3, DVec3) {
    let n = pairs.len() as f64;
    let sum = |(a, b): (DVec3, DVec3), p: &&(DVec3, DVec3)| (a + p.0 / n, b + p.1 / n);
    let (from, to) = pairs.iter().fold((DVec3::ZERO, DVec3::ZERO), sum);
    let each = pairs.iter().map(|p| {
        let (a, b) = (p.0 - from, p.1 - to);
        DMat3::from_cols(b * a.x, b * a.y, b * a.z)
    });
    let mut r = each.fold(DMat3::ZERO, |s, m| s + m);
    // Halfway to its inverse turned over, again and again, leaves only the turn of a matrix.
    r *= 1.0 / r.determinant().abs().cbrt();
    for _ in 0..60 {
        r = (r + r.inverse().transpose()) * 0.5;
    }
    (from, r, to)
}

/// Drag every wreck back the way it came, all of it alike, at so much more speed a second
/// (m/s²), for the step to come. A tow truck cannot tell whether what it pulls is crushed; two
/// cars that only touch must part.
pub fn tow(s: &mut Sim, wrecks: &[Wreck], by: f64, dt: f64) {
    let before = s.kinetic();
    for w in wrecks {
        let more = w.back * (by * dt);
        for &i in &w.points {
            s.v[i as usize] += more;
        }
        for f in &mut s.frames.all {
            if f.bodies.iter().any(|b| w.bodies.contains(b)) {
                f.v += more;
            }
        }
    }
    s.ledger.outside += s.kinetic() - before;
}

/// Watches wrecks come to rest.
pub struct Rest {
    since: f64,
    was: Vec<DVec3>,
    calm: u32,
}

impl Rest {
    /// How often to look (s): long enough for ringing metal not to count as going anywhere.
    pub const EVERY: f64 = 0.1;
    /// Slower than this (m/s) nobody sees it move.
    pub const STILL: f64 = 0.02;
    /// It is over once no more of the wrecks than this moves, so many looks in a row: a car that
    /// rocks on its springs stops for a moment at each end.
    pub const NEARLY: f64 = 0.05;
    pub const LOOKS: u32 = 5;

    pub fn new(s: &Sim) -> Self {
        Rest {
            since: s.time,
            was: Self::places(s),
            calm: 0,
        }
    }
    /// Where everything with weight is: points, then bodies.
    fn places(s: &Sim) -> Vec<DVec3> {
        let bodies = s.frames.parts.iter().map(|p| {
            let f = &s.frames.all[p.frame as usize];
            f.x + f.stands * (p.firm.at - f.home)
        });
        s.x.iter().copied().chain(bodies).collect()
    }
    /// The share of the cars' wrecks that moved since the last look at more than
    /// [`Rest::STILL`]. Nothing before it is time to look again.
    pub fn moving(&mut self, s: &Sim, m: &Model, cars: &[Car]) -> Option<f64> {
        let took = s.time - self.since;
        if took < Self::EVERY {
            return None;
        }
        let now = Self::places(s);
        let far = |i: usize| now[i].distance(self.was[i]) > Self::STILL * took;
        let (mut all, mut moved) = (0.0, 0.0);
        for w in cars.iter().map(|c| Wreck::of(s, m, c)) {
            let loose = w.points.iter().map(|&i| i as usize);
            let loose = loose.filter(|&i| s.inv[i] > 0.0).map(|i| (i, s.mass[i]));
            let bodies = w.bodies.iter().map(|&b| {
                let kg = s.frames.parts[b as usize].firm.kg;
                (s.x.len() + b as usize, kg)
            });
            for (i, kg) in loose.chain(bodies) {
                all += kg;
                moved += if far(i) { kg } else { 0.0 };
            }
        }
        (self.since, self.was) = (s.time, now);
        let share = moved / all;
        self.calm = if share < Self::NEARLY {
            self.calm + 1
        } else {
            0
        };
        Some(share)
    }
    pub fn over(&self) -> bool {
        self.calm >= Self::LOOKS
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use engine_crash::model::Mount;

    /// Two blocks on a mount and one that came off, which rolls on: the wreck is the two, and it is
    /// at rest once they are, whatever the third does. Then it is dragged off by itself.
    #[test]
    fn a_wreck_is_what_hangs_together() {
        let mut m = Model::default();
        let part = m.part("block");
        let mut at = [0.0, 0.2, 0.4].map(|x| m.block([x, 0.0, 0.0], [0.1; 3], 10.0, 1e-3, part).0);
        at.sort_unstable();
        let ends = [Anchor::Body(at[0]), Anchor::Body(at[1])];
        let mut mount = Mount::rubber(ends, [0.1, 0.0, 0.0], 1e5, 1e4, 1e2);
        mount.drag = [50.0; 6];
        m.mounts.push(mount);
        m.bodies[at[0] as usize].velocity = [0.5, 0.0, 0.0];
        m.bodies[at[1] as usize].velocity = [-0.5, 0.0, 0.0];
        m.bodies[at[2] as usize].velocity = [1.0, 0.0, 0.0];
        let car = Car {
            points: 0..m.points.len(),
            bodies: 0..3,
            back: DVec3::NEG_Z,
        };
        let mut s = Sim::new(&m);
        let w = Wreck::of(&s, &m, &car);
        assert!(w.has(at[0]) && w.has(at[1]) && !w.has(at[2]));
        assert!((w.kg - 20.0).abs() < 1e-9 && (w.lost - 10.0).abs() < 1e-9);

        let (dt, mut rest, mut looks) = (1e-4, Rest::new(&s), Vec::new());
        while !rest.over() {
            s.step(dt);
            looks.extend(rest.moving(&s, &m, std::slice::from_ref(&car)));
            assert!(s.time < 5.0, "it never rests: {looks:?}");
        }
        assert!(looks.contains(&1.0) && looks.ends_with(&[0.0; Rest::LOOKS as usize]));

        let from = w.backed(&s);
        (0..1000).for_each(|_| {
            tow(&mut s, std::slice::from_ref(&w), 10.0, dt);
            s.step(dt)
        });
        assert!((w.leaving(&s) - 1.0).abs() < 1e-6);
        assert!((w.backed(&s) - from - 0.05).abs() < 1e-3);
        assert!(s.frames.all[at[2] as usize].v.z.abs() < 1e-9);
    }
}
