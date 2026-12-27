//! What is left of a car after a crash: all that still hangs together, without the wheels and
//! doors that came off. When it lies still, and how to drag it away.

use crate::crash::Car;
use engine_crash::frame::groups;
use engine_crash::model::{Anchor, Model, Tri, SKIN};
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
    /// The way the car came from, and how many were ahead of it.
    pub back: DVec3,
    pub ahead: u32,
}

impl Wreck {
    /// The heaviest of the pieces that a car is in now.
    pub fn of(s: &Sim, m: &Model, car: &Car) -> Wreck {
        // Everything has a number: points, then frames.
        let n = s.x.len() as u32;
        let frame = |b: u32| n + s.frames.parts[b as usize].frame;
        let own = |i: &u32| car.points.contains(&(s.made(*i) as usize));
        let points: Vec<u32> = (0..n).filter(own).collect();
        let sheet = s.tris.iter().filter(|t| t.material != SKIN);
        let mut pairs: Vec<[u32; 2]> = sheet
            .filter(|t| own(&t.v[0]))
            .flat_map(|t| [[t.v[0], t.v[1]], [t.v[1], t.v[2]]])
            .collect();
        let on = |i: u32| Some(s.frames.on[i as usize]).filter(|&f| f < s.frames.all.len() as u32);
        pairs.extend(points.iter().filter_map(|&i| on(i).map(|f| [i, n + f])));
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
            Anchor::Point(i) => car.points.contains(&(*i as usize)),
            Anchor::Body(b) => own(b),
        };
        let held = s
            .mounts
            .iter()
            .filter(|h| !h.broken && mine(&h.what.ends[0]));
        pairs.extend(held.map(|h| h.what.ends.map(end)));
        let frames = car.bodies.clone().map(frame);
        let all = points.into_iter().chain(frames);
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
            ahead: car.ahead,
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
    /// How deep its side is dented that looked `out`, along a line at a height (m), as laboratories
    /// measure it: at places a step apart, how much further in the outermost surface is, as seen
    /// from the half of the car behind it. Each with how far along the car it is. Mirrors, wheels
    /// and glass, whose bits fly about, are left out, and doors that came off.
    pub fn dents(&self, s: &Sim, m: &Model, out: DVec3, high: f64) -> Vec<(f64, f64)> {
        /// How far apart the places are, and how far in what is still its side begins (m).
        const STEP: f64 = 0.05;
        const SIDE: f64 = 0.2;
        let mut has = vec![false; s.x.len()];
        self.points.iter().for_each(|&i| has[i as usize] = true);
        let home = |i: usize| DVec3::from(m.points[s.made(i as u32) as usize]);
        let all: Vec<(DVec3, DVec3)> = (self.points.iter())
            .map(|&i| (home(i as usize), s.x[i as usize]))
            .collect();
        let mean = all.iter().map(|p| p.0.dot(out)).sum::<f64>() / all.len() as f64;
        let far: Vec<_> = all.iter().filter(|p| p.0.dot(out) < mean).collect();
        let (from, turn, to) = laid(&far);
        let along = out.cross(DVec3::Y);
        let axes = |p: DVec3| DVec3::new(p.dot(along), p.y, p.dot(out));
        let whose = |t: &&Tri| {
            let name = &m.parts[t.part as usize];
            let body = !["mirror", "wheel", "tyre", "glass"]
                .iter()
                .any(|n| name.contains(n));
            body && t.v.iter().all(|&i| has[i as usize])
        };
        let tris: Vec<(u16, [[DVec3; 3]; 2])> = (s.tris.iter().filter(whose))
            .map(|t| {
                let v = t.v.map(|i| i as usize);
                let back = |i: usize| axes(from + turn.transpose() * (s.x[i] - to));
                (t.part, [v.map(|i| axes(home(i))), v.map(back)])
            })
            .collect();
        let places = tris.iter().flat_map(|t| t.1[0]);
        let edge = places.clone().fold(f64::MIN, |e, p| e.max(p.z));
        let (low, top) = places.fold((f64::MAX, f64::MIN), |(l, h), p| (l.min(p.x), h.max(p.x)));
        let steps = (0..=((top - low) / STEP) as usize).map(|k| low + k as f64 * STEP);
        // The skin: what was outermost at some place. A dent is how far in that went, not what is
        // seen between two panels that parted.
        let was: Vec<(f64, f64, u16)> = steps
            .filter_map(|x| {
                let hits = (tris.iter()).filter_map(|t| Some((through(&t.1[0], x, high)?, t.0)));
                let (at, part) = hits.max_by(|a, b| a.0.total_cmp(&b.0))?;
                (at > edge - SIDE).then_some((x, at, part))
            })
            .collect();
        let skin: Vec<_> = (tris.iter())
            .filter(|t| was.iter().any(|w| w.2 == t.0))
            .collect();
        let line: Vec<(f64, f64)> = (was.iter())
            .filter_map(|&(x, was, _)| {
                let hits = skin.iter().filter_map(|t| through(&t.1[1], x, high));
                let now = hits.fold(f64::NEG_INFINITY, f64::max);
                // Through a hole one sees the other side.
                (now > mean).then_some((x, was - now))
            })
            .collect();
        // Nor is one place alone a dent: that is a gap between two panels.
        let mid = |w: &[(f64, f64)]| {
            let [a, b, c] = [w[0].1, w[1].1, w[2].1];
            (w[1].0, a.max(b).min(a.min(b).max(c)))
        };
        line.windows(3).map(mid).collect()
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

/// How far out a line at a place along and a height goes through a triangle.
fn through(t: &[DVec3; 3], x: f64, y: f64) -> Option<f64> {
    let [a, b, c] = *t;
    let (u, v, w) = (b - a, c - a, DVec3::new(x, y, 0.0) - a);
    let whole = u.x * v.y - u.y * v.x;
    let (p, q) = (w.x * v.y - w.y * v.x, u.x * w.y - u.y * w.x);
    let (p, q) = (p / whole, q / whole);
    (p >= 0.0 && q >= 0.0 && p + q <= 1.0).then_some(a.z + p * u.z + q * v.z)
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
/// (m/s²), for the step to come; twice that if it ran into the back of one, and so on, so that
/// all come apart. A tow truck cannot tell whether what it pulls is crushed; two
/// cars that only touch must part.
pub fn tow(s: &mut Sim, wrecks: &[Wreck], by: f64, dt: f64) {
    let before = s.kinetic();
    for w in wrecks {
        let more = w.back * (by * dt * (1 + w.ahead) as f64);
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
    /// Where all points were, then all bodies: by themselves, for a tear makes new points.
    was: [Vec<DVec3>; 2],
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
    /// Where everything with weight is: points, and bodies.
    fn places(s: &Sim) -> [Vec<DVec3>; 2] {
        let bodies = s.frames.parts.iter().map(|p| {
            let f = &s.frames.all[p.frame as usize];
            f.x + f.stands * (p.firm.at - f.home)
        });
        [s.x.clone(), bodies.collect()]
    }
    /// The share of the cars' wrecks that moved since the last look at more than
    /// [`Rest::STILL`]. Nothing before it is time to look again.
    pub fn moving(&mut self, s: &Sim, m: &Model, cars: &[Car]) -> Option<f64> {
        let took = s.time - self.since;
        if took < Self::EVERY {
            return None;
        }
        let now = Self::places(s);
        // What was not there before has just been torn off, and does not lie still.
        let far = |k: usize, i: usize| {
            let was = self.was[k].get(i);
            was.is_none_or(|was| now[k][i].distance(*was) > Self::STILL * took)
        };
        let (mut all, mut moved) = (0.0, 0.0);
        for w in cars.iter().map(|c| Wreck::of(s, m, c)) {
            let loose = w.points.iter().map(|&i| i as usize);
            let loose = loose.filter(|&i| s.inv[i] > 0.0).map(|i| (0, i, s.mass[i]));
            let bodies = w.bodies.iter().map(|&b| {
                let kg = s.frames.parts[b as usize].firm.kg;
                (1, b as usize, kg)
            });
            for (k, i, kg) in loose.chain(bodies) {
                all += kg;
                moved += if far(k, i) { kg } else { 0.0 };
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
            ahead: 0,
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

    /// What a tear adds to the points is not taken for a body that moved: a block lies still while
    /// a strip beside it is torn in two.
    #[test]
    fn a_tear_does_not_wake_what_lies_still() {
        let mut m = Model::default();
        let part = m.part("strip");
        let steel = m.material(engine_crash::Material::mild());
        let grid: Vec<u32> = (0..=1)
            .flat_map(|j| (0..=8).map(move |i| [0.02 * i as f64, 1.0 + 0.02 * j as f64, 0.0]))
            .map(|p| m.point(p))
            .collect();
        m.grid(&grid, 8, 1, false, 1e-3, steel, part);
        for (i, v) in [(0, -25.0), (9, -25.0), (8, 25.0), (17, 25.0)] {
            m.lumps.push((grid[i], 5.0));
            m.velocity[grid[i] as usize] = [v, 0.0, 0.0];
        }
        m.block([0.0; 3], [0.1; 3], 100.0, 1e-3, part);
        let car = Car {
            points: 0..m.points.len(),
            bodies: 0..1,
            back: DVec3::NEG_Z,
            ahead: 0,
        };
        let mut s = Sim::new(&m);
        let (mut rest, mut looks) = (Rest::new(&s), Vec::new());
        while s.time < 0.25 {
            s.step(2e-6);
            looks.extend(rest.moving(&s, &m, std::slice::from_ref(&car)));
        }
        assert!(!s.tears.all.is_empty(), "nothing tore");
        assert_eq!(looks, [0.0, 0.0]);
    }

    /// Two panels side by side are pushed in 0.1 m and part 0.24 m, and one sees a block far behind
    /// them. The dent is 0.1 m, all along.
    #[test]
    fn a_gap_between_two_panels_is_no_dent() {
        let mut m = Model::default();
        let mut add = |name: &str, x: f64, z: f64, size: [f64; 3]| {
            let part = m.part(name);
            m.block([x, 0.0, z], size, 10.0, 1e-3, part);
        };
        add("far side", -0.9, 0.0, [0.1, 1.0, 2.0]);
        add("engine", 0.4, 0.0, [0.1, 1.0, 2.0]);
        add("door", 0.9, 0.5, [0.1, 1.0, 1.0]);
        add("fender", 0.9, -0.5, [0.1, 1.0, 1.0]);
        let mut s = Sim::new(&m);
        // The last two blocks, eight corners each.
        for (part, out) in [(2, 1.0), (3, -1.0)] {
            (s.x[8 * part..][..8].iter_mut()).for_each(|p| *p += DVec3::new(-0.1, 0.0, 0.12 * out));
        }
        let w = Wreck {
            points: (0..m.points.len() as u32).collect(),
            bodies: (0..4).collect(),
            kg: 40.0,
            lost: 0.0,
            back: DVec3::NEG_Z,
            ahead: 0,
        };
        let line = w.dents(&s, &m, DVec3::X, 0.1);
        assert!(line.len() > 20, "{line:?}");
        let off = line.iter().map(|p| (p.1 - 0.1).abs()).fold(0.0, f64::max);
        assert!(off < 1e-9, "{line:?}");
    }
}
