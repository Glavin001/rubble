//! Wheels, which a panel lies against and never in.
//!
//! The car's nodes stand far apart, and the solver lets some of them into a wheel, so what hangs on them would be
//! drawn through its tyre and between its spokes. Real metal that a wheel is driven into is crushed against
//! it or slides off its side. A panel finds out for itself which: each of its points stops where it meets the wheel, and
//! its metal holds them together (`lay.rs`). What is drawn without being a sheet of metal, as the
//! sills and pillars behind the panels, goes aside as a whole ([`Clear`]).

use crate::build::name;
use glam::{Quat, Vec3};
use serde::{Deserialize, Serialize};
use std::collections::BTreeSet;

/// What a wheel holds off takes along what is round it, so much less for each metre from there: a sheet that is lifted
/// somewhere comes down again at 45°. A choice.
const DOWN: f32 = 1.0;

/// What stands within this of a wheel is packed as it comes closer (m), a choice: about as much as is behind a tyre
/// before the pillar. What was closer when built is packed from there on.
const PACKS: f32 = 0.1;
/// And the least that it is packed from (m).
const LEAST: f32 = 2e-3;
/// A part goes another way round a wheel than before once the one before takes it so far (m), and the other
/// is so much less far (as the sum of squares).
const LONG: f32 = 0.25;
const RATHER: f32 = 0.5;
/// How far apart the places on a triangle are that are looked at (m).
const FINE: f32 = 0.03;
/// How deep one may be in it and count as touching it (m).
const TOUCH: f32 = 1e-3;

/// A wheel: a cylinder about its axle.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct Wheel {
    pub middle: Vec3,
    /// Of length 1.
    pub axle: Vec3,
    /// How far it goes from its middle to either side (m).
    pub half: f32,
    pub radius: f32,
}

impl Wheel {
    /// How far a place is from the middle along the axle, and which way and how far from the axle.
    fn place(&self, p: Vec3) -> (f32, Vec3, f32) {
        let d = p - self.middle;
        let along = d.dot(self.axle);
        let out = d - self.axle * along;
        (along, out, out.length())
    }

    /// How far a place is outside (less than nothing if it is in it), and the way out by the nearest side.
    pub fn off(&self, p: Vec3) -> (f32, Vec3) {
        let (along, out, far) = self.place(p);
        let round = out / far.max(1e-9);
        let side = self.axle * if along < 0.0 { -1.0 } else { 1.0 };
        let (a, b) = (along.abs() - self.half, far - self.radius);
        if a > 0.0 && b > 0.0 {
            let way = side * a + round * b;
            let l = way.length();
            (l, way / l)
        } else if a > b {
            (a, side)
        } else {
            (b, round)
        }
    }

    /// Where a point stops that goes from `a`, outside, to `b`: it slides along the side that it meets.
    pub(crate) fn stops(&self, a: Vec3, b: Vec3) -> Vec3 {
        let Some(from) = self.cuts(a, b - a).filter(|c| c[0] < 1.0 && c[1] > 1e-3) else {
            return b;
        };
        let at = a + (b - a) * from[0].max(0.0);
        let (far, up) = self.off(at);
        b + up * (up.dot(at - b) - far.min(0.0)).max(0.0)
    }

    /// Whether it stands between two places.
    pub(crate) fn bars(&self, a: Vec3, b: Vec3) -> bool {
        self.cuts(a, b - a)
            .is_some_and(|c| c[0] < 1.0 && c[1] > 1e-3)
    }

    /// Where a place is as it sees it.
    pub(crate) fn sees(&self, p: Vec3) -> Vec3 {
        Quat::from_rotation_arc(self.axle, Vec3::X) * (p - self.middle)
    }

    /// Which part of the line from `p` along `way` is in it, by how far along that it is.
    fn cuts(&self, p: Vec3, way: Vec3) -> Option<[f32; 2]> {
        let (along, out, _) = self.place(p);
        let on = way.dot(self.axle);
        let flat = way - self.axle * on;
        let (mut from, mut to) = (f32::MIN, f32::MAX);
        if on.abs() > 1e-9 {
            let ends = [-self.half, self.half].map(|h| (h - along) / on);
            (from, to) = (ends[0].min(ends[1]), ends[0].max(ends[1]));
        } else if along.abs() >= self.half {
            return None;
        }
        let (a, b) = (flat.length_squared(), flat.dot(out));
        let c = out.length_squared() - self.radius * self.radius;
        if a > 1e-12 {
            let root = b * b - a * c;
            if root <= 0.0 {
                return None;
            }
            let root = root.sqrt();
            (from, to) = (from.max((-b - root) / a), to.min((-b + root) / a));
        } else if c >= 0.0 {
            return None;
        }
        (to > from).then_some([from, to])
    }

    /// Where a point that goes with it is once it is at `now`. Its turning about its axle carries nothing along.
    pub(crate) fn carry(&self, now: &Wheel, p: Vec3) -> Vec3 {
        now.middle + Quat::from_rotation_arc(self.axle, now.axle) * (p - self.middle)
    }

    pub(crate) fn between(&self, to: &Wheel, u: f32) -> Wheel {
        Wheel {
            middle: self.middle.lerp(to.middle, u),
            axle: self.axle.lerp(to.axle, u).normalize_or(to.axle),
            ..*to
        }
    }
}

/// The way that a part goes round a wheel: off its tread, or off either side.
#[derive(Clone, Copy, Debug, PartialEq)]
enum Way {
    Tread,
    Side(f32),
}

impl Way {
    const ALL: [Way; 3] = [Way::Tread, Way::Side(-1.0), Way::Side(1.0)];

    /// How far a place is from having gone out that way, if it is in the wheel or beside where it goes out, and the direction.
    /// `mid` is the way from the axle to the part: it goes out of the tread there, the deeper it is the more, so that
    /// what comes as far as the axle is not strewn all round.
    fn off(self, w: &Wheel, mid: Vec3, p: Vec3) -> (Option<f32>, Vec3) {
        let (along, out, far) = w.place(p);
        match self {
            Way::Tread => {
                let deep = (w.radius - far).max(0.0);
                let way = (out + mid * deep).normalize_or(mid);
                let b = out.dot(way);
                let by = if deep > 0.0 {
                    b - (b * b + w.radius * w.radius - far * far).max(0.0).sqrt()
                } else {
                    far - w.radius
                };
                ((along.abs() < w.half).then_some(by), way)
            }
            Way::Side(side) => {
                let by = along * side - w.half;
                let by = (far < w.radius && by > -2.0 * w.half).then_some(by);
                (by, w.axle * side)
            }
        }
    }
}

/// One part of what is drawn.
#[derive(Clone, Debug)]
struct Part {
    points: Vec<u32>,
    /// Its triangles and their sides, by those, and how long the sides are as built.
    t: Vec<[u32; 3]>,
    sides: Vec<([u32; 2], f32)>,
    /// For each wheel, how far from it each point is packed, and the way that the part goes round it.
    room: Vec<Vec<f32>>,
    way: Vec<Option<Way>>,
}

/// The parts of the cars that are drawn as their nodes have them, kept out of the wheels.
#[derive(Clone, Debug, Default)]
pub struct Clear {
    parts: Vec<Part>,
}

impl Part {
    fn new(t: &[[u32; 3]]) -> Part {
        let mut points: Vec<u32> = t.iter().flatten().copied().collect();
        points.sort_unstable();
        points.dedup();
        let own = |i: u32| points.binary_search(&i).unwrap() as u32;
        let t: Vec<[u32; 3]> = t.iter().map(|t| t.map(own)).collect();
        let sides = t
            .iter()
            .flat_map(|t| [0, 1, 2].map(|k| name(t[k], t[(k + 1) % 3])));
        let sides: BTreeSet<[u32; 2]> = sides.collect();
        Part {
            points,
            t,
            sides: sides.into_iter().map(|s| (s, 0.0)).collect(),
            room: Vec::new(),
            way: Vec::new(),
        }
    }

    /// Learns how far its points `x` are from the wheels as built.
    fn learn(&mut self, x: &[Vec3], wheels: &[Wheel]) {
        let room = |w: &Wheel| x.iter().map(|&p| w.off(p).0.clamp(LEAST, PACKS)).collect();
        self.room = wheels.iter().map(room).collect();
        self.way = vec![None; wheels.len()];
        for ([a, b], long) in &mut self.sides {
            *long = x[*a as usize].distance(x[*b as usize]);
        }
    }

    /// Puts its points, which are at `x`, out of the wheel `w`, which is the one of the number `k`.
    fn put(&mut self, x: &mut [Vec3], k: usize, w: &Wheel) {
        let reach = |p: &Vec3| w.off(*p).0;
        if x.iter().map(reach).fold(f32::MAX, f32::min) > PACKS {
            self.way[k] = None;
            return;
        }
        let near = x.iter().map(|&p| w.place(p));
        let near = near.filter(|(along, _, far)| along.abs() < w.half && *far < w.radius + PACKS);
        let mid = near.map(|(_, out, _)| out).sum::<Vec3>();
        let mid = mid.normalize_or(w.axle.any_orthonormal_vector());
        let cost = |by: &Vec<Vec3>| by.iter().map(|by| by.length_squared()).sum::<f32>();
        let best = || {
            let all = Way::ALL.map(|way| (way, self.goes(x, k, w, mid, way)));
            all.into_iter()
                .min_by(|a, b| cost(&a.1).total_cmp(&cost(&b.1)))
                .unwrap()
        };
        let (way, by) = match self.way[k] {
            // It stays on the side that it came to first, unless that takes it far.
            Some(way) => {
                let by = self.goes(x, k, w, mid, way);
                if by.iter().all(|by| by.length() < LONG) {
                    (way, by)
                } else {
                    let best = best();
                    if cost(&best.1) < RATHER * cost(&by) {
                        best
                    } else {
                        (way, by)
                    }
                }
            }
            None => {
                let mut all = self
                    .t
                    .iter()
                    .flat_map(|t| places(t.map(|i| x[i as usize]), w));
                if !all.any(|p| w.off(p).0 < 0.0) {
                    return;
                }
                best()
            }
        };
        self.way[k] = Some(way);
        x.iter_mut().zip(&by).for_each(|(x, by)| *x += *by);
    }

    /// How far each of its points, which are at `x`, goes to be out of the wheel `w`, the one of the number `k`, that way.
    fn goes(&self, x: &[Vec3], k: usize, w: &Wheel, mid: Vec3, way: Way) -> Vec<Vec3> {
        let place: Vec<(Option<f32>, Vec3)> = x.iter().map(|&p| way.off(w, mid, p)).collect();
        let room = &self.room[k];
        let packed = |(&(off, _), room): (&(Option<f32>, Vec3), &f32)| {
            let off = off.filter(|off| off < room);
            off.map_or(0.0, |off| room * ((off - room) / room).exp() - off)
        };
        let by = place.iter().zip(room).map(packed);
        let mut by: Vec<Vec3> = by.zip(&place).map(|(by, (_, up))| *up * by).collect();
        // A triangle whose corners are out of it can still go through it.
        for _ in 0..8 {
            // What is round it goes along.
            self.along(&mut by);
            let mut more = false;
            for t in &self.t {
                let own = t.map(|i| i as usize);
                let to = w.lifts(own.map(|i| x[i] + by[i]), |p| {
                    let (off, up) = way.off(w, mid, p);
                    (off.unwrap_or(0.0), up)
                });
                if let Some(to) = to {
                    (0..3).for_each(|k| by[own[k]] = to[k] - x[own[k]]);
                    more = true;
                }
            }
            if !more {
                break;
            }
        }
        by
    }

    /// What is moved by `by` takes along what is round it, as [`spread`] has it.
    fn along(&self, by: &mut [Vec3]) {
        for _ in 0..40 {
            let mut more = false;
            for &([a, b], long) in &self.sides {
                for [a, b] in [[a, b], [b, a]].map(|s| s.map(|i| i as usize)) {
                    let (most, had) = (by[a].length(), by[b].length());
                    let least = most - DOWN * long;
                    if had < least - 1e-4 {
                        (by[b], more) = (by[a] * (least / most), true);
                    }
                }
            }
            if !more {
                break;
            }
        }
    }
}

/// Places all over a triangle that may be in a wheel.
fn places(c: [Vec3; 3], w: &Wheel) -> impl Iterator<Item = Vec3> {
    shares(c, w).map(move |by| c[0] * by[0] + c[1] * by[1] + c[2] * by[2])
}

/// How near each of those is to each corner: they add up to 1.
fn shares(c: [Vec3; 3], w: &Wheel) -> impl Iterator<Item = [f32; 3]> {
    let (lo, hi) = (c[0].min(c[1]).min(c[2]), c[0].max(c[1]).max(c[2]));
    let reach = w.half.hypot(w.radius);
    let near = (w.middle - reach).cmplt(hi).all() && (w.middle + reach).cmpgt(lo).all();
    let long = (0..3)
        .map(|k| c[k].distance(c[(k + 1) % 3]))
        .fold(0.0, f32::max);
    // Its corners and sides are among them.
    let n = if near {
        (long / FINE).ceil().clamp(2.0, 40.0) as u32
    } else {
        0
    };
    let all = (0..=n).flat_map(move |a| (0..=n - a).map(move |b| (a, b)));
    all.filter(move |_| near).map(move |(a, b)| {
        let [u, v] = [a, b].map(|k| k as f32 / n as f32);
        [1.0 - u - v, u, v]
    })
}

impl Wheel {
    /// Where the corners of a triangle go that is in it, as far as each has a part in the deepest place. How far off a
    /// place is, less than nothing if it is in it, and which way out, `off` tells.
    pub(crate) fn lifts(
        &self,
        c: [Vec3; 3],
        off: impl Fn(Vec3) -> (f32, Vec3),
    ) -> Option<[Vec3; 3]> {
        let one = |by: [f32; 3]| (off(c[0] * by[0] + c[1] * by[1] + c[2] * by[2]), by);
        let least = shares(c, self)
            .map(one)
            .min_by(|a, b| a.0 .0.total_cmp(&b.0 .0));
        let ((deep, up), by) = least.filter(|((deep, _), _)| *deep < -TOUCH)?;
        let all: f32 = by.iter().map(|b| b * b).sum();
        Some([0, 1, 2].map(|k| c[k] - up * (deep * by[k] / all)))
    }

    /// Where a stiff piece goes that is in it: out as it is, by the nearest side.
    pub fn moves(&self, mut c: [Vec3; 3]) -> [Vec3; 3] {
        for _ in 0..4 {
            let off = |p: Vec3| self.off(p);
            let Some((deep, up)) = places(c, self).map(off).min_by(|a, b| a.0.total_cmp(&b.0))
            else {
                break;
            };
            if deep >= -TOUCH {
                break;
            }
            c = c.map(|p| p - up * deep);
        }
        c
    }
}

/// What is moved so far, by point, takes along what is round it, by `DOWN` less for each metre along the sides.
pub(crate) fn spread(by: &mut [f32], sides: impl Iterator<Item = ([u32; 2], f32)> + Clone) {
    for _ in 0..40 {
        let mut more = false;
        for (side, long) in sides.clone() {
            let [a, b] = side.map(|i| i as usize);
            let least = by[a].max(by[b]) - DOWN * long;
            for i in [a, b] {
                if by[i] < least - 1e-4 {
                    (by[i], more) = (least, true);
                }
            }
        }
        if !more {
            break;
        }
    }
}

impl Clear {
    /// Of the triangles of each part. What belongs to a wheel is not to be among them.
    pub fn new<'a>(parts: impl Iterator<Item = &'a [[u32; 3]]>) -> Clear {
        Clear {
            parts: parts.map(Part::new).collect(),
        }
    }

    /// The points would be at `x` now, and the wheels are at `wheels`: puts those elsewhere that would be in one, or that
    /// something packed against it leaves no room for. The first time it only learns how far each is from them.
    pub fn put(&mut self, x: &mut [Vec3], wheels: &[Wheel]) {
        for part in &mut self.parts {
            let mut own: Vec<Vec3> = part.points.iter().map(|&i| x[i as usize]).collect();
            if part.way.len() != wheels.len() {
                part.learn(&own, wheels);
                continue;
            }
            for (k, w) in wheels.iter().enumerate() {
                part.put(&mut own, k, w);
            }
            let own = part.points.iter().zip(own);
            own.for_each(|(&i, p)| x[i as usize] = p);
        }
    }
}
