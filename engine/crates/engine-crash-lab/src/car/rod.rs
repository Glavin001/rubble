//! A member of the Kit, a section along a path, cut into straight lengths between stations.
//!
//! One with a closed section is also cut in two along it, into the half that faces out of the car
//! and the half that faces in, as real ones are pressed: struck from outside it can be squashed.

use engine_crash::model::{Section, Wall};
use engine_vehiclegen::kit::asm::Swept;
use glam::{DVec2, DVec3};

/// Walls a section is brought down to.
const WALLS: usize = 6;
/// How far off its outline a wall may lie before corners are given up for being too many (m).
const OFF: f64 = 0.004;

/// Only a member this deep is cut in two: pressed flat, a thinner one gives way by no more than
/// the gaps between a car's panels.
const WIDE: f64 = 0.04;
/// An open one's web may bow this far.
const BOW: f64 = 0.01;
/// And no further under the car's outside than this: about where doors have it, and what carries
/// the radiators behind a bumper.
const DEEP: f64 = 0.3;

/// A stretch of one build: up to where, its gauge and in how many sheets.
#[derive(Clone, Copy, Debug)]
pub struct Run {
    pub to: f64,
    pub gauge: f64,
    pub sheets: f64,
}

struct Station {
    s: f64,
    at: DVec3,
    u: DVec3,
    /// Its outline's points about `at`.
    ring: Vec<DVec3>,
}

pub struct Rod {
    stations: Vec<Station>,
    runs: Vec<Run>,
    closed: bool,
    /// The outline's points that are corners all along.
    corners: Vec<usize>,
    /// Of each corner, whether it is the outer half's; none if it stays whole.
    outer: Option<Vec<bool>>,
    /// Where it is held as one with what it meets.
    pub knots: Vec<f64>,
    /// Where it is bent so sharply that it needs a knot, whatever else is near.
    pub bends: Vec<f64>,
}

/// What stands between two knots.
pub struct Length {
    pub ends: [DVec3; 2],
    pub side: DVec3,
    /// Its section, or its outer and its inner half.
    pub sections: Vec<Section>,
}

/// The way across a web, given where each corner is.
type Web<'a> = dyn Fn(&dyn Fn(usize) -> DVec3) -> DVec3 + 'a;

/// A wall between the halves, at a knot: from the outer to the inner one.
pub struct Between {
    pub at: [DVec3; 2],
    pub along: DVec3,
    /// How much of the member it stands for (m), its gauge and in how many sheets.
    pub length: f64,
    pub thick: f64,
    pub sheets: f64,
}

impl Rod {
    pub fn new(s: &Swept, run: Run) -> Rod {
        let mut r = Rod {
            stations: Vec::new(),
            runs: Vec::new(),
            closed: s.closed,
            corners: Vec::new(),
            outer: None,
            knots: Vec::new(),
            bends: Vec::new(),
        };
        r.add(s, run);
        r
    }
    /// Lengthens it by a run that starts where it ends, if it does.
    pub fn go_on(&mut self, s: &Swept, run: Run) -> bool {
        let last = self.stations.last().expect("a rod has stations").at;
        let on = s.closed == self.closed && s.stations[0].at.distance(last) < 0.01;
        if on {
            self.add(s, run);
        }
        on
    }
    fn add(&mut self, s: &Swept, run: Run) {
        for st in &s.stations {
            let from = self.stations.last();
            let s = from.map_or(0.0, |l| l.s + l.at.distance(st.at));
            // A run's first station is the last one's again.
            if from.is_some_and(|l| s - l.s < 1e-6) {
                continue;
            }
            let ring = st.ring.iter().map(|p| st.u * p[0] + st.v * p[1]);
            self.stations.push(Station {
                s,
                at: st.at,
                u: st.u,
                ring: ring.collect(),
            });
        }
        self.runs.push(Run {
            to: self.long(),
            ..run
        });
        self.corners = self.find_corners();
    }
    pub fn long(&self) -> f64 {
        self.stations.last().map_or(0.0, |s| s.s)
    }

    /// The path, its section's axis and its outline at `s`.
    fn at(&self, s: f64) -> (DVec3, DVec3, Vec<DVec3>) {
        let n = self.stations.len();
        let k = self.stations.partition_point(|t| t.s < s).clamp(1, n - 1);
        let (a, b) = (&self.stations[k - 1], &self.stations[k]);
        let f = ((s - a.s) / (b.s - a.s)).clamp(0.0, 1.0);
        let ring = a.ring.iter().zip(&b.ring).map(|(p, q)| p.lerp(*q, f));
        (a.at.lerp(b.at, f), a.u.lerp(b.u, f), ring.collect())
    }
    pub fn point(&self, s: f64) -> DVec3 {
        self.at(s).0
    }
    /// How far a place is from its middle line (m), and where along it that is nearest.
    fn beside(&self, p: DVec3) -> (f64, f64) {
        let on = self.stations.windows(2).map(|w| {
            let u = w[1].at - w[0].at;
            let f = ((p - w[0].at).dot(u) / u.length_squared()).clamp(0.0, 1.0);
            (
                (w[0].at + u * f).distance(p),
                w[0].s + f * (w[1].s - w[0].s),
            )
        });
        let near = on.min_by(|a, b| a.0.total_cmp(&b.0));
        near.unwrap_or((f64::MAX, 0.0))
    }
    /// How far along it the place nearest `p` is.
    pub fn nearest(&self, p: DVec3) -> f64 {
        self.beside(p).1
    }
    pub fn off(&self, p: DVec3) -> f64 {
        self.beside(p).0
    }
    pub fn knot(&self, p: DVec3) -> usize {
        let s = self.nearest(p);
        let far = |k: &usize| (self.knots[*k] - s).abs();
        (0..self.knots.len())
            .min_by(|a, b| far(a).total_cmp(&far(b)))
            .expect("a rod has knots")
    }

    fn along(&self, s: f64) -> DVec3 {
        (self.point(s + 0.01) - self.point(s - 0.01)).normalize_or_zero()
    }
    /// Whether a place is inside its section, further from its ends than it is wide.
    fn has_inside(&self, p: DVec3) -> bool {
        let s = self.nearest(p);
        let along = self.along(s);
        let (at, u, ring) = self.at(s);
        let y = u.reject_from_normalized(along).normalize_or_zero();
        let z = along.cross(y);
        let flat = |q: DVec3| DVec2::new(q.dot(y), q.dot(z));
        let wide = 2.0 * ring.iter().map(|q| q.length()).sum::<f64>() / ring.len() as f64;
        if !self.closed || s < wide || s > self.long() - wide {
            return false;
        }
        let (p, ring): (DVec2, Vec<DVec2>) = (flat(p - at), ring.into_iter().map(flat).collect());
        // A ray from a place inside leaves through one wall more than it comes in by.
        let next = |i: usize| ring[(i + 1) % ring.len()];
        let through = (0..ring.len()).filter(|&i| {
            let (a, b) = (ring[i], next(i));
            (a.y > p.y) != (b.y > p.y) && p.x < a.x + (p.y - a.y) / (b.y - a.y) * (b.x - a.x)
        });
        through.count() % 2 == 1
    }
    /// Ends it where it goes into another's side, as it is welded there: the Kit runs some on to
    /// the far wall, which would prop the other open. Where the two run on side by side, one in
    /// the other, both stay.
    pub fn end_at(&mut self, other: &Rod) {
        const STEP: f64 = 2e-3;
        let long = self.long();
        let inside = |from: f64, way: f64| {
            let on = other.along(other.nearest(self.point(from)));
            if self.along(from).dot(on).abs() > 0.5f64.sqrt() {
                return 0.0;
            }
            let at = |k: usize| from + way * STEP * k as f64;
            let most = (0.5 * long / STEP) as usize;
            let out = (0..most).find(|&k| !other.has_inside(self.point(at(k))));
            out.map_or(0.0, |k| STEP * k as f64)
        };
        let (a, b) = (inside(0.0, 1.0), long - inside(long, -1.0));
        if a == 0.0 && b == long {
            return;
        }
        let cut = |s: f64| {
            let (at, u, ring) = self.at(s);
            Station { s, at, u, ring }
        };
        let (first, last) = (cut(a), cut(b));
        self.stations.retain(|t| t.s > a + STEP && t.s < b - STEP);
        self.stations.insert(0, first);
        self.stations.push(last);
        self.stations.iter_mut().for_each(|t| t.s -= a);
        self.runs.iter_mut().for_each(|r| r.to = r.to.min(b) - a);
        self.runs.retain(|r| r.to > 0.0);
    }

    /// Chooses the knots: its ends, then the places asked for, the heaviest first and none too
    /// near another, then evenly between.
    pub fn tie_knots(&mut self, mut asked: Vec<(f64, f64)>, cell: f64) {
        let long = self.long();
        let mut knots = vec![0.0, long];
        // Where its build changes, if nothing else is there.
        asked.extend(self.runs.iter().map(|r| (r.to, 0.5)));
        asked.extend(self.bends.iter().map(|&s| (s, f64::MAX)));
        asked.sort_by(|a, b| b.1.total_cmp(&a.1).then(a.0.total_cmp(&b.0)));
        for (s, _) in asked {
            if knots.iter().all(|k: &f64| (k - s).abs() > 0.6 * cell) {
                knots.push(s);
            }
        }
        knots.sort_by(f64::total_cmp);
        let mut all = vec![0.0];
        for w in knots.windows(2) {
            let n = ((w[1] - w[0]) / cell).round().max(1.0) as usize;
            all.extend((1..=n).map(|i| w[0] + (w[1] - w[0]) * i as f64 / n as f64));
        }
        self.knots = all;
    }

    /// Its outline over a stretch, about the line `a`-`b`, in that line's y and z: the median of
    /// what is there, so that one odd station does not show.
    fn outline(&self, from: f64, to: f64, a: DVec3, y: DVec3, z: DVec3) -> Vec<DVec2> {
        const N: usize = 9;
        let along = y.cross(z);
        let rings: Vec<Vec<DVec2>> = (0..N)
            .map(|i| {
                let (at, _, ring) = self.at(from + (to - from) * (i as f64 + 0.5) / N as f64);
                let off = (at - a).reject_from_normalized(along);
                let on = |p: &DVec3| DVec2::new((off + *p).dot(y), (off + *p).dot(z));
                ring.iter().map(on).collect()
            })
            .collect();
        let median = |k: usize, c: usize| {
            let mut v: Vec<f64> = rings.iter().map(|r| r[k][c]).collect();
            v.sort_by(f64::total_cmp);
            v[N / 2]
        };
        (0..rings[0].len())
            .map(|k| DVec2::new(median(k, 0), median(k, 1)))
            .collect()
    }
    fn axes(&self, a: f64, b: f64) -> (DVec3, DVec3, DVec3) {
        let along = (self.point(b) - self.point(a)).normalize();
        let u = self.at(0.5 * (a + b)).1;
        let y = u.reject_from_normalized(along).normalize();
        (self.point(a), y, along.cross(y))
    }

    /// Which of its outline's points stay when it is brought down to a few flat walls
    /// (Douglas and Peucker's way), looked at all along it at once.
    fn find_corners(&self) -> Vec<usize> {
        let n = self.stations[0].ring.len();
        let far = |i: usize, a: usize, b: usize| self.far([i, a, b]);
        let mut off = OFF;
        loop {
            let mut keep = if self.closed {
                let wide = |a: usize, b: usize| {
                    let one = |s: &Station| s.ring[a].distance(s.ring[b]);
                    self.stations.iter().map(one).sum::<f64>()
                };
                let all = (0..n).flat_map(|a| (0..a).map(move |b| (b, a)));
                let (a, b) = all
                    .max_by(|p, q| wide(p.0, p.1).total_cmp(&wide(q.0, q.1)))
                    .unwrap();
                vec![a, b, a + n]
            } else {
                vec![0, n - 1]
            };
            let mut k = 0;
            while k + 1 < keep.len() {
                let (a, b) = (keep[k], keep[k + 1]);
                let worst = (a + 1..b).max_by(|&i, &j| far(i, a, b).total_cmp(&far(j, a, b)));
                match worst.filter(|&i| far(i, a, b) > off) {
                    Some(i) => keep.insert(k + 1, i),
                    None => k += 1,
                }
            }
            if keep.len() - 1 <= WALLS {
                if self.closed {
                    keep.pop();
                }
                return keep.iter().map(|i| i % n).collect();
            }
            off *= 1.2;
        }
    }

    /// Cuts it into an outer and an inner half, if it is wide enough for that to matter and just
    /// under the surface of the car, which fills `room`, on any side of it: there it is struck
    /// across, for what cars hit stands on the ground as they do. What lies deeper takes its load end on, and the step carries that and its bending better in one piece.
    /// A half has a wall of its own at least.
    pub fn halve(&mut self, room: [DVec3; 2]) {
        let n = self.corners.len();
        if n < 4 {
            return;
        }
        let at = |i: usize| self.stations[i.min(self.stations.len() - 1)].at;
        let out = |i: usize| {
            let along = (at(i + 1) - at(i.saturating_sub(1))).normalize();
            let way = (at(i) - 0.5 * (room[0] + room[1])) * DVec3::new(1.0, 0.0, 1.0);
            way.reject_from_normalized(along).normalize_or_zero()
        };
        // How far it is to the car's outside that way.
        let deep = |i: usize| {
            let (p, way) = (at(i), out(i));
            let to = |c: usize| (room[(way[c] > 0.0) as usize][c] - p[c]) / way[c];
            (0..3).map(to).fold(f64::MAX, f64::min)
        };
        let all = self.stations.len();
        if (0..all).map(deep).sum::<f64>() / all as f64 > DEEP {
            return;
        }
        // How well a web divides it, as the mean over its stations: the share of its depth that it
        // is, and how squarely that is outwards. Then how deep it is that way, and whether the
        // half after it is the outer one.
        let apart = |web: &Web| {
            let one = |(i, s): (usize, &Station)| {
                let web = web(&|k| s.ring[self.corners[k % n]]);
                let (long, across) = (web.length().max(1e-6), web.normalize_or_zero());
                let on = self.corners.iter().map(|&c| s.ring[c].dot(across));
                let (lo, hi) = on.fold((f64::MAX, f64::MIN), |r, d| (r.0.min(d), r.1.max(d)));
                let out = across.dot(out(i));
                [
                    out * out * long / (hi - lo).max(1e-6),
                    out.abs() * long,
                    out,
                ]
            };
            let all: Vec<[f64; 3]> = self.stations.iter().enumerate().map(one).collect();
            [0, 1, 2].map(|k| all.iter().map(|w| w[k]).sum::<f64>() / all.len() as f64)
        };
        // Two walls of a closed one, by the corners they start at, or one from corner to corner of
        // an open one, which may bow a little between: it is to fold.
        let all = (0..n).flat_map(|a| (a + 1..n).map(move |b| (a, b)));
        let each = all.filter_map(|(a, b)| {
            if self.closed {
                let both = |p: &dyn Fn(usize) -> DVec3| 0.5 * (p(a + 1) - p(a) - p(b + 1) + p(b));
                (b - a >= 2 && a + n - b >= 2).then(|| (apart(&both), a, b))
            } else {
                let flat = (a + 1..b).all(|k| self.far([k, a, b].map(|k| self.corners[k])) < BOW);
                (a >= 1 && b + 2 <= n && flat).then(|| (apart(&|p| p(b) - p(a)), a, b))
            }
        });
        let best = each.max_by(|p, q| p.0[0].total_cmp(&q.0[0]));
        let Some(([.., beyond], a, b)) = best.filter(|b| b.0[1] > WIDE) else {
            return;
        };
        let after = |k: usize| if self.closed { k > a && k <= b } else { k >= b };
        let keep = |k: &usize| self.closed || *k <= a || *k >= b;
        let kept: Vec<usize> = (0..n).filter(keep).collect();
        self.outer = Some(kept.iter().map(|&k| after(k) == (beyond > 0.0)).collect());
        self.corners = kept.iter().map(|&k| self.corners[k]).collect();
    }
    /// How far point `i` of its outline is from the line between `a` and `b`: the mean over its
    /// stations, so that one odd one does not decide.
    fn far(&self, [i, a, b]: [usize; 3]) -> f64 {
        let one = |s: &Station| {
            let n = s.ring.len();
            let (p, a, b) = (s.ring[i % n], s.ring[a % n], s.ring[b % n]);
            super::net::on_line(p, a, b).distance(p)
        };
        self.stations.iter().map(one).sum::<f64>() / self.stations.len() as f64
    }
    /// How many bodies each of its stations is.
    pub fn bodies(&self) -> usize {
        1 + self.outer.is_some() as usize
    }
    /// Its middle at a knot, or that of one of its halves there.
    pub fn middle(&self, k: usize, half: usize) -> DVec3 {
        let Some(outer) = &self.outer else {
            return self.point(self.knots[k]);
        };
        let ring = self.ring(k);
        let own = outer.iter().zip(ring).filter(|c| *c.0 == (half == 0));
        let (sum, n) = own.fold((DVec3::ZERO, 0.0), |(s, n), (_, p)| (s + p, n + 1.0));
        sum / n
    }
    /// Which half at a knot a place is nearest to.
    pub fn half(&self, k: usize, p: DVec3) -> usize {
        if self.outer.is_none() {
            return 0;
        }
        let [out, inn] = [0, 1].map(|h| self.middle(k, h));
        ((p - 0.5 * (out + inn)).dot(out - inn) < 0.0) as usize
    }
    /// Which half a corner is of.
    pub fn half_of(&self, corner: usize) -> usize {
        self.outer.as_ref().map_or(0, |o| !o[corner] as usize)
    }
    /// The walls between its halves at a knot.
    pub fn between(&self, k: usize) -> Vec<Between> {
        let Some(outer) = &self.outer else {
            return Vec::new();
        };
        let near = |i: usize| self.knots[i.min(self.knots.len() - 1)];
        let (from, to) = (near(k.saturating_sub(1)), near(k + 1));
        let along = (self.point(to) - self.point(from)).normalize();
        let (from, to) = (0.5 * (from + near(k)), 0.5 * (to + near(k)));
        let ring = self.ring(k);
        let n = ring.len();
        let (thick, sheets) = self.build(from, to);
        let walls = if self.closed { n } else { n - 1 };
        let cut = (0..walls).filter(|&w| outer[w] != outer[(w + 1) % n]);
        let one = |w: usize| {
            let ends = [ring[w], ring[(w + 1) % n]];
            Between {
                at: if outer[w] { ends } else { [ends[1], ends[0]] },
                along,
                length: to - from,
                thick,
                sheets,
            }
        };
        cut.map(one).collect()
    }

    /// Its build over a stretch is that of the runs it spans, each for its share. The walls keep
    /// the metal of the corners they cut.
    fn build(&self, from: f64, to: f64) -> (f64, f64) {
        let (a, y, z) = self.axes(from, to);
        let ring = self.outline(from, to, a, y, z);
        let few: Vec<DVec2> = self.corners.iter().map(|&i| ring[i]).collect();
        let (mut thick, mut sheets, mut start) = (0.0, 0.0, 0.0f64);
        for r in &self.runs {
            let share = ((r.to.min(to) - start.max(from)) / (to - from)).max(0.0);
            thick += r.gauge * share;
            sheets += r.sheets * share;
            start = r.to;
        }
        let round = |p: &[DVec2]| {
            let n = p.len();
            let sides = if self.closed { n } else { n - 1 };
            (0..sides)
                .map(|i| p[i].distance(p[(i + 1) % n]))
                .sum::<f64>()
        };
        (thick * round(&ring) / round(&few), sheets.max(1.0))
    }
    /// What stands between a knot and the next.
    pub fn length(&self, k: usize) -> Length {
        let (from, to) = (self.knots[k], self.knots[k + 1]);
        let (a, y, z) = self.axes(from, to);
        let ring = self.outline(from, to, a, y, z);
        let (thick, sheets) = self.build(from, to);
        let corners = self.corners.iter().enumerate();
        let mut few: Vec<(DVec2, usize)> =
            corners.map(|(c, &i)| (ring[i], self.half_of(c))).collect();
        few.dedup_by(|a, b| a.0.distance(b.0) < 2e-3);
        if self.closed && few.len() > 1 && few[0].0.distance(few[few.len() - 1].0) < 2e-3 {
            few.pop();
        }
        let n = few.len();
        let walls = (0..if self.closed { n } else { n - 1 }).map(|i| Wall {
            from: few[i].0.to_array(),
            to: few[(i + 1) % n].0.to_array(),
            thick,
            sheets,
        });
        let whole = Section {
            walls: walls.collect(),
            others: Vec::new(),
        };
        let sections = if self.outer.is_some() {
            let first: Vec<bool> = few.iter().map(|c| c.1 == 0).collect();
            let halves = whole.halves(&first);
            halves.expect("a half has a wall of its own").0.into()
        } else {
            vec![whole]
        };
        Length {
            ends: [a, self.point(to)],
            side: y,
            sections,
        }
    }
    /// Its corners at a knot, for the skin that things touch.
    pub fn ring(&self, k: usize) -> Vec<DVec3> {
        let (n, s) = (self.knots.len(), self.knots[k]);
        let (a, b) = (
            self.knots[k.saturating_sub(1)],
            self.knots[(k + 1).min(n - 1)],
        );
        let (_, y, z) = self.axes(a, b);
        let at = self.point(s);
        let (a, b) = (0.5 * (a + s), 0.5 * (b + s));
        let ring = self.outline(a, b, at, y, z);
        let on = |&i: &usize| at + y * ring[i].x + z * ring[i].y;
        self.corners.iter().map(on).collect()
    }
    pub fn closed(&self) -> bool {
        self.closed
    }
}
