//! How a panel is drawn and pressed, as far as the car can tell.
//!
//! A car of nodes 30 cm apart knows its shape at every place, but how much a panel is longer or shorter
//! only from one node to the next: what a cell of 5 cm says of that is how the drawing was laid between them. So it is
//! taken over as far as the nodes are apart. It is a length that is taken so, not a shape: a panel
//! that is only bent is as long as it was.

use crate::build::{name, waves, ROUGH};
use crate::Sheet;
use glam::{Mat3, Vec3};

/// How far apart a car's nodes are (m).
pub(crate) const APART: f32 = 0.3;
/// How many times as high as it was built a panel is out of flat once it has buckled (as ln).
const RISES: f32 = 4.3;
/// How far a cell has to be pressed before it tells which way its folds run: twice what a panel's bow hides.
const PRESSED: f32 = 0.02;

/// How long lines are that were 1 long: squared, `w · long w` for the line `w`, of which `on` tells how much
/// lies in the panel.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Drawn {
    long: Mat3,
    on: Mat3,
}

fn outer(a: Vec3, b: Vec3) -> Mat3 {
    Mat3::from_cols(a * b.x, a * b.y, a * b.z)
}

impl Drawn {
    const NONE: Drawn = Drawn {
        long: Mat3::ZERO,
        on: Mat3::ZERO,
    };
    fn of(was: [Vec3; 3], now: [Vec3; 3]) -> Drawn {
        let [a, b] = [was[1] - was[0], was[2] - was[0]];
        let n = a.cross(b);
        let n = n / n.length_squared().max(1e-18);
        // The lines that tell how far along each side a place is.
        let (g, h) = (b.cross(n), n.cross(a));
        let [p, q] = [now[1] - now[0], now[2] - now[0]];
        let mixed = outer(g, h) + outer(h, g);
        let up = n.normalize_or_zero();
        Drawn {
            long: outer(g, g) * p.dot(p) + mixed * p.dot(q) + outer(h, h) * q.dot(q),
            on: Mat3::IDENTITY - outer(up, up),
        }
    }
    /// How many times as long a line that lay along `way` is.
    pub(crate) fn along(&self, way: Vec3) -> f32 {
        let on = way.dot(self.on * way);
        if on < 0.05 * way.length_squared() {
            return 1.0;
        }
        (way.dot(self.long * way) / on).max(0.0).sqrt()
    }
}

impl Sheet {
    /// Which cells tell how each is drawn.
    pub(crate) fn knows(&mut self) {
        let one = |k: usize| {
            let [a, b, c] = self.cage.corners(&self.cage.x, k);
            ((a + b + c) / 3.0, 0.5 * (b - a).cross(c - a).length())
        };
        let all: Vec<_> = (0..self.cage.t.len()).map(one).collect();
        let round = |&(p, _): &(Vec3, f32)| {
            let near = all.iter().zip(0..).filter_map(|(&(q, area), k)| {
                let by = 1.0 - p.distance_squared(q) / (APART * APART);
                (by > 0.0).then_some((k, by * by * area.max(1e-6)))
            });
            near.collect()
        };
        self.known = all.iter().map(round).collect();
    }

    /// How each cell is drawn now that the cage's corners are at `at`. One that is torn tells only itself: the gap
    /// is its own, and so is whether it opens on.
    pub(crate) fn draws(&self, at: &[Vec3]) -> Vec<Drawn> {
        let torn = |k: usize| {
            let t = self.cage.t[k];
            (0..3).any(|c| self.parted.contains(&name(t[c], t[(c + 1) % 3])))
        };
        let one = |k: usize| {
            let [was, now] = [&self.cage.x[..], at].map(|x| self.cage.corners(x, k));
            (Drawn::of(was, now), torn(k))
        };
        let own: Vec<(Drawn, bool)> = (0..self.cage.t.len()).map(one).collect();
        let round = |(near, &(itself, parted)): (&Vec<(u32, f32)>, &(Drawn, bool))| {
            if parted {
                return itself;
            }
            let (mut sum, mut all) = (Drawn::NONE, 1e-12);
            for &(k, by) in near {
                if let (d, false) = own[k as usize] {
                    sum.long += d.long * by;
                    sum.on += d.on * by;
                    all += by;
                }
            }
            Drawn {
                long: sum.long / all,
                on: sum.on / all,
            }
        };
        self.known.iter().zip(&own).map(round).collect()
    }

    /// How far a side of the cage is drawn (true strain), by the cells that have it.
    pub(crate) fn far(&self, drawn: &[Drawn], cell: usize, [a, b]: [u32; 2]) -> f32 {
        let way = self.cage.x[b as usize] - self.cage.x[a as usize];
        drawn[cell].along(way).max(1e-3).ln()
    }

    /// Of a sheet that is pressed one way the folds run across that: how high waves along `way` stand among them.
    /// All grow by as much as they are pressed, until the highest is `RISES` times as high. `least` is the least of a
    /// few ways, and one between two of them can be pressed further on a part that curves sharply: it stands as high.
    fn stands(d: &Drawn, up: Vec3, least: f32, way: Vec3) -> f32 {
        let way = (way - up * up.dot(way)).normalize_or_zero();
        let by = ((1.0 - d.along(way)).max(0.0) / (1.0 - least)).min(1.0);
        (RISES * (by - 1.0)).exp()
    }

    /// Where the panel is pressed for the first time it is laid out of flat the way its folds will run.
    pub(crate) fn set(&mut self) {
        for i in 0..self.x.len() {
            let Some(&t) = self.round[2].at(i).first().filter(|_| !self.set[i]) else {
                continue;
            };
            let d = self.drawn[self.of[t as usize].0 as usize];
            let up = self.up[i];
            let x = up.any_orthonormal_vector();
            let ways = (0..16)
                .map(|k| Mat3::from_axis_angle(up, k as f32 * std::f32::consts::PI / 16.0) * x);
            let least = ways.map(|w| d.along(w)).fold(1.0, f32::min);
            if 1.0 - least < PRESSED {
                continue;
            }
            let place = self.first[self.root(i)];
            let high = waves(place, self.half, |way| Sheet::stands(&d, up, least, way));
            self.set[i] = true;
            self.x[i] = self.lie.x[i] + self.lie.turn[i] * up * (ROUGH * high);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A bumper cover's corner at 100 km/h: the ways that were tried were pressed by a fiftieth, one between them flat.
    /// Its waves were endlessly high, and the whole cover was gone from the film.
    #[test]
    fn a_way_between_those_tried_stands_no_higher_than_the_highest() {
        let flat = Drawn {
            long: outer(Vec3::Y, Vec3::Y),
            on: Mat3::IDENTITY - outer(Vec3::Z, Vec3::Z),
        };
        let high = |way| Sheet::stands(&flat, Vec3::Z, 0.98, way);
        assert_eq!(high(Vec3::X), 1.0);
        assert!(high(Vec3::Y) < 0.1);
        assert!(waves(Vec3::splat(0.3), 0.05, high).is_finite());
    }
}
