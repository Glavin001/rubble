//! A member of the Kit, a section along a path, cut into straight lengths between stations.

use engine_crash::model::{Section, Wall};
use engine_vehiclegen::kit::asm::Swept;
use glam::{DVec2, DVec3};

/// Walls a section is brought down to.
const WALLS: usize = 6;
/// How far off its outline a wall may lie before corners are given up for being too many (m).
const OFF: f64 = 0.004;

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
    /// Where it is held as one with what it meets.
    pub knots: Vec<f64>,
}

impl Rod {
    pub fn new(s: &Swept, run: Run) -> Rod {
        let mut r = Rod {
            stations: Vec::new(),
            runs: Vec::new(),
            closed: s.closed,
            corners: Vec::new(),
            knots: Vec::new(),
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
    /// How far along it the place nearest `p` is.
    pub fn nearest(&self, p: DVec3) -> f64 {
        let on = self.stations.windows(2).map(|w| {
            let u = w[1].at - w[0].at;
            let f = ((p - w[0].at).dot(u) / u.length_squared()).clamp(0.0, 1.0);
            (
                (w[0].at + u * f).distance(p),
                w[0].s + f * (w[1].s - w[0].s),
            )
        });
        on.min_by(|a, b| a.0.total_cmp(&b.0)).map_or(0.0, |b| b.1)
    }
    pub fn knot(&self, p: DVec3) -> usize {
        let s = self.nearest(p);
        let far = |k: &usize| (self.knots[*k] - s).abs();
        (0..self.knots.len())
            .min_by(|a, b| far(a).total_cmp(&far(b)))
            .expect("a rod has knots")
    }

    /// Chooses the knots: its ends, then the places asked for, the heaviest first and none too
    /// near another, then evenly between.
    pub fn tie_knots(&mut self, mut asked: Vec<(f64, f64)>, cell: f64) {
        let long = self.long();
        let mut knots = vec![0.0, long];
        // Where its build changes, if nothing else is there.
        asked.extend(self.runs.iter().map(|r| (r.to, 0.5)));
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
        let far = |i: usize, a: usize, b: usize| {
            // The mean over the stations, so that one odd one does not decide.
            let one = |s: &Station| {
                let (p, a, b) = (s.ring[i % n], s.ring[a % n], s.ring[b % n]);
                super::net::on_line(p, a, b).distance(p)
            };
            self.stations.iter().map(one).sum::<f64>() / self.stations.len() as f64
        };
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

    /// The length between two knots: its ends, its side and its section.
    pub fn length(&self, k: usize) -> ([DVec3; 2], DVec3, Section) {
        let (from, to) = (self.knots[k], self.knots[k + 1]);
        let (a, y, z) = self.axes(from, to);
        let ring = self.outline(from, to, a, y, z);
        // Its build is that of the runs it spans, each for its share.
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
        let mut few: Vec<DVec2> = self.corners.iter().map(|&i| ring[i]).collect();
        few.dedup_by(|a, b| a.distance(*b) < 2e-3);
        if self.closed && few.len() > 1 && few[0].distance(few[few.len() - 1]) < 2e-3 {
            few.pop();
        }
        // The walls keep the metal of the corners they cut.
        let thick = thick * round(&ring) / round(&few);
        let n = few.len();
        let walls = (0..if self.closed { n } else { n - 1 }).map(|i| Wall {
            from: few[i].to_array(),
            to: few[(i + 1) % n].to_array(),
            thick,
            sheets: sheets.max(1.0),
        });
        let section = Section {
            walls: walls.collect(),
        };
        ([a, self.point(to)], y, section)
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
