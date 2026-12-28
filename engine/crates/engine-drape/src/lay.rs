//! Laying a sheet on a car that has moved.

use crate::build::{root, up, BOW};
use crate::{Bend, Guard, Lie, Sheet};
use glam::{Mat3, Vec3};

/// The cage is moved in steps in which no side of it changes by more than this share, and at most so many.
const STEP: (f32, usize) = (0.02, 12);
/// How far from its cell a fold may stand (m).
const FAR: f32 = 0.03;
/// How many times as high folds may become at once, every so many rounds of the first two thirds.
const GROW: (f32, usize) = (2.5, 4);
/// It is laid again on a cell once a side of that has changed by such a share since it was last, or it has
/// turned so far (rad) from its neighbour.
const CALM: (f32, f32) = (0.004, 0.02);

impl Guard {
    /// Where a point that is in it is to go.
    fn out(&self, p: Vec3) -> Vec3 {
        match *self {
            Guard::Ground { up, at } => p + up * (at - up.dot(p)).max(0.0),
            Guard::Block { middle, half } => {
                let d = p - middle;
                let deep = half - d.abs();
                if deep.min_element() <= 0.0 {
                    return p;
                }
                let way = if deep.x <= deep.y && deep.x <= deep.z {
                    Vec3::X
                } else if deep.y <= deep.z {
                    Vec3::Y
                } else {
                    Vec3::Z
                };
                p + way * d.dot(way).signum() * deep.dot(way)
            }
        }
    }
}

impl Sheet {
    /// The corners of its cage are now at `to`. Goes over the points of what has changed `rounds` times for each
    /// step: 24 changes nothing more that can be seen. Tells whether anything tore.
    pub fn step(&mut self, to: &[Vec3], guards: &[Guard], rounds: usize) -> bool {
        let had = self.torn.len();
        let (was, now) = (self.shape(&self.at).0, self.shape(to).0);
        let sides = was.iter().flatten().zip(now.iter().flatten());
        let most = sides.map(|(a, b)| (b - a).abs() / a.max(1e-3));
        let most = most.fold(0.0, f32::max);
        let steps = ((most / STEP.0).ceil() as usize).clamp(1, STEP.1);
        let was = self.at.clone();
        for s in 1..=steps {
            let u = s as f32 / steps as f32;
            let at: Vec<Vec3> = was.iter().zip(to).map(|(a, b)| a.lerp(*b, u)).collect();
            self.part(&at);
            let turned = self.cage.turned(&at);
            let now = self.lies(&at, &turned);
            for (i, x) in self.x.iter_mut().enumerate() {
                let off = self.lie.turn[i].transpose() * (*x - self.lie.x[i]);
                *x = now.x[i] + now.turn[i] * off;
            }
            (self.at, self.turned, self.lie) = (at, turned, now);
            let on = self.changed();
            if on.contains(&true) {
                self.drawn = self.draws(&self.at);
                self.set();
                self.long();
                self.lay(&on, guards, rounds);
            }
        }
        self.torn.len() > had
    }

    /// The cells that have changed since the sheet was last laid on them, and their neighbours; from now on it is.
    fn changed(&mut self) -> Vec<bool> {
        let now = self.shape(&self.at);
        let other =
            |(a, b): (&[f32; 3], &[f32; 3])| (0..3).any(|k| (a[k] - b[k]).abs() > CALM.0 * b[k]);
        let mut hit: Vec<bool> = now.0.iter().zip(&self.laid.0).map(other).collect();
        for ((&[a, b], t), was) in self.beside.iter().zip(&now.1).zip(&self.laid.1) {
            if (t - was).abs() > CALM.1 {
                (hit[a as usize], hit[b as usize]) = (true, true);
            }
        }
        let first = hit.clone();
        for &[a, b] in &self.beside {
            let either = first[a as usize] || first[b as usize];
            hit[a as usize] |= either;
            hit[b as usize] |= either;
        }
        for (k, side) in now.0.into_iter().enumerate().filter(|(k, _)| hit[*k]) {
            self.laid.0[k] = side;
        }
        for (k, turn) in now.1.into_iter().enumerate() {
            if self.beside[k].iter().all(|&c| hit[c as usize]) {
                self.laid.1[k] = turn;
            }
        }
        hit
    }

    /// How long each side is to be: as the cage has it, and longer by as much as the panel is pressed there.
    fn long(&mut self) {
        for e in &mut self.edges {
            let [a, b] = e.v.map(|i| i as usize);
            let way = self.first[root(self.built, &self.torn, b)]
                - self.first[root(self.built, &self.torn, a)];
            let by = self.drawn[self.of[e.t as usize].0 as usize].along(way);
            let more = ((1.0 - BOW) / by.max(0.2)).max(1.0);
            e.long = self.lie.x[a].distance(self.lie.x[b]) * more;
        }
    }

    /// What has buckled stands off as far as the length to be put away needs it to: so far the points `mine` go,
    /// each the way that it is off already. Going over them alone would find it too, but slowly.
    fn grow(&mut self, mine: &[u32]) {
        // Of each cell the sum of the squares of its small sides: as long as they are to be, as they are, and if it were flat.
        let mut sums = vec![[0.0f32; 3]; self.cage.t.len()];
        for e in &self.edges {
            let [a, b] = e.v.map(|i| i as usize);
            let flat = self.lie.x[a].distance_squared(self.lie.x[b]);
            let sum = &mut sums[self.of[e.t as usize].0 as usize];
            sum[0] += e.long * e.long;
            sum[1] += self.x[a].distance_squared(self.x[b]);
            sum[2] += flat;
        }
        let by = |&[want, is, flat]: &[f32; 3]| {
            let (want, has) = (want - flat, is - flat);
            if want < 1e-3 * flat || has <= 0.0 {
                return 1.0;
            }
            (want / has).sqrt().clamp(1.0, GROW.0)
        };
        let each: Vec<f32> = sums.iter().map(by).collect();
        for &i in mine {
            let i = i as usize;
            let near = self.round[2].at(i);
            let by = near.iter().map(|&t| each[self.of[t as usize].0 as usize]);
            let by = by.sum::<f32>() / near.len().max(1) as f32;
            let up = self.lie.turn[i] * self.up[i];
            let off = up * up.dot(self.x[i] - self.lie.x[i]);
            self.x[i] += off * (by - 1.0);
        }
    }

    /// Lay it on the cells `on`: each point in turn goes where it has the least energy, the others being where they are.
    fn lay(&mut self, on: &[bool], guards: &[Guard], rounds: usize) {
        let mut mine: Vec<u32> = (self.t.iter().zip(&self.of))
            .filter(|(_, of)| on[of.0 as usize])
            .flat_map(|(t, _)| *t)
            .collect();
        mine.sort_unstable();
        mine.dedup();
        let bends = mine.iter().flat_map(|&i| self.round[1].at(i as usize));
        let mut near: Vec<u32> = bends.copied().collect();
        near.sort_unstable();
        near.dedup();
        let first: Vec<f32> = near.iter().map(|&b| self.bends[b as usize].rest).collect();
        // How much each bends beyond what it is to, and which way.
        let mut off = vec![Vec3::ZERO; self.bends.len()];
        for round in 0..rounds {
            if round % GROW.1 == 0 && 3 * round < 2 * rounds {
                self.grow(&mine);
            }
            for (&k, first) in near.iter().zip(&first) {
                let b = &mut self.bends[k as usize];
                let at = b.v.map(|i| self.x[i as usize]);
                let (way, up): (Vec3, _) = ((0..4).map(|k| at[k] * b.by[k]).sum(), up(at));
                // What it bends further than it springs back stays.
                let more = way.dot(up) - first;
                b.rest = first + more - more.clamp(-b.springs, b.springs);
                off[k as usize] = way - up * b.rest;
            }
            for n in 0..mine.len() {
                let n = if round % 2 == 0 {
                    n
                } else {
                    mine.len() - 1 - n
                };
                self.settle(mine[n] as usize, &mut off);
            }
        }
        for &i in &mine {
            let i = i as usize;
            let up = self.lie.turn[i] * self.up[i];
            let off = (self.x[i] - self.lie.x[i]).clamp_length_max(FAR);
            // It goes no further than what lies behind it, nor into what stands in its way.
            let [out, back] = self.room[i];
            let far = up.dot(off);
            let at = self.lie.x[i] + off + up * (far.clamp(-back, out) - far);
            self.x[i] = guards.iter().fold(at, |at, g| g.out(at));
        }
    }

    fn settle(&mut self, i: usize, off: &mut [Vec3]) {
        let at = self.x[i];
        let mut push = (self.lie.x[i] - at) * self.bed[i];
        let mut all = self.bed[i];
        let mut hold = Mat3::ZERO;
        for &e in self.round[0].at(i) {
            let e = &self.edges[e as usize];
            let j = (e.v[0] + e.v[1]) as usize - i;
            let (d, long) = (self.x[j] - at, e.long);
            let l = d.length().max(1e-9);
            let d = d / l;
            push += d * (e.stiff * (l - long));
            hold += Mat3::from_cols(d * d.x, d * d.y, d * d.z) * e.stiff;
            all += e.stiff * (1.0 - long / l).max(0.0);
        }
        for &k in self.round[1].at(i) {
            let b = &self.bends[k as usize];
            let by = b.by[b.v.iter().position(|&v| v as usize == i).unwrap()];
            push -= off[k as usize] * (b.stiff * by);
            all += b.stiff * by * by;
        }
        let go = (hold + Mat3::from_diagonal(Vec3::splat(all))).inverse() * push;
        self.x[i] += go;
        for &k in self.round[1].at(i) {
            let b = &self.bends[k as usize];
            let by = b.by[b.v.iter().position(|&v| v as usize == i).unwrap()];
            off[k as usize] += go * by;
        }
    }

    /// How far each point is from its place on the cage (m).
    pub fn off(&self) -> impl Iterator<Item = f32> + '_ {
        (0..self.x.len()).map(|i| self.x[i].distance(self.lie.x[i]))
    }

    /// Its creases: how far it is bent for good, all along them and for each of its square metres (rad/m).
    pub fn creased(&self) -> f32 {
        let x = |i: u32| self.first[self.root(i as usize)];
        let one = |b: &Bend| (b.rest - b.built).abs() * x(b.v[2]).distance(x(b.v[3]));
        self.bends.iter().map(one).sum::<f32>() / self.surface()
    }

    fn area(&self, x: impl Fn(usize) -> Vec3) -> f32 {
        let one = |t: &[u32; 3]| {
            let [a, b, c] = t.map(|i| x(i as usize));
            0.5 * (b - a).cross(c - a).length()
        };
        self.t.iter().map(one).sum()
    }
    /// How much it was built with (m²).
    pub fn surface(&self) -> f32 {
        self.area(|i| self.first[self.root(i)])
    }
    /// How much of its surface it has, and how much its cage would leave it.
    pub fn whole(&self) -> [f32; 2] {
        let lie: &Lie = &self.lie;
        [self.area(|i| self.x[i]), self.area(|i| lie.x[i])].map(|a| a / self.surface())
    }
}
