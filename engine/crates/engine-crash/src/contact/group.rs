//! Stops that lean on each other: which of them push, and how hard.
//!
//! Which push is guessed, the guess solved directly, and those that came out wrong are swapped
//! over, all at once (block principal pivoting). That mostly ends within a few guesses, but where
//! thin sheet is caught between heavy things it can go round and round. So once it no longer gets
//! better the best guess is walked downhill, one stop at a time (Lawson and Hanson's active set):
//! no way is ever taken twice, so it always ends. Sweeping over the pairs instead takes thousands
//! of rounds there, and that is what a crash is.

use super::solve::EVEN;

/// Guesses that do not get better before walking.
const PATIENCE: usize = 3;

#[derive(Clone, Debug, Default)]
pub struct Group {
    n: usize,
    /// How each one's parting speed answers to each one's push: the whole matrix.
    a: Vec<f64>,
    /// How fast each pair would part, over what it must, without any pushes.
    bare: Vec<f64>,
    pub push: Vec<f64>,
    over: Vec<f64>,
    best: Vec<f64>,
    on: Vec<bool>,
    /// Those that push, their matrix's factor with the diagonal kept as its inverse, a row for
    /// each, and what they come to.
    who: Vec<usize>,
    next: Vec<usize>,
    l: Vec<f64>,
    y: Vec<f64>,
}

impl Group {
    /// So many stops; `answer` says how one's parting speed answers to an earlier one's push.
    pub fn gather(&mut self, n: usize, answer: impl Fn(usize, usize) -> f64) {
        self.n = n;
        self.who.clear();
        self.a.clear();
        self.a.resize(n * n, 0.0);
        if self.l.len() < n * n {
            self.l.resize(n * n, 0.0);
        }
        for r in 0..n {
            for c in 0..=r {
                let w = answer(r, c);
                (self.a[r * n + c], self.a[c * n + r]) = (w, w);
            }
        }
    }

    /// How hard each pushes now, and how much faster than it must its pair parts.
    pub fn look(&mut self, now: impl Iterator<Item = (f64, f64)>) {
        self.push.clear();
        self.over.clear();
        for (push, over) in now {
            self.push.push(push);
            self.over.push(over);
        }
        self.bare.clear();
        for r in 0..self.n {
            let a = &self.a[r * self.n..][..self.n];
            self.bare.push(self.over[r] - dot(a, &self.push));
        }
    }

    /// Find the pushes, to a speed of `fine`; returns whether they changed.
    pub fn solve(&mut self, fine: f64) -> bool {
        let n = self.n;
        let wrong = |push: f64, over: f64| push < 0.0 || over < -fine || push > 0.0 && over > fine;
        if (0..n).all(|i| !wrong(self.push[i], self.over[i])) {
            return false;
        }
        self.on.clear();
        let all = self.push.iter().zip(&self.over);
        self.on
            .extend(all.map(|(&push, &over)| push > 0.0 || over < 0.0));
        let (mut fewest, mut tries) = (usize::MAX, PATIENCE);
        while tries > 0 {
            self.direct();
            let off = |s: &Self, i: usize| {
                if s.on[i] {
                    s.push[i] * s.a[i * n + i] < -fine
                } else {
                    s.over[i] < -fine
                }
            };
            let count = (0..n).filter(|&i| off(self, i)).count();
            if count < fewest {
                (fewest, tries) = (count, PATIENCE);
                self.best.clone_from(&self.push);
            } else {
                tries -= 1;
            }
            if count == 0 {
                self.push.iter_mut().for_each(|p| *p = p.max(0.0));
                return true;
            }
            for i in 0..n {
                if off(self, i) {
                    self.on[i] = !self.on[i];
                }
            }
        }
        self.walk(fine);
        true
    }

    /// From the best guess downhill: always towards what those that push would come to alone,
    /// until one of them would have to pull, which then stops pushing; and when none would, the
    /// pair that closes fastest begins to.
    fn walk(&mut self, fine: f64) {
        let n = self.n;
        std::mem::swap(&mut self.push, &mut self.best);
        self.push.iter_mut().for_each(|p| *p = p.max(0.0));
        for i in 0..n {
            self.on[i] = self.push[i] > 0.0;
        }
        self.factor();
        let mut newest = usize::MAX;
        // Far more than it takes. Whatever it has come to by then takes no less out than `best`.
        for _ in 0..10 * n + 10 {
            self.reach();
            let (mut go, mut first) = (1.0, usize::MAX);
            for (r, &i) in self.who.iter().enumerate() {
                let (from, to) = (self.push[i], self.y[r]);
                if to * self.a[i * n + i] < -fine && from / (from - to) < go {
                    (go, first) = (from / (from - to), r);
                }
            }
            for (r, &i) in self.who.iter().enumerate() {
                self.push[i] = (self.push[i] + go * (self.y[r] - self.push[i])).max(0.0);
            }
            if first != usize::MAX {
                let i = self.who[first];
                self.push[i] = 0.0;
                self.leave(first);
                if i == newest && go == 0.0 {
                    // Only rounding asked for it.
                    return;
                }
                continue;
            }
            let over = |i: usize| self.bare[i] + dot(&self.a[i * n..][..n], &self.push);
            let least = (0..n)
                .filter(|&i| !self.on[i])
                .map(|i| (over(i), i))
                .min_by(|a, b| a.0.total_cmp(&b.0));
            match least {
                Some((over, i)) if over < -fine => {
                    self.on[i] = true;
                    self.who.push(i);
                    self.row(self.who.len() - 1);
                    newest = i;
                }
                _ => return,
            }
        }
    }

    /// The pushes of those that push if the others did not, and how fast the others then part.
    fn direct(&mut self) {
        let n = self.n;
        self.factor();
        self.reach();
        self.push.fill(0.0);
        for (&i, &y) in self.who.iter().zip(&self.y) {
            self.push[i] = y;
        }
        for i in 0..n {
            self.over[i] = if self.on[i] {
                0.0
            } else {
                self.bare[i] + dot(&self.a[i * n..][..n], &self.push)
            };
        }
    }

    /// The factor for those that are on.
    fn factor(&mut self) {
        self.next.clear();
        self.next.extend((0..self.n).filter(|&i| self.on[i]));
        // A row depends on those before it alone: up to the first that is new they stand.
        let both = self.who.iter().zip(&self.next);
        let kept = both.take_while(|(a, b)| a == b).count();
        std::mem::swap(&mut self.who, &mut self.next);
        (kept..self.who.len()).for_each(|r| self.row(r));
    }

    /// Row `r` of the factor.
    fn row(&mut self, r: usize) {
        let (n, i) = (self.n, self.who[r]);
        let (done, mine) = self.l.split_at_mut(r * n);
        for c in 0..r {
            let theirs = &done[c * n..][..=c];
            let v = self.a[i * n + self.who[c]] - dot(&mine[..c], &theirs[..c]);
            mine[c] = v * theirs[c];
        }
        let own = self.a[i * n + i];
        let left = (own - dot(&mine[..r], &mine[..r])).max(EVEN * own);
        mine[r] = 1.0 / left.sqrt();
    }

    /// Take row `r` out of the factor: those after it move up, each with an entry too many, and
    /// turning pairs of columns into each other takes those away again.
    fn leave(&mut self, r: usize) {
        let n = self.n;
        self.on[self.who.remove(r)] = false;
        let k = self.who.len();
        for q in r..k {
            let from = (q + 1) * n;
            self.l.copy_within(from..from + q + 2, q * n);
            self.l[q * n + q + 1] = 1.0 / self.l[q * n + q + 1];
        }
        for c in r..k {
            let (a, b) = (self.l[c * n + c], self.l[c * n + c + 1]);
            let long = 1.0 / a.hypot(b);
            let (cos, sin) = (a * long, b * long);
            self.l[c * n + c] = long;
            for q in c + 1..k {
                let at = q * n + c;
                let (x, y) = (self.l[at], self.l[at + 1]);
                (self.l[at], self.l[at + 1]) = (cos * x + sin * y, cos * y - sin * x);
            }
        }
    }

    /// What those that push come to, in `y`.
    fn reach(&mut self) {
        let (n, k) = (self.n, self.who.len());
        self.y.clear();
        for r in 0..k {
            let mine = &self.l[r * n..][..=r];
            let y = (-self.bare[self.who[r]] - dot(&mine[..r], &self.y)) * mine[r];
            self.y.push(y);
        }
        for r in (0..k).rev() {
            let mine = &self.l[r * n..][..=r];
            let x = self.y[r] * mine[r];
            let (before, own) = self.y.split_at_mut(r);
            own[0] = x;
            before.iter_mut().zip(mine).for_each(|(y, l)| *y -= l * x);
        }
    }
}

/// Σ aᵢ bᵢ, four at a time.
#[inline]
fn dot(a: &[f64], b: &[f64]) -> f64 {
    let (a4, b4) = (a.chunks_exact(4), b.chunks_exact(4));
    let rest: f64 = a4
        .remainder()
        .iter()
        .zip(b4.remainder())
        .map(|(a, b)| a * b)
        .sum();
    let mut s = [0.0; 4];
    for (a, b) in a4.zip(b4) {
        (0..4).for_each(|k| s[k] += a[k] * b[k]);
    }
    s[0] + s[1] + s[2] + s[3] + rest
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Thin things between heavy ones, many of them nearly the same: whatever way it is found,
    /// every pair parts as it must, and only those that would not without it are pushed.
    #[test]
    fn only_what_must_be_pushed_is() {
        let mut seed = 7u64;
        let mut r = || {
            seed = seed
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (seed >> 11) as f64 / (1u64 << 53) as f64 * 2.0 - 1.0
        };
        let (mut g, fine) = (Group::default(), 1e-6);
        for (n, things) in [(1, 3), (8, 4), (60, 20), (120, 40), (120, 12)].repeat(12) {
            // Each stop pushes on some things of all weights; every other is almost a copy.
            let mut line: Vec<Vec<f64>> = Vec::new();
            for i in 0..n {
                let row = if i % 2 == 1 {
                    line[i - 1].iter().map(|v| v * (1.0 + 1e-4 * r())).collect()
                } else {
                    let mut one = |k: usize| match (k + i) % 5 {
                        0 | 1 => r() * 30f64.powf(r()),
                        _ => 0.0,
                    };
                    (0..things).map(&mut one).collect()
                };
                line.push(row);
            }
            g.gather(n, |i, j| {
                let w: f64 = line[i].iter().zip(&line[j]).map(|(a, b)| a * b).sum();
                w * if i == j { 1.0 + EVEN } else { 1.0 } + if i == j { 1e-9 } else { 0.0 }
            });
            let bare: Vec<f64> = (0..n).map(|_| 10.0 * r() - 5.0).collect();
            for walk in [false, true] {
                g.look(bare.iter().map(|&b| (0.0, b)));
                if walk {
                    g.on = vec![false; n];
                    g.best = vec![0.0; n];
                    g.walk(fine);
                } else {
                    g.solve(fine);
                }
                for i in 0..n {
                    let a = &g.a[i * n..][..n];
                    let over = bare[i] + dot(a, &g.push);
                    let push = g.push[i];
                    assert!(
                        push >= 0.0 && over > -2.0 * fine,
                        "{n} {walk}: {push} {over}"
                    );
                    assert!(
                        push * a[i] < fine || over < 2.0 * fine,
                        "{n} {walk}: {push} {over}"
                    );
                }
            }
        }
    }
}
