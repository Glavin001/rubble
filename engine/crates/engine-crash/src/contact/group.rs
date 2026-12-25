//! Stops that lean on each other: which of them push, and how hard.
//!
//! From how they push now it is walked downhill, one stop at a time (Lawson and Hanson's active
//! set): always towards what those that push would come to by themselves, and when that is reached
//! the pair that closes fastest begins to push too. No way is ever taken twice, so it always ends,
//! also where thin sheet is caught between heavy things. (Guessing which push and swapping all that
//! came out wrong at once can go round and round there, and where many pairs stop one pair of
//! things nearly all the guesses are wrong: it took four times as long. Sweeping over the pairs
//! takes thousands of rounds.)

use crate::simd::Wide;
use crate::wide;

/// Added to what each stop answers to itself, as a share: two stops for one pair would else
/// leave nothing to say which of them pushes, and stops that cannot all be met would push
/// without end. It lets a pair close at this share of the speed it is stopped from.
const EVEN: f64 = 1e-6;
/// Rows are padded with nothing to so many numbers.
const PAD: usize = 4;

#[derive(Clone, Debug, Default)]
pub struct Group {
    n: usize,
    /// How long a row is.
    row: usize,
    /// How each one's parting speed answers to each one's push: the whole matrix.
    a: Vec<f64>,
    /// How fast each pair would part, over what it must, without any pushes.
    bare: Vec<f64>,
    /// How hard each pushes, and how much faster than it must its pair parts.
    pub push: Vec<f64>,
    over: Vec<f64>,
    on: Vec<bool>,
    /// Those that push, their matrix's factor with the diagonal kept as its inverse, a row for
    /// each, and what they come to.
    who: Vec<usize>,
    next: Vec<usize>,
    l: Vec<f64>,
    y: Vec<f64>,
}

impl Group {
    /// So many stops. Returns a matrix of nothing and how long its rows are, for the caller to put
    /// in how each row's parting speed answers the pushes of those up to itself.
    pub fn begin(&mut self, n: usize) -> (&mut [f64], usize) {
        (self.n, self.row) = (n, n.next_multiple_of(PAD));
        self.who.clear();
        self.a.clear();
        self.a.resize(n * self.row, 0.0);
        if self.l.len() < n * self.row {
            self.l.resize(n * self.row, 0.0);
        }
        (&mut self.a, self.row)
    }
    /// That is done; the other half is its mirror image.
    pub fn ready(&mut self) {
        let m = self.row;
        for r in 0..self.n {
            self.a[r * m + r] *= 1.0 + EVEN;
            for c in 0..r {
                self.a[c * m + r] = self.a[r * m + c];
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
        self.push.resize(self.row, 0.0);
    }

    /// Find the pushes, to a speed of `fine`; returns whether they changed.
    #[inline(always)]
    fn find(&mut self, fine: f64) -> bool {
        let (n, m) = (self.n, self.row);
        let wrong = |push: f64, over: f64| push < 0.0 || over < -fine || push > 0.0 && over > fine;
        if (0..n).all(|i| !wrong(self.push[i], self.over[i])) {
            return false;
        }
        self.bare.clear();
        self.on.clear();
        for r in 0..n {
            let pushed = dot(&self.a[r * m..][..m], &self.push);
            self.bare.push(self.over[r] - pushed);
            self.push[r] = self.push[r].max(0.0);
            self.on.push(self.push[r] > 0.0);
        }
        self.factor();
        let mut newest = usize::MAX;
        // Far more than it takes. Whatever it has come to by then takes no less out than now.
        for _ in 0..10 * n + 10 {
            self.reach();
            let (mut go, mut first) = (1.0, usize::MAX);
            for (r, &i) in self.who.iter().enumerate() {
                let (from, to) = (self.push[i], self.y[r]);
                if to * self.a[i * m + i] < -fine && from / (from - to) < go {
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
                    break;
                }
                continue;
            }
            let (mut least, mut who) = (-fine, usize::MAX);
            for i in 0..n {
                if !self.on[i] {
                    let over = self.bare[i] + dot(&self.a[i * m..][..m], &self.push);
                    if over < least {
                        (least, who) = (over, i);
                    }
                }
            }
            if who == usize::MAX {
                break;
            }
            self.on[who] = true;
            self.who.push(who);
            self.row(self.who.len() - 1);
            newest = who;
        }
        true
    }

    /// The factor for those that are on.
    #[inline(always)]
    fn factor(&mut self) {
        self.next.clear();
        for i in 0..self.n {
            if self.on[i] {
                self.next.push(i);
            }
        }
        // A row depends on those before it alone: up to the first that is new they stand. Those
        // that were on stay where they are.
        let mut kept = 0;
        while kept < self.who.len() && self.on[self.who[kept]] {
            kept += 1;
        }
        self.who.truncate(kept);
        for k in 0..self.next.len() {
            let i = self.next[k];
            if !self.who[..kept].contains(&i) {
                self.who.push(i);
                self.row(self.who.len() - 1);
            }
        }
    }

    /// Row `r` of the factor.
    #[inline(always)]
    fn row(&mut self, r: usize) {
        let (m, i) = (self.row, self.who[r]);
        let (done, mine) = self.l.split_at_mut(r * m);
        let mine = &mut mine[..m];
        mine.fill(0.0);
        for c in 0..r {
            let theirs = &done[c * m..][..m];
            // The rest of `mine` is nothing yet.
            let all = c.next_multiple_of(PAD);
            let v = self.a[i * m + self.who[c]] - dot(&mine[..all], &theirs[..all]);
            mine[c] = v * theirs[c];
        }
        let own = self.a[i * m + i];
        let left = (own - dot(mine, mine)).max(EVEN * own);
        mine[r] = 1.0 / left.sqrt();
    }

    /// Take row `r` out of the factor: those after it move up, each with an entry too many, and
    /// turning pairs of columns into each other takes those away again.
    #[inline(always)]
    fn leave(&mut self, r: usize) {
        let m = self.row;
        self.on[self.who.remove(r)] = false;
        let k = self.who.len();
        for q in r..k {
            let from = (q + 1) * m;
            self.l.copy_within(from..from + q + 2, q * m);
            self.l[q * m + q + 1] = 1.0 / self.l[q * m + q + 1];
        }
        for c in r..k {
            let (a, b) = (self.l[c * m + c], self.l[c * m + c + 1]);
            let long = 1.0 / a.hypot(b);
            let (cos, sin) = (a * long, b * long);
            self.l[c * m + c] = long;
            for q in c + 1..k {
                let at = q * m + c;
                let (x, y) = (self.l[at], self.l[at + 1]);
                (self.l[at], self.l[at + 1]) = (cos * x + sin * y, cos * y - sin * x);
            }
        }
    }

    /// What those that push come to, in `y`.
    #[inline(always)]
    fn reach(&mut self) {
        let (m, k) = (self.row, self.who.len());
        self.y.clear();
        self.y.resize(k.next_multiple_of(PAD), 0.0);
        for r in 0..k {
            let mine = &self.l[r * m..][..m];
            // The rest of `y` is nothing yet.
            let all = r.next_multiple_of(PAD);
            self.y[r] = (-self.bare[self.who[r]] - dot(&mine[..all], &self.y[..all])) * mine[r];
        }
        for r in (0..k).rev() {
            let mine = &self.l[r * m..][..=r];
            let x = self.y[r] * mine[r];
            let (before, own) = self.y.split_at_mut(r);
            own[0] = x;
            for (y, l) in before.iter_mut().zip(mine) {
                *y -= l * x;
            }
        }
    }
}

wide!(
    /// [`Group::find`].
    fn solve = solve_all(g: &mut Group, fine: f64) -> bool
);

#[inline(always)]
#[allow(clippy::extra_unused_type_parameters)] // Which registers: the compiler does the rest.
fn solve_all<W: Wide>(g: &mut Group, fine: f64) -> bool {
    g.find(fine)
}

/// Σ aᵢ bᵢ of whole pads.
#[inline(always)]
fn dot(a: &[f64], b: &[f64]) -> f64 {
    let mut s = [0.0; PAD];
    for (a, b) in a.chunks_exact(PAD).zip(b.chunks_exact(PAD)) {
        for k in 0..PAD {
            s[k] += a[k] * b[k];
        }
    }
    s[0] + s[1] + (s[2] + s[3])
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
            let (a, m) = g.begin(n);
            for i in 0..n {
                for j in 0..=i {
                    let w: f64 = line[i].iter().zip(&line[j]).map(|(a, b)| a * b).sum();
                    a[i * m + j] = w + if i == j { 1e-9 } else { 0.0 };
                }
            }
            g.ready();
            let bare: Vec<f64> = (0..n).map(|_| 10.0 * r() - 5.0).collect();
            g.look(bare.iter().map(|&b| (0.0, b)));
            solve(&mut g, fine);
            for i in 0..n {
                let over = bare[i] + dot(&g.a[i * m..][..m], &g.push);
                let push = g.push[i];
                assert!(push >= 0.0 && over > -2.0 * fine, "{n}: {push} {over}");
                let slack = push * g.a[i * m + i] < fine || over < 2.0 * fine;
                assert!(slack, "{n}: {push} {over}");
            }
        }
    }
}
