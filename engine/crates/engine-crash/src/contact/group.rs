//! Stops that lean on each other: which of them push, and how hard.
//!
//! From how they push now it is walked downhill, one stop at a time (Lawson and Hanson's active
//! set): always towards what those that push would come to by themselves, and when that is reached
//! the pair that closes fastest begins to push too, and those that close nearly as fast. If that
//! was too many at once it goes on with one at a time. No way is ever taken twice, so it always
//! ends, also where thin sheet is caught between heavy things. (Guessing which push and swapping
//! all that came out wrong at once can go round and round there, and where many pairs stop one pair
//! of things nearly all the guesses are wrong: it took four times as long. Sweeping over the pairs
//! takes thousands of rounds.)

use crate::simd::Wide;
use crate::wide;

/// Added to what each stop answers to itself, as a share: two stops for one pair would else
/// leave nothing to say which of them pushes, and stops that cannot all be met would push
/// without end. It lets a pair close at this share of the speed it is stopped from.
const EVEN: f64 = 1e-6;
/// Rows are padded with nothing to so many numbers.
const PAD: usize = 4;
/// Pairs that close at this share of the fastest's speed begin to push with it.
const NEARLY: f64 = 0.3;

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
    /// Those that push, and their matrix's factor with the diagonal kept as its inverse, a row for
    /// each.
    who: Vec<usize>,
    next: Vec<usize>,
    l: Vec<f64>,
    /// What they come to, and that half way, which is still right for so many of them.
    y: Vec<f64>,
    half: Vec<f64>,
    right: usize,
}

impl Group {
    /// So many stops, of which the first `old` are those there were: all that is known of how these
    /// answer each other stays. Returns the matrix and how long its rows are, for the caller to put
    /// in how the parting speed of each new row answers the pushes of those up to itself.
    pub fn grow(&mut self, old: usize, n: usize) -> (&mut [f64], usize) {
        if old == 0 {
            self.row = n.next_multiple_of(PAD);
            self.who.clear();
            self.a.clear();
        } else if n > self.row {
            // With room for some more.
            let (m, row) = (self.row, (n + n / 4).next_multiple_of(PAD));
            for (all, rows) in [(&mut self.a, old), (&mut self.l, self.who.len())] {
                let mut to = vec![0.0; n * row];
                for r in 0..rows {
                    to[r * row..][..m].copy_from_slice(&all[r * m..][..m]);
                }
                *all = to;
            }
            self.row = row;
        }
        self.n = n;
        self.a.resize(n * self.row, 0.0);
        if self.l.len() < n * self.row {
            self.l.resize(n * self.row, 0.0);
        }
        (&mut self.a, self.row)
    }
    /// That is done for all from number `old` on; the other half is its mirror image.
    pub fn ready(&mut self, old: usize) {
        let m = self.row;
        for r in old..self.n {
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
        self.push.resize(self.n.next_multiple_of(PAD), 0.0);
    }

    /// Find the pushes, to a speed of `fine`; returns whether they changed.
    #[inline(always)]
    fn find(&mut self, fine: f64) -> bool {
        let (n, m, all) = (self.n, self.row, self.push.len());
        let wrong = |push: f64, over: f64| push < 0.0 || over < -fine || push > 0.0 && over > fine;
        if (0..n).all(|i| !wrong(self.push[i], self.over[i])) {
            return false;
        }
        self.bare.clear();
        self.on.clear();
        for r in 0..n {
            let pushed = dot(&self.a[r * m..][..all], &self.push);
            self.bare.push(self.over[r] - pushed);
            self.push[r] = self.push[r].max(0.0);
            self.on.push(self.push[r] > 0.0);
        }
        self.factor();
        self.right = 0;
        // Those that began to push last and still do, and whether several may at once.
        let (mut newest, mut several) = (std::mem::take(&mut self.next), true);
        newest.clear();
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
                let new = newest.iter().position(|&k| k == i);
                if let (Some(k), 0.0) = (new, go) {
                    newest.swap_remove(k);
                    if newest.is_empty() && !several {
                        // Only rounding asked for it.
                        break;
                    }
                    several &= !newest.is_empty();
                }
                continue;
            }
            let (mut least, mut who) = (-fine, usize::MAX);
            for i in 0..n {
                if !self.on[i] {
                    self.over[i] = self.bare[i] + dot(&self.a[i * m..][..all], &self.push);
                    if self.over[i] < least {
                        (least, who) = (self.over[i], i);
                    }
                }
            }
            if who == usize::MAX {
                break;
            }
            newest.clear();
            newest.push(who);
            if several {
                let more = |&i: &usize| !self.on[i] && i != who && self.over[i] < NEARLY * least;
                newest.extend((0..n).filter(more));
            }
            for &i in &newest {
                self.on[i] = true;
                self.who.push(i);
                self.row(self.who.len() - 1);
            }
        }
        self.next = newest;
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
        self.right = self.right.min(r);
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
        self.half.truncate(self.right);
        self.half.resize(k.next_multiple_of(PAD), 0.0);
        for r in self.right..k {
            let mine = &self.l[r * m..][..m];
            // The rest of `half` is nothing yet.
            let all = r.next_multiple_of(PAD);
            let bare = self.bare[self.who[r]];
            self.half[r] = (-bare - dot(&mine[..all], &self.half[..all])) * mine[r];
        }
        self.right = k;
        self.y.clone_from(&self.half);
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
            let bare: Vec<f64> = (0..n).map(|_| 10.0 * r() - 5.0).collect();
            // They come in three lots, each on top of what the ones before have come to.
            let (mut old, mut push) = (0, vec![0.0; n]);
            for now in [n / 3, 1 + n / 3, n] {
                let (a, m) = g.grow(old, now);
                for i in old..now {
                    for j in 0..=i {
                        let w: f64 = line[i].iter().zip(&line[j]).map(|(a, b)| a * b).sum();
                        a[i * m + j] = w + if i == j { 1e-9 } else { 0.0 };
                    }
                }
                g.ready(old);
                let over =
                    |i: usize| bare[i] + (0..now).map(|j| g.a[i * m + j] * push[j]).sum::<f64>();
                let how: Vec<_> = (0..now).map(|i| (push[i], over(i))).collect();
                g.look(how.into_iter());
                solve(&mut g, fine);
                push[..now].copy_from_slice(&g.push[..now]);
                old = now;
            }
            let m = g.row;
            for i in 0..n {
                let over = bare[i] + dot(&g.a[i * m..][..g.push.len()], &g.push);
                let push = g.push[i];
                assert!(push >= 0.0 && over > -2.0 * fine, "{n}: {push} {over}");
                let slack = push * g.a[i * m + i] < fine || over < 2.0 * fine;
                assert!(slack, "{n}: {push} {over}");
            }
        }
    }
}
