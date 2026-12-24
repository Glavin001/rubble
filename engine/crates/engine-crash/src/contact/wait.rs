//! Things that can be left alone until they have moved enough against each other.
//!
//! How much two patches can have closed since some moment is how far their middles have moved
//! against each other, and how far the points of each can have gone about its middle. All that
//! are waiting are asked every step whether that uses up what they had, eight at a time, which
//! costs less than working out whom to ask. Two that a plane parts use it up only by what they
//! come together across that plane, so what slides past or goes away is left alone.

use crate::crew::Crew;
use crate::simd::{Wide, F8, L, V3};
use crate::wide;

/// The most the sums here can be off by rounding (m), while nothing has gone further than [`FAR`].
const ROUND: f32 = 2e-5;
/// How far anything may go before all is measured from anew (m).
pub const FAR: f64 = 16.0;

/// How each patch has moved (m): its middle's way against the drift, and how far its points can
/// have gone besides. One more stands still.
#[derive(Clone, Debug, Default)]
pub struct Ways {
    /// So far, in the step ahead, and by the end of that.
    pub gone: Vec<[f32; 4]>,
    pub goes: Vec<[f32; 4]>,
    pub next: Vec<[f32; 4]>,
}

impl Ways {
    pub fn new(n: usize) -> Self {
        let none = || vec![[0.0; 4]; n + 1];
        Ways {
            gone: none(),
            goes: none(),
            next: none(),
        }
    }
    /// How far patch `p` goes in the step ahead.
    #[inline]
    pub fn go(&mut self, p: usize, to: [f32; 4]) {
        self.goes[p] = to;
        for c in 0..4 {
            self.next[p][c] = self.gone[p][c] + to[c];
        }
    }
    /// The most two can close in the step ahead (m).
    #[inline]
    pub fn ahead(&self, (a, b): (u32, u32)) -> f32 {
        let (p, q) = (&self.goes[a as usize], &self.goes[b as usize]);
        length([p[0] - q[0], p[1] - q[1], p[2] - q[2]]) + p[3] + q[3] + ROUND
    }
}

fn length(d: [f32; 3]) -> f32 {
    (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).sqrt()
}

/// Eight that wait: which two patches each is of, how those stood to each other when it began to
/// wait or the way across the plane between them, and what they may come to; nothing waits in a
/// lane that has forever.
#[derive(Clone, Copy, Debug)]
pub struct Eight {
    who: [[u32; L]; 2],
    from: [F8; 3],
    /// Mask: `from` is a way.
    plane: F8,
    until: F8,
}

/// Eights that one core takes at a time.
const PIECE: usize = 256;

#[derive(Clone, Debug, Default)]
pub struct Waits {
    all: Vec<Eight>,
    spare: Vec<u32>,
    /// The eights that may hold one due before the next [`Waits::scan`].
    soon: Vec<u32>,
    is_soon: Vec<bool>,
    /// What each piece of a scan finds: eights for `soon`, and those due.
    desks: Vec<[Vec<u32>; 2]>,
}

impl Waits {
    /// One more, that is due at once.
    pub fn add(&mut self, a: u32, b: u32) -> u32 {
        let k = self.spare.pop().unwrap_or_else(|| {
            let k = (self.all.len() * L) as u32;
            self.all.push(Eight {
                who: [[0; L]; 2],
                from: [F8::ZERO; 3],
                plane: F8::ZERO,
                until: F8::all(f32::INFINITY),
            });
            self.is_soon.push(false);
            self.spare.extend((k + 1..k + L as u32).rev());
            k
        });
        let (e, l) = (&mut self.all[k as usize / L], k as usize % L);
        (e.who[0][l], e.who[1][l]) = (a, b);
        self.hurry(k);
        k
    }

    pub fn drop(&mut self, k: u32) {
        self.all[k as usize / L].until.0[k as usize % L] = f32::INFINITY;
        self.spare.push(k);
    }

    #[inline]
    pub fn who(&self, k: u32) -> (u32, u32) {
        let (e, l) = (&self.all[k as usize / L], k as usize % L);
        (e.who[0][l], e.who[1][l])
    }

    /// From now `k` can be left alone until its two have closed by `left`.
    #[inline]
    pub fn set(&mut self, k: u32, left: f32, w: &Ways) {
        let (e, l) = (&mut self.all[k as usize / L], k as usize % L);
        let (p, q) = (&w.gone[e.who[0][l] as usize], &w.gone[e.who[1][l] as usize]);
        for c in 0..3 {
            e.from[c].0[l] = p[c] - q[c];
        }
        e.plane.0[l] = 0.0;
        e.until.0[l] = left - ROUND + p[3] + q[3];
        self.list(k);
    }

    /// The same, where all of the first patch is further along `way` than all of the second by
    /// `left`: only coming together along it counts.
    pub fn part(&mut self, k: u32, way: [f32; 3], left: f32, w: &Ways) {
        let (e, l) = (&mut self.all[k as usize / L], k as usize % L);
        let (p, q) = (&w.gone[e.who[0][l] as usize], &w.gone[e.who[1][l] as usize]);
        let mut along = 0.0;
        for c in 0..3 {
            along += (p[c] - q[c]) * way[c];
            e.from[c].0[l] = way[c];
        }
        e.plane.0[l] = f32::from_bits(!0);
        e.until.0[l] = left - ROUND - along + p[3] + q[3];
        self.list(k);
    }

    /// `k` is due.
    pub fn hurry(&mut self, k: u32) {
        self.all[k as usize / L].until.0[k as usize % L] = f32::NEG_INFINITY;
        self.list(k);
    }
    #[inline]
    fn list(&mut self, k: u32) {
        let e = k as usize / L;
        if !std::mem::replace(&mut self.is_soon[e], true) {
            self.soon.push(e as u32);
        }
    }

    /// Whether `k` is due as things are now.
    pub fn is_due(&self, k: u32, w: &Ways) -> bool {
        let (e, l) = (&self.all[k as usize / L], k as usize % L);
        let (p, q) = (&w.gone[e.who[0][l] as usize], &w.gone[e.who[1][l] as usize]);
        let (d, f) = ([0, 1, 2].map(|c| p[c] - q[c]), e.from.map(|f| f.0[l]));
        let used = if e.plane.0[l].to_bits() == 0 {
            length([d[0] - f[0], d[1] - f[1], d[2] - f[2]])
        } else {
            -(d[0] * f[0] + d[1] * f[1] + d[2] * f[2])
        };
        used + p[3] + q[3] >= e.until.0[l]
    }

    /// Those due by the end of the step ahead. Until the next scan [`Waits::again`] finds all
    /// that may be due though the step ahead should come out up to `spare` longer.
    pub fn scan(&mut self, w: &Ways, spare: f32, due: &mut Vec<u32>, crew: &Crew) {
        for e in self.soon.drain(..) {
            self.is_soon[e as usize] = false;
        }
        due.clear();
        let all = &self.all;
        let pieces = all.len().div_ceil(PIECE);
        crew.desks(&mut self.desks, pieces, |k, [soon, due]| {
            soon.clear();
            due.clear();
            let from = k * PIECE;
            let some = &all[from..(from + PIECE).min(all.len())];
            scan(some, from, &w.next, spare, soon, due);
        });
        for [soon, some] in &self.desks[..pieces] {
            soon.iter().for_each(|&e| self.is_soon[e as usize] = true);
            self.soon.extend_from_slice(soon);
            due.extend_from_slice(some);
        }
    }

    /// Those due by now, or by the end of the step ahead.
    pub fn again(&self, w: &Ways, ahead: bool, due: &mut Vec<u32>) {
        due.clear();
        let ways = if ahead { &w.next } else { &w.gone };
        again(&self.all, &self.soon, ways, due);
    }
}

wide!(
    fn scan = scan_all(
        some: &[Eight],
        from: usize,
        ways: &[[f32; 4]],
        spare: f32,
        soon: &mut Vec<u32>,
        due: &mut Vec<u32>,
    )
);
wide!(
    fn again = again_all(all: &[Eight], soon: &[u32], ways: &[[f32; 4]], due: &mut Vec<u32>)
);

/// How much each has left once the patches have gone these ways. That it had enough up to the
/// start of the step ahead was seen before, and on the way from there to its end things are never
/// further than at the worse of the two.
#[inline(always)]
fn left<W: Wide>(e: &Eight, ways: &[[f32; 4]]) -> W {
    let (p, still) = W::rows(ways, &e.who[0]);
    let (q, more) = W::rows(ways, &e.who[1]);
    let (d, from) = (p - q, V3::load(&e.from));
    let far = d - from;
    let used = W::pick(W::load(&e.plane), -d.dot(from), far.dot(far).sqrt());
    W::load(&e.until) - used - still - more
}

#[inline(always)]
fn push<W: Wide>(e: usize, left: W, due: &mut Vec<u32>) {
    let mut bits = !W::bits(left.gt(W::zero())) & 0xff;
    while bits != 0 {
        due.push((e * L) as u32 + bits.trailing_zeros());
        bits &= bits - 1;
    }
}

#[inline(always)]
fn scan_all<W: Wide>(
    some: &[Eight],
    from: usize,
    ways: &[[f32; 4]],
    spare: f32,
    soon: &mut Vec<u32>,
    due: &mut Vec<u32>,
) {
    for (k, e) in (from..).zip(some) {
        let left = left::<W>(e, ways);
        if W::bits(left.gt(W::all(spare))) != 0xff {
            soon.push(k as u32);
            push(k, left, due);
        }
    }
}

#[inline(always)]
fn again_all<W: Wide>(all: &[Eight], soon: &[u32], ways: &[[f32; 4]], due: &mut Vec<u32>) {
    for &k in soon {
        push(k as usize, left::<W>(&all[k as usize], ways), due);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// One pair's patches move apart, another's together, a third's shake: only what can have
    /// closed is due, and what is taken out never is.
    #[test]
    fn only_what_can_have_closed_is_due() {
        let mut w = Ways::new(3);
        let mut s = Waits::default();
        let crew = Crew::new(2);
        let k: Vec<u32> = [(0, 1), (0, 2), (1, 2), (3, 3)]
            .map(|(a, b)| s.add(a, b))
            .to_vec();
        let mut due = Vec::new();
        s.scan(&w, 0.0, &mut due, &crew);
        assert_eq!(due, k, "new ones are due");
        k.iter().for_each(|&k| s.set(k, 0.01, &w));
        s.scan(&w, 0.0, &mut due, &crew);
        assert!(due.is_empty(), "{due:?}");
        // 1 and 2 go the same way by more than is left between them and 0.
        w.go(1, [0.02, 0.0, 0.0, 0.0]);
        w.go(2, [0.02, 0.0, 0.0, 0.0]);
        s.scan(&w, 0.0, &mut due, &crew);
        assert_eq!(due, [k[0], k[1]]);
        s.again(&w, false, &mut due);
        assert!(due.is_empty(), "nothing has moved yet: {due:?}");
        // Its points can meet each other though it goes nowhere.
        w.go(3, [5.0, 0.0, 0.0, 0.006]);
        s.scan(&w, 0.0, &mut due, &crew);
        assert_eq!(due, [k[0], k[1], k[3]]);
        s.drop(k[3]);
        k[..3].iter().for_each(|&k| s.hurry(k));
        s.scan(&w, 0.0, &mut due, &crew);
        assert_eq!(due, [k[0], k[1], k[2]]);
        // Parted by a plane, only what comes nearer counts, not what slides.
        w.gone[0] = [3.0, 0.0, 0.0, 0.0];
        for (n, way) in [[1.0, 0.0], [-1.0, 0.0], [0.0, 1.0]].iter().enumerate() {
            s.part(k[0], [way[0], way[1], 0.0], 0.01, &w);
            s.set(k[1], 0.1, &w);
            s.set(k[2], 0.1, &w);
            w.go(0, [0.0; 4]);
            s.scan(&w, 0.0, &mut due, &crew);
            assert_eq!(due, if n == 0 { vec![k[0]] } else { vec![] });
        }
    }
}
