//! Which things are tied to each other by the pairs that push on them, found by several cores.

use crate::crew::Crew;
use std::sync::atomic::{AtomicU32, Ordering::Relaxed};

/// Each thing leads to a lower one of its group, or to itself: the lowest of all, whatever order
/// they were tied in.
#[derive(Debug, Default)]
pub struct Tied {
    up: Vec<AtomicU32>,
}

impl Clone for Tied {
    fn clone(&self) -> Self {
        Tied::default()
    }
}

impl Tied {
    /// None of `n` things is tied to another.
    pub fn clear(&mut self, n: usize, crew: &Crew) {
        self.up.resize_with(n, AtomicU32::default);
        crew.chunks(&mut self.up, PIECE, |k, some| {
            for (i, up) in (k * PIECE..).zip(some) {
                *up.get_mut() = i as u32;
            }
        });
    }
    /// The lowest of the group of `i`, so far.
    pub fn top(&self, mut i: u32) -> u32 {
        loop {
            let up = self.up[i as usize].load(Relaxed);
            if up == i {
                return i;
            }
            // Lead on past the next: shorter, and still down the same way.
            let next = self.up[up as usize].load(Relaxed);
            if next != up {
                self.up[i as usize].fetch_min(next, Relaxed);
            }
            i = up;
        }
    }
    /// These two are in one group.
    pub fn tie(&self, mut a: u32, mut b: u32) {
        loop {
            (a, b) = (self.top(a), self.top(b));
            if a == b {
                return;
            }
            let (low, high) = (a.min(b), a.max(b));
            // Unless another core has just led it elsewhere.
            let up = &self.up[high as usize];
            if up.compare_exchange(high, low, Relaxed, Relaxed).is_ok() {
                return;
            }
        }
    }
}

const PIECE: usize = 1024;

#[cfg(test)]
mod tests {
    use super::*;

    /// Tied by several cores at once, all of a chain are in one group, and no others.
    #[test]
    fn what_is_tied_is_together() {
        let (n, step) = (30_000u32, 3);
        let crew = Crew::new(4);
        let mut all = Tied::default();
        for _ in 0..20 {
            all.clear(n as usize, &crew);
            crew.each((n - step) as usize, |k| {
                // In an order that has nothing to do with the chain.
                let i = (k as u64 * 7919 % (n - step) as u64) as u32;
                all.tie(i + step, i);
            });
            assert!((0..n).all(|i| all.top(i) == i % step));
        }
    }
}
