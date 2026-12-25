//! Adding up what many pairs give to the things they touch, so that several cores can.
//!
//! Each piece of work writes down what it gives and to whom. Then the things take what is due to
//! them, from one piece after the other: every sum is added up in the same order however many
//! cores there are.

use crate::crew::Crew;
use std::ops::Range;

#[derive(Clone, Debug)]
pub struct Dues<T> {
    who: Vec<u32>,
    what: Vec<T>,
    /// The lowest and highest of whom.
    from: u32,
    to: u32,
}

impl<T> Default for Dues<T> {
    fn default() -> Self {
        Dues {
            who: Vec::new(),
            what: Vec::new(),
            from: u32::MAX,
            to: 0,
        }
    }
}

impl<T> Dues<T> {
    pub fn clear(&mut self) {
        self.who.clear();
        self.what.clear();
        (self.from, self.to) = (u32::MAX, 0);
    }
    #[inline]
    pub fn add(&mut self, who: u32, what: T) {
        self.who.push(who);
        self.what.push(what);
        (self.from, self.to) = (self.from.min(who), self.to.max(who));
    }
    /// What is due to these, in the order it was written down.
    #[inline]
    pub fn of<'a>(&'a self, own: &Range<usize>) -> impl Iterator<Item = (usize, &'a T)> {
        let own = own.start as u32..own.end as u32;
        let any = self.from < own.end && self.to >= own.start;
        let who = if any { &self.who[..] } else { &[] };
        who.iter()
            .zip(&self.what)
            .filter(move |(i, _)| own.contains(i))
            .map(|(&i, t)| (i as usize, t))
    }
}

/// Things that one core takes at a time.
const PIECE: usize = 1024;

/// Have `take` see to all of `n` things, some at a time.
pub fn pay(n: usize, crew: &Crew, take: impl Fn(Range<usize>) + Sync) {
    crew.each(n.div_ceil(PIECE), |k| {
        take(k * PIECE..((k + 1) * PIECE).min(n))
    });
}
