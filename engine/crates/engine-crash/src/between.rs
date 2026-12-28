//! Things that push two others against each other: mounts, webs, spots.
//!
//! What each pushes with is worked out by as many cores as there are. It is put on them by one, in
//! the same order every time, so the sums come out the same to the last bit.

use crate::crew::{Crew, Split};
use crate::sheet::Tally;
use glam::DVec3;

/// A push on the second of two things and its opposite on the first, and what turns each about its
/// own centre (N, N m).
#[derive(Clone, Copy, Debug, Default)]
pub struct Push {
    pub force: DVec3,
    pub turns: [DVec3; 2],
}

/// How many one core takes at a time.
const PIECE: usize = 32;

#[derive(Clone, Debug, Default)]
pub struct Pushes {
    each: Vec<Push>,
    tallies: Vec<Tally>,
}

impl Pushes {
    /// Work out `one` push for each of `all`.
    pub fn of<T: Send>(
        &mut self,
        all: &mut [T],
        crew: &Crew,
        one: impl Fn(&mut T, &mut Tally) -> Push + Sync,
    ) -> Tally {
        self.each.resize(all.len(), Push::default());
        self.tallies
            .resize(all.len().div_ceil(PIECE), Tally::default());
        let (each, tallies) = (Split::new(&mut self.each), Split::new(&mut self.tallies));
        crew.chunks(all, PIECE, |k, some| {
            // Each has a place of its own.
            let to = unsafe { each.range(k * PIECE..k * PIECE + some.len()) };
            let mut tally = Tally::default();
            for (t, to) in some.iter_mut().zip(to) {
                *to = one(t, &mut tally);
            }
            unsafe { *tallies.at(k) = tally };
        });
        let mut sum = Tally::default();
        self.tallies.iter().for_each(|t| sum.add(t));
        sum
    }
    /// They, in the order of what they are for.
    pub fn each(&self) -> &[Push] {
        &self.each
    }
}
