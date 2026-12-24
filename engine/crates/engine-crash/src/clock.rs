//! Where a run's time goes.

use std::time::Instant;

/// A part of a step.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Stage {
    /// Sheets and their creases.
    Sheets,
    Beams,
    Mounts,
    /// Moving points and frames on.
    Move,
    /// Finding which pairs are near.
    Find,
    /// Pushing what is within its thickness.
    Press,
    /// Which pairs would cross, and the impulses that stop them.
    Check,
    Stop,
    /// Booking what contact did.
    Settle,
    /// The energy account.
    Account,
    /// Loads on joints, and what lets go.
    Joints,
}

const STAGES: usize = Stage::Joints as usize + 1;
const NAMES: [&str; STAGES] = [
    "sheets", "beams", "mounts", "move", "find", "press", "check", "stop", "settle", "account",
    "joints",
];

/// A stopwatch with a total for each stage.
#[derive(Clone, Debug)]
pub struct Clock {
    spent: [f64; STAGES],
    last: Instant,
}

impl Default for Clock {
    fn default() -> Self {
        Clock {
            spent: [0.0; STAGES],
            last: Instant::now(),
        }
    }
}

impl Clock {
    /// From here on it is the next stage's time.
    #[inline]
    pub fn start(&mut self) {
        self.last = Instant::now();
    }
    /// What has passed since the last call was this stage's.
    #[inline]
    pub fn lap(&mut self, was: Stage) {
        let now = Instant::now();
        self.spent[was as usize] += (now - self.last).as_secs_f64();
        self.last = now;
    }
    /// Each stage's name and total (s).
    pub fn spent(&self) -> impl Iterator<Item = (&'static str, f64)> + '_ {
        NAMES.into_iter().zip(self.spent)
    }
}
