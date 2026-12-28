//! Several cores at one job.
//!
//! A job is cut into pieces the same way however many cores there are, each piece writes only
//! what is its own, and what the pieces found is put together in their order. So a run ends the
//! same to the last bit on one core or twenty.

use std::cell::Cell;
use std::marker::PhantomData;
use std::ops::Range;
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, AtomicUsize, Ordering::*};
use std::sync::{Arc, OnceLock};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

type Job<'a> = &'a (dyn Fn(usize) + Sync);

/// What the crew works from.
///
/// Nobody waits for a hand that has not come: whoever has a piece holds the job up until it is
/// done, but one that the system has put aside, because another program wants its core, only finds
/// the job gone. (To wait for all to report made three cores twelve times as slow as one there.)
struct Desk {
    /// The job, as the two halves of its address, and how many pieces it has. A hand may read them
    /// while the next job is written, so it goes by them only once it has got a piece.
    job: [AtomicUsize; 2],
    pieces: AtomicUsize,
    /// Which job it is, counted from the first.
    given: AtomicU32,
    shares: Vec<Share>,
    /// Pieces done.
    done: AtomicUsize,
    asleep: AtomicUsize,
    failed: AtomicBool,
    over: AtomicBool,
}

/// One core's share of a job: which job, and how many pieces nobody has taken yet. By itself in a
/// line of cache.
#[derive(Default)]
#[repr(align(128))]
struct Share(AtomicU64);

impl Share {
    fn word(which: u32, left: usize) -> u64 {
        (which as u64) << 32 | left as u64
    }
    /// Take some of what is left, less the less there is: how many were left, and how many of
    /// those are taken. None if none are, or if that job is over.
    fn take(&self, which: u32) -> Option<(usize, usize)> {
        let mut word = self.0.load(Acquire);
        loop {
            let left = (word & u32::MAX as u64) as usize;
            if (word >> 32) as u32 != which || left == 0 {
                return None;
            }
            let some = left.div_ceil(8);
            let to = Share::word(which, left - some);
            match self.0.compare_exchange_weak(word, to, AcqRel, Acquire) {
                Ok(_) => return Some((left, some)),
                Err(now) => word = now,
            }
        }
    }
}

impl Desk {
    /// Do your own share, then what is left of the others'. The same pieces fall to the same core
    /// every time, so what they work on is mostly in its cache already.
    fn work(&self, me: usize, which: u32) -> thread::Result<()> {
        let job = self.job.each_ref().map(|j| j.load(Acquire));
        let pieces = self.pieces.load(Acquire);
        let n = self.shares.len();
        let mut fared = Ok(());
        for whose in (0..n).map(|d| (me + d) % n) {
            let (end, taken) = (pieces * (whose + 1) / n, Cell::new(0));
            let did = catch_unwind(AssertUnwindSafe(|| {
                while let Some((left, some)) = self.shares[whose].take(which) {
                    taken.set(taken.get() + some);
                    // With a piece of it in hand the job is this one, and lives until that is done.
                    let job = unsafe { std::mem::transmute::<[usize; 2], Job>(job) };
                    (end - left..end - left + some).for_each(job);
                }
            }));
            if taken.get() > 0 {
                if did.is_err() {
                    self.failed.store(true, Relaxed);
                }
                self.done.fetch_add(taken.get(), Release);
            }
            fared = fared.and(did);
        }
        fared
    }
    /// What a hand does all day.
    fn serve(&self, me: usize) {
        let mut seen = 0;
        loop {
            let (mut looks, mut since) = (0u32, None);
            while self.given.load(Acquire) == seen {
                looks = looks.wrapping_add(1);
                if !looks.is_multiple_of(1024)
                    || since.get_or_insert_with(Instant::now).elapsed() < PATIENCE
                {
                    std::hint::spin_loop();
                    continue;
                }
                self.asleep.fetch_add(1, SeqCst);
                if self.given.load(SeqCst) == seen {
                    thread::park();
                }
                self.asleep.fetch_sub(1, SeqCst);
            }
            if self.over.load(Acquire) {
                return;
            }
            // It may have slept through some.
            seen = self.given.load(Acquire);
            // The caller hears of a failure from `failed`.
            let _ = self.work(me, seen);
        }
    }
}

/// How long a hand looks for a job before it goes to sleep: longer than a step. To wake one takes
/// a tenth of a millisecond.
const PATIENCE: Duration = Duration::from_millis(2);

/// A job of so many µs is not worth handing out. (To do so with every turn of the stops of a
/// head-on, 20 to 70 µs each, made four cores a sixth slower than one there.)
const SMALL: usize = 150;

/// The caller's core and some others.
pub struct Crew {
    desk: Arc<Desk>,
    hands: Vec<JoinHandle<()>>,
}

impl Default for Crew {
    fn default() -> Self {
        Crew::new(1)
    }
}

impl Crew {
    /// `cores` of them, the caller's among them.
    pub fn new(cores: usize) -> Self {
        let desk = Arc::new(Desk {
            job: Default::default(),
            pieces: AtomicUsize::new(0),
            given: AtomicU32::new(0),
            shares: (0..cores.max(1)).map(|_| Share::default()).collect(),
            done: AtomicUsize::new(0),
            asleep: AtomicUsize::new(0),
            failed: AtomicBool::new(false),
            over: AtomicBool::new(false),
        });
        let hands = (1..cores)
            .map(|me| {
                let desk = desk.clone();
                thread::spawn(move || desk.serve(me))
            })
            .collect();
        Crew { desk, hands }
    }
    pub fn cores(&self) -> usize {
        self.hands.len() + 1
    }

    /// Who should do a job that would take one core so many µs: only one if it is small. The
    /// others take some µs each to come, and what they wrote as many to get back.
    pub fn over(&self, us: usize) -> &Crew {
        static ALONE: OnceLock<Crew> = OnceLock::new();
        match us < SMALL {
            true => ALONE.get_or_init(Crew::default),
            false => self,
        }
    }

    /// Call the hands to a job.
    fn ring(&self, which: u32) {
        self.desk.given.store(which, SeqCst);
        if self.desk.asleep.load(SeqCst) > 0 {
            self.hands.iter().for_each(|h| h.thread().unpark());
        }
    }
    fn next(&self) -> u32 {
        self.desk.given.load(Relaxed).wrapping_add(1)
    }

    /// Do `job` for every number below `pieces`, in no order. Returns when all are done.
    pub fn each(&self, pieces: usize, job: impl Fn(usize) + Sync) {
        if self.hands.is_empty() || pieces < 2 {
            return (0..pieces).for_each(job);
        }
        let (desk, n, which) = (&*self.desk, self.cores(), self.next());
        assert!(pieces <= u32::MAX as usize, "a job of {pieces} pieces");
        // Its life is the call's: nobody touches it once all pieces are done, which this waits for.
        let far = unsafe { std::mem::transmute::<Job, [usize; 2]>(&job) };
        (0..2).for_each(|k| desk.job[k].store(far[k], Relaxed));
        desk.pieces.store(pieces, Relaxed);
        desk.done.store(0, Relaxed);
        for (k, share) in desk.shares.iter().enumerate() {
            let own = pieces * (k + 1) / n - pieces * k / n;
            share.0.store(Share::word(which, own), Release);
        }
        self.ring(which);
        let did = desk.work(0, which);
        let mut tries = 0u32;
        while desk.done.load(Acquire) < pieces {
            tries += 1;
            // Whoever has the last piece may be waiting for this very core.
            if tries.is_multiple_of(1 << 14) {
                thread::yield_now();
            }
            std::hint::spin_loop();
        }
        let failed = desk.failed.swap(false, Relaxed);
        if let Err(e) = did {
            std::panic::resume_unwind(e);
        }
        assert!(!failed, "a piece of a job failed");
    }

    /// `job` for every piece of `all`, `size` long but for the last, with its number.
    pub fn chunks<T: Send>(
        &self,
        all: &mut [T],
        size: usize,
        job: impl Fn(usize, &mut [T]) + Sync,
    ) {
        let n = all.len();
        let all = Split::new(all);
        self.each(n.div_ceil(size), |k| {
            // Pieces do not overlap.
            job(k, unsafe { all.range(k * size..((k + 1) * size).min(n)) });
        });
    }

    /// `job` for every piece, each with a desk of its own to put what it finds on.
    pub fn desks<T: Default + Send>(
        &self,
        desks: &mut Vec<T>,
        pieces: usize,
        job: impl Fn(usize, &mut T) + Sync,
    ) {
        if desks.len() < pieces {
            desks.resize_with(pieces, T::default);
        }
        self.chunks(&mut desks[..pieces], 1, |k, desk| job(k, &mut desk[0]));
    }
}

impl Drop for Crew {
    fn drop(&mut self) {
        self.desk.over.store(true, Release);
        self.ring(self.next());
        for h in self.hands.drain(..) {
            let _ = h.join();
        }
    }
}

/// A slice that the pieces of a job write to, each in places no other touches.
pub struct Split<'a, T> {
    at: *mut T,
    n: usize,
    life: PhantomData<&'a mut [T]>,
}

unsafe impl<T: Send> Sync for Split<'_, T> {}

impl<'a, T> Split<'a, T> {
    pub fn new(all: &'a mut [T]) -> Self {
        Split {
            at: all.as_mut_ptr(),
            n: all.len(),
            life: PhantomData,
        }
    }
    pub(crate) fn len(&self) -> usize {
        self.n
    }
    /// # Safety
    /// No other piece may use this place.
    #[inline(always)]
    #[allow(clippy::mut_from_ref)]
    pub unsafe fn at(&self, i: usize) -> &mut T {
        assert!(i < self.n);
        &mut *self.at.add(i)
    }
    /// # Safety
    /// No other piece may use these places.
    #[inline(always)]
    #[allow(clippy::mut_from_ref)]
    pub unsafe fn range(&self, r: Range<usize>) -> &mut [T] {
        assert!(r.start <= r.end && r.end <= self.n);
        std::slice::from_raw_parts_mut(self.at.add(r.start), r.len())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Every piece is done once, job after job, also after the hands have gone to sleep.
    #[test]
    fn every_piece_is_done_once() {
        for cores in [1, 2, 5] {
            let crew = Crew::new(cores);
            let mut all = vec![0u32; 1000];
            for round in 1..=300u32 {
                crew.chunks(&mut all, 7, |_, some| some.iter_mut().for_each(|a| *a += 1));
                assert!(all.iter().all(|&a| a == round));
                if round % 100 == 0 {
                    thread::sleep(2 * PATIENCE);
                }
            }
        }
    }

    /// Many short jobs, with far more hands than there are cores: whoever is late must neither do
    /// a piece of a job that is over nor hold up the next.
    #[test]
    fn who_is_late_finds_the_job_gone() {
        let crew = Crew::new(4 * thread::available_parallelism().map_or(4, |n| n.get()));
        let mut all = vec![0u32; 61];
        for round in 1..=20_000u32 {
            let pieces = 1 + round as usize % all.len();
            all.fill(0);
            crew.chunks(&mut all[..pieces], 1, |k, one| one[0] += round ^ k as u32);
            let right = |(k, &a): (usize, &u32)| a == if k < pieces { round ^ k as u32 } else { 0 };
            assert!(all.iter().enumerate().all(right), "job {round}: {all:?}");
        }
    }

    #[test]
    #[should_panic]
    fn a_failure_is_not_lost() {
        Crew::new(3).each(50, |k| assert!(k != 31));
    }
}
