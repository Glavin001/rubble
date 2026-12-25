//! Several cores at one job.
//!
//! A job is cut into pieces the same way however many cores there are, each piece writes only
//! what is its own, and what the pieces found is put together in their order. So a run ends the
//! same to the last bit on one core or twenty.

use std::cell::UnsafeCell;
use std::marker::PhantomData;
use std::ops::Range;
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering::*};
use std::sync::Arc;
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

type Job = *const (dyn Fn(usize) + Sync);

/// What the crew works from.
struct Desk {
    /// The job and how many pieces it has. Only the caller writes them, while no hand works.
    job: UnsafeCell<Option<(Job, usize)>>,
    /// Jobs given out so far, the next piece in each one's share, and the hands not yet done.
    given: AtomicUsize,
    next: Vec<Next>,
    busy: AtomicUsize,
    asleep: AtomicUsize,
    failed: AtomicBool,
    over: AtomicBool,
}

/// By itself in a line of cache.
#[derive(Default)]
#[repr(align(128))]
struct Next(AtomicUsize);

// The job is written before `given` rises and read after, and lives until `busy` is 0.
unsafe impl Send for Desk {}
unsafe impl Sync for Desk {}

impl Desk {
    /// Do your own share, then what is left of the others'. The same pieces fall to the same core
    /// every time, so what they work on is mostly in its cache already.
    fn work(&self, me: usize, job: &(dyn Fn(usize) + Sync), pieces: usize) {
        let n = self.next.len();
        for whose in (0..n).map(|d| (me + d) % n) {
            let end = pieces * (whose + 1) / n;
            loop {
                let k = self.next[whose].0.fetch_add(1, Relaxed);
                if k >= end {
                    break;
                }
                job(k);
            }
        }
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
            seen += 1;
            if self.over.load(Acquire) {
                return;
            }
            let (job, pieces) = unsafe { (*self.job.get()).expect("a job was given") };
            let did = catch_unwind(AssertUnwindSafe(|| self.work(me, unsafe { &*job }, pieces)));
            if did.is_err() {
                self.failed.store(true, Relaxed);
            }
            self.busy.fetch_sub(1, Release);
        }
    }
}

/// How long a hand looks for a job before it goes to sleep: longer than a step. To wake one takes
/// a tenth of a millisecond.
const PATIENCE: Duration = Duration::from_millis(2);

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
            job: UnsafeCell::new(None),
            given: AtomicUsize::new(0),
            next: (0..cores.max(1)).map(|_| Next::default()).collect(),
            busy: AtomicUsize::new(0),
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

    fn ring(&self) {
        self.desk.given.fetch_add(1, SeqCst);
        if self.desk.asleep.load(SeqCst) > 0 {
            self.hands.iter().for_each(|h| h.thread().unpark());
        }
    }

    /// Do `job` for every number below `pieces`, in no order. Returns when all are done.
    pub fn each(&self, pieces: usize, job: impl Fn(usize) + Sync) {
        if self.hands.is_empty() || pieces < 2 {
            return (0..pieces).for_each(job);
        }
        let desk = &*self.desk;
        let job: &(dyn Fn(usize) + Sync) = &job;
        // Its life is the call's: nobody touches it after `busy` is 0, which this waits for.
        let far = unsafe { std::mem::transmute::<&(dyn Fn(usize) + Sync), Job>(job) };
        unsafe { *desk.job.get() = Some((far, pieces)) };
        for (k, next) in desk.next.iter().enumerate() {
            next.0.store(pieces * k / desk.next.len(), Relaxed);
        }
        desk.busy.store(self.hands.len(), Relaxed);
        self.ring();
        let did = catch_unwind(AssertUnwindSafe(|| desk.work(0, job, pieces)));
        let mut tries = 0u32;
        while desk.busy.load(Acquire) > 0 {
            tries += 1;
            // More hands than cores: let them have this one.
            if tries.is_multiple_of(1 << 16) {
                thread::yield_now();
            }
            std::hint::spin_loop();
        }
        if let Err(e) = did {
            std::panic::resume_unwind(e);
        }
        assert!(!desk.failed.swap(false, Relaxed), "a piece of a job failed");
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
        self.ring();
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

    #[test]
    #[should_panic]
    fn a_failure_is_not_lost() {
        Crew::new(3).each(50, |k| assert!(k != 31));
    }
}
