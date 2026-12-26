//! The strips of a member's cross-section, eight at a time: each stretches, yields and folds
//! along the member by itself, and carries its part of the shear that twisting makes.
//!
//! Metal that yields before it buckles hardens, so it squashes evenly, until folding has become
//! cheaper: then one fold takes all the rest while the metal around it springs back. That is
//! what makes a hinge in a bent tube one fold long, however long the pieces it is reckoned in.

use crate::fold;
use crate::material::{Material, SMOOTH, SPRINGY};
use crate::section::{Shape, Strip};
use crate::simd::{Plain, Wide, F8, L};

/// Eight strips as they were made.
#[derive(Clone, Copy, Debug)]
pub struct Strips {
    /// Place in the section (m), share of its area, and shear strain for a unit twist.
    y: F8,
    z: F8,
    share: F8,
    shear: F8,
    /// Folding: where it starts and its mean stress when slow (Pa), and how many folds long the
    /// slice is.
    peak: F8,
    mean: F8,
    folds: F8,
}

/// Eight strips as they are now: what every step needs.
#[derive(Clone, Copy, Debug)]
struct Fibers {
    /// Length now over length at rest by its place, and how much of its stiffness folding has
    /// left it.
    ///
    /// Inside a sharp bend a strip's place may leave it less than no length. From where its folds
    /// are packed its strain goes on evenly, so what it pushes with is always what squashing it
    /// takes. Were it held at that length instead, it would push and never be paid for it.
    ///
    /// A strip folded to a quarter would be 16 times as stiff for its rest length, and no step
    /// could carry it. Its folds spring instead, so it is never stiffer than it began.
    stretch: F8,
    firm: F8,
    /// Elastic strain, along and in shear.
    give: F8,
    skew: F8,
    /// How far it has shortened in folds, the stress any more of that would take, and the yield
    /// stress.
    gone: F8,
    ease: F8,
    yield_pa: F8,
    /// The stresses.
    pull: F8,
    rub: F8,
}

/// What only matters once they give way: how far their metal has squashed, their plastic strain
/// so far and the hardening slope there.
#[derive(Clone, Copy, Debug)]
struct Worked {
    squash: F8,
    sum: F8,
    slope: F8,
}

/// What a new pose would make of eight strips.
#[derive(Clone, Copy, Debug)]
pub struct Now {
    stretch: F8,
    firm: F8,
    give: F8,
    skew: F8,
    pull: F8,
    rub: F8,
    /// How much of its stiffness meets a little more stretch: all while it springs, next to
    /// nothing while it flows or folds.
    left: F8,
    /// Shortened in folds, flowed along and flowed in shear.
    fold: F8,
    flowed: F8,
    sheared: F8,
}

impl Now {
    pub const NONE: Now = Now {
        stretch: F8::ZERO,
        firm: F8::ZERO,
        give: F8::ZERO,
        skew: F8::ZERO,
        pull: F8::ZERO,
        rub: F8::ZERO,
        left: F8::ZERO,
        fold: F8::ZERO,
        flowed: F8::ZERO,
        sheared: F8::ZERO,
    };
}

/// One place along a member where its strips are followed.
#[derive(Clone, Debug)]
pub struct Slice {
    fibers: Vec<Fibers>,
    worked: Vec<Worked>,
    /// Smoothed strain rates (1/s): of plastic flow, and in the folds for a shortening of 1.
    rate: f32,
    fold_rate: f32,
    pace: f32,
    material: u16,
    gave: bool,
}

/// How a slice is stretched and twisted, and how stiff its metal is.
pub struct Pose {
    /// Length over rest length on the stations' line, and how that changes along z and y (1/m).
    pub stretch: f32,
    pub by_z: f32,
    pub by_y: f32,
    /// How much further it twisted since the last step (rad).
    pub twist: f32,
    /// Moduli (Pa).
    pub young: f32,
    pub shear: f32,
    /// The most of them that is left of each strip's.
    pub worn: f32,
}

/// How long a strip is, of its length at rest, once its folds are packed.
const PACKED: f32 = 1.0 - fold::PACKED as f32;

/// What a slice answers, for each m³ of metal: the work a change of `stretch`, `by_z`, `by_y`
/// and twist takes; and whether any strip flowed or folded.
#[derive(Clone, Copy, Debug, Default)]
pub struct Answer {
    pub pull: f64,
    pub by_z: f64,
    pub by_y: f64,
    pub twist: f64,
    pub gave: bool,
}

impl Strips {
    /// `per_twist` turns the strips' shear for a radian a metre into shear for a radian.
    pub fn of(shape: &Shape, per_twist: f64) -> Vec<Strips> {
        let one = |c: &[Strip]| {
            let mut f = Strips {
                y: F8::ZERO,
                z: F8::ZERO,
                share: F8::ZERO,
                shear: F8::ZERO,
                peak: F8::all(f32::MAX),
                mean: F8::all(f32::MAX),
                folds: F8::all(1.0),
            };
            for (i, s) in c.iter().enumerate() {
                (f.y.0[i], f.z.0[i]) = (s.at.x as f32, s.at.y as f32);
                f.share.0[i] = s.share as f32;
                f.shear.0[i] = (s.shear * per_twist) as f32;
                f.folds.0[i] = s.folds as f32;
                f.peak.0[i] = s.law.peak as f32;
                f.mean.0[i] = s.law.mean as f32;
            }
            f
        };
        shape.strips.chunks(L).map(one).collect()
    }
}

impl Slice {
    /// `length` is how much member it stands for (m).
    pub fn new(shape: &Shape, strips: &[Strips], m: &Material, material: u16, length: f64) -> Self {
        let (zero, one) = (F8::ZERO, F8::all(1.0));
        let (y0, slope) = m.flow.at(0.0);
        let fibers = strips.iter().map(|s| Fibers {
            stretch: one,
            firm: one,
            give: zero,
            skew: zero,
            gone: zero,
            ease: s.peak,
            yield_pa: F8::all(y0),
            pull: zero,
            rub: zero,
        });
        let fresh = Worked {
            squash: zero,
            sum: zero,
            slope: F8::all(slope),
        };
        let width = shape.strips.iter().map(|s| s.share * s.width).sum::<f64>();
        Slice {
            fibers: fibers.collect(),
            worked: vec![fresh; strips.len()],
            rate: 0.0,
            fold_rate: 0.0,
            pace: (fold::RATE * length / width) as f32,
            material,
            gave: false,
        }
    }

    /// The most any strip has flowed.
    pub fn strain(&self, strips: &[Strips]) -> f32 {
        let all = self.worked.iter().zip(strips).flat_map(|(f, s)| {
            let (s, w) = (f.sum.0, s.share.0);
            (0..L).map(move |i| if w[i] > 0.0 { s[i] } else { 0.0 })
        });
        all.fold(0.0, f32::max)
    }
    /// The most any strip has folded, as a share of its length.
    pub fn folded(&self) -> f32 {
        let all = self.fibers.iter().flat_map(|f| f.gone.0);
        1.0 - (-all.fold(0.0, f32::max)).exp()
    }

    /// Its metal is `stiff` times as stiff as it is, now and before, and folds and turns had `left`
    /// that much of it; `short` as in [`Span`](crate::span::Span). Its strips hold what they held,
    /// but for what they would have to spring too far for: that, for each m³ and over the
    /// stiffness `young`.
    pub fn refit(
        &mut self,
        strips: &[Strips],
        stiff: [f64; 2],
        left: [f64; 2],
        short: f64,
        shear: f32,
    ) -> f64 {
        let mut let_go = 0.0;
        for (f, c) in self.fibers.iter_mut().zip(strips) {
            for i in 0..L {
                let (long, was) = (f.stretch.0[i].max(PACKED), f.firm.0[i]);
                let more = (left[1] / left[0]).max(1.0) as f32;
                let firm = (was * more).min(long * long).min((left[1] * short) as f32);
                let (k0, k1) = (stiff[0] as f32 * was, stiff[1] as f32 * firm);
                // Shear is as hard on it as √3 times the pull.
                let (e, t) = (f.give.0[i], f.skew.0[i]);
                let hard = (e * e + 3.0 * (shear * t).powi(2)).sqrt();
                let by = (k0 / k1).sqrt().min(SPRINGY / hard.max(f32::MIN_POSITIVE));
                let held = 0.5 * (e * e + shear * t * t) * c.share.0[i];
                let_go += (held * (k0 - k1 * by * by)) as f64;
                f.firm.0[i] = firm;
                (f.give.0[i], f.skew.0[i]) = (e * by, t * by);
                let less = k1 * by / k0;
                (f.pull.0[i], f.rub.0[i]) = (f.pull.0[i] * less, f.rub.0[i] * less);
            }
        }
        let_go
    }
    /// In the pose it has settled in, for each m³: the work a change of `stretch`, `by_z` and
    /// `by_y` takes, and how fast that rises with them while it springs. `young`: of its metal.
    pub fn stands(&self, strips: &[Strips], young: f64) -> ([f64; 3], [[f64; 3]; 3]) {
        let (mut push, mut stiff) = ([0.0; 3], [[0.0; 3]; 3]);
        for (f, c) in self.fibers.iter().zip(strips) {
            for i in 0..L {
                let of = |v: &F8| v.0[i] as f64;
                let long = of(&f.stretch).max(PACKED as f64);
                let at = [1.0, of(&c.z), of(&c.y)].map(|b| b / long);
                let k = young * of(&f.firm) - of(&f.pull);
                for a in 0..3 {
                    push[a] += of(&c.share) * of(&f.pull) * at[a];
                    (0..3).for_each(|b| stiff[a][b] += of(&c.share) * k * at[a] * at[b]);
                }
            }
        }
        (push, stiff)
    }

    /// What it would answer in a new pose, and in `now` what that would make of its strips.
    /// Nothing is settled until [`Slice::settle`].
    #[inline(always)]
    pub(crate) fn try_out<W: Wide>(
        &mut self,
        strips: &[Strips],
        p: &Pose,
        now: &mut [Now; MOST],
    ) -> Answer {
        let (zero, one) = (W::zero(), W::all(1.0));
        let mut sums = [zero; 4];
        self.gave = false;
        for (k, (f, n)) in self.fibers.iter().zip(now).enumerate() {
            let c = &strips[k];
            let (y, z) = (W::load(&c.y), W::load(&c.z));
            let packed = W::all(PACKED);
            let (was, to) = (W::load(&f.stretch), z * p.by_z + y * p.by_y + p.stretch);
            let (from, long) = (was.max(packed), to.max(packed));
            let squashed = (to.min(packed) - was.min(packed)) * (1.0 / PACKED);
            let give = W::load(&f.give) + (long - from) * 2.0 / (long + from) + squashed;
            let skew = W::load(&f.skew) + W::load(&c.shear) * p.twist;
            let firm = W::load(&f.firm).min(long * long).min(W::all(p.worn));
            let (young, shear) = (firm * p.young, firm * p.shear);
            let (s, t) = (give * young, skew * shear);
            let limit = W::load(&f.yield_pa).min(young * SPRINGY);
            // Pulled metal has nothing to unfold unless it folded before.
            let gone = W::load(&f.gone);
            let fold = W::pick(s.gt(gone * f32::MAX), zero, s.abs());
            let past = W::any((s * s + t * t * 3.0).gt(limit * limit))
                || W::any(fold.gt(W::load(&f.ease)));
            let (s, t) = if past {
                self.gave = true;
                let pulled = s.gt(zero);
                let room = W::pick(pulled, gone, W::all(fold::FULL) - gone).max(zero);
                let past = ((s.abs() - W::load(&f.ease)).max(zero) / young).min(room);
                let fold = W::pick(pulled, past, -past);
                let s = s - fold * young;
                let q = (s * s + t * t * 3.0).sqrt().max(one);
                let slope = W::pick(
                    W::load(&f.yield_pa).gt(limit),
                    zero,
                    W::load(&self.worked[k].slope),
                );
                let by = (q - limit).max(zero) / (slope + young);
                // Back along the line to no stress: both parts shrink alike.
                let flowed = s / q * by;
                let sheared = t / q * by * (p.young / p.shear);
                let flows = by.gt(zero);
                let (keeps, along) = (one - by * young / q, s / q);
                let left = keeps - along * along * (keeps - slope / (slope + young));
                let left = W::pick(flows, left, one);
                W::pick(past.gt(zero), zero, left).store(&mut n.left);
                fold.store(&mut n.fold);
                flowed.store(&mut n.flowed);
                sheared.store(&mut n.sheared);
                (give - fold - flowed).store(&mut n.give);
                (skew - sheared).store(&mut n.skew);
                (s - flowed * young, t - sheared * shear)
            } else {
                (n.fold, n.flowed, n.sheared) = (F8::ZERO, F8::ZERO, F8::ZERO);
                one.store(&mut n.left);
                give.store(&mut n.give);
                skew.store(&mut n.skew);
                (s, t)
            };
            to.store(&mut n.stretch);
            firm.store(&mut n.firm);
            s.store(&mut n.pull);
            t.store(&mut n.rub);
            let w = W::load(&c.share);
            let push = s * w / long;
            sums[0] = sums[0] + push;
            sums[1] = sums[1] + push * z;
            sums[2] = sums[2] + push * y;
            sums[3] = sums[3] + t * w * W::load(&c.shear);
        }
        let [pull, by_z, by_y, twist] = sums.map(|s| s.sum() as f64);
        Answer {
            pull,
            by_z,
            by_y,
            twist,
            gave: self.gave,
        }
    }

    /// How fast [pull, by_z, by_y] rise with [stretch, by_z, by_y] in the pose last tried, and
    /// no less than `least` of what springing metal would. Pulled thin, metal that flows meets
    /// less the further it goes.
    #[inline(always)]
    pub(crate) fn stiff<W: Wide>(
        strips: &[Strips],
        now: &[Now; MOST],
        young: f32,
        least: f32,
    ) -> [[f64; 3]; 3] {
        let zero = W::zero();
        let mut sums = [zero; 6];
        for (c, n) in strips.iter().zip(now) {
            let (y, z) = (W::load(&c.y), W::load(&c.z));
            let long = W::load(&n.stretch).max(W::all(PACKED));
            let whole = W::load(&n.firm) * young;
            let k = (whole * W::load(&n.left) - W::load(&n.pull)).max(whole * least);
            let k = k * W::load(&c.share) / (long * long);
            let (kz, ky) = (k * z, k * y);
            for (s, k) in sums.iter_mut().zip([k, kz, ky, kz * z, kz * y, ky * y]) {
                *s = *s + k;
            }
        }
        let [k, z, y, zz, zy, yy] = sums.map(|s| s.sum() as f64);
        [[k, z, y], [z, zz, zy], [y, zy, yy]]
    }

    /// Take the pose last tried: the energy each m³ then holds, and the heat it made.
    #[inline(always)]
    pub(crate) fn settle<W: Wide>(
        &mut self,
        strips: &[Strips],
        now: &[Now; MOST],
        materials: &[Material],
        dt: f32,
    ) -> (f64, f64) {
        let (one, mut held, mut heat) = (W::all(1.0), W::zero(), W::zero());
        let (mut most, mut most_folded) = (0.0f32, 0.0f32);
        for (k, (f, n)) in self.fibers.iter_mut().zip(now).enumerate() {
            let w = W::load(&strips[k].share);
            let (s, t) = (W::load(&n.pull), W::load(&n.rub));
            let (s0, t0) = (W::load(&f.pull), W::load(&f.rub));
            held = held + (s * W::load(&n.give) + t * W::load(&n.skew)) * w;
            // Folds that spring more softly let go of some of what they held.
            let had = s0 * W::load(&f.give) + t0 * W::load(&f.skew);
            heat = heat + had * (one - W::load(&n.firm) / W::load(&f.firm)) * w;
            if self.gave {
                let (fold, flowed) = (W::load(&n.fold), W::load(&n.flowed));
                let sheared = W::load(&n.sheared);
                // Folding can drop the stress a long way within a step: its work is at the mean
                // of before and after.
                heat = heat + ((s + s0) * (fold + flowed) + (t + t0) * sheared) * w;
                let by = (flowed * flowed + sheared * sheared * (1.0 / 3.0)).sqrt();
                let m = &mut self.worked[k];
                (W::load(&m.sum) + by).store(&mut m.sum);
                (W::load(&m.squash) - flowed).store(&mut m.squash);
                (W::load(&f.gone) - fold).max(W::zero()).store(&mut f.gone);
                let top = |v: W, m: f32| v.lanes().into_iter().fold(m, f32::max);
                most = top(by, most);
                most_folded = top(fold.abs(), most_folded);
            }
            (f.stretch, f.firm) = (n.stretch, n.firm);
            (f.give, f.skew) = (n.give, n.skew);
            (f.pull, f.rub) = (n.pull, n.rub);
        }
        if self.gave || self.rate > 0.0 || self.fold_rate > 0.0 {
            self.harden(strips, materials, most, most_folded, dt);
        }
        (0.5 * held.sum() as f64, 0.5 * heat.sum() as f64)
    }

    /// After metal gave way: its new yield stress, and what folding takes now.
    fn harden(
        &mut self,
        strips: &[Strips],
        materials: &[Material],
        flowed: f32,
        folded: f32,
        dt: f32,
    ) {
        let flow = &materials[self.material as usize].flow;
        let mix = (dt / SMOOTH).min(1.0);
        let ease = |rate: f32, by: f32| {
            let r = rate + (by / dt - rate) * mix;
            if r < 1e-3 {
                0.0
            } else {
                r
            }
        };
        self.rate = ease(self.rate, flowed);
        self.fold_rate = ease(self.fold_rate, folded * self.pace);
        let lift = flow.rate_factor(self.rate);
        let fold_lift = flow.rate_factor(self.fold_rate);
        for ((f, m), c) in self.fibers.iter_mut().zip(&mut self.worked).zip(strips) {
            for i in 0..L {
                let (y, slope) = flow.at(m.sum.0[i]);
                f.yield_pa.0[i] = y * lift;
                m.slope.0[i] = slope * lift;
            }
            let gone = Plain::load(&f.gone);
            let at = Plain::load(&m.squash).max(Plain::zero()) + gone * Plain::load(&c.folds);
            let s = fold::in_turn(Plain::load(&c.peak), Plain::load(&c.mean), gone, at);
            (s * fold_lift).store(&mut f.ease);
        }
    }
}

/// The most groups of eight strips a section may have.
pub const MOST: usize = 8;
