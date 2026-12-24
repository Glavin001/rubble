//! The strips of a member's cross-section, eight at a time: each stretches, yields and folds
//! along the member by itself, and carries its part of the shear that twisting makes.
//!
//! Metal that yields before it buckles hardens, so it squashes evenly, until folding has become
//! cheaper: then one fold takes all the rest while the metal around it springs back. That is
//! what makes a hinge in a bent tube one fold long, however long the pieces it is reckoned in.

use crate::fold;
use crate::material::{Material, SMOOTH, SPRINGY};
use crate::section::Shape;
use crate::simd::{Plain, Wide, F8, L};

#[derive(Clone, Debug)]
pub struct Fibers {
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
    /// Length now over length at rest, and how much of its stiffness folding has left it.
    ///
    /// A strip folded to a quarter would be 16 times as stiff for its rest length, and no step
    /// could carry it. Its folds spring instead, so it is never stiffer than it began.
    stretch: F8,
    firm: F8,
    /// Elastic strain, along and in shear.
    give: F8,
    skew: F8,
    /// How far its metal has squashed, how far it has shortened in folds, and the stress any
    /// more of that would take.
    squash: F8,
    gone: F8,
    ease: F8,
    /// Plastic strain so far, and the yield stress and hardening slope there.
    sum: F8,
    yield_pa: F8,
    slope: F8,
    /// The stresses.
    pull: F8,
    rub: F8,
    now: Now,
}

/// What a new pose would make of the strips.
#[derive(Clone, Copy, Debug)]
struct Now {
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

/// One place along a member where its strips are followed.
#[derive(Clone, Debug)]
pub struct Slice {
    fibers: Vec<Fibers>,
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

impl Slice {
    /// `length` is how much member it stands for (m); `per_twist` turns the strips' shear for a
    /// radian a metre into shear for a radian.
    pub fn new(shape: &Shape, m: &Material, material: u16, length: f64, per_twist: f64) -> Self {
        let (zero, one) = (F8::ZERO, F8::all(1.0));
        let (y0, slope) = m.flow.at(0.0);
        let fibers = shape
            .strips
            .chunks(L)
            .map(|c| {
                let mut f = Fibers {
                    y: zero,
                    z: zero,
                    share: zero,
                    shear: zero,
                    peak: F8::all(f32::MAX),
                    mean: F8::all(f32::MAX),
                    folds: one,
                    stretch: one,
                    firm: one,
                    give: zero,
                    skew: zero,
                    squash: zero,
                    gone: zero,
                    ease: F8::all(f32::MAX),
                    sum: zero,
                    yield_pa: F8::all(y0),
                    slope: F8::all(slope),
                    pull: zero,
                    rub: zero,
                    now: Now {
                        stretch: one,
                        firm: one,
                        give: zero,
                        skew: zero,
                        pull: zero,
                        rub: zero,
                        left: one,
                        fold: zero,
                        flowed: zero,
                        sheared: zero,
                    },
                };
                for (i, s) in c.iter().enumerate() {
                    (f.y.0[i], f.z.0[i]) = (s.at.x as f32, s.at.y as f32);
                    f.share.0[i] = s.share as f32;
                    f.shear.0[i] = (s.shear * per_twist) as f32;
                    f.folds.0[i] = s.folds as f32;
                    f.peak.0[i] = s.law.peak as f32;
                    f.ease.0[i] = s.law.peak as f32;
                    f.mean.0[i] = s.law.mean as f32;
                }
                f
            })
            .collect();
        let width = shape.strips.iter().map(|s| s.share * s.width).sum::<f64>();
        Slice {
            fibers,
            rate: 0.0,
            fold_rate: 0.0,
            pace: (fold::RATE * length / width) as f32,
            material,
            gave: false,
        }
    }

    /// The most any strip has flowed.
    pub fn strain(&self) -> f32 {
        let all = self.fibers.iter().flat_map(|f| {
            let (s, w) = (f.sum.0, f.share.0);
            (0..L).map(move |i| if w[i] > 0.0 { s[i] } else { 0.0 })
        });
        all.fold(0.0, f32::max)
    }
    /// The most any strip has folded, as a share of its length.
    pub fn folded(&self) -> f32 {
        let all = self.fibers.iter().flat_map(|f| f.gone.0);
        1.0 - (-all.fold(0.0, f32::max)).exp()
    }

    /// What it would answer in a new pose. Nothing is settled until [`Slice::settle`].
    #[inline(always)]
    pub(crate) fn try_out<W: Wide>(&mut self, p: &Pose) -> Answer {
        let (zero, one) = (W::zero(), W::all(1.0));
        let mut sums = [zero; 4];
        self.gave = false;
        for f in &mut self.fibers {
            let (y, z) = (W::load(&f.y), W::load(&f.z));
            let long = (z * p.by_z + y * p.by_y + p.stretch).max(W::all(0.02));
            let was = W::load(&f.stretch);
            let give = W::load(&f.give) + (long - was) * 2.0 / (long + was);
            let skew = W::load(&f.skew) + W::load(&f.shear) * p.twist;
            let firm = W::load(&f.firm).min(long * long).min(W::all(p.worn));
            let (young, shear) = (firm * p.young, firm * p.shear);
            let (s, t) = (give * young, skew * shear);
            let limit = W::load(&f.yield_pa).min(young * SPRINGY);
            // Pulled metal has nothing to unfold unless it folded before.
            let gone = W::load(&f.gone);
            let fold = W::pick(s.gt(gone * f32::MAX), zero, s.abs());
            let past = W::any((s * s + t * t * 3.0).gt(limit * limit))
                || W::any(fold.gt(W::load(&f.ease)));
            let n = &mut f.now;
            let (s, t) = if past {
                self.gave = true;
                let pulled = s.gt(zero);
                let room = W::pick(pulled, gone, W::all(fold::FULL) - gone).max(zero);
                let past = ((s.abs() - W::load(&f.ease)).max(zero) / young).min(room);
                let fold = W::pick(pulled, past, -past);
                let s = s - fold * young;
                let q = (s * s + t * t * 3.0).sqrt().max(one);
                let slope = W::pick(W::load(&f.yield_pa).gt(limit), zero, W::load(&f.slope));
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
            long.store(&mut n.stretch);
            firm.store(&mut n.firm);
            s.store(&mut n.pull);
            t.store(&mut n.rub);
            let w = W::load(&f.share);
            let push = s * w / long;
            sums[0] = sums[0] + push;
            sums[1] = sums[1] + push * z;
            sums[2] = sums[2] + push * y;
            sums[3] = sums[3] + t * w * W::load(&f.shear);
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
    pub(crate) fn stiff<W: Wide>(&self, young: f32, least: f32) -> [[f64; 3]; 3] {
        let zero = W::zero();
        let mut sums = [zero; 6];
        for f in &self.fibers {
            let (y, z, n) = (W::load(&f.y), W::load(&f.z), &f.now);
            let long = W::load(&n.stretch);
            let whole = W::load(&n.firm) * young;
            let k = (whole * W::load(&n.left) - W::load(&n.pull)).max(whole * least);
            let k = k * W::load(&f.share) / (long * long);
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
    pub(crate) fn settle<W: Wide>(&mut self, materials: &[Material], dt: f32) -> (f64, f64) {
        let (one, mut held, mut heat) = (W::all(1.0), W::zero(), W::zero());
        let (mut most, mut most_folded) = (0.0f32, 0.0f32);
        for f in &mut self.fibers {
            let (n, w) = (&f.now, W::load(&f.share));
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
                (W::load(&f.sum) + by).store(&mut f.sum);
                (W::load(&f.squash) - flowed).store(&mut f.squash);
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
            self.harden(materials, most, most_folded, dt);
        }
        (0.5 * held.sum() as f64, 0.5 * heat.sum() as f64)
    }

    /// After metal gave way: its new yield stress, and what folding takes now.
    fn harden(&mut self, materials: &[Material], flowed: f32, folded: f32, dt: f32) {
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
        for f in &mut self.fibers {
            for i in 0..L {
                let (y, slope) = flow.at(f.sum.0[i]);
                f.yield_pa.0[i] = y * lift;
                f.slope.0[i] = slope * lift;
            }
            let gone = Plain::load(&f.gone);
            let at = Plain::load(&f.squash).max(Plain::zero()) + gone * Plain::load(&f.folds);
            let s = fold::in_turn(Plain::load(&f.peak), Plain::load(&f.mean), gone, at);
            (s * fold_lift).store(&mut f.ease);
        }
    }
}

/// The most groups of eight strips a section may have.
pub const MOST: usize = 8;
