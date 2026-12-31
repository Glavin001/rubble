//! The rows' impulses summed to velocities, once or twice an iteration of the velocity solve.

use super::{precise, Ctx, VRow, VEL_FIXED};
use glam::Vec3;
use std::cell::RefCell;

/// Working space kept between calls: every node's sum, all zero, and the nodes a call touched.
#[derive(Default)]
struct Sums {
    at: Vec<Vec<[i64; 3]>>,
    touched: Vec<(usize, u32)>,
}

thread_local!(static SUMS: RefCell<Sums> = RefCell::default());

/// `round_ties_even`, without its library call below 2⁵¹: adding 1.5·2⁵² leaves no bits for the
/// fraction, so the sum itself rounds it to even.
fn round(x: f64) -> f64 {
    const WHOLE: f64 = 6_755_399_441_055_744.;
    if x.abs() < 2_251_799_813_685_248. {
        (x + WHOLE) - WHOLE
    } else {
        x.round_ties_even()
    }
}

#[test]
fn rounding_is_to_even_bit_for_bit() {
    for i in -4000..4000 {
        for scale in [0.25, 0.1, 1e3 + 1. / 3., 1e9 + 0.125, 1e12 + 0.7] {
            let x = i as f64 * scale;
            assert_eq!(round(x) as i64, x.round_ties_even() as i64);
        }
    }
    for x in [0.5, 1.5, 2.5, 2_251_799_813_685_247.5, 2_251_799_813_685_248.5, 4.6e18, 1e300] {
        assert_eq!((round(x), round(-x)), (x.round_ties_even(), (-x).round_ties_even()));
    }
    assert!(round(f64::NAN).is_nan());
}

impl Ctx<'_> {
    /// vel = base + M⁻¹Jᵀ·(s·λ), the impulses summed per node in fixed point (the kernels'
    /// scale, `VEL_FIXED`) as 64-bit integers: order free and exact, with no range to overflow.
    /// (In 32 bits, ±476 m/s, the accelerated iterates of a 130 km/h head-on's impact rows,
    /// many on one node, wrapped 902 times: 2026-11-27.) A term past 2⁶² units is counted.
    pub(super) fn velocities(
        &self,
        rows: &[VRow],
        l: &[f32],
        s: f32,
        base: &[Vec<Vec3>],
        vel: &mut [Vec<Vec3>],
    ) {
        if self.precise {
            return self.wide_velocities(rows, l, s, base, vel);
        }
        SUMS.with_borrow_mut(|Sums { at, touched }| {
            at.resize(at.len().max(base.len()), Vec::new());
            for (at, x) in at.iter_mut().zip(base) {
                at.resize(at.len().max(x.len()), [0; 3]);
            }
            touched.clear();
            for (r, &l) in rows.iter().zip(l) {
                if l == 0.0 {
                    continue;
                }
                for j in 0..4 {
                    let m = self.mi(r.k[j]);
                    if m > 0.0 && r.w[j] != 0.0 {
                        let d = r.n * (r.w[j] * if m < precise::HEAVY { 1.0 } else { m } * l * s);
                        let e = &mut at[r.k[j].0][r.k[j].1 as usize];
                        touched.push(r.k[j]);
                        for (k, c) in d.to_array().into_iter().enumerate() {
                            let f = round(c as f64 * VEL_FIXED as f64);
                            if !(f.abs() < 4.6e18) {
                                super::super::ccd::FIXED_OVERFLOWS
                                    .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                            }
                            e[k] = e[k].wrapping_add(f.clamp(-4.6e18, 4.6e18) as i64);
                        }
                    }
                }
            }
            vel.clone_from_slice(base);
            // (Taken as it is read: a node listed again finds zero, and every sum is left zero.)
            for &(v, i) in touched.iter() {
                let a = std::mem::take(&mut at[v][i as usize]);
                if a != [0; 3] {
                    let sum = Vec3::from(a.map(|a| (a as f64 / VEL_FIXED as f64) as f32));
                    let m = self.im[v][i as usize];
                    vel[v][i as usize] += if m < precise::HEAVY { sum * m } else { sum };
                }
            }
        });
    }
}
