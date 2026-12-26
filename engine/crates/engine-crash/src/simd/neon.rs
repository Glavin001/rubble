//! Eight lanes in two NEON registers, which every 64-bit ARM machine has.

use super::*;
use std::arch::aarch64::*;

#[derive(Clone, Copy, Debug)]
pub struct Neon(float32x4_t, float32x4_t);

// SAFETY, for every block below: NEON is part of the machine; loads and stores go through
// references.
macro_rules! op {
    ($($tr:ident $f:ident $i:ident),*) => {$(
        impl $tr for Neon {
            type Output = Neon;
            #[inline(always)]
            fn $f(self, b: Neon) -> Neon {
                unsafe { Neon($i(self.0, b.0), $i(self.1, b.1)) }
            }
        }
    )*};
}
op!(Add add vaddq_f32, Sub sub vsubq_f32, Mul mul vmulq_f32, Div div vdivq_f32);
with_scalar!(Neon, Add add, Sub sub, Mul mul);
impl Neg for Neon {
    type Output = Neon;
    #[inline(always)]
    fn neg(self) -> Neon {
        unsafe { Neon(vnegq_f32(self.0), vnegq_f32(self.1)) }
    }
}
impl Wide for Neon {
    #[inline(always)]
    fn all(v: f32) -> Self {
        unsafe { Neon(vdupq_n_f32(v), vdupq_n_f32(v)) }
    }
    #[inline(always)]
    fn load(v: &F8) -> Self {
        unsafe { Neon(vld1q_f32(v.0.as_ptr()), vld1q_f32(v.0[4..].as_ptr())) }
    }
    #[inline(always)]
    fn store(self, to: &mut F8) {
        unsafe {
            vst1q_f32(to.0.as_mut_ptr(), self.0);
            vst1q_f32(to.0[4..].as_mut_ptr(), self.1);
        }
    }
    #[inline(always)]
    fn sqrt(self) -> Self {
        unsafe { Neon(vsqrtq_f32(self.0), vsqrtq_f32(self.1)) }
    }
    #[inline(always)]
    fn abs(self) -> Self {
        unsafe { Neon(vabsq_f32(self.0), vabsq_f32(self.1)) }
    }
    // The machine's own greater and lesser treat zeros and what is no number another way than
    // the others do.
    #[inline(always)]
    fn max(self, b: Self) -> Self {
        let one = |a, b| unsafe { vbslq_f32(vcgtq_f32(a, b), a, b) };
        Neon(one(self.0, b.0), one(self.1, b.1))
    }
    #[inline(always)]
    fn min(self, b: Self) -> Self {
        let one = |a, b| unsafe { vbslq_f32(vcltq_f32(a, b), a, b) };
        Neon(one(self.0, b.0), one(self.1, b.1))
    }
    #[inline(always)]
    fn gt(self, b: Self) -> Self {
        let one = |a, b| unsafe { vreinterpretq_f32_u32(vcgtq_f32(a, b)) };
        Neon(one(self.0, b.0), one(self.1, b.1))
    }
    #[inline(always)]
    fn pick(m: Self, a: Self, b: Self) -> Self {
        let one = |m, a, b| unsafe { vbslq_f32(set(m), a, b) };
        Neon(one(m.0, a.0, b.0), one(m.1, a.1, b.1))
    }
    #[inline(always)]
    fn bits(m: Self) -> u32 {
        const EACH: [u32; 4] = [1, 2, 4, 8];
        unsafe {
            let each = vld1q_u32(EACH.as_ptr());
            let of = |m| vaddvq_u32(vandq_u32(set(m), each));
            of(m.0) | of(m.1) << 4
        }
    }
    #[inline(always)]
    fn between(x: &[Grid], a: &[u32; L], b: &[u32; L]) -> V3<Self> {
        let row = |i: usize| unsafe {
            let at = |i: u32| vld1q_s32(x[i as usize].as_ptr());
            let d = vsubq_s32(at(b[i]), at(a[i]));
            vmulq_n_f32(vcvtq_f32_s32(d), UNIT)
        };
        columns(std::array::from_fn(row)).0
    }
    #[inline(always)]
    fn vectors(x: &[glam::DVec3], at: &[u32; L], from: glam::DVec3) -> V3<Self> {
        let row = |i: usize| unsafe {
            let d = x[at[i] as usize] - from;
            let xy = vcvt_f32_f64(vld1q_f64([d.x, d.y].as_ptr()));
            let z = vcvt_f32_f64(vld1q_f64([d.z, 0.0].as_ptr()));
            vcombine_f32(xy, z)
        };
        columns(std::array::from_fn(row)).0
    }
    #[inline(always)]
    fn rows(x: &[[f32; 4]], at: &[u32; L]) -> (V3<Self>, Self) {
        let row = |i: usize| unsafe { vld1q_f32(x[at[i] as usize].as_ptr()) };
        columns(std::array::from_fn(row))
    }
    #[inline(always)]
    fn turn((v, w): (V3<Self>, Self), at: &[u8; L]) -> (V3<Self>, Self) {
        // Each lane's four bytes among the thirty-two.
        let bytes = |k: usize| unsafe {
            let lanes: [u32; 4] = std::array::from_fn(|i| at[k + i] as u32);
            let first = vmulq_n_u32(vld1q_u32(lanes.as_ptr()), 0x0404_0404);
            vreinterpretq_u8_u32(vaddq_u32(first, vdupq_n_u32(0x0302_0100)))
        };
        let (lo, hi) = (bytes(0), bytes(4));
        let one = |v: Self| unsafe {
            let all = uint8x16x2_t(vreinterpretq_u8_f32(v.0), vreinterpretq_u8_f32(v.1));
            let of = |at| vreinterpretq_f32_u8(vqtbl2q_u8(all, at));
            Neon(of(lo), of(hi))
        };
        let v = V3 {
            x: one(v.x),
            y: one(v.y),
            z: one(v.z),
        };
        (v, one(w))
    }
    #[inline(always)]
    fn scatter_add(v: V3<Self>, to: &mut [[f32; 4]], at: &[u32; L]) {
        let none = unsafe { vdupq_n_f32(0.0) };
        let (lo, hi) = (
            turned([v.x.0, v.y.0, v.z.0, none]),
            turned([v.x.1, v.y.1, v.z.1, none]),
        );
        for (&i, d) in at.iter().zip(lo.into_iter().chain(hi)) {
            let p = &mut to[i as usize];
            unsafe { vst1q_f32(p.as_mut_ptr(), vaddq_f32(vld1q_f32(p.as_ptr()), d)) };
        }
    }
}

/// All bits of the lanes whose first is set.
#[inline(always)]
fn set(m: float32x4_t) -> uint32x4_t {
    unsafe { vcltzq_s32(vreinterpretq_s32_f32(m)) }
}
/// Rows for columns.
#[inline(always)]
fn turned([a, b, c, d]: [float32x4_t; 4]) -> [float32x4_t; 4] {
    unsafe {
        let wide = |v| vreinterpretq_f64_f32(v);
        let slim = |v| vreinterpretq_f32_f64(v);
        let (t0, t1) = (wide(vtrn1q_f32(a, b)), wide(vtrn2q_f32(a, b)));
        let (t2, t3) = (wide(vtrn1q_f32(c, d)), wide(vtrn2q_f32(c, d)));
        [
            slim(vtrn1q_f64(t0, t2)),
            slim(vtrn1q_f64(t1, t3)),
            slim(vtrn2q_f64(t0, t2)),
            slim(vtrn2q_f64(t1, t3)),
        ]
    }
}
/// Eight vectors and numbers from the rows that hold one each.
#[inline(always)]
fn columns([a, b, c, d, e, f, g, h]: [float32x4_t; 8]) -> (V3<Neon>, Neon) {
    let ([x0, y0, z0, w0], [x1, y1, z1, w1]) = (turned([a, b, c, d]), turned([e, f, g, h]));
    let v = V3 {
        x: Neon(x0, x1),
        y: Neon(y0, y1),
        z: Neon(z0, z1),
    };
    (v, Neon(w0, w1))
}
