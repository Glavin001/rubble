//! Eight lanes in one AVX register. Only [`wide!`](crate::wide) makes these, after checking the
//! machine.

use super::*;
use std::arch::x86_64::*;

#[derive(Clone, Copy, Debug)]
#[repr(transparent)]
pub struct Avx(__m256);

// SAFETY, for every block below: `Avx` is only used inside functions that enable AVX2,
// which `wide!` enters after detecting it; loads and stores go through references.
macro_rules! op {
    ($($tr:ident $f:ident $i:ident),*) => {$(
        impl $tr for Avx {
            type Output = Avx;
            #[inline(always)]
            fn $f(self, b: Avx) -> Avx {
                Avx(unsafe { $i(self.0, b.0) })
            }
        }
    )*};
}
op!(Add add _mm256_add_ps, Sub sub _mm256_sub_ps, Mul mul _mm256_mul_ps, Div div _mm256_div_ps);
with_scalar!(Avx, Add add, Sub sub, Mul mul);
impl Neg for Avx {
    type Output = Avx;
    #[inline(always)]
    fn neg(self) -> Avx {
        Avx(unsafe { _mm256_xor_ps(self.0, _mm256_set1_ps(-0.0)) })
    }
}
impl Wide for Avx {
    #[inline(always)]
    fn all(v: f32) -> Self {
        Avx(unsafe { _mm256_set1_ps(v) })
    }
    #[inline(always)]
    fn load(v: &F8) -> Self {
        Avx(unsafe { _mm256_load_ps(v.0.as_ptr()) })
    }
    #[inline(always)]
    fn store(self, to: &mut F8) {
        unsafe { _mm256_store_ps(to.0.as_mut_ptr(), self.0) }
    }
    #[inline(always)]
    fn sqrt(self) -> Self {
        Avx(unsafe { _mm256_sqrt_ps(self.0) })
    }
    #[inline(always)]
    fn abs(self) -> Self {
        Avx(unsafe { _mm256_andnot_ps(_mm256_set1_ps(-0.0), self.0) })
    }
    #[inline(always)]
    fn max(self, b: Self) -> Self {
        Avx(unsafe { _mm256_max_ps(self.0, b.0) })
    }
    #[inline(always)]
    fn min(self, b: Self) -> Self {
        Avx(unsafe { _mm256_min_ps(self.0, b.0) })
    }
    #[inline(always)]
    fn gt(self, b: Self) -> Self {
        Avx(unsafe { _mm256_cmp_ps::<_CMP_GT_OQ>(self.0, b.0) })
    }
    #[inline(always)]
    fn pick(m: Self, a: Self, b: Self) -> Self {
        Avx(unsafe { _mm256_blendv_ps(b.0, a.0, m.0) })
    }
    #[inline(always)]
    fn bits(m: Self) -> u32 {
        unsafe { _mm256_movemask_ps(m.0) as u32 }
    }
    #[inline(always)]
    fn between(x: &[Grid], a: &[u32; L], b: &[u32; L]) -> V3<Self> {
        unsafe {
            turned(
                row(x, a, b, 0),
                row(x, a, b, 1),
                row(x, a, b, 2),
                row(x, a, b, 3),
            )
        }
    }
    #[inline(always)]
    fn vectors(x: &[glam::DVec3], at: &[u32; L], from: glam::DVec3) -> V3<Self> {
        // Spelled out: what goes through a closure may not be inlined, and then stalls.
        unsafe {
            let from = three(&from);
            let r0 = _mm256_set_m128(less(x, at[4], from), less(x, at[0], from));
            let r1 = _mm256_set_m128(less(x, at[5], from), less(x, at[1], from));
            let r2 = _mm256_set_m128(less(x, at[6], from), less(x, at[2], from));
            let r3 = _mm256_set_m128(less(x, at[7], from), less(x, at[3], from));
            threes(r0, r1, r2, r3)
        }
    }
    #[inline(always)]
    fn rows(x: &[[f32; 4]], at: &[u32; L]) -> (V3<Self>, Self) {
        unsafe {
            let r0 = _mm256_set_m128(four(x, at[4]), four(x, at[0]));
            let r1 = _mm256_set_m128(four(x, at[5]), four(x, at[1]));
            let r2 = _mm256_set_m128(four(x, at[6]), four(x, at[2]));
            let r3 = _mm256_set_m128(four(x, at[7]), four(x, at[3]));
            let (t0, t1) = (_mm256_unpacklo_ps(r0, r1), _mm256_unpacklo_ps(r2, r3));
            let (t2, t3) = (_mm256_unpackhi_ps(r0, r1), _mm256_unpackhi_ps(r2, r3));
            let v = V3 {
                x: Avx(_mm256_shuffle_ps::<0x44>(t0, t1)),
                y: Avx(_mm256_shuffle_ps::<0xee>(t0, t1)),
                z: Avx(_mm256_shuffle_ps::<0x44>(t2, t3)),
            };
            (v, Avx(_mm256_shuffle_ps::<0xee>(t2, t3)))
        }
    }
    #[inline(always)]
    fn turn((v, w): (V3<Self>, Self), at: &[u8; L]) -> (V3<Self>, Self) {
        unsafe {
            let at = _mm256_cvtepu8_epi32(_mm_loadl_epi64(at.as_ptr().cast()));
            let v = V3 {
                x: Avx(_mm256_permutevar8x32_ps(v.x.0, at)),
                y: Avx(_mm256_permutevar8x32_ps(v.y.0, at)),
                z: Avx(_mm256_permutevar8x32_ps(v.z.0, at)),
            };
            (v, Avx(_mm256_permutevar8x32_ps(w.0, at)))
        }
    }
    #[inline(always)]
    fn gather(from: &[f32], at: &[u32; L]) -> Self {
        let v = |i: usize| from[at[i] as usize];
        Avx(unsafe { _mm256_setr_ps(v(0), v(1), v(2), v(3), v(4), v(5), v(6), v(7)) })
    }
    #[inline(always)]
    fn scatter_add(v: V3<Self>, to: &mut [[f32; 4]], at: &[u32; L]) {
        unsafe {
            let zero = _mm256_setzero_ps();
            let (t0, t1) = (
                _mm256_unpacklo_ps(v.x.0, v.y.0),
                _mm256_unpacklo_ps(v.z.0, zero),
            );
            let (t2, t3) = (
                _mm256_unpackhi_ps(v.x.0, v.y.0),
                _mm256_unpackhi_ps(v.z.0, zero),
            );
            let r = [
                _mm256_shuffle_ps::<0x44>(t0, t1),
                _mm256_shuffle_ps::<0xee>(t0, t1),
                _mm256_shuffle_ps::<0x44>(t2, t3),
                _mm256_shuffle_ps::<0xee>(t2, t3),
            ];
            let mut add = |i: u32, d: __m128| {
                let p = to[i as usize].as_mut_ptr();
                _mm_storeu_ps(p, _mm_add_ps(_mm_loadu_ps(p), d));
            };
            for i in 0..4 {
                add(at[i], _mm256_castps256_ps128(r[i]));
            }
            for i in 0..4 {
                add(at[i + 4], _mm256_extractf128_ps::<1>(r[i]));
            }
        }
    }
}

// SAFETY: called only from the blocks above; the mask leaves the fourth lane unread.
#[inline(always)]
unsafe fn three(v: &glam::DVec3) -> __m256d {
    _mm256_maskload_pd((&raw const *v).cast(), _mm256_setr_epi64x(-1, -1, -1, 0))
}
#[inline(always)]
unsafe fn less(x: &[glam::DVec3], i: u32, from: __m256d) -> __m128 {
    _mm256_cvtpd_ps(_mm256_sub_pd(three(&x[i as usize]), from))
}
/// Eight vectors from rows that each hold lanes `i` and `i + 4`.
#[inline(always)]
unsafe fn threes(r0: __m256, r1: __m256, r2: __m256, r3: __m256) -> V3<Avx> {
    let (t0, t1) = (_mm256_unpacklo_ps(r0, r1), _mm256_unpacklo_ps(r2, r3));
    let (t2, t3) = (_mm256_unpackhi_ps(r0, r1), _mm256_unpackhi_ps(r2, r3));
    V3 {
        x: Avx(_mm256_shuffle_ps::<0x44>(t0, t1)),
        y: Avx(_mm256_shuffle_ps::<0xee>(t0, t1)),
        z: Avx(_mm256_shuffle_ps::<0x44>(t2, t3)),
    }
}
#[inline(always)]
unsafe fn four(x: &[[f32; 4]], i: u32) -> __m128 {
    _mm_loadu_ps(x[i as usize].as_ptr())
}
#[inline(always)]
unsafe fn at_grid(x: &[Grid], i: u32) -> __m128i {
    _mm_loadu_si128(x[i as usize].as_ptr().cast())
}
/// Lanes `i` and `i + 4`: from point a to point b, in whole units.
#[inline(always)]
unsafe fn row(x: &[Grid], a: &[u32; L], b: &[u32; L], i: usize) -> __m256i {
    let p = _mm256_set_m128i(at_grid(x, a[i + 4]), at_grid(x, a[i]));
    let q = _mm256_set_m128i(at_grid(x, b[i + 4]), at_grid(x, b[i]));
    _mm256_sub_epi32(q, p)
}
/// Eight vectors from rows of whole units that each hold two.
#[inline(always)]
unsafe fn turned(r0: __m256i, r1: __m256i, r2: __m256i, r3: __m256i) -> V3<Avx> {
    let (t0, t1) = (_mm256_unpacklo_epi32(r0, r1), _mm256_unpacklo_epi32(r2, r3));
    let (t2, t3) = (_mm256_unpackhi_epi32(r0, r1), _mm256_unpackhi_epi32(r2, r3));
    V3 {
        x: metres(_mm256_unpacklo_epi64(t0, t1)),
        y: metres(_mm256_unpackhi_epi64(t0, t1)),
        z: metres(_mm256_unpacklo_epi64(t2, t3)),
    }
}
#[inline(always)]
unsafe fn metres(v: __m256i) -> Avx {
    Avx(_mm256_mul_ps(_mm256_cvtepi32_ps(v), _mm256_set1_ps(UNIT)))
}
