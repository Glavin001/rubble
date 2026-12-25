//! Eight numbers at a time.
//!
//! Element kernels are written once, generic over [`Wide`]: eight numbers with ordinary
//! arithmetic. On x86 with AVX2 that is one register; everywhere else it is a plain array the
//! compiler splits as it can. Both do the same operations in the same order, so the results
//! are the same bits.

use std::ops::{Add, Div, Mul, Neg, Sub};

/// Lanes in a block.
pub const L: usize = 8;

/// Eight numbers at rest in memory.
#[derive(Clone, Copy, Debug, PartialEq)]
#[repr(C, align(32))]
pub struct F8(pub [f32; L]);

impl F8 {
    pub const ZERO: F8 = F8([0.0; L]);
    pub const fn all(v: f32) -> F8 {
        F8([v; L])
    }
}

/// A position as three whole numbers of [`UNIT`]s, wrapped to 32 bits. Metal is so stiff that
/// 32-bit floating positions a car's length from their origin would make steel hum; whole
/// numbers subtract exactly, and wrapping makes the difference of two points right wherever
/// in the world they are, as long as they are within 4 m of each other.
pub type Grid = [i32; 4];
/// 1/536870912 m: 1.9 nm.
const UNIT: f32 = 1.0 / (1u32 << 29) as f32;
/// Differences of points further apart than this along an axis are wrong (m).
pub const SPAN: f64 = 4.0;

#[inline(always)]
pub fn to_grid(p: glam::DVec3) -> Grid {
    // Adding 1.5·2⁵² leaves the rounded whole number in the low bits.
    let f = |v: f64| (v * (1u32 << 29) as f64 + 6_755_399_441_055_744.0).to_bits() as i32;
    [f(p.x), f(p.y), f(p.z), 0]
}

/// Eight numbers in flight. A comparison gives a mask of the same type (all bits set or none).
pub trait Wide:
    Copy
    + Add<Output = Self>
    + Sub<Output = Self>
    + Mul<Output = Self>
    + Div<Output = Self>
    + Neg<Output = Self>
    + Add<f32, Output = Self>
    + Sub<f32, Output = Self>
    + Mul<f32, Output = Self>
{
    fn all(v: f32) -> Self;
    fn load(v: &F8) -> Self;
    fn store(self, to: &mut F8);
    fn sqrt(self) -> Self;
    fn abs(self) -> Self;
    fn max(self, b: Self) -> Self;
    fn min(self, b: Self) -> Self;
    fn gt(self, b: Self) -> Self;
    /// `a` where the mask is set, `b` elsewhere.
    fn pick(mask: Self, a: Self, b: Self) -> Self;
    /// One bit a lane.
    fn bits(mask: Self) -> u32;
    /// From the points `a` to the points `b` (m).
    fn between(x: &[Grid], a: &[u32; L], b: &[u32; L]) -> V3<Self>;
    /// The vectors `at` of `x`, less `from`.
    fn vectors(x: &[glam::DVec3], at: &[u32; L], from: glam::DVec3) -> V3<Self>;
    /// The rows `at` of `x`: a vector and a number.
    fn rows(x: &[[f32; 4]], at: &[u32; L]) -> (V3<Self>, Self);
    /// The lanes `at`, each below eight, of a vector and a number.
    fn turn(v: (V3<Self>, Self), at: &[u8; L]) -> (V3<Self>, Self);
    /// Add each lane to `to[at[i]]`, in lane order.
    fn scatter_add(v: V3<Self>, to: &mut [[f32; 4]], at: &[u32; L]);

    #[inline(always)]
    fn zero() -> Self {
        Self::all(0.0)
    }
    #[inline(always)]
    fn any(mask: Self) -> bool {
        Self::bits(mask) != 0
    }
    #[inline(always)]
    fn lanes(self) -> [f32; L] {
        let mut r = F8::ZERO;
        self.store(&mut r);
        r.0
    }
    /// The entries `at[i]` of `from`.
    #[inline(always)]
    fn gather(from: &[f32], at: &[u32; L]) -> Self {
        Self::load(&F8(std::array::from_fn(|i| from[at[i] as usize])))
    }
    #[inline(always)]
    fn sum(self) -> f32 {
        let v = self.lanes();
        v[0] + v[1] + v[2] + v[3] + v[4] + v[5] + v[6] + v[7]
    }
    /// The least of the lanes.
    #[inline(always)]
    fn least(self) -> f32 {
        let v = self.lanes();
        let (a, b) = (v[0].min(v[1]), v[2].min(v[3]));
        let (c, d) = (v[4].min(v[5]), v[6].min(v[7]));
        a.min(b).min(c.min(d))
    }
}

macro_rules! with_scalar {
    ($t:ty, $($tr:ident $f:ident),*) => {$(
        impl $tr<f32> for $t {
            type Output = Self;
            #[inline(always)]
            fn $f(self, b: f32) -> Self {
                self.$f(<$t as Wide>::all(b))
            }
        }
    )*};
}

/// Eight lanes as an array: any machine.
#[derive(Clone, Copy, Debug)]
#[repr(C, align(32))]
pub struct Plain([f32; L]);

macro_rules! plain_op {
    ($($tr:ident $f:ident $o:tt),*) => {$(
        impl $tr for Plain {
            type Output = Plain;
            #[inline(always)]
            fn $f(self, b: Plain) -> Plain {
                Plain(std::array::from_fn(|i| self.0[i] $o b.0[i]))
            }
        }
    )*};
}
plain_op!(Add add +, Sub sub -, Mul mul *, Div div /);
with_scalar!(Plain, Add add, Sub sub, Mul mul);
impl Neg for Plain {
    type Output = Plain;
    #[inline(always)]
    fn neg(self) -> Plain {
        Plain(self.0.map(|v| -v))
    }
}
impl Wide for Plain {
    #[inline(always)]
    fn all(v: f32) -> Self {
        Plain([v; L])
    }
    #[inline(always)]
    fn load(v: &F8) -> Self {
        Plain(v.0)
    }
    #[inline(always)]
    fn store(self, to: &mut F8) {
        to.0 = self.0;
    }
    #[inline(always)]
    fn sqrt(self) -> Self {
        Plain(self.0.map(f32::sqrt))
    }
    #[inline(always)]
    fn abs(self) -> Self {
        Plain(self.0.map(f32::abs))
    }
    #[inline(always)]
    fn max(self, b: Self) -> Self {
        Plain(std::array::from_fn(|i| {
            if self.0[i] > b.0[i] {
                self.0[i]
            } else {
                b.0[i]
            }
        }))
    }
    #[inline(always)]
    fn min(self, b: Self) -> Self {
        Plain(std::array::from_fn(|i| {
            if self.0[i] < b.0[i] {
                self.0[i]
            } else {
                b.0[i]
            }
        }))
    }
    #[inline(always)]
    fn gt(self, b: Self) -> Self {
        Plain(std::array::from_fn(|i| {
            f32::from_bits(if self.0[i] > b.0[i] { !0 } else { 0 })
        }))
    }
    #[inline(always)]
    fn pick(m: Self, a: Self, b: Self) -> Self {
        Plain(std::array::from_fn(|i| {
            if m.0[i].to_bits() >> 31 == 1 {
                a.0[i]
            } else {
                b.0[i]
            }
        }))
    }
    #[inline(always)]
    fn bits(m: Self) -> u32 {
        (0..L).fold(0, |r, i| r | (m.0[i].to_bits() >> 31) << i)
    }
    #[inline(always)]
    fn between(x: &[Grid], a: &[u32; L], b: &[u32; L]) -> V3<Self> {
        let f = |c: usize| {
            Plain(std::array::from_fn(|i| {
                x[b[i] as usize][c].wrapping_sub(x[a[i] as usize][c]) as f32 * UNIT
            }))
        };
        V3 {
            x: f(0),
            y: f(1),
            z: f(2),
        }
    }
    #[inline(always)]
    fn vectors(x: &[glam::DVec3], at: &[u32; L], from: glam::DVec3) -> V3<Self> {
        let d = at.map(|i| (x[i as usize] - from).as_vec3());
        V3 {
            x: Plain(d.map(|d| d.x)),
            y: Plain(d.map(|d| d.y)),
            z: Plain(d.map(|d| d.z)),
        }
    }
    #[inline(always)]
    fn rows(x: &[[f32; 4]], at: &[u32; L]) -> (V3<Self>, Self) {
        let f = |c: usize| Plain(std::array::from_fn(|i| x[at[i] as usize][c]));
        let v = V3 {
            x: f(0),
            y: f(1),
            z: f(2),
        };
        (v, f(3))
    }
    #[inline(always)]
    fn turn((v, w): (V3<Self>, Self), at: &[u8; L]) -> (V3<Self>, Self) {
        let one = |v: Self| Plain(at.map(|i| v.0[i as usize % L]));
        let v = V3 {
            x: one(v.x),
            y: one(v.y),
            z: one(v.z),
        };
        (v, one(w))
    }
    #[inline(always)]
    fn scatter_add(v: V3<Self>, to: &mut [[f32; 4]], at: &[u32; L]) {
        for i in 0..L {
            let p = &mut to[at[i] as usize];
            p[0] += v.x.0[i];
            p[1] += v.y.0[i];
            p[2] += v.z.0[i];
        }
    }
}

/// Eight lanes in one AVX register. Only [`wide!`] makes these, after checking the machine.
#[cfg(target_arch = "x86_64")]
pub mod avx {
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
}

/// Three-vectors, eight at a time.
#[derive(Clone, Copy, Debug)]
pub struct V3<W> {
    pub x: W,
    pub y: W,
    pub z: W,
}

impl<W: Wide> V3<W> {
    #[inline(always)]
    pub fn all(v: [f32; 3]) -> Self {
        V3 {
            x: W::all(v[0]),
            y: W::all(v[1]),
            z: W::all(v[2]),
        }
    }
    #[inline(always)]
    pub fn dot(self, b: Self) -> W {
        self.x * b.x + self.y * b.y + self.z * b.z
    }
    #[inline(always)]
    pub fn cross(self, b: Self) -> Self {
        V3 {
            x: self.y * b.z - self.z * b.y,
            y: self.z * b.x - self.x * b.z,
            z: self.x * b.y - self.y * b.x,
        }
    }
    #[inline(always)]
    pub fn scale(self, s: W) -> Self {
        V3 {
            x: self.x * s,
            y: self.y * s,
            z: self.z * s,
        }
    }
    /// `a` where the mask is set, `b` elsewhere.
    #[inline(always)]
    pub fn pick(mask: W, a: Self, b: Self) -> Self {
        V3 {
            x: W::pick(mask, a.x, b.x),
            y: W::pick(mask, a.y, b.y),
            z: W::pick(mask, a.z, b.z),
        }
    }
    #[inline(always)]
    pub fn load(v: &[F8; 3]) -> Self {
        V3 {
            x: W::load(&v[0]),
            y: W::load(&v[1]),
            z: W::load(&v[2]),
        }
    }
    #[inline(always)]
    pub fn store(self, to: &mut [F8; 3]) {
        self.x.store(&mut to[0]);
        self.y.store(&mut to[1]);
        self.z.store(&mut to[2]);
    }
}
impl<W: Wide> Add for V3<W> {
    type Output = Self;
    #[inline(always)]
    fn add(self, b: Self) -> Self {
        V3 {
            x: self.x + b.x,
            y: self.y + b.y,
            z: self.z + b.z,
        }
    }
}
impl<W: Wide> Sub for V3<W> {
    type Output = Self;
    #[inline(always)]
    fn sub(self, b: Self) -> Self {
        V3 {
            x: self.x - b.x,
            y: self.y - b.y,
            z: self.z - b.z,
        }
    }
}
impl<W: Wide> Neg for V3<W> {
    type Output = Self;
    #[inline(always)]
    fn neg(self) -> Self {
        V3 {
            x: -self.x,
            y: -self.y,
            z: -self.z,
        }
    }
}

/// The angle of the point (`c`, `s`), in (−π, π]. Within 3e-7 rad.
#[inline(always)]
pub fn atan2<W: Wide>(s: W, c: W) -> W {
    let (a, b) = (s.abs(), c.abs());
    let hi = a.max(b).max(W::all(1e-30));
    let t = a.min(b) / hi;
    // Above tan(π/8), use atan t = π/4 + atan((t − 1)/(t + 1)).
    let big = t.gt(W::all(0.414_213_56));
    let u = W::pick(big, (t - 1.0) / (t + 1.0), t);
    let z = u * u;
    let p = ((z * 0.080_537_45 - 0.138_776_86) * z + 0.199_777_11) * z - 0.333_329_5;
    let r = p * z * u + u + W::pick(big, W::all(std::f32::consts::FRAC_PI_4), W::zero());
    let r = W::pick(a.gt(b), W::all(std::f32::consts::FRAC_PI_2) - r, r);
    let r = W::pick(W::zero().gt(c), W::all(std::f32::consts::PI) - r, r);
    W::pick(W::zero().gt(s), -r, r)
}

/// `$name(args)` runs the generic `$kernel::<W>(args)` with the widest `W` the machine has.
#[macro_export]
macro_rules! wide {
    ($(#[$doc:meta])* fn $name:ident = $kernel:ident($($a:ident : $t:ty),* $(,)?) $(-> $r:ty)?) => {
        $(#[$doc])*
        pub(crate) fn $name($($a: $t),*) $(-> $r)? {
            #[cfg(target_arch = "x86_64")]
            {
                #[target_feature(enable = "avx2")]
                fn avx($($a: $t),*) $(-> $r)? { $kernel::<$crate::simd::avx::Avx>($($a),*) }
                if std::arch::is_x86_feature_detected!("avx2") {
                    // SAFETY: the feature was just detected.
                    return unsafe { avx($($a),*) };
                }
            }
            $kernel::<$crate::simd::Plain>($($a),*)
        }
    };
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn atan2_is_the_angle_all_the_way_round() {
        for k in -3141..=3141 {
            let a = k as f32 * 1e-3;
            let got = atan2(Plain::all(a.sin() * 3.0), Plain::all(a.cos() * 3.0)).lanes()[0];
            assert!((got - a).abs() < 1e-6, "{a}: {got}");
        }
    }
}
