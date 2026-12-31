//! Eight numbers at a time.
//!
//! Element kernels are written once, generic over [`Wide`]: eight numbers with ordinary
//! arithmetic. On x86 with AVX2 that is one register, on ARM two; everywhere else it is a plain
//! array the compiler splits as it can. All do the same operations in the same order, so the
//! results are the same bits.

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

#[cfg(target_arch = "x86_64")]
pub mod avx;
#[cfg(target_arch = "aarch64")]
pub mod neon;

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
            #[cfg(target_arch = "aarch64")]
            return $kernel::<$crate::simd::neon::Neon>($($a),*);
            #[cfg(not(target_arch = "aarch64"))]
            $kernel::<$crate::simd::Plain>($($a),*)
        }
    };
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Every operation on some lanes, with zeros of both signs and the very large and small
    /// among them, as bits.
    #[inline(always)]
    fn everything<W: Wide>(a: &F8, b: &F8, x: &[glam::DVec3], at: &[u32; L]) -> Vec<u32> {
        let grid: Vec<Grid> = x.iter().map(|&p| to_grid(p)).collect();
        let rows: Vec<[f32; 4]> = x
            .iter()
            .map(|p| [p.y, p.x, p.z, -p.x].map(|v| v as f32))
            .collect();
        let places = at.map(|i| (i % 8) as u8);
        let back: [u32; L] = std::array::from_fn(|i| at[7 - i]);
        let (p, q) = (W::load(a), W::load(b));
        let mut all = vec![
            W::all(a.0[1]),
            p + q,
            p - q,
            p * q,
            p / q,
            p + 0.3,
            p - 0.3,
            p * 0.3,
            -p,
            p.abs().sqrt(),
            p.abs(),
            p.max(q),
            p.min(q),
            q.max(p),
            q.min(p),
            p.gt(q),
            q.gt(p),
            W::pick(p.gt(q), p, q),
            W::pick(p, q, p),
            W::gather(&a.0, &places.map(u32::from)),
            W::zero(),
            atan2(p, q),
        ];
        let (rows_at, fourth) = W::rows(&rows, at);
        let (turned, w) = W::turn((rows_at, fourth), &places);
        let between = W::between(&grid, at, &back);
        for v in [rows_at, turned, between, W::vectors(x, at, x[3])] {
            all.extend([v.x, v.y, v.z]);
        }
        all.extend([fourth, w]);
        let mut to = rows.clone();
        // Two lanes go to one place: which comes first tells in the last bit.
        W::scatter_add(between, &mut to, &at.map(|i| i / 2));
        let numbers = all.iter().flat_map(|v| v.lanes());
        let numbers = numbers
            .chain(to.into_iter().flatten())
            .chain([p.sum(), p.least()]);
        let masks = [W::bits(p.gt(q)), W::bits(p), W::any(p) as u32];
        numbers.map(f32::to_bits).chain(masks).collect()
    }
    wide!(
        fn widest = everything(a: &F8, b: &F8, x: &[glam::DVec3], at: &[u32; L]) -> Vec<u32>
    );

    #[test]
    fn the_machines_own_lanes_do_as_plain_ones() {
        let mut seed = 7u64;
        let mut next = || {
            seed = seed
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (seed >> 33) as u32
        };
        let odd = [0.0, -0.0, 1e-42, -3e38, 2.0, -2.0, f32::INFINITY, 1.0];
        for round in 0..2000 {
            let mut lane = |_| match next() % 4 {
                0 => odd[next() as usize % odd.len()],
                _ => (next() as f32 - 1e9) * 1e-8,
            };
            let (a, b): (F8, F8) = (F8([0; L].map(&mut lane)), F8([0; L].map(&mut lane)));
            let mut far = |_| next() as f64 * 1e-9 - 1.0;
            let x: Vec<_> = (0..16)
                .map(|_| glam::DVec3::from_array([0; 3].map(&mut far)))
                .collect();
            let at = [0; L].map(|_| next() % 16);
            let same = |(p, q): (&u32, &u32)| {
                p == q || f32::from_bits(*p).is_nan() && f32::from_bits(*q).is_nan()
            };
            let (own, plain) = (
                widest(&a, &b, &x, &at),
                everything::<Plain>(&a, &b, &x, &at),
            );
            let off = own.iter().zip(&plain).position(|p| !same(p));
            assert!(
                off.is_none(),
                "round {round}, number {off:?}: {a:?} {b:?} {at:?}"
            );
        }
    }

    #[test]
    fn atan2_is_the_angle_all_the_way_round() {
        for k in -3141..=3141 {
            let a = k as f32 * 1e-3;
            let got = atan2(Plain::all(a.sin() * 3.0), Plain::all(a.cos() * 3.0)).lanes()[0];
            assert!((got - a).abs() < 1e-6, "{a}: {got}");
        }
    }
}
