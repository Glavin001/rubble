//! Lines: between two points, round a corner, and from the car's left over its middle to its right.

use glam::DVec3;

pub fn mix(a: DVec3, b: DVec3, t: f64) -> DVec3 {
    a + (b - a) * t
}
/// A curve that leaves `a` for `b` and arrives at `c` from it.
pub fn bend(a: DVec3, b: DVec3, c: DVec3, t: f64) -> DVec3 {
    mix(mix(a, b, t), mix(b, c, t), t)
}

pub fn to(p: &[[f64; 3]]) -> Vec<DVec3> {
    p.iter().map(|&p| p.into()).collect()
}
/// From the left through the middle to the right.
pub fn over(half: &[[f64; 3]]) -> Vec<DVec3> {
    let left = to(half);
    let right = left.iter().rev().filter(|p| p.x > 1e-9).map(|p| DVec3::new(-p.x, p.y, p.z));
    left.iter().copied().chain(right).collect()
}
