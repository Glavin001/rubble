//! `FE_MOUNT_SHARED=1` (off by default): a lump's or subframe's mount is one bushing on one
//! bracket, so its rating (the spring a rubber mount asks, the bracket's yield and break) belongs
//! to the mount, not to each of the beams that stand for it. Without it every beam of a site
//! carries the whole rating: a six-beam engine mount held six bushings' force and stored six
//! times a bushing's energy, which the crash gave back as rebound. The bumper beam's bolts share
//! their proof load the same way (`bumper::BOLT_PROOF_N`, along the car).
use super::draft::Draft;

/// Whether mounts share their rating among their beams.
pub fn on() -> bool {
    std::env::var("FE_MOUNT_SHARED").is_ok_and(|v| v == "1")
}

/// Shares the rating of the mount whose beams are `first..` among them: each beam's yield and
/// break are divided by the sum of |cos| along the direction the beams cover most (so the mount
/// holds its rating that way and no more any way), and a set spring by the sum of cos² along it.
pub fn share(d: &mut Draft, first: usize) {
    let dirs: Vec<[f64; 3]> = (first..d.beams.len()).map(|j| (d.p(d.beams[j].b) - d.p(d.beams[j].a)).normalize_or_zero().to_array()).collect();
    let most = |f: &dyn Fn(f64) -> f64| (0..3).map(|k| dirs.iter().map(|v| f(v[k])).sum::<f64>()).fold(0.0, f64::max).max(1.0);
    let (force, spring) = (most(&|c| c.abs()), most(&|c| c * c));
    for b in &mut d.beams[first..] {
        b.yield_n = b.yield_n.map(|y| y / force);
        b.break_n = b.break_n.map(|y| y / force);
        b.k = b.k.map(|k| k / spring);
    }
}
