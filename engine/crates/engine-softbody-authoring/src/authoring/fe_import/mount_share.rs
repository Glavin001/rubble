//! `FE_MOUNT_SHARED=1` (off by default): a lump's or subframe's mount is one bushing on one
//! bracket, so its rating (the spring a rubber mount asks, the bracket's yield and break) belongs
//! to the mount, not to each of the beams that stand for it. Without it every beam of a site
//! carries the whole rating: a six-beam engine mount held six bushings' force and stored six
//! times a bushing's energy, which the crash gave back as rebound. The bumper beam's bolts share
//! their proof load the same way (`bumper::BOLT_PROOF_N`, along the car).
//!
//! `FE_MOUNT_SHARED=force` is a separate experiment. Keep the fitted springs so
//! the static support (P16) is unchanged and share the bracket's yield and
//! failure forces. Leave this off in shipping builds. On the midsize, it
//! improved recoil in ordinary frontal controls but increased offset contact
//! work and opened every front cradle mount in the 80 km/h wall. Check
//! `rebound_probe`'s `joints` as push-only stops can mask that disconnection.
//! Before adoption, calibrate each mount family and recheck P15, P16, joint
//! failures, contact work and cabin shape across ordinary and severe impacts.
use super::draft::Draft;

/// Isolate the block bracket from the cradle, suspension and seat mounts.
/// Keep P16 fitted stiffness in the engine-only strength experiment.
fn applies(mode: &str, group: &str) -> bool {
    matches!(mode, "1" | "force") || (mode == "engine" && group == "engine")
}

pub fn on(group: &str) -> bool {
    std::env::var("FE_MOUNT_SHARED").is_ok_and(|v| applies(&v, group))
}

/// Use the largest projection on a vehicle axis. This controls the three
/// axis-aligned loads only. Oblique loads can still have a larger projection.
fn divisors(dirs: &[[f64; 3]], share_spring: bool) -> (f64, f64) {
    let most = |f: &dyn Fn(f64) -> f64| {
        (0..3)
            .map(|k| dirs.iter().map(|v| f(v[k])).sum::<f64>())
            .fold(1.0, f64::max)
    };
    let spring = if share_spring { most(&|c| c * c) } else { 1.0 };
    (most(&|c| c.abs()), spring)
}

/// Share one mount's rating across its bracket beams and centre tie.
pub fn share(d: &mut Draft, first: usize) {
    let dirs: Vec<_> = d.beams[first..]
        .iter()
        .map(|b| (d.p(b.b) - d.p(b.a)).normalize_or_zero().to_array())
        .collect();
    let mode = std::env::var("FE_MOUNT_SHARED").unwrap_or_default();
    let (force, spring) = if mode == "engine" {
        (bracket_divisor(&dirs), 1.)
    } else {
        divisors(&dirs, mode == "1")
    };
    for b in &mut d.beams[first..] {
        b.yield_n = b.yield_n.map(|y| y / force);
        b.break_n = b.break_n.map(|y| y / force);
        b.k = b.k.map(|k| k / spring);
    }
}

#[test]
fn force_sharing_preserves_vertical_stiffness_and_bounds_bracket_load() {
    let dirs = [[0.6, 0.8, 0.0], [-0.6, 0.8, 0.0], [0.0, 1.0, 0.0]];
    for repeats in [1, 2, 5] {
        let beams = dirs.repeat(repeats);
        let (force, spring) = divisors(&beams, false);
        let (both_force, both_spring) = divisors(&beams, true);
        assert_eq!(force, both_force);
        assert_eq!(spring, 1.0);
        let vertical: f64 = beams.iter().map(|d| d[1]).sum();
        let vertical_k: f64 = beams.iter().map(|d| d[1] * d[1]).sum();
        assert!((vertical * (30e3 / force) - 30e3).abs() < 1e-9);
        assert!((vertical * (90e3 / force) - 90e3).abs() < 1e-9);
        assert_eq!(vertical_k, both_spring);
    }
    assert_eq!(divisors(&[], false), (1.0, 1.0));
}

/// The largest sum of absolute direction cosines for any pull axis equals
/// max |sum(sign_i * dir_i)|. A direction parallel to that signed sum
/// achieves the bound. Fix one sign by symmetry. P16 block brackets have
/// up to 2x3 links and one center tie. For unusually large brackets use
/// the conservative spectral bound instead of exponential enumeration.
fn bracket_divisor(dirs: &[[f64; 3]]) -> f64 {
    use glam::DVec3;
    let v: Vec<_> = dirs.iter().copied().map(DVec3::from_array).collect();
    if v.len() > 12 {
        return super::bumper::clips::divisors(&v).0;
    }
    let Some((&start, rest)) = v.split_first() else {
        return 1.;
    };
    (0..1usize << rest.len())
        .map(|mask| {
            rest.iter()
                .enumerate()
                .fold(start, |sum, (i, x)| {
                    if mask & (1 << i) == 0 {
                        sum + *x
                    } else {
                        sum - *x
                    }
                })
                .length()
        })
        .fold(1., f64::max)
}

#[test]
fn engine_only_bound_includes_oblique_loads_without_softening_the_cradle() {
    assert!(applies("engine", "engine"));
    assert!(!applies("engine", "lump_subframe"));
    assert!(!applies("engine", "seat"));
    assert!(applies("force", "lump_subframe"));
    assert!(!applies("0", "engine"));
    for copies in [1, 2, 4, 8] {
        let orthogonal = [[1., 0., 0.], [0., 1., 0.], [0., 0., -1.]].repeat(copies);
        let expected = 3f64.sqrt() * copies as f64;
        assert!((bracket_divisor(&orthogonal) - expected).abs() < 1e-8);
        let opposing = [[0.6, 0.8, 0.], [-0.6, -0.8, 0.]].repeat(copies);
        assert!((bracket_divisor(&opposing) - 2. * copies as f64).abs() < 1e-8);
    }
}
