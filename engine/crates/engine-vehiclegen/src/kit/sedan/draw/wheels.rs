//! Wheels, brakes and what holds them: a road tyre with its grooves, a cast wheel of ten spokes, a disc and its
//! caliper, the arms, struts, springs and shafts.

use super::{BLACK, BRIGHT, INK};
use crate::kit::sedan::shape::{FRONT, REAR, TYRE};
use crate::kit::shape::Tri;
use crate::kit::written::art::{Art, Rgb};
use crate::kit::written::forms::{all, band, block, disc, loft, oval, pipe, smooth, spring, turned};
use crate::mesh::Mat;
use glam::DVec3;
use std::f64::consts::TAU;

/// Half the track, and the rim's radius: 16 inches.
const HUB: f64 = 0.79;
const RIM: f64 = 0.205;
const SILVER: Rgb = [0.46, 0.47, 0.48];
const DARK: Rgb = [0.050, 0.052, 0.055];

/// Round the wheel's axle: so far out from its middle, so far round, so far along.
fn at(r: f64, a: f64, x: f64) -> DVec3 {
    DVec3::new(x, r * a.cos(), r * a.sin())
}

fn tyre() -> Tri {
    // Its side, the shoulder, and a tread with four grooves round it.
    let side = [(RIM - 0.004, 0.084), (RIM + 0.006, 0.097), (0.228, 0.102), (0.262, 0.1075), (0.290, 0.105), (0.309, 0.098), (0.321, 0.086)];
    let mut half: Vec<(f64, f64)> = side.to_vec();
    for (mid, wide) in [(0.055, 0.005), (0.019, 0.006)] {
        half.extend([(TYRE - 0.0015, mid + wide), (TYRE - 0.008, mid + 0.8 * wide), (TYRE - 0.008, mid - 0.8 * wide), (TYRE - 0.0005, mid - wide)]);
    }
    let mut line: Vec<(f64, f64)> = half.iter().map(|&(r, x)| (r, -x)).collect();
    line.extend(half.iter().rev());
    let mut parts = vec![turned(&line, DVec3::ZERO, DVec3::X, 96)];
    // Cuts across its shoulders, as ribs that stand a little proud.
    for k in 0..56 {
        for s in [-1.0, 1.0] {
            let a = TAU * (f64::from(k) + 0.25 * s) / 56.0;
            let ring = |r: f64, x: f64| [(-0.036, 0.0), (0.036, 0.0), (0.036, 1.0), (-0.036, 1.0)].map(|(q, d)| at(r - 0.004 * d, a + q + 0.10 * s * (x - 0.07), x * s)).to_vec();
            parts.push(loft(&[ring(TYRE, 0.064), ring(TYRE - 0.004, 0.085), ring(TYRE - 0.018, 0.099)]));
        }
    }
    all(parts)
}

fn rim() -> [Tri; 3] {
    let barrel = turned(&[(RIM, -0.098), (RIM + 0.012, -0.098), (RIM + 0.002, -0.076), (RIM - 0.016, -0.042), (RIM - 0.010, 0.066), (RIM + 0.012, 0.098), (RIM + 0.006, 0.104), (RIM - 0.008, 0.101), (RIM - 0.020, 0.066), (RIM - 0.024, -0.042), (RIM - 0.008, -0.080)], DVec3::ZERO, DVec3::X, 72);
    let mut cast = vec![turned(&[(0.0, 0.040), (0.070, 0.040), (0.072, 0.058), (0.062, 0.070), (0.033, 0.072), (0.031, 0.064), (0.0, 0.064)], DVec3::ZERO, DVec3::X, 40)];
    for k in 0..10 {
        // In pairs, each a blade from the hub out to the lip, dished.
        let a = TAU * (f64::from(k / 2) + if k % 2 == 0 { -0.115 } else { 0.115 }) / 5.0;
        let lean = if k % 2 == 0 { -0.10 } else { 0.10 };
        let ring = |t: f64| -> Vec<DVec3> {
            let r = 0.050 + (RIM - 0.014 - 0.050) * t;
            let on = a + lean * t;
            let (w, d) = (0.0125 + 0.0035 * (2.0 * t - 1.0).powi(4), 0.014 - 0.003 * t);
            oval(at(r, on, 0.052 + 0.036 * t * t), at(1.0, on + TAU / 4.0, 0.0) * w, DVec3::X * d, 4.0, 12)
        };
        cast.push(loft(&(0..=8).map(|k| ring(f64::from(k) / 8.0)).collect::<Vec<_>>()));
    }
    let mut nuts = vec![disc(0.030, 0.010, DVec3::X * 0.063, DVec3::X, 30)];
    nuts.extend((0..5).map(|k| disc(0.0095, 0.014, at(0.050, TAU * f64::from(k) / 5.0, 0.062), DVec3::X, 6)));
    [barrel, all(cast), all(nuts)]
}

fn brake(front: bool) -> [Tri; 3] {
    let (r, x) = (if front { 0.150 } else { 0.140 }, -0.012);
    let ring = |x: f64| turned(&[(0.086, x), (r, x), (r, x + 0.009), (0.086, x + 0.009)], DVec3::ZERO, DVec3::X, 56);
    let hat = turned(&[(0.0, x + 0.004), (0.088, x + 0.004), (0.088, x + 0.012), (0.076, x + 0.034), (0.0, x + 0.034)], DVec3::ZERO, DVec3::X, 36);
    // The caliper sits over the disc's front edge.
    let ring_of = |a: f64, s: f64| oval(at(r - 0.016, a, x - 0.006), at(0.030 * s, a, 0.0), DVec3::X * 0.032 * s, 5.0, 14);
    let caliper: Vec<Vec<DVec3>> = [(-1.0, 0.72), (-0.9, 0.96), (0.9, 0.96), (1.0, 0.72)].iter().map(|&(t, s)| ring_of(TAU / 4.0 + 0.38 * t, s)).collect();
    [all([ring(x), ring(x - 0.018)]), hat, loft(&caliper)]
}

pub fn add(art: &mut Art) {
    let (tyre, [barrel, cast, nuts]) = (tyre(), rim());
    let to = |m: &Tri, z: f64| -> Tri { (m.0.iter().map(|p| *p + DVec3::new(HUB, TYRE, z)).collect(), m.1.clone()) };
    for (end, z) in [("F", FRONT), ("R", REAR)] {
        let [rotor, hat, caliper] = brake(end == "F");
        let name = |what: &str| format!("{what}_{end}L");
        art.pair(&name("wheel"), Mat::Rubber, BLACK, &to(&tyre, z));
        let rim = name("rim");
        art.pair(&rim, Mat::Paint, DARK, &to(&barrel, z));
        art.pair(&rim, Mat::LampEmissive, SILVER, &to(&cast, z));
        art.pair(&rim, Mat::Chrome, BRIGHT, &to(&nuts, z));
        let hub = name("hub_caliper");
        art.pair(&hub, Mat::LampEmissive, [0.42, 0.41, 0.40], &to(&rotor, z));
        art.pair(&hub, Mat::MetalBare, [0.5; 3], &to(&hat, z));
        art.pair(&hub, Mat::Paint, [0.20, 0.20, 0.20], &to(&caliper, z));
        legs(art, end, z);
    }
}

fn legs(art: &mut Art, end: &str, z: f64) {
    let p = |x: f64, y: f64, dz: f64| DVec3::new(x, y, z + dz);
    let name = |what: &str| format!("{what}_{end}L");
    let steel = |art: &mut Art, n: &str, m: &Tri| art.pair(n, Mat::MetalBare, [0.75; 3], m);
    // The lower arm, a fork from the subframe to the hub.
    let ball = p(0.685, 0.225, 0.0);
    let fork = all([
        band(&[p(0.370, 0.245, 0.145), p(0.520, 0.234, 0.080), ball], 0.032, 0.024, DVec3::Y),
        band(&[p(0.370, 0.245, -0.145), p(0.520, 0.234, -0.080), ball], 0.032, 0.024, DVec3::Y),
        disc(0.028, 0.048, ball - DVec3::Y * 0.024, DVec3::Y, 18),
        disc(0.025, 0.050, p(0.370, 0.245, 0.120), DVec3::Z, 16),
        disc(0.025, 0.050, p(0.370, 0.245, -0.170), DVec3::Z, 16),
    ]);
    art.pair(&name("arm"), Mat::Paint, DARK, &fork);
    steel(art, &name("hub_caliper"), &all([block(p(0.695, 0.325, 0.0), DVec3::new(0.030, 0.090, 0.040), 0.012), disc(0.055, 0.070, p(0.672, 0.325, 0.0), DVec3::X, 24)]));
    // The strut in its spring.
    let (low, high) = (p(0.655, 0.370, 0.0), p(0.580, if end == "F" { 0.805 } else { 0.760 }, 0.0));
    let on = |t: f64| low.lerp(high, t);
    let strut = name("strut");
    steel(art, &strut, &pipe(&[on(0.0), on(0.50)], 0.025, 16));
    art.pair(&strut, Mat::Chrome, [0.8; 3], &pipe(&[on(0.50), on(1.0)], 0.010, 10));
    art.pair(&strut, Mat::Paint, INK, &spring(on(0.40), on(0.95), 0.050, 5.5, 0.0066));
    let up = (high - low).normalize();
    steel(art, &strut, &all([disc(0.060, 0.007, on(0.385), up, 24), disc(0.060, 0.010, on(0.955), up, 24)]));
    // The shaft with its gaiters, and the rod that steers or keeps the wheel straight.
    if end == "F" {
        let shaft = name("halfshaft");
        let (a, b) = (p(0.200, 0.345, 0.0), p(0.680, 0.330, 0.0));
        steel(art, &shaft, &pipe(&[a, b], 0.014, 12));
        for (q, s) in [(a, 1.0), (b, -1.0)] {
            let mut line = vec![(0.0, 0.0)];
            line.extend((0..10).map(|k| (0.043 - 0.0024 * f64::from(k) + if k % 2 == 0 { 0.005 } else { -0.003 }, 0.009 * f64::from(k))));
            line.push((0.0, 0.088));
            art.pair(&shaft, Mat::Rubber, BLACK, &turned(&line, q, DVec3::X * s, 24));
        }
    }
    let rod = smooth(&[[0.350, 0.290, z - 0.115], [0.500, 0.288, z - 0.118], [0.685, 0.290, z - 0.110]], 6);
    steel(art, &name("toe_link"), &pipe(&rod, 0.009, 10));
}
