//! Wheels, brakes and what holds them: a gravel tyre with its blocks, a cast wheel of six forked
//! spokes, a drilled disc and its caliper, the arms, struts, springs and shafts.

use super::art::{faces, right, Art};
use super::forms::{all, band, block, disc, loft, oval, pipe, smooth, turned};
use super::livery::{AMBER, INK, IVORY};
use super::paint::Place;
use crate::kit::rally::patch::flip;
use crate::kit::rally::shape::{AXLE, TYRE};
use crate::kit::shape::Tri;
use crate::mesh::Mat;
use glam::DVec3;
use std::f64::consts::TAU;

const HUB: f64 = 0.81;
const RIM: f64 = 0.205;
pub const BRONZE: [f32; 3] = [0.46, 0.27, 0.075];

/// Round the wheel's axle: so far out from its middle, so far round, so far along.
fn at(r: f64, a: f64, x: f64) -> DVec3 {
    DVec3::new(x, r * a.cos(), r * a.sin())
}

fn tyre() -> Tri {
    let side = [(RIM - 0.004, 0.074), (RIM + 0.006, 0.088), (0.228, 0.093), (0.262, 0.100), (0.288, 0.098), (0.303, 0.091), (0.311, 0.078)];
    let mut line: Vec<(f64, f64)> = side.iter().map(|&(r, x)| (r, -x)).collect();
    line.extend(side.iter().rev());
    let mut parts = vec![turned(&line, DVec3::ZERO, DVec3::X, 120)];
    // The tread: rows of blocks, each row a little on from the last.
    let n = 42;
    for (row, (x, wide)) in [(-0.074, 0.036), (-0.026, 0.040), (0.026, 0.040), (0.074, 0.036)].into_iter().enumerate() {
        for k in 0..n {
            let a = TAU * (f64::from(k) + 0.5 * (row % 2) as f64) / f64::from(n);
            let edge = if f64::abs(x) > 0.05 { 0.004 } else { 0.0 };
            let turn = 0.018 * f64::from(if x > 0.0 { 1 } else { -1 });
            let ring = |r: f64, s: f64| -> Vec<DVec3> {
                let (w, l) = (0.5 * wide * s, 0.5 * 0.66 * TAU / f64::from(n) * s);
                [(-w, -l), (w, -l), (w, l), (-w, l)].iter().map(|&(p, q)| at(r - edge * (p * x).signum().max(0.0), a + q + turn * p / wide, x + p)).collect()
            };
            parts.push(loft(&[ring(0.300, 1.0), ring(TYRE, 0.94)]));
        }
    }
    all(parts)
}

fn rim() -> [Tri; 3] {
    let barrel = turned(&[(RIM, -0.090), (RIM + 0.012, -0.090), (RIM + 0.002, -0.070), (RIM - 0.016, -0.040), (RIM - 0.010, 0.060), (RIM + 0.012, 0.090), (RIM + 0.006, 0.095), (RIM - 0.008, 0.092), (RIM - 0.020, 0.060), (RIM - 0.024, -0.040), (RIM - 0.008, -0.074)], DVec3::ZERO, DVec3::X, 96);
    let mut cast = vec![turned(&[(0.0, 0.030), (0.074, 0.030), (0.074, 0.050), (0.066, 0.058), (0.032, 0.058), (0.030, 0.052), (0.0, 0.052)], DVec3::ZERO, DVec3::X, 48)];
    for k in 0..6 {
        let a = TAU * f64::from(k) / 6.0;
        for s in [-1.0, 1.0] {
            // From the hub out to the lip, forking on the way, hollow at the middle.
            let ring = |t: f64| -> Vec<DVec3> {
                let r = 0.050 + (RIM - 0.016 - 0.050) * t;
                let on = a + s * (0.10 + 0.155 * t.powf(1.5));
                let (w, d) = (0.0155 - 0.0035 * t + 0.004 * (2.0 * t - 1.0).powi(4), 0.013 - 0.003 * t);
                let x = 0.036 + 0.042 * t * t;
                oval(at(r, on, x), at(1.0, on + TAU / 4.0, 0.0) * w, DVec3::X * d, 4.5, 12)
            };
            let rings: Vec<Vec<DVec3>> = (0..=10).map(|k| ring(f64::from(k) / 10.0)).collect();
            cast.push(loft(&rings));
        }
    }
    let mut nuts = vec![disc(0.026, 0.012, DVec3::X * 0.052, DVec3::X, 24), disc(0.018, 0.018, DVec3::X * 0.052, DVec3::X, 6)];
    for k in 0..5 {
        let p = at(0.050, TAU * (f64::from(k) + 0.25) / 5.0, 0.050);
        nuts.push(disc(0.0095, 0.020, p, DVec3::X, 6));
    }
    [barrel, all(cast), all(nuts)]
}

fn brake() -> [Tri; 3] {
    let (r, x) = (0.166, -0.012);
    let ring = |x: f64| turned(&[(0.092, x), (r, x), (r, x + 0.009), (0.092, x + 0.009)], DVec3::ZERO, DVec3::X, 72);
    let mut rotor = vec![ring(x), ring(x - 0.020)];
    for k in 0..36 {
        let a = TAU * f64::from(k) / 36.0;
        rotor.push(pipe(&[at(0.095, a, x - 0.005), at(r - 0.003, a + 0.12, x - 0.005)], 0.0046, 5));
    }
    let hat = turned(&[(0.0, x + 0.004), (0.094, x + 0.004), (0.094, x + 0.012), (0.080, x + 0.030), (0.0, x + 0.030)], DVec3::ZERO, DVec3::X, 48);
    // The caliper sits over the disc's front edge.
    let ring = |a: f64, s: f64| oval(at(0.152, a, x - 0.006), at(0.034 * s, a, 0.0), DVec3::X * 0.034 * s, 5.0, 16);
    let half: f64 = 0.40;
    let caliper: Vec<Vec<DVec3>> = [(-1.0, 0.72), (-0.92, 0.95), (-0.4, 1.0), (0.4, 1.0), (0.92, 0.95), (1.0, 0.72)].iter().map(|&(t, s)| ring(TAU / 4.0 + half * t, s)).collect();
    [all(rotor), hat, loft(&caliper)]
}

/// A spring of so many turns about a line.
fn spring(a: DVec3, b: DVec3, r: f64, turns: f64, wire: f64) -> Tri {
    let d = (b - a).normalize();
    let u = d.any_orthonormal_vector();
    let v = d.cross(u);
    let n = (turns * 18.0) as usize;
    let path: Vec<DVec3> = (0..=n).map(|k| {
        let t = k as f64 / n as f64;
        let g = TAU * turns * t;
        a.lerp(b, t) + (u * g.cos() + v * g.sin()) * r
    }).collect();
    pipe(&path, wire, 7)
}

pub fn add(art: &mut Art) {
    let (tyre, [barrel, cast, nuts], [rotor, hat, caliper]) = (tyre(), rim(), brake());
    let to = |m: &Tri, z: f64| -> Tri { (m.0.iter().map(|p| *p + DVec3::new(HUB, TYRE, z)).collect(), m.1.clone()) };
    for (end, z) in [("F", AXLE), ("R", -AXLE)] {
        let name = |what: &str| format!("{what}_{end}L");
        // The maker's name on the side that is seen, the right way up on either side.
        for left in [true, false] {
            let m = if left { to(&tyre, z) } else { flip(&to(&tyre, z)) };
            let mut f = faces(&m, Mat::Rubber, [1.0; 3]);
            let mut words = Place::side(left, z, TYRE + 0.262).text("BEDROCK", 0.034, 0.21, IVORY);
            words.extend(Place::side(left, z, TYRE - 0.262).text("GRAVEL", 0.030, 0.21, IVORY));
            for w in words {
                f = w.paint(f);
            }
            // Rubber takes no colour: what is written is paint.
            for f in f.iter_mut().filter(|f| f.rgb != [1.0; 3]) {
                f.mat = Mat::Paint;
            }
            let n = name("wheel");
            art.faces(&if left { n } else { right(&n) }, "trim", f);
        }
        let rim = name("rim");
        art.pair(&rim, Mat::Paint, BRONZE, &to(&barrel, z));
        art.pair(&rim, Mat::Paint, BRONZE, &to(&cast, z));
        art.pair(&rim, Mat::LampEmissive, [0.55; 3], &to(&nuts, z));
        let hub = name("hub_caliper");
        art.pair(&hub, Mat::LampEmissive, [0.42, 0.41, 0.40], &to(&rotor, z));
        art.pair(&hub, Mat::MetalBare, [0.5; 3], &to(&hat, z));
        art.pair(&hub, Mat::Paint, AMBER, &to(&caliper, z));
        legs(art, end, z);
    }
}

fn legs(art: &mut Art, end: &str, z: f64) {
    let p = |x: f64, y: f64, dz: f64| DVec3::new(x, y, z + dz);
    let name = |what: &str| format!("{what}_{end}L");
    let steel = |art: &mut Art, n: &str, m: &Tri| art.pair(n, Mat::MetalBare, [0.75; 3], m);
    // The lower arm, a fork from the subframe to the hub.
    let arm = name("arm");
    let ball = p(0.690, 0.225, 0.0);
    let fork = all([
        band(&[p(0.350, 0.240, 0.145), p(0.520, 0.232, 0.085), ball], 0.030, 0.026, DVec3::Y),
        band(&[p(0.350, 0.240, -0.145), p(0.520, 0.232, -0.085), ball], 0.030, 0.026, DVec3::Y),
        band(&[p(0.500, 0.232, 0.090), p(0.500, 0.232, -0.090)], 0.022, 0.020, DVec3::Y),
        disc(0.030, 0.050, ball - DVec3::Y * 0.025, DVec3::Y, 20),
        disc(0.026, 0.050, p(0.350, 0.240, 0.120), DVec3::Z, 18),
        disc(0.026, 0.050, p(0.350, 0.240, -0.170), DVec3::Z, 18),
    ]);
    art.pair(&arm, Mat::Paint, [0.09, 0.095, 0.10], &fork);
    let knuckle = all([block(p(0.705, 0.325, 0.0), DVec3::new(0.030, 0.090, 0.040), 0.012), disc(0.058, 0.070, p(0.680, 0.325, 0.0), DVec3::X, 28)]);
    steel(art, &name("hub_caliper"), &knuckle);
    // The strut in its spring.
    let (low, high) = (p(0.672, 0.360, 0.0), p(0.560, 0.758, 0.0));
    let on = |t: f64| low.lerp(high, t);
    let strut = name("strut");
    steel(art, &strut, &pipe(&[on(0.0), on(0.50)], 0.026, 18));
    art.pair(&strut, Mat::Chrome, [0.8; 3], &pipe(&[on(0.50), on(1.0)], 0.011, 12));
    art.pair(&strut, Mat::Paint, AMBER, &spring(on(0.40), on(0.95), 0.046, 6.5, 0.0062));
    let up = (high - low).normalize();
    steel(art, &strut, &all([disc(0.056, 0.007, on(0.385), up, 28), disc(0.056, 0.010, on(0.955), up, 28)]));
    // The shaft with its gaiters, and the rod that steers or keeps the wheel straight.
    let shaft = name("halfshaft");
    let (a, b) = (p(0.150, 0.335, 0.0), p(0.690, 0.325, 0.0));
    steel(art, &shaft, &pipe(&[a, b], 0.015, 14));
    for (q, s) in [(a, 1.0), (b, -1.0)] {
        let folds: Vec<(f64, f64)> = (0..12).map(|k| (0.044 - 0.0022 * f64::from(k) + if k % 2 == 0 { 0.005 } else { -0.003 }, 0.008 * f64::from(k))).collect();
        let mut line = vec![(0.0, 0.0)];
        line.extend(folds);
        line.push((0.0, 0.088));
        art.pair(&shaft, Mat::Rubber, [1.0; 3], &turned(&line, q, DVec3::X * s, 28));
    }
    let rod = smooth(&[[0.330, 0.290, z - 0.115], [0.500, 0.288, z - 0.118], [0.690, 0.290, z - 0.110]], 6);
    steel(art, &name("toe_link"), &pipe(&rod, 0.010, 10));
    // A line for the brake, and its fitting.
    let line = smooth(&[[0.560, 0.560, z - 0.10], [0.600, 0.470, z - 0.13], [0.660, 0.400, z - 0.09], [0.700, 0.420, z - 0.02]], 8);
    art.pair(&strut, Mat::Paint, INK, &pipe(&line, 0.0055, 8));
}
