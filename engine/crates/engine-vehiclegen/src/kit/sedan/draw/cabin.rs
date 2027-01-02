//! What is in the cabin: two seats and a bench, the dash, wheel, lever and pedals, the doors' cards and the
//! carpet.

use super::{BLACK, BRIGHT, INK};
use crate::kit::sedan::frame::{floor, BOOT};
use crate::kit::sedan::shape::DOOR;
use crate::kit::sedan::skin::Skin;
use crate::kit::shape::Tri;
use crate::kit::written::art::{Art, Rgb};
use crate::kit::written::forms::{all, band, block, disc, loft, oval, pipe, smooth, turned};
use crate::kit::written::patch::{hem, turned_over, Patch};
use crate::mesh::Mat;
use glam::DVec3;

const SEAT: f64 = 0.365;
const CLOTH: Rgb = [0.060, 0.056, 0.050];
const TRIM: Rgb = [0.110, 0.100, 0.088];
const CARPET: Rgb = [0.022, 0.022, 0.024];

fn p(x: f64, y: f64, z: f64) -> DVec3 {
    DVec3::new(x, y, z)
}

pub fn add(art: &mut Art, s: &Skin) {
    for (side, x) in [("l", SEAT), ("r", -SEAT)] {
        let on = format!("seat_front_{side}");
        let seat = Seat { x, half: 0.245, foot: p(0.0, 0.440, 0.140), hip: p(0.0, 0.400, -0.345), top: p(0.0, 0.985, -0.560), wings: 0.050 };
        seat.draw(art, &on, 1);
        let rails = [-0.19, 0.19].map(|d| block(p(x + d, floor(0.3) + 0.075, -0.090), p(0.018, 0.062, 0.240), 0.006));
        art.add(&on, Mat::TrimBlack, BLACK, &all(rails));
    }
    let bench = Seat { x: 0.0, half: 0.610, foot: p(0.0, 0.535, -0.770), hip: p(0.0, 0.500, -1.175), top: p(0.0, 0.930, -1.300), wings: 0.018 };
    bench.draw(art, "rear_floor_bench", 3);
    dash(art);
    controls(art);
    cards(art, s);
    carpet(art);
}

/// A seat: where its cushion begins, where that meets the back, and the back's top.
struct Seat {
    x: f64,
    half: f64,
    foot: DVec3,
    hip: DVec3,
    top: DVec3,
    wings: f64,
}

impl Seat {
    fn draw(&self, art: &mut Art, on: &str, heads: u32) {
        let (along, back) = ((self.hip - self.foot).normalize(), (self.top - self.hip).normalize());
        // Two pads, each a rounded slab, fuller at its sides, with a line of stitching to either side.
        for (a, b, thick) in [(self.foot, self.hip, 0.060), (self.hip + back * 0.035 - along * 0.015, self.top, 0.052)] {
            let d = (b - a).normalize();
            let up = d.cross(DVec3::X).normalize();
            let up = if up.y + up.z > 0.0 { up } else { -up };
            let face = |u: f64, v: f64| {
                let edge = |t: f64, by: f64| (1.0 - ((t.abs() - (1.0 - by)).max(0.0) / by).powi(3)).max(0.0).powf(0.45);
                let groove = (-((u.abs() - 0.66) / 0.025).powi(2)).exp() * 0.008;
                let wing = self.wings * ((u.abs() - 0.60).max(0.0) / 0.40).powf(1.4);
                let narrow = 1.0 - 0.10 * v * f64::from(self.half < 0.4);
                a + (b - a) * v + DVec3::X * (self.x + self.half * narrow * u) + up * ((thick + wing) * edge(u, 0.12) * edge(2.0 * v - 1.0, 0.16) - groove)
            };
            let front = Patch::new(&[-1.0, -0.66, 0.0, 0.66, 1.0], &[0.0, 0.5, 1.0], face).cut(0.026);
            let behind = Patch::new(&[-1.0, 0.0, 1.0], &[0.0, 1.0], |u, v| face(u, v) - up * (2.0 * (face(u, v) - (a + (b - a) * v)).dot(up)) * 0.7).cut(0.05);
            let towards = |m: Tri| {
                let n: DVec3 = m.1.iter().map(|t| (m.0[t[1] as usize] - m.0[t[0] as usize]).cross(m.0[t[2] as usize] - m.0[t[0] as usize])).sum();
                if n.dot(up) > 0.0 { m } else { turned_over(&m) }
            };
            art.add(on, Mat::InteriorFabric, CLOTH, &towards(front));
            art.add(on, Mat::InteriorFabric, CLOTH, &turned_over(&towards(behind)));
        }
        for k in 0..heads {
            let x = self.x + if heads == 1 { 0.0 } else { (f64::from(k) - 1.0) * 0.400 };
            let c = DVec3::new(x, self.top.y + 0.115, self.top.z - 0.010);
            let pad = [(-0.120, 0.6), (-0.105, 0.95), (0.0, 1.0), (0.105, 0.95), (0.120, 0.6)].map(|(d, s)| oval(c + DVec3::X * d, DVec3::Y * 0.072 * s, DVec3::Z * 0.036 * s, 3.0, 20));
            art.add(on, Mat::InteriorFabric, CLOTH, &loft(&pad));
            art.add(on, Mat::Chrome, BRIGHT, &all([-0.05, 0.05].map(|d| pipe(&[c + p(d, -0.050, 0.0), c + p(d, -0.140, 0.008)], 0.0055, 8))));
        }
    }
}

fn dash(art: &mut Art) {
    let on = "instrument_panel";
    let ring = |x: f64| -> Vec<DVec3> {
        let t = (x.abs() / 0.70).min(1.0);
        let z = -0.045 * t * t;
        [(0.905, 0.860), (0.920, 0.700), (0.915, 0.560), (0.885, 0.520), (0.800, 0.505), (0.760, 0.540), (0.640, 0.570), (0.560, 0.640), (0.600, 0.780), (0.800, 0.880)].iter().map(|&(y, q)| p(x, y - 0.018 * t, q + z)).collect()
    };
    art.add(on, Mat::TrimBlack, BLACK, &loft(&(0..=28).map(|k| ring(-0.700 + 1.400 * f64::from(k) / 28.0)).collect::<Vec<_>>()));
    // A pale band across it, vents at its ends and middle, the screen and the knobs under it.
    let strip: Vec<DVec3> = (0..=24).map(|k| -0.690 + 1.380 * f64::from(k) / 24.0).map(|x| p(x, 0.832, 0.5085 - 0.045 * (x / 0.70_f64).powi(2))).collect();
    art.add(on, Mat::LampEmissive, [0.35, 0.34, 0.32], &band(&strip, 0.020, 0.006, DVec3::Y));
    for x in [-0.62, -0.145, 0.145, 0.62] {
        let z = 0.510 - 0.045 * (x / 0.70_f64).powi(2);
        art.add(on, Mat::Paint, INK, &block(p(x, 0.865, z), p(0.052, 0.018, 0.010), 0.004));
        art.add(on, Mat::LampEmissive, BRIGHT, &all([-0.008, 0.0, 0.008].map(|d| block(p(x, 0.865 + d, z - 0.0102), p(0.046, 0.0012, 0.002), 0.0008))));
    }
    art.add(on, Mat::Paint, INK, &block(p(0.0, 0.930, 0.545), p(0.110, 0.056, 0.008), 0.005));
    art.add(on, Mat::LampEmissive, [0.10, 0.22, 0.38], &block(p(0.0, 0.930, 0.5368), p(0.100, 0.047, 0.0008), 0.0005));
    art.add(on, Mat::LampEmissive, [0.70, 0.80, 0.88], &all([block(p(-0.045, 0.944, 0.5358), p(0.036, 0.018, 0.0006), 0.0004), block(p(0.048, 0.950, 0.5358), p(0.034, 0.010, 0.0006), 0.0004), block(p(0.048, 0.920, 0.5358), p(0.034, 0.010, 0.0006), 0.0004)]));
    for x in [-0.070, 0.0, 0.070] {
        art.add(on, Mat::LampEmissive, BRIGHT, &disc(0.020, 0.018, p(x, 0.775, 0.525), DVec3::NEG_Z, 24));
    }
    // The dials under their hood.
    let hood = |z: f64, s: f64| oval(p(SEAT, 0.915, z), DVec3::X * 0.165 * s, DVec3::Y * 0.060 * s, 3.0, 28);
    art.add(on, Mat::TrimBlack, BLACK, &loft(&[hood(0.505, 1.0), hood(0.620, 0.95), hood(0.720, 0.60)]));
    for d in [-0.075, 0.075] {
        let c = p(SEAT + d, 0.920, 0.5045);
        art.add(on, Mat::Paint, INK, &disc(0.046, 0.002, c, DVec3::NEG_Z, 32));
        art.add(on, Mat::LampEmissive, [0.75; 3], &all((0..11).map(|k| {
            let a = -2.2 + 4.4 * f64::from(k) / 10.0;
            let q = |r: f64| c + p(r * a.sin(), r * a.cos(), -0.0026);
            pipe(&[q(0.036), q(0.043)], 0.0010, 4)
        })));
        art.add(on, Mat::LampEmissive, [0.90, 0.10, 0.03], &pipe(&[c + p(0.0, 0.0, -0.004), c + p(0.026, 0.020, -0.004)], 0.0014, 5));
    }
}

fn controls(art: &mut Art) {
    let on = "steering_wheel";
    let c = p(SEAT, 0.830, 0.255);
    let axis = p(0.0, 0.40, -0.92).normalize();
    let up = (DVec3::Y - axis * axis.y).normalize();
    let round: Vec<DVec3> = (0..=40).map(|k| std::f64::consts::TAU * f64::from(k) / 40.0).map(|a| c + (DVec3::X * a.sin() + up * a.cos()) * 0.180).collect();
    art.add(on, Mat::Paint, INK, &pipe(&round, 0.0145, 12));
    let spokes = [(-0.172, 0.010), (0.172, 0.010), (0.0, -0.172)].map(|(a, b)| band(&[c - axis * 0.012, c + DVec3::X * a + up * b], 0.040, 0.012, axis));
    art.add(on, Mat::TrimBlack, BLACK, &all(spokes));
    let pad = |d: f64, s: f64| oval(c + axis * d, DVec3::X * 0.082 * s, up * 0.066 * s, 3.0, 28);
    art.add(on, Mat::TrimBlack, BLACK, &all([loft(&[pad(-0.030, 1.0), pad(0.010, 1.0), pad(0.020, 0.80)]), pipe(&[c, c - axis * 0.34], 0.032, 14)]));
    art.add(on, Mat::TrimBlack, BLACK, &all([-1.0, 1.0].map(|s| pipe(&[c - axis * 0.085, c - axis * 0.080 + p(s * 0.150, 0.020, 0.0)], 0.0065, 8))));
    // Between the seats: a box with the lever, the handbrake and two cups.
    let on = "console";
    art.add(on, Mat::TrimBlack, BLACK, &all([block(p(0.0, 0.450, 0.090), p(0.092, 0.050, 0.420), 0.014), block(p(0.0, 0.535, -0.420), p(0.088, 0.060, 0.150), 0.018), block(p(0.0, 0.600, 0.560), p(0.105, 0.150, 0.045), 0.014)]));
    let (foot, top) = (p(0.0, 0.500, 0.300), p(0.0, 0.640, 0.262));
    art.add(on, Mat::Chrome, BRIGHT, &all([pipe(&[foot, top], 0.007, 10), disc(0.046, 0.005, foot, DVec3::Y, 24)]));
    art.add(on, Mat::TrimBlack, BLACK, &all([turned(&[(0.0, -0.022), (0.016, -0.018), (0.024, 0.004), (0.018, 0.022), (0.0, 0.026)], top, DVec3::Y, 20), turned(&[(0.044, 0.0), (0.030, 0.030), (0.014, 0.060), (0.0, 0.062)], foot, DVec3::Y, 20)]));
    art.add(on, Mat::TrimBlack, BLACK, &pipe(&[p(0.045, 0.505, -0.060), p(0.045, 0.545, 0.080), p(0.045, 0.560, 0.150)], 0.014, 12));
    art.add(on, Mat::Paint, INK, &all([0.0, 0.095].map(|d| turned(&[(0.038, 0.0), (0.041, 0.0), (0.041, 0.006), (0.038, 0.006)], p(-0.032, 0.499, 0.100 + d), DVec3::Y, 26))));
    // Pedals.
    for (x, half) in [(0.255, 0.022), (0.365, 0.040)] {
        art.add("firewall_pedals", Mat::TrimBlack, BLACK, &all([block(p(x, 0.375, 0.700), p(half, 0.040, 0.006), 0.003), pipe(&[p(x, 0.400, 0.706), p(x, 0.520, 0.760), p(x, 0.580, 0.840)], 0.007, 8)]));
    }
}

fn cards(art: &mut Art, s: &Skin) {
    let b = &s.0;
    for (end, z, pull) in [("F", [DOOR[0] - 0.045, DOOR[1] + 0.045], 0.130), ("R", [DOOR[1] - 0.045, -0.965], -0.560)] {
        let on = format!("door_trim_{end}L");
        let face = |u: f64, v: f64, more: f64| {
            let z = z[0] + (z[1] - z[0]) * u;
            let rest = 0.030 * (-((v - 0.62) / 0.085).powi(2)).exp();
            b.on_side(0.400 + 0.505 * v, z) - DVec3::X * (0.066 + rest - 0.022 * v.powi(6) + more)
        };
        let card = |v: [f64; 2], more: f64| turned_over(&Patch::new(&[0.0, 1.0], &v, move |u, v| face(u, v, more)).cut(0.03));
        art.pair(&on, Mat::InteriorFabric, TRIM, &hem(&card([0.0, 1.0], 0.0), 0.006));
        art.pair(&on, Mat::InteriorFabric, CARPET, &hem(&card([0.66, 0.93], 0.003), 0.003));
        let at = |v: f64, z0: f64| face((z0 - z[0]) / (z[1] - z[0]), v, 0.0);
        art.pair(&on, Mat::Chrome, BRIGHT, &band(&smooth(&[at(0.80, pull + 0.075).to_array(), (at(0.80, pull) - DVec3::X * 0.014).to_array(), at(0.80, pull - 0.075).to_array()], 6), 0.014, 0.005, DVec3::X));
        let speaker = at(0.22, if end == "F" { 0.560 } else { -0.420 });
        art.pair(&on, Mat::TrimBlack, BLACK, &disc(0.075, 0.008, speaker, DVec3::NEG_X, 32));
    }
}

fn carpet(art: &mut Art) {
    let lay = |x: [f64; 4], at: &dyn Fn(f64, f64) -> DVec3| Patch::new(&x, &[0.0, 1.0], at).cut(0.05);
    let wide = [-0.690, -0.170, 0.170, 0.690];
    art.add("floor_carpet", Mat::InteriorFabric, CARPET, &face_up(lay(wide, &|x, v| p(x, floor(x) + 0.060, 0.840 - 1.640 * v))));
    art.add("rear_floor_carpet", Mat::InteriorFabric, CARPET, &face_up(lay([-0.600, -0.2, 0.2, 0.600], &|x, v| p(x, BOOT + 0.040, -1.330 - 0.900 * v))));
    // The roof's lining.
    let head = Patch::new(&[-0.560, 0.0, 0.560], &[0.0, 1.0], |x, v| p(x, 1.362 - 0.045 * (x / 0.56).powi(2) - 0.040 * (2.0 * v - 1.0).powi(2), 0.130 - 1.120 * v)).cut(0.06);
    art.add("roof_panel_c_lining", Mat::InteriorFabric, [0.30, 0.29, 0.27], &turned_over(&face_up(head)));
}
fn face_up(m: Tri) -> Tri {
    let n: f64 = m.1.iter().map(|t| (m.0[t[1] as usize] - m.0[t[0] as usize]).cross(m.0[t[2] as usize] - m.0[t[0] as usize]).y).sum();
    if n > 0.0 { m } else { turned_over(&m) }
}
