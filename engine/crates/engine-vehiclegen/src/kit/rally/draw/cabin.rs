//! What is in the cabin: two bucket seats and who sits in them, the dash, wheel, levers and
//! screens, the doors' cards, and what is stowed behind.

use crate::kit::written::art::{Art, Rgb};
use crate::kit::written::forms::{all, band, block, disc, loft, oval, pipe, plate, smooth, turned};
use super::livery::{AMBER, INK, IVORY, PINE, WHITE};
use crate::kit::written::patch::{hem, Patch};
use crate::kit::rally::shape::DOOR;
use crate::kit::rally::skin::Skin;
use crate::mesh::Mat;
use glam::{DVec2, DVec3};

const SEAT: f64 = 0.335;
const BLACK: Rgb = [1.0; 3];
const BRIGHT: Rgb = [0.60; 3];
const CLOTH: Rgb = [0.020, 0.024, 0.030];

fn p(x: f64, y: f64, z: f64) -> DVec3 {
    DVec3::new(x, y, z)
}

pub fn add(art: &mut Art, s: &Skin) {
    for (side, x) in [("l", SEAT), ("r", -SEAT)] {
        seat(art, &format!("seat_front_{side}"), x);
        crew(art, &format!("seat_front_{side}_crew"), x, side == "l");
    }
    dash(art);
    cards(art, s);
    stowed(art);
}

fn seat(art: &mut Art, on: &str, x: f64) {
    // A shell: from under the knees, down, and up the back to the wings beside the head.
    let line = [[0.360, 0.080], [0.335, -0.040], [0.310, -0.190], [0.325, -0.330], [0.400, -0.420], [0.540, -0.470], [0.700, -0.510], [0.880, -0.550], [1.050, -0.585], [1.160, -0.602]];
    let half = [0.215, 0.232, 0.240, 0.240, 0.236, 0.232, 0.236, 0.226, 0.170, 0.110];
    let deep = [0.110, 0.125, 0.140, 0.150, 0.165, 0.165, 0.150, 0.085, 0.145, 0.070];
    let mid: Vec<DVec3> = line.iter().map(|q| p(x, q[0], q[1])).collect();
    let n = mid.len();
    let at = |u: f64, k: f64| -> DVec3 {
        let i = (k as usize).min(n - 2);
        let f = k - i as f64;
        let mix = |a: f64, b: f64| a + (b - a) * f;
        let (a, b) = (mid[i], mid[i + 1]);
        let along = (b - a).normalize();
        let up = along.cross(DVec3::X).normalize();
        let up = if up.y + up.z > 0.0 { up } else { -up };
        let c = a.lerp(b, f);
        let (w, d) = (mix(half[i], half[i + 1]), mix(deep[i], deep[i + 1]));
        c + DVec3::X * w * (u - 0.10 * u.powi(5)) + up * d * u.abs().powf(4.5)
    };
    let shell = Patch::new(&[-1.0, 0.0, 1.0], &[0.0, 0.5 * (n - 1) as f64, (n - 1) as f64], at).cut(0.022);
    art.add(on, Mat::TrimBlack, BLACK, &hem(&shell, 0.010));
    let pad = |low: f64, high: f64, w: f64| Patch::new(&[-w, 0.0, w], &[low, high], |u, k| {
        let edge = ((w - u.abs()) / 0.12).min(1.0).max(0.0) * ((k - low).min(high - k) / 0.25).min(1.0).max(0.0);
        let (a, b) = (at(u, k), at(u, k.min(8.9) + 0.1));
        let up = (b - a).cross(DVec3::X).normalize_or(DVec3::Y);
        let up = if up.y + up.z > 0.0 { up } else { -up };
        a + up * (0.004 + 0.026 * edge.sqrt())
    }).cut(0.022);
    art.add(on, Mat::InteriorFabric, CLOTH, &all([pad(0.2, 3.2, 0.74), pad(3.9, 6.8, 0.74), pad(7.4, 8.7, 0.70)]));
    let mut rails = Vec::new();
    for s in [-1.0, 1.0] {
        rails.push(band(&[p(x + s * 0.222, 0.255, 0.060), p(x + s * 0.222, 0.255, -0.450)], 0.030, 0.012, DVec3::Y));
        rails.push(plate(&[DVec2::new(0.040, 0.250), DVec2::new(0.010, 0.400), DVec2::new(-0.390, 0.430), DVec2::new(-0.430, 0.250)], DVec3::X * (x + s * 0.240 - 0.002), DVec3::Z, DVec3::Y, 0.004));
    }
    art.add(on, Mat::LampEmissive, BRIGHT, &all(rails));
}

/// Someone in a race suit and helmet, strapped in: the one drives, the other reads the notes.
fn crew(art: &mut Art, on: &str, x: f64, drives: bool) {
    let suit = if drives { PINE } else { [0.09, 0.10, 0.11] };
    let ring = |c: DVec3, w: f64, d: f64, up: DVec3| {
        let v = up.normalize().cross(DVec3::X).normalize();
        oval(c, DVec3::X * w, v * d, 2.6, 26)
    };
    let back = p(0.0, 0.95, -0.24);
    let trunk = [(0.350, -0.270, 0.155, 0.110), (0.420, -0.290, 0.170, 0.125), (0.520, -0.320, 0.165, 0.120), (0.640, -0.355, 0.175, 0.125), (0.760, -0.390, 0.195, 0.125), (0.850, -0.415, 0.200, 0.105), (0.900, -0.425, 0.150, 0.080), (0.935, -0.428, 0.070, 0.060)];
    art.add(on, Mat::InteriorFabric, suit, &loft(&trunk.map(|(y, z, w, d)| ring(p(x, y, z), w, d, back))));
    let limb = |a: DVec3, b: DVec3, r: [f64; 2]| {
        let d = b - a;
        let u = d.normalize().any_orthonormal_vector();
        let v = d.normalize().cross(u);
        let at = |t: f64, s: f64| oval(a + d * t, u * r[0].mul_add(1.0 - t, r[1] * t) * s, v * r[0].mul_add(1.0 - t, r[1] * t) * s, 2.0, 18);
        loft(&[at(-0.10, 0.55), at(-0.03, 0.9), at(0.05, 1.0), at(0.5, 1.04), at(0.95, 1.0), at(1.03, 0.9), at(1.10, 0.55)])
    };
    let mut cloth = Vec::new();
    let mut black = Vec::new();
    for s in [-1.0, 1.0] {
        let (hip, knee) = (p(x + s * 0.095, 0.405, -0.200), p(x + s * 0.135, 0.505, 0.170));
        let heel = p(x + s * 0.095, 0.300, 0.500);
        cloth.push(limb(hip, knee, [0.082, 0.064]));
        cloth.push(limb(knee, heel, [0.060, 0.044]));
        black.push(block(heel + p(0.0, -0.010, 0.045), p(0.042, 0.036, 0.095), 0.024));
        let shoulder = p(x + s * 0.205, 0.840, -0.395);
        let (elbow, hand) = if drives { (p(x + s * 0.255, 0.660, -0.150), p(x + s * 0.165, 0.800, 0.115)) } else { (p(x + s * 0.240, 0.610, -0.200), p(x + s * 0.085, 0.620, 0.020)) };
        cloth.push(limb(shoulder, elbow, [0.058, 0.046]));
        cloth.push(limb(elbow, hand, [0.043, 0.032]));
        black.push(block(hand + p(0.0, 0.006, 0.026), p(0.034, 0.038, 0.034), 0.020));
    }
    art.add(on, Mat::InteriorFabric, suit, &all(cloth));
    art.add(on, Mat::InteriorFabric, INK, &all(black));
    // The helmet, its visor and the frame that holds the head.
    let c = p(x, 1.045, -0.405);
    let dome = |r: DVec3, from: f64, to: f64, n: usize| -> Vec<Vec<DVec3>> {
        (0..=n).map(|k| {
            let a = from + (to - from) * k as f64 / n as f64;
            oval(c + DVec3::Y * r.y * a.sin(), DVec3::X * r.x * a.cos(), DVec3::Z * r.z * a.cos(), 2.15, 36)
        }).collect()
    };
    let shell = if drives { IVORY } else { AMBER };
    art.add(on, Mat::Paint, shell, &loft(&dome(p(0.128, 0.138, 0.150), -1.05, 1.50, 18)));
    let visor = Patch::new(&[-1.15, 0.0, 1.15], &[-0.10, 0.42], |a, b| c + p(0.1325 * a.sin() * b.cos(), 0.142 * b.sin(), 0.1555 * a.cos() * b.cos())).cut(0.012);
    art.add(on, Mat::Paint, INK, &hem(&visor, 0.004));
    let stripe = Patch::new(&[-0.030, 0.030], &[0.45, 2.60], |u, b| c + p(u, 0.1405 * b.sin(), 0.1525 * b.cos())).cut(0.012);
    art.add(on, Mat::Paint, if drives { AMBER } else { INK }, &stripe);
    let yoke = smooth(&[[x - 0.120, 0.890, -0.300], [x - 0.110, 0.920, -0.420], [x, 0.940, -0.490], [x + 0.110, 0.920, -0.420], [x + 0.120, 0.890, -0.300]], 6);
    art.add(on, Mat::TrimBlack, BLACK, &band(&yoke, 0.040, 0.014, DVec3::Y));
    // Six straps to one buckle.
    let buckle = p(x, 0.500, -0.196);
    let web = if drives { [0.55, 0.012, 0.010] } else { HARNESS };
    let mut belts = Vec::new();
    for s in [-1.0, 1.0] {
        belts.push(band(&smooth(&[[x + s * 0.085, 0.930, -0.500], [x + s * 0.088, 0.918, -0.350], [x + s * 0.075, 0.780, -0.262], [x + s * 0.045, 0.620, -0.225], [x + s * 0.012, 0.510, -0.194]], 6), 0.044, 0.004, DVec3::Z));
        belts.push(band(&smooth(&[[x + s * 0.205, 0.400, -0.340], [x + s * 0.170, 0.455, -0.225], [x + s * 0.020, 0.500, -0.194]], 6), 0.044, 0.004, DVec3::Y));
    }
    art.add(on, Mat::InteriorFabric, web, &all(belts));
    art.add(on, Mat::LampEmissive, BRIGHT, &disc(0.028, 0.012, buckle, p(0.0, 0.30, 0.95), 24));
    if !drives {
        let book = p(x, 0.650, 0.060);
        art.add(on, Mat::Paint, WHITE, &crate::kit::written::forms::turn(&block(book, p(0.100, 0.005, 0.075), 0.002), glam::DMat3::from_rotation_x(0.75), book));
    }
}
const HARNESS: Rgb = [0.012, 0.10, 0.36];

fn dash(art: &mut Art) {
    let on = "instrument_panel";
    // A carbon beam over the tube, deep at the middle.
    let ring = |x: f64| -> Vec<DVec3> {
        let t = (x.abs() / 0.64).min(1.0);
        let low = 0.690 + 0.030 * t;
        [(0.880, 0.660), (0.895, 0.560), (0.888, 0.455), (0.862, 0.425), (0.800, 0.418), (low, 0.450), (low - 0.010, 0.560), (0.760, 0.670)].iter().map(|&(y, z)| p(x, y - 0.012 * t, z)).collect()
    };
    let rings: Vec<Vec<DVec3>> = (0..=26).map(|k| ring(-0.640 + 1.280 * f64::from(k) / 26.0)).collect();
    art.add(on, Mat::TrimBlack, BLACK, &loft(&rings));
    let cowl = |x: f64, z: f64, s: f64| oval(p(x, 0.900, z), DVec3::X * 0.150 * s, DVec3::Y * 0.048 * s, 3.0, 28);
    art.add(on, Mat::TrimBlack, BLACK, &loft(&[cowl(SEAT, 0.405, 1.0), cowl(SEAT, 0.500, 0.95), cowl(SEAT, 0.590, 0.60)]));
    // The driver's screen, with its bars of light, and the other's trip meter.
    let screen = |art: &mut Art, x: f64, y: f64, w: f64, h: f64, z: f64| {
        art.add(on, Mat::Paint, INK, &block(p(x, y, z), p(w, h, 0.006), 0.003));
        for k in 0..8 {
            let q = p(x - w * 0.80 + w * 1.60 * f64::from(k) / 7.0, y + h * 0.62, z - 0.0066);
            let rgb = if k < 4 { [0.05, 0.75, 0.15] } else if k < 6 { [0.95, 0.55, 0.05] } else { [0.95, 0.05, 0.03] };
            art.add(on, Mat::LampEmissive, rgb, &block(q, p(w * 0.075, h * 0.10, 0.0008), 0.0004));
        }
        for (dx, dy, a, b) in [(-0.35, -0.12, 0.40, 0.34), (0.45, 0.02, 0.30, 0.14), (0.45, -0.45, 0.30, 0.14)] {
            art.add(on, Mat::LampEmissive, [0.45, 0.70, 0.95], &block(p(x + dx * w, y + dy * h, z - 0.0066), p(a * w, b * h, 0.0008), 0.0004));
        }
    };
    screen(art, SEAT, 0.905, 0.092, 0.036, 0.402);
    screen(art, -SEAT, 0.835, 0.070, 0.028, 0.408);
    // Switches in the middle, by rows.
    art.add(on, Mat::Paint, [0.05; 3], &block(p(0.0, 0.795, 0.412), p(0.110, 0.066, 0.006), 0.004));
    for k in 0..15 {
        let q = p(-0.080 + 0.040 * f64::from(k % 5), 0.835 - 0.038 * f64::from(k / 5), 0.404);
        let rgb = match k {
            0 => [0.80, 0.02, 0.01],
            4 => [0.05, 0.60, 0.10],
            _ => BRIGHT,
        };
        art.add(on, if k == 0 || k == 4 { Mat::Paint } else { Mat::LampEmissive }, rgb, &all([disc(0.0095, 0.004, q, DVec3::NEG_Z, 16), pipe(&[q, q + p(0.0, 0.010, -0.018)], 0.0030, 8)]));
    }
    // The wheel, flat at its foot, on its column.
    let on = "steering_wheel";
    let c = p(SEAT, 0.805, 0.150);
    let axis = p(0.0, 0.36, -0.93).normalize();
    let up = (DVec3::Y - axis * axis.y).normalize();
    let round: Vec<DVec3> = (0..=48).map(|k| std::f64::consts::TAU * f64::from(k) / 48.0).map(|a| c + DVec3::X * 0.165 * a.sin() + up * (0.165 * a.cos()).max(-0.128)).collect();
    art.add(on, Mat::Paint, INK, &pipe(&round, 0.0145, 14));
    art.add(on, Mat::Paint, AMBER, &pipe(&round[47..=48].iter().chain(&round[..=1]).copied().collect::<Vec<_>>(), 0.0152, 14));
    let spokes = [(-0.153, 0.020), (0.153, 0.020), (0.0, -0.118)].map(|(a, b)| band(&[c - axis * 0.010, c + DVec3::X * a + up * b], 0.030, 0.005, axis));
    art.add(on, Mat::LampEmissive, BRIGHT, &all(spokes));
    art.add(on, Mat::TrimBlack, BLACK, &all([disc(0.048, 0.024, c - axis * 0.016, axis, 30), pipe(&[c, c - axis * 0.36], 0.018, 14)]));
    for k in 0..6 {
        let a = std::f64::consts::TAU * (f64::from(k) + 0.5) / 6.0;
        let q = c + (DVec3::X * a.cos() + up * a.sin()) * 0.034 + axis * 0.008;
        let rgb = [AMBER, WHITE, [0.02, 0.45, 0.10], [0.60, 0.01, 0.01], WHITE, [0.02, 0.10, 0.50]][k as usize];
        art.add(on, Mat::Paint, rgb, &disc(0.0068, 0.005, q, axis, 14));
    }
    // Between the seats: the gear lever and the tall handbrake, on a carbon box.
    let on = "console";
    art.add(on, Mat::TrimBlack, BLACK, &block(p(0.0, 0.468, 0.080), p(0.066, 0.024, 0.300), 0.010));
    for (z, high, rgb) in [(0.220, 0.300, AMBER), (0.080, 0.330, INK)] {
        let foot = p(0.030, 0.490, z);
        let top = foot + p(0.020, high, -0.060);
        art.add(on, Mat::LampEmissive, BRIGHT, &all([pipe(&[foot, top], 0.0085, 12), disc(0.030, 0.010, foot, DVec3::Y, 20)]));
        art.add(on, Mat::Paint, rgb, &pipe(&[foot.lerp(top, 0.66), top.lerp(foot, -0.02)], 0.0165, 14));
    }
    art.add(on, Mat::Paint, [0.55, 0.012, 0.010], &disc(0.017, 0.012, p(-0.030, 0.492, 0.020), DVec3::Y, 20));
    // Pedals, and the plate for the other's feet.
    for x in [0.250, 0.330, 0.410] {
        art.add("firewall_pedals", Mat::LampEmissive, BRIGHT, &all([block(p(x, 0.380, 0.640), p(0.026, 0.040, 0.004), 0.002), pipe(&[p(x, 0.400, 0.645), p(x, 0.520, 0.700), p(x, 0.560, 0.780)], 0.006, 8)]));
    }
    let rest = Patch::new(&[-0.500, -0.180], &[0.0, 1.0], |x, v| p(-x, 0.250 + 0.200 * v, 0.560 + 0.120 * v)).cut(0.04);
    art.add("firewall_pedals", Mat::LampEmissive, BRIGHT, &hem(&crate::kit::written::patch::flip(&rest), 0.004));
}

fn cards(art: &mut Art, s: &Skin) {
    let b = &s.0;
    let card = Patch::new(&[-DOOR[0] + 0.030, -DOOR[1] - 0.030], &[0.0, 1.0], |u, v| {
        let y = 0.400 + 0.505 * v;
        b.on_side(y, -u) - DVec3::X * (0.064 - 0.020 * v.powi(6))
    });
    let m = crate::kit::written::patch::flip(&crate::kit::written::patch::flip(&card.cut(0.03)));
    let inside = (m.0, m.1.iter().map(|t| [t[0], t[2], t[1]]).collect());
    art.pair("door_trim_FL", Mat::TrimBlack, BLACK, &hem(&inside, 0.006));
    let at = |y: f64, z: f64| b.on_side(y, z) - DVec3::X * 0.072;
    art.pair("door_trim_FL", Mat::Paint, [0.55, 0.012, 0.010], &band(&[at(0.700, 0.140), at(0.680, 0.060), at(0.700, -0.020)], 0.026, 0.004, DVec3::X));
    art.pair("door_trim_FL", Mat::LampEmissive, BRIGHT, &all([disc(0.010, 0.006, at(0.700, 0.140), DVec3::NEG_X, 14), disc(0.010, 0.006, at(0.700, -0.020), DVec3::NEG_X, 14), block(at(0.800, -0.380), p(0.006, 0.012, 0.040), 0.004)]));
    let pocket = [at(0.440, 0.500), at(0.440, 0.100)];
    art.pair("door_trim_FL", Mat::Paint, CLOTH, &all([band(&[pocket[0] - DVec3::X * 0.012, pocket[1] - DVec3::X * 0.012], 0.110, 0.022, DVec3::X)]));
}

fn stowed(art: &mut Art) {
    // A spare wheel's place is taken by the tools: a jack, a bag, an extinguisher; and the wires.
    let on = "rear_floor_kit";
    art.add(on, Mat::Paint, [0.60, 0.012, 0.010], &turned(&[(0.0, 0.0), (0.050, 0.004), (0.056, 0.030), (0.056, 0.300), (0.036, 0.340), (0.014, 0.352), (0.0, 0.352)], p(-0.180, 0.585, -1.000), DVec3::X, 30));
    art.add(on, Mat::TrimBlack, BLACK, &block(p(0.190, 0.582, -0.990), p(0.018, 0.016, 0.012), 0.004));
    for x in [-0.100, 0.080] {
        art.add(on, Mat::MetalBare, BLACK, &turned(&[(0.056, -0.012), (0.060, -0.012), (0.060, 0.012), (0.056, 0.012)], p(x, 0.585, -1.000), DVec3::X, 30));
    }
    art.add(on, Mat::InteriorFabric, CLOTH, &block(p(-0.220, 0.590, -1.220), p(0.170, 0.060, 0.080), 0.030));
    art.add(on, Mat::Paint, AMBER, &all([block(p(0.250, 0.560, -1.210), p(0.150, 0.026, 0.050), 0.008), pipe(&[p(0.120, 0.600, -1.210), p(0.390, 0.600, -1.210)], 0.010, 10)]));
    let loom = smooth(&[[0.100, 0.440, 0.700], [0.085, 0.452, 0.300], [0.095, 0.450, -0.300], [0.100, 0.455, -0.780], [0.200, 0.530, -0.900], [0.500, 0.535, -1.100]], 10);
    art.add("floor_loom", Mat::Paint, INK, &pipe(&loom, 0.012, 10));
    let line = smooth(&[[-0.100, 0.440, 0.700], [-0.090, 0.450, 0.200], [-0.095, 0.450, -0.780], [-0.150, 0.530, -0.900], [-0.150, 0.560, -1.430]], 10);
    art.add("floor_loom", Mat::Paint, [0.02, 0.10, 0.45], &pipe(&line, 0.007, 8));
}
