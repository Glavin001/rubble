//! What is under the bonnet and in the tail: engine and gearbox, its pipes, the coolers, the
//! battery, the fuel cell and the rear axle's gears.

use crate::kit::written::art::{faces, Art, Rgb};
use crate::kit::written::forms::{all, band, bar, block, disc, loft, oval, pipe, smooth, turned};
use super::livery::{AMBER, INK, IVORY, PINE, WHITE};
use crate::kit::written::paint::Place;
use crate::kit::shape::Tri;
use crate::mesh::Mat;
use glam::DVec3;

const CAST: Rgb = [0.42, 0.42, 0.41];
const IRON: Rgb = [0.55, 0.52, 0.50];
const HOSE: Rgb = [0.012, 0.050, 0.150];
const BLACK: Rgb = [1.0; 3];
const BRIGHT: Rgb = [0.62, 0.62, 0.61];

fn p(x: f64, y: f64, z: f64) -> DVec3 {
    DVec3::new(x, y, z)
}
fn bolts(at: &[DVec3], up: DVec3) -> Tri {
    all(at.iter().map(|&q| disc(0.0062, 0.008, q, up, 6)))
}

pub fn add(art: &mut Art) {
    engine(art);
    breath(art);
    coolers(art);
    boxes(art);
    tail(art);
}

fn engine(art: &mut Art) {
    let on = "lump_powertrain";
    // Sump, block, head and gearbox: castings with ribs.
    art.add(on, Mat::MetalBare, [0.9; 3], &all([block(p(0.120, 0.335, 1.320), p(0.205, 0.045, 0.125), 0.014), block(p(-0.215, 0.420, 1.330), p(0.115, 0.105, 0.130), 0.030)]));
    art.add(on, Mat::LampEmissive, CAST, &all([block(p(0.120, 0.470, 1.320), p(0.215, 0.105, 0.105), 0.012), block(p(0.120, 0.620, 1.320), p(0.210, 0.050, 0.112), 0.010)]));
    let ribs = (0..9).map(|k| block(p(-0.060 + 0.045 * f64::from(k), 0.470, 1.427), p(0.004, 0.085, 0.006), 0.002));
    let more = (0..5).map(|k| block(p(-0.300 + 0.042 * f64::from(k), 0.420, 1.462), p(0.004, 0.080, 0.006), 0.002));
    art.add(on, Mat::LampEmissive, CAST, &all(ribs.chain(more)));
    let bell = turned(&[(0.0, 0.0), (0.140, 0.0), (0.140, 0.020), (0.105, 0.075), (0.0, 0.075)], p(-0.095, 0.445, 1.320), DVec3::NEG_X, 40);
    art.add(on, Mat::LampEmissive, CAST, &bell);
    // The cover over the cams, with the name cast in it, its caps, coils and leads.
    let mut f = faces(&all([block(p(0.120, 0.692, 1.320), p(0.200, 0.026, 0.100), 0.016), block(p(0.120, 0.716, 1.268), p(0.180, 0.012, 0.030), 0.010), block(p(0.120, 0.716, 1.372), p(0.180, 0.012, 0.030), 0.010)]), Mat::Paint, AMBER);
    let words = Place { at: p(0.120, 0.72, 1.320), right: DVec3::X, up: DVec3::NEG_Z };
    for w in words.text("RUBBLE", 0.034, 0.21, INK) {
        // (it is far from the car's side, so the fields' own limit does not hold here)
        let w = crate::kit::written::paint::Field { planes: w.planes.into_iter().take(8).collect(), ..w };
        f = w.paint(f);
    }
    art.faces(on, "trim", f);
    for k in 0..4 {
        let x = -0.015 + 0.090 * f64::from(k);
        art.add(on, Mat::TrimBlack, BLACK, &all([block(p(x, 0.735, 1.318), p(0.017, 0.012, 0.013), 0.004), disc(0.012, 0.030, p(x, 0.705, 1.318), DVec3::Y, 16)]));
        let lead = smooth(&[[x, 0.742, 1.305], [x - 0.010, 0.752, 1.285], [x - 0.030, 0.750, 1.245], [-0.070, 0.738, 1.215]], 6);
        art.add(on, Mat::Paint, INK, &pipe(&lead, 0.0042, 7));
    }
    art.add(on, Mat::TrimBlack, BLACK, &disc(0.022, 0.022, p(0.275, 0.722, 1.372), DVec3::Y, 24));
    let rim: Vec<DVec3> = (0..7).flat_map(|k| [1.226, 1.414].map(|z| p(-0.060 + 0.060 * f64::from(k), 0.708, z))).collect();
    art.add(on, Mat::Chrome, BRIGHT, &bolts(&rim, DVec3::Y));
    // The belt round its pulleys, at the car's left.
    let x = 0.345;
    let wheel = |y: f64, z: f64, r: f64| turned(&[(0.0, 0.0), (r * 0.35, 0.0), (r * 0.40, 0.008), (r * 0.8, 0.008), (r, 0.0), (r, 0.004), (r - 0.004, 0.012), (r, 0.020), (r, 0.024), (0.0, 0.024)], p(x, y, z), DVec3::X, 32);
    art.add(on, Mat::MetalBare, [0.9; 3], &all([wheel(0.400, 1.320, 0.062), wheel(0.585, 1.425, 0.034), wheel(0.600, 1.240, 0.046), wheel(0.500, 1.420, 0.026)]));
    let belt = [p(x + 0.012, 0.340, 1.300), p(x + 0.012, 0.370, 1.375), p(x + 0.012, 0.500, 1.394), p(x + 0.012, 0.570, 1.458), p(x + 0.012, 0.620, 1.430), p(x + 0.012, 0.648, 1.240), p(x + 0.012, 0.600, 1.193), p(x + 0.012, 0.420, 1.258), p(x + 0.012, 0.340, 1.300)];
    art.add(on, Mat::Rubber, BLACK, &band(&belt, 0.016, 0.005, DVec3::Y));
    art.add(on, Mat::LampEmissive, CAST, &turned(&[(0.0, 0.0), (0.044, 0.0), (0.052, 0.018), (0.052, 0.080), (0.040, 0.098), (0.0, 0.098)], p(0.240, 0.585, 1.480), DVec3::X, 30));
}

fn breath(art: &mut Art) {
    let on = "lump_powertrain";
    // The plenum and its runners, ahead of the head.
    let runner = |x: f64| pipe(&smooth(&[[x, 0.622, 1.425], [x, 0.655, 1.470], [x, 0.700, 1.490], [x, 0.722, 1.482]], 6), 0.022, 16);
    art.add(on, Mat::LampEmissive, BRIGHT, &all((0..4).map(|k| runner(-0.015 + 0.090 * f64::from(k)))));
    let ring = |x: f64, s: f64| oval(p(x, 0.735, 1.488), DVec3::Z * 0.044 * s, DVec3::Y * 0.030 * s, 3.0, 24);
    art.add(on, Mat::LampEmissive, BRIGHT, &loft(&[(-0.075, 0.55), (-0.060, 0.9), (0.0, 1.0), (0.270, 1.0), (0.300, 0.85), (0.312, 0.5)].map(|(x, s)| ring(x, s))));
    // The pipes from the head to the turbo behind it, and its two scrolls.
    let hot = p(-0.020, 0.560, 1.150);
    for k in 0..4 {
        let x = -0.015 + 0.090 * f64::from(k);
        let run = smooth(&[[x, 0.622, 1.212], [x, 0.612, 1.178], [0.5 * (x + hot.x), 0.592, 1.165], [hot.x + 0.045, 0.570, 1.160]], 7);
        art.add(on, Mat::MetalBare, [1.0, 0.86, 0.72], &pipe(&run, 0.0165, 14));
    }
    let scroll = |mid: DVec3, r: f64, tube: f64| -> Tri {
        let path: Vec<DVec3> = (0..=30).map(|k| {
            let a = std::f64::consts::TAU * f64::from(k) / 30.0 * 0.94;
            mid + DVec3::new(0.0, a.sin(), a.cos()) * (r + 0.010 * a / 6.0)
        }).collect();
        all([pipe(&path, tube, 14), disc(r, 0.030, mid - DVec3::X * 0.015, DVec3::X, 30)])
    };
    art.add(on, Mat::MetalBare, IRON, &scroll(hot, 0.044, 0.021));
    let cold = hot - DVec3::X * 0.115;
    art.add(on, Mat::LampEmissive, BRIGHT, &scroll(cold, 0.046, 0.020));
    art.add(on, Mat::MetalBare, [0.9; 3], &disc(0.030, 0.085, cold, DVec3::X, 24));
    let down = smooth(&[[-0.010, 0.560, 1.125], [-0.030, 0.500, 1.070], [-0.080, 0.410, 1.040], [-0.100, 0.360, 1.020]], 8);
    art.add(on, Mat::MetalBare, [1.0, 0.86, 0.72], &pipe(&down, 0.031, 18));
    // Air: from the box to the turbo, to the cooler in the nose, and back to the plenum.
    let hose = |art: &mut Art, path: &[[f64; 3]], r: f64| {
        let path = smooth(path, 9);
        art.add(on, Mat::Paint, HOSE, &pipe(&path, r, 18));
        for k in [1, path.len() - 2] {
            let d = (path[k + 1] - path[k - 1]).normalize();
            art.add(on, Mat::Chrome, BRIGHT, &turned(&[(r - 0.001, -0.005), (r + 0.0028, -0.005), (r + 0.0028, 0.005), (r - 0.001, 0.005)], path[k], d, 24));
        }
    };
    hose(art, &[[-0.330, 0.690, 1.590], [-0.335, 0.695, 1.480], [-0.310, 0.690, 1.300], [-0.240, 0.620, 1.190], [-0.165, 0.562, 1.150]], 0.030);
    hose(art, &[[-0.135, 0.505, 1.150], [-0.300, 0.545, 1.190], [-0.385, 0.600, 1.480], [-0.375, 0.480, 1.690], [-0.330, 0.400, 1.815]], 0.025);
    hose(art, &[[0.330, 0.400, 1.815], [0.385, 0.480, 1.710], [0.400, 0.690, 1.600], [0.370, 0.740, 1.520], [0.310, 0.736, 1.488]], 0.025);
    let water = |art: &mut Art, path: &[[f64; 3]], r: f64| art.add(on, Mat::Rubber, BLACK, &pipe(&smooth(path, 8), r, 14));
    water(art, &[[0.250, 0.640, 1.420], [0.200, 0.690, 1.560], [0.230, 0.660, 1.680], [0.260, 0.630, 1.745]], 0.018);
    water(art, &[[-0.260, 0.330, 1.745], [-0.230, 0.350, 1.640], [-0.080, 0.400, 1.480], [0.000, 0.420, 1.420]], 0.018);
}

fn coolers(art: &mut Art) {
    for (on, wide, y, z, thick) in [("radiator", 0.345, [0.310, 0.645], 1.755, 0.020), ("intercooler", 0.300, [0.305, 0.478], 1.835, 0.026)] {
        let (mid, high) = (0.5 * (y[0] + y[1]), 0.5 * (y[1] - y[0]));
        art.add(on, Mat::TrimBlack, [1.0; 3], &block(p(0.0, mid, z), p(wide, high - 0.014, 0.6 * thick), 0.003));
        // Tubes with a zigzag of fins between them.
        let rows = ((y[1] - y[0]) / 0.021) as usize;
        let mut m = Vec::new();
        for k in 0..rows {
            let q = y[0] + 0.022 + (y[1] - y[0] - 0.044) * k as f64 / (rows - 1) as f64;
            m.push(bar(p(0.0, q, z + 0.004), p(wide, 0.0022, 0.6 * thick)));
        }
        for k in 0..((2.0 * wide / 0.013) as usize) {
            let x = -wide + 0.0065 + 0.013 * k as f64;
            m.push(bar(p(x, mid, z + 0.003), p(0.0009, high - 0.018, 0.55 * thick)));
        }
        art.add(on, Mat::LampEmissive, [0.30; 3], &all(m));
        let ends = [-1.0, 1.0].map(|s| block(p(s * (wide + 0.012), mid, z), p(0.018, high, thick), 0.008));
        art.add(on, Mat::LampEmissive, BRIGHT, &all(ends));
    }
    // The fan behind the radiator, in its ring.
    let c = p(0.0, 0.478, 1.725);
    art.add("radiator", Mat::TrimBlack, [1.0; 3], &turned(&[(0.150, -0.004), (0.158, -0.004), (0.158, 0.020), (0.150, 0.020)], c, DVec3::Z, 56));
    let blades = (0..7).map(|k| {
        let a = std::f64::consts::TAU * f64::from(k) / 7.0;
        let ring = |r: f64, wide: f64, turn: f64| {
            let (o, s) = (DVec3::new(a.cos(), a.sin(), 0.0), DVec3::new(-a.sin(), a.cos(), 0.0));
            let u = s * turn.cos() + DVec3::Z * turn.sin();
            oval(c + o * r, u * wide, o.cross(u) * 0.0016, 2.0, 10)
        };
        loft(&[ring(0.036, 0.018, 0.9), ring(0.090, 0.028, 0.6), ring(0.146, 0.034, 0.4)])
    });
    art.add("radiator", Mat::TrimBlack, [1.0; 3], &all(blades.chain([disc(0.040, 0.024, c - DVec3::Z * 0.010, DVec3::Z, 28)])));
}

fn boxes(art: &mut Art) {
    // The battery under its strap.
    let on = "lump_battery";
    art.add(on, Mat::TrimBlack, [1.0; 3], &block(p(0.320, 0.602, 1.660), p(0.080, 0.044, 0.064), 0.006));
    art.add(on, Mat::Paint, WHITE, &block(p(0.320, 0.648, 1.660), p(0.076, 0.005, 0.060), 0.003));
    art.add(on, Mat::Paint, PINE, &block(p(0.320, 0.654, 1.660), p(0.040, 0.0015, 0.030), 0.001));
    for (x, rgb) in [(0.265, [0.55, 0.01, 0.01]), (0.375, INK)] {
        art.add(on, Mat::Paint, rgb, &disc(0.012, 0.018, p(x, 0.650, 1.700), DVec3::Y, 16));
        let lead = smooth(&[[x, 0.668, 1.700], [x, 0.690, 1.670], [x + 0.040, 0.660, 1.600], [0.420, 0.600, 1.500]], 7);
        art.add(on, Mat::Paint, rgb, &pipe(&lead, 0.0075, 9));
    }
    art.add(on, Mat::LampEmissive, BRIGHT, &band(&[p(0.236, 0.560, 1.640), p(0.236, 0.660, 1.640), p(0.404, 0.660, 1.640), p(0.404, 0.560, 1.640)], 0.020, 0.003, DVec3::Z.cross(DVec3::X)));
    // The box with the air filter, and its mouth.
    let on = "lump_airbox";
    art.add(on, Mat::TrimBlack, [1.0; 3], &block(p(-0.332, 0.680, 1.662), p(0.074, 0.070, 0.068), 0.014));
    art.add(on, Mat::Paint, AMBER, &block(p(-0.332, 0.752, 1.662), p(0.060, 0.006, 0.054), 0.004));
    art.add(on, Mat::TrimBlack, [1.0; 3], &pipe(&smooth(&[[-0.360, 0.660, 1.730], [-0.400, 0.655, 1.775], [-0.440, 0.650, 1.840]], 6), 0.032, 18));
    // Fluids: brakes, clutch, washer and water, on the firewall and the towers.
    let pot = |art: &mut Art, at: DVec3, r: f64, high: f64, rgb: Rgb, cap: Rgb| {
        art.add("firewall_pots", Mat::Paint, rgb, &turned(&[(0.0, 0.0), (r - 0.004, 0.0), (r, 0.004), (r, high - 0.004), (r - 0.004, high), (0.0, high)], at, DVec3::Y, 26));
        art.add("firewall_pots", Mat::Paint, cap, &disc(0.62 * r, 0.016, at + DVec3::Y * high, DVec3::Y, 22));
    };
    pot(art, p(0.400, 0.785, 0.880), 0.026, 0.060, IVORY, INK);
    pot(art, p(0.335, 0.785, 0.880), 0.020, 0.052, IVORY, AMBER);
    pot(art, p(-0.400, 0.740, 0.900), 0.048, 0.090, IVORY, INK);
    pot(art, p(-0.180, 0.745, 0.890), 0.040, 0.085, BRIGHT, [0.55, 0.01, 0.01]);
    art.add("firewall_pots", Mat::TrimBlack, [1.0; 3], &block(p(0.080, 0.800, 0.870), p(0.090, 0.040, 0.028), 0.006));
    for k in 0..5 {
        let x = 0.020 + 0.030 * f64::from(k);
        let run = smooth(&[[x, 0.790, 0.895], [x, 0.770, 0.960], [x - 0.04, 0.735, 1.060], [x - 0.06, 0.720, 1.180]], 7);
        art.add("firewall_pots", Mat::Paint, if k % 2 == 0 { INK } else { [0.10, 0.10, 0.11] }, &pipe(&run, 0.006, 8));
    }
    // The strut's plates, by which the wheels are set.
    for z in [1.275, -1.275] {
        let on = if z > 0.0 { "strut_tower_l" } else { "rear_strut_l" };
        art.pair(on, Mat::LampEmissive, BRIGHT, &disc(0.058, 0.007, p(0.560, 0.782, z), DVec3::Y, 36));
        let ring: Vec<DVec3> = (0..5).map(|k| std::f64::consts::TAU * f64::from(k) / 5.0).map(|a| p(0.560 + 0.044 * a.cos(), 0.788, z + 0.044 * a.sin())).collect();
        art.pair(on, Mat::Chrome, BRIGHT, &all([bolts(&ring, DVec3::Y), disc(0.016, 0.024, p(0.560, 0.784, z), DVec3::Y, 16)]));
    }
}

fn tail(art: &mut Art) {
    let on = "lump_fuel";
    art.add(on, Mat::LampEmissive, CAST, &block(p(0.0, 0.670, -1.560), p(0.345, 0.122, 0.116), 0.012));
    for x in [-0.200, 0.200] {
        let strap = [p(x, 0.545, -1.440), p(x, 0.797, -1.440), p(x, 0.797, -1.680), p(x, 0.545, -1.680)];
        art.add(on, Mat::MetalBare, [0.9; 3], &band(&strap, 0.030, 0.004, DVec3::X.cross(DVec3::Y)));
    }
    art.add(on, Mat::TrimBlack, [1.0; 3], &disc(0.090, 0.012, p(0.0, 0.791, -1.560), DVec3::Y, 36));
    let ring: Vec<DVec3> = (0..12).map(|k| std::f64::consts::TAU * f64::from(k) / 12.0).map(|a| p(0.077 * a.cos(), 0.803, -1.560 + 0.077 * a.sin())).collect();
    art.add(on, Mat::Chrome, BRIGHT, &bolts(&ring, DVec3::Y));
    art.add(on, Mat::Paint, AMBER, &disc(0.028, 0.026, p(0.0, 0.803, -1.560), DVec3::Y, 24));
    let on = "lump_diff";
    art.add(on, Mat::LampEmissive, CAST, &all([block(p(0.0, 0.345, -1.250), p(0.085, 0.070, 0.095), 0.030), turned(&[(0.0, 0.0), (0.064, 0.0), (0.045, 0.060), (0.0, 0.060)], p(0.0, 0.335, -1.160), DVec3::Z, 28)]));
    let ribs = (0..5).map(|k| block(p(-0.060 + 0.030 * f64::from(k), 0.345, -1.348), p(0.003, 0.056, 0.008), 0.0015));
    art.add(on, Mat::LampEmissive, CAST, &all(ribs.chain([-1.0, 1.0].map(|s| disc(0.052, 0.050, p(s * 0.080, 0.335, -1.250), DVec3::X * s, 28)))));
}
