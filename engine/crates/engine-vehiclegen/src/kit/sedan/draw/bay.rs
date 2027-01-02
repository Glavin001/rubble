//! What is under the bonnet and the floor: engine and gearbox, its pipes, the coolers, battery, bottles, tank.

use super::{BLACK, BRIGHT, INK};
use crate::kit::shape::Tri;
use crate::kit::written::art::{faces, Art, Rgb};
use crate::kit::written::forms::{all, band, block, disc, loft, oval, pipe, smooth, turned};
use crate::kit::written::paint::{Field, Place};
use crate::mesh::Mat;
use glam::DVec3;

const CAST: Rgb = [0.40, 0.40, 0.39];

fn p(x: f64, y: f64, z: f64) -> DVec3 {
    DVec3::new(x, y, z)
}

pub fn add(art: &mut Art) {
    engine(art);
    pipes(art);
    coolers(art);
    boxes(art);
}

fn engine(art: &mut Art) {
    let on = "lump_powertrain";
    // Sump, block, head, and the gearbox beside them, with ribs.
    art.add(on, Mat::MetalBare, [0.9; 3], &all([block(p(0.130, 0.335, 1.500), p(0.200, 0.045, 0.130), 0.014), block(p(-0.215, 0.430, 1.500), p(0.120, 0.115, 0.140), 0.034)]));
    art.add(on, Mat::LampEmissive, CAST, &all([block(p(0.130, 0.480, 1.500), p(0.205, 0.105, 0.110), 0.012), block(p(0.130, 0.620, 1.500), p(0.205, 0.045, 0.120), 0.010)]));
    let ribs = (0..8).map(|k| block(p(-0.040 + 0.048 * f64::from(k), 0.480, 1.612), p(0.004, 0.085, 0.005), 0.002));
    let more = (0..5).map(|k| block(p(-0.300 + 0.042 * f64::from(k), 0.430, 1.642), p(0.004, 0.085, 0.006), 0.002));
    art.add(on, Mat::LampEmissive, CAST, &all(ribs.chain(more)));
    art.add(on, Mat::LampEmissive, CAST, &turned(&[(0.0, 0.0), (0.140, 0.0), (0.140, 0.020), (0.105, 0.070), (0.0, 0.070)], p(-0.085, 0.450, 1.500), DVec3::NEG_X, 36));
    // A plastic cover over it, ribbed, with the badge, the filler's cap and the dipstick.
    let ring = |x: f64, s: f64| oval(p(x, 0.700, 1.500), DVec3::Z * 0.155 * s, DVec3::Y * 0.038 * s, 5.0, 28);
    art.add(on, Mat::TrimBlack, BLACK, &loft(&[(-0.085, 0.90), (-0.075, 1.0), (0.335, 1.0), (0.345, 0.90)].map(|(x, s)| ring(x, s))));
    art.add(on, Mat::TrimBlack, BLACK, &all((0..4).map(|k| block(p(-0.010 + 0.090 * f64::from(k), 0.739, 1.565), p(0.032, 0.004, 0.058), 0.003))));
    let words = Place { at: p(0.130, 0.740, 1.440), right: DVec3::X, up: DVec3::NEG_Z };
    let mut f = faces(&block(p(0.130, 0.739, 1.440), p(0.110, 0.004, 0.030), 0.002), Mat::Paint, INK);
    for w in words.text("RUBBLE", 0.030, 0.20, [0.55, 0.55, 0.54]) {
        // (it is far from the car's side, so the fields' own limit does not hold here)
        f = Field { planes: w.planes.into_iter().take(8).collect(), ..w }.paint(f);
    }
    art.faces(on, "trim", f);
    art.add(on, Mat::Paint, [0.55, 0.30, 0.01], &all([disc(0.022, 0.020, p(0.285, 0.730, 1.410), DVec3::Y, 20), pipe(&[p(0.060, 0.560, 1.630), p(0.060, 0.715, 1.662), p(0.060, 0.735, 1.680), p(0.060, 0.715, 1.690)], 0.0045, 8)]));
    // The belt round its pulleys, at the car's left.
    let x = 0.338;
    let wheel = |y: f64, z: f64, r: f64| turned(&[(0.0, 0.0), (0.8 * r, 0.006), (r, 0.0), (r, 0.022), (0.0, 0.022)], p(x, y, z), DVec3::X, 28);
    art.add(on, Mat::MetalBare, [0.9; 3], &all([wheel(0.390, 1.500, 0.062), wheel(0.560, 1.610, 0.032), wheel(0.580, 1.420, 0.044)]));
    let belt = [[0.330, 1.485], [0.358, 1.555], [0.535, 1.638], [0.590, 1.620], [0.620, 1.435], [0.590, 1.378], [0.410, 1.440], [0.330, 1.485]].map(|[y, z]| p(x + 0.012, y, z));
    art.add(on, Mat::Rubber, BLACK, &band(&belt, 0.016, 0.005, DVec3::Y));
    art.add(on, Mat::LampEmissive, CAST, &disc(0.052, 0.090, p(0.235, 0.560, 1.655), DVec3::X, 26));
}

fn pipes(art: &mut Art) {
    let on = "lump_powertrain";
    // The manifolds: plastic ahead of the head, cast iron and its shield behind.
    for k in 0..4 {
        let x = 0.0 + 0.088 * f64::from(k);
        art.add(on, Mat::TrimBlack, BLACK, &pipe(&smooth(&[[x, 0.620, 1.615], [x, 0.600, 1.675], [x, 0.655, 1.700]], 6), 0.021, 12));
        art.add(on, Mat::MetalBare, [0.62, 0.50, 0.42], &pipe(&smooth(&[[x, 0.610, 1.385], [0.6 * x + 0.05, 0.570, 1.340], [0.3 * x + 0.08, 0.500, 1.320]], 6), 0.018, 12));
    }
    let ring = |x: f64, s: f64| oval(p(x, 0.670, 1.698), DVec3::Z * 0.036 * s, DVec3::Y * 0.034 * s, 3.0, 20);
    art.add(on, Mat::TrimBlack, BLACK, &loft(&[(-0.050, 0.6), (-0.035, 1.0), (0.300, 1.0), (0.315, 0.6)].map(|(x, s)| ring(x, s))));
    art.add(on, Mat::MetalBare, [0.62, 0.50, 0.42], &pipe(&smooth(&[[0.130, 0.510, 1.320], [0.120, 0.420, 1.240], [0.060, 0.345, 1.170], [0.030, 0.330, 1.120]], 8), 0.030, 16));
    // Air from the box, water to and from the radiator.
    let hose = |art: &mut Art, path: &[[f64; 3]], r: f64| art.add(on, Mat::Rubber, BLACK, &pipe(&smooth(path, 8), r, 14));
    hose(art, &[[-0.400, 0.740, 1.730], [-0.330, 0.745, 1.725], [-0.180, 0.720, 1.705], [-0.045, 0.675, 1.698]], 0.033);
    hose(art, &[[0.300, 0.630, 1.610], [0.315, 0.660, 1.740], [0.290, 0.660, 1.950]], 0.018);
    hose(art, &[[-0.060, 0.420, 1.610], [-0.200, 0.360, 1.740], [-0.290, 0.350, 1.950]], 0.018);
}

fn coolers(art: &mut Art) {
    let on = "radiator";
    let (y, z) = ([0.300, 0.690], 1.985);
    let (mid, high) = (0.5 * (y[0] + y[1]), 0.5 * (y[1] - y[0]));
    art.add(on, Mat::TrimBlack, BLACK, &block(p(0.0, mid, z), p(0.320, high - 0.010, 0.012), 0.003));
    // Tubes with fins between, tanks at the ends, and the fan with its frame behind.
    let rows = 18;
    let tubes = (0..rows).map(|k| block(p(0.0, y[0] + (y[1] - y[0]) * (f64::from(k) + 0.5) / f64::from(rows), z), p(0.318, 0.0035, 0.0145), 0.001));
    art.add(on, Mat::LampEmissive, [0.36; 3], &all(tubes));
    art.add(on, Mat::TrimBlack, BLACK, &all([-1.0, 1.0].map(|s| block(p(s * 0.330, mid, z), p(0.020, high, 0.024), 0.008))));
    let fan = p(0.060, mid, z - 0.055);
    let frame = turned(&[(0.172, -0.022), (0.184, -0.022), (0.184, 0.026), (0.172, 0.026)], fan, DVec3::NEG_Z, 40);
    let blades = (0..7).map(|k| {
        let a = std::f64::consts::TAU * f64::from(k) / 7.0;
        let q = |r: f64, a: f64, d: f64| fan + p(r * a.cos(), r * a.sin(), d);
        band(&[q(0.040, a, 0.0), q(0.105, a + 0.12, 0.0), q(0.166, a + 0.34, 0.0)], 0.046, 0.003, p(0.35 * -a.sin(), 0.35 * a.cos(), 1.0).normalize())
    });
    let arms = (0..4).map(|k| f64::from(k) * std::f64::consts::TAU / 4.0 + 0.4).map(|a| pipe(&[fan + p(0.040 * a.cos(), 0.040 * a.sin(), -0.020), fan + p(0.178 * a.cos(), 0.178 * a.sin(), -0.020)], 0.006, 6));
    art.add(on, Mat::TrimBlack, BLACK, &all([frame, disc(0.046, 0.050, fan + DVec3::Z * 0.020, DVec3::NEG_Z, 24)].into_iter().chain(blades).chain(arms)));
}

fn boxes(art: &mut Art) {
    // The battery in its tray, with its poles and leads.
    let on = "lump_battery";
    art.add(on, Mat::Paint, [0.020, 0.021, 0.024], &all([block(p(0.422, 0.670, 1.828), p(0.082, 0.080, 0.106), 0.005), block(p(0.422, 0.765, 1.828), p(0.084, 0.014, 0.108), 0.004)]));
    art.add(on, Mat::Paint, [0.60, 0.60, 0.56], &block(p(0.422, 0.7795, 1.828), p(0.052, 0.0008, 0.060), 0.0004));
    art.add(on, Mat::Paint, [0.50, 0.012, 0.010], &all([disc(0.014, 0.022, p(0.370, 0.776, 1.750), DVec3::Y, 16), pipe(&smooth(&[[0.370, 0.790, 1.750], [0.340, 0.785, 1.700], [0.290, 0.690, 1.640]], 7), 0.007, 8)]));
    art.add(on, Mat::Paint, INK, &all([disc(0.014, 0.018, p(0.370, 0.776, 1.905), DVec3::Y, 16), pipe(&smooth(&[[0.370, 0.788, 1.905], [0.400, 0.786, 1.945], [0.500, 0.720, 1.950]], 7), 0.007, 8)]));
    // The air filter's box: a tub, a lid and the clips between.
    let on = "lump_airbox";
    art.add(on, Mat::TrimBlack, BLACK, &all([block(p(-0.430, 0.655, 1.822), p(0.080, 0.052, 0.102), 0.014), block(p(-0.430, 0.752, 1.822), p(0.082, 0.036, 0.104), 0.016)]));
    art.add(on, Mat::Chrome, BRIGHT, &all([1.760, 1.880].map(|z| block(p(-0.348, 0.712, z), p(0.003, 0.018, 0.008), 0.001))));
    // Bottles on the bulkhead and the fenders, the brakes' servo, the fuse box.
    let on = "firewall_servo";
    art.add(on, Mat::Paint, INK, &turned(&[(0.0, 0.0), (0.085, 0.006), (0.112, 0.040), (0.112, 0.052), (0.078, 0.094), (0.030, 0.104), (0.0, 0.104)], p(0.365, 0.720, 0.985), DVec3::Z, 32));
    art.add(on, Mat::MetalBare, [0.9; 3], &disc(0.019, 0.110, p(0.365, 0.720, 1.085), DVec3::Z, 18));
    art.add(on, Mat::Paint, [0.62, 0.62, 0.55], &block(p(0.365, 0.765, 1.130), p(0.026, 0.024, 0.045), 0.006));
    art.add(on, Mat::Paint, INK, &disc(0.020, 0.014, p(0.365, 0.789, 1.140), DVec3::Y, 18));
    let on = "apron_r_bottle";
    art.add(on, Mat::Paint, [0.62, 0.62, 0.58], &loft(&[(0.585, 0.8), (0.600, 1.0), (0.715, 1.0), (0.735, 0.7)].map(|(y, s)| oval(p(-0.535, y, 1.560), DVec3::X * 0.050 * s, DVec3::Z * 0.070 * s, 3.4, 22))));
    art.add(on, Mat::Paint, [0.02, 0.12, 0.45], &disc(0.022, 0.016, p(-0.535, 0.735, 1.560), DVec3::Y, 18));
    art.add("apron_l_fuses", Mat::TrimBlack, BLACK, &block(p(0.545, 0.700, 1.640), p(0.045, 0.040, 0.050), 0.006));
    // The tank under the rear seat.
    let ring = |x: f64, s: f64| oval(p(x, 0.362, -0.997), DVec3::Z * 0.108 * s, DVec3::Y * 0.088 * s, 5.0, 26);
    let tank: Tri = loft(&[(-0.400, 0.85), (-0.385, 1.0), (0.385, 1.0), (0.400, 0.85)].map(|(x, s)| ring(x, s)));
    art.add("lump_fuel", Mat::Paint, [0.050, 0.050, 0.052], &tank);
}
