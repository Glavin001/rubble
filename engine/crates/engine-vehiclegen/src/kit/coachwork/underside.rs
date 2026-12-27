//! Visual envelopes for the fitted carried masses. Keep each lump's original
//! name, mounting and rigid binding. These castings and caps have no separate
//! material law or collision topology.
use super::interior::block;
use super::*;
use crate::mesh::{closed_lathe, rot_z};

fn cap(x: f64, h: f64, d: f64, r: f64, mat: Mat) -> Mesh {
    let mut m = closed_lathe(
        &[(0., -6.), (r, -6.), (r, 6.), (r - 2., 8.), (0., 8.)],
        20,
        mat,
    );
    for p in &mut m.v {
        *p *= 0.001;
    }
    m.transform(Some(rot_z(std::f64::consts::FRAC_PI_2)), point(x, h, d));
    m
}
pub(super) fn draw(parts: &mut Parts) {
    use Mat::*;
    // Off until it has been approved.
    let bay = std::env::var("KIT_BAY").as_deref() == Ok("1");
    for (key, m) in parts {
        if let Some(new) = bay.then(|| super::bay::drawn(key, m)).flatten() {
            *m = new;
            continue;
        }
        *m = match key.as_str() {
            "lump_battery" => {
                // Use the fitted lump's own centre. The axle datum is positive
                // aft, whereas the GLB z axis points towards the front bumper.
                let bounds = m.v.iter().fold(
                    (V::splat(f64::INFINITY), V::splat(f64::NEG_INFINITY)),
                    |(lo, hi), &p| (lo.min(p), hi.max(p)),
                );
                let centre = (bounds.0 + bounds.1) * 0.5;
                let mut battery = block(0., -7., 0., [126., 76., 98.], 12., TrimBlack);
                battery.add(&block(0., 67., 0., [129., 10., 101.], 8., InteriorPlastic));
                battery.add(&block(0., 79., 0., [14., 4., 103.], 3., MetalBare));
                for x in [-87., 87.] {
                    battery.add(&cap(x, 77., -61., 12., MetalBare));
                }
                battery.translate(centre);
                battery
            }
            "lump_powertrain" => {
                let mut engine = block(82., 455., -196., [276., 163., 154.], 38., MetalBare);
                engine.add(&block(84., 285., -186., [215., 84., 138.], 49., TrimBlack));
                engine.add(&block(
                    -303.,
                    422.,
                    -172.,
                    [170., 167., 153.],
                    87.,
                    MetalBare,
                ));
                for j in 0..6 {
                    engine.add(&block(
                        -416. + j as f64 * 45.,
                        422.,
                        -172.,
                        [6., 163., 157.],
                        5.,
                        MetalBare,
                    ));
                }
                engine.add(&block(82., 633., -196., [291., 55., 168.], 26., MetalBare));
                engine.add(&block(82., 707., -189., [260., 45., 145.], 40., TrimBlack));
                for x in [-100., 20., 140., 260.] {
                    engine.add(&block(
                        x,
                        605.,
                        -363.,
                        [36., 107., 66.],
                        35.,
                        InteriorPlastic,
                    ));
                    engine.add(&block(x, 751., -202., [26., 5., 85.], 5., InteriorPlastic));
                }
                engine.add(&cap(267., 760., -116., 26., TrimBlack));
                for x in [-98., -30., 38., 106., 174., 242.] {
                    engine.add(&block(x, 202., -186., [6., 5., 100.], 5., MetalBare));
                }
                engine
            }
            "lump_fuel" => {
                let mut tank = block(24., 269., 2329., [457., 103., 268.], 91., TrimBlack);
                for x in [-282., 321.] {
                    tank.add(&block(x, 268., 2329., [18., 114., 275.], 17., MetalBare));
                }
                for x in [-162., -72., 18., 108., 198.] {
                    tank.add(&block(x, 166., 2329., [21., 6., 168.], 6., InteriorPlastic));
                }
                tank
            }
            "lump_subframe_front" | "lump_subframe_rear" => {
                let rear = key.ends_with("rear");
                let (h, d, w, l) = if rear {
                    (304., 2827., 473., 132.)
                } else {
                    (215., -164., 440., 294.)
                };
                let mut frame = Mesh::new();
                for s in [-1., 1.] {
                    frame.add(&block(0., h, d + s * l, [w, 47., 47.], 34., MetalBare));
                    let mut rail = block(s * w, h, d, [66., 53., l + 56.], 41., MetalBare);
                    for p in &mut rail.v {
                        let t = (-p.z * 1000. - d) / l;
                        p.x += s * 0.046 * t * t;
                        p.y += 0.025 * t * t;
                    }
                    frame.add(&rail);
                    for z in [d - l, d + l] {
                        frame.add(&cap(s * (w + 46.), h - 32., z, 33., TrimBlack));
                    }
                }
                frame
            }
            _ => continue,
        };
    }
}
