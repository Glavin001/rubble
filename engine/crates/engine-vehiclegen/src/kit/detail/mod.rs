//! Optional visual trim for a fitted passenger car. Fit the parts to the surfaces supplied
//! by the assembly. A piece without its landmarks (e.g. a frame with no doors) gets nothing.
//! These solids move with their host via the ordinary flexbody binding. They draw trim
//! already included in the assembly's riding masses and have no independent failure law.

use super::{
    asm::{Assembly, Piece},
    shape::Tri,
};
use crate::mesh::{orient_outward, rbox, rot_x, rot_y, rrect, sweep, Mat, Mesh, SweepOpts};
use glam::DVec3 as V;

mod fascia;
mod fuel;

fn bounds(v: &[V]) -> (V, V) {
    v.iter().fold(
        (V::splat(f64::INFINITY), V::splat(f64::NEG_INFINITY)),
        |(lo, hi), &p| (lo.min(p), hi.max(p)),
    )
}

fn surface(p: &Piece) -> &Tri {
    p.drawn.as_ref().unwrap_or(&p.mesh)
}

/// Drawn parts named for the kit's existing binding conventions. Never replace an authored
/// piece. The door coordinates are local to each panel so left and right need not match.
pub fn trim(a: &Assembly) -> Vec<(String, Mesh)> {
    let mut out = Vec::new();
    for (side, s) in [("l", 1.0), ("r", -1.0)] {
        for (row, axle) in [("front", "F"), ("rear", "R")] {
            let Some(p) = a.piece(&format!("door_{row}_outer_{side}")) else {
                continue;
            };
            let shell = &surface(p).0;
            let (lo, hi) = bounds(shell);
            if hi.y - lo.y < 0.45 || hi.z - lo.z < 0.65 {
                continue;
            }
            let corner = format!("{axle}{}", side.to_uppercase());
            if let Some(m) = handle(shell, lo, hi, s) {
                out.push((format!("handle_{corner}"), m));
            }
            if let Some(window) = a.piece(&format!("glass_door_{row}_{side}")) {
                let (bottom, top) = bounds(&surface(window).0);
                if top.y - bottom.y > 0.15 && bottom.y - lo.y > 0.30 {
                    if row == "front" {
                        if let Some(m) = mirror(shell, top.z, bottom.y, s) {
                            out.push((format!("mirror_{}", side.to_uppercase()), m));
                        }
                    }
                    out.push((format!("door_trim_{corner}"), liner(lo, hi, bottom.y, s)));
                }
            }
        }
    }
    cabin(a, &mut out);
    if let Some(flap) = fuel::flap(a) {
        out.push(("fuel_flap".into(), flap));
    }
    fascia::draw(a, &mut out);
    out.retain(|(name, m)| a.piece(name).is_none() && m.ntris() != 0);
    out
}

// In the upper aft part of a door, find the deepest finger recess bracketed by panel
// material on both sides. Reject missing samples and large steps such as an open cutout.
fn handle(shell: &[V], lo: V, hi: V, s: f64) -> Option<Mesh> {
    let mut best = None;
    let mut depth = 0.006;
    for i in 0..15 {
        let z = lo.z + 0.100 + 0.015 * i as f64;
        for j in 0..13 {
            let y = hi.y - 0.22 + 0.013 * j as f64;
            let x_at = |at: f64| {
                shell
                    .iter()
                    .filter(|p| (p.z - at).abs() < 0.006 && (p.y - y).abs() < 0.006)
                    .map(|p| p.x * s)
                    .reduce(f64::max)
            };
            let (Some(x), Some(rear), Some(front)) = (x_at(z), x_at(z - 0.083), x_at(z + 0.083))
            else {
                continue;
            };
            let d = rear.min(front) - x;
            if d > depth && d < 0.04 && (front - rear).abs() < 0.02 {
                best = Some((
                    V::new(s * rear, y, z - 0.083),
                    V::new(s * front, y, z + 0.083),
                ));
                depth = d;
            }
        }
    }
    let (rear, front) = best?;
    let path: Vec<V> = (0..=12)
        .map(|i| {
            let f = i as f64 / 12.0;
            rear.lerp(front, f) + V::X * s * (0.010 + 0.014 * (std::f64::consts::PI * f).sin())
        })
        .collect();
    let mut m = orient_outward(sweep(
        &path,
        &rrect(0.020, 0.024, 0.008, 2),
        Mat::Chrome,
        &SweepOpts::default(),
    ));
    for at in [rear, front] {
        m.add(&rbox(
            at,
            V::new(0.018, 0.014, 0.014),
            0.009,
            1,
            Mat::Chrome,
        ));
    }
    Some(m)
}

// The pedestal is set into the shoulder of the front door at the foot of the glass.
// The housing tapers toward its outer end, with a recessed, rear-facing silver mirror.
fn mirror(shell: &[V], z: f64, y: f64, s: f64) -> Option<Mesh> {
    let base = *shell
        .iter()
        .filter(|p| (p.z - z).abs() < 0.018 && (p.y - y).abs() < 0.025)
        .max_by(|a, b| (a.x * s).total_cmp(&(b.x * s)))?;
    let mut m = rbox(base, V::new(0.024, 0.035, 0.065), 0.022, 2, Mat::TrimBlack);
    let path = [
        base,
        base + V::new(0.040 * s, 0.030, -0.012),
        base + V::new(0.083 * s, 0.058, -0.036),
    ];
    m.add(&orient_outward(sweep(
        &path,
        &rrect(0.056, 0.032, 0.014, 2),
        Mat::TrimBlack,
        &SweepOpts::default(),
    )));
    let mut head = rbox(V::ZERO, V::new(0.096, 0.060, 0.062), 0.045, 4, Mat::Paint);
    head.add(&rbox(
        V::new(0.0, 0.0, -0.049),
        V::new(0.084, 0.051, 0.015),
        0.014,
        2,
        Mat::TrimBlack,
    ));
    head.add(&rbox(
        V::new(0.0, 0.0, -0.064),
        V::new(0.078, 0.045, 0.002),
        0.002,
        1,
        Mat::Chrome,
    ));
    for p in &mut head.v {
        p.y *= 1.0 - 1.6 * s * p.x;
    }
    head.transform(
        Some(rot_y(0.16 * s)),
        base + V::new(0.132 * s, 0.095, -0.043),
    );
    m.add(&head);
    Some(m)
}

fn liner(lo: V, hi: V, belt: f64, s: f64) -> Mesh {
    let x = if s > 0.0 { lo.x } else { hi.x };
    let c = V::new(x - 0.043 * s, 0.5 * (belt + lo.y), (lo.z + hi.z) * 0.5);
    let h = V::new(0.048, (belt - lo.y) * 0.5 - 0.015, (hi.z - lo.z) * 0.43);
    let mut m = rbox(c, h, 0.04, 2, Mat::InteriorPlastic);
    // Leave a relief at the rear lower corner for the wheel arch.
    for p in &mut m.v {
        let t = ((c.y - p.y) / h.y).clamp(0.0, 1.0);
        p.z += 0.26 * (c.z - p.z).max(0.0) * t;
    }
    m.add(&rbox(
        c + V::new(-s * 0.054, 0.018, 0.0),
        V::new(0.032, 0.032, 0.25),
        0.023,
        2,
        Mat::InteriorPlastic,
    ));
    m
}

fn cabin(a: &Assembly, out: &mut Vec<(String, Mesh)>) {
    let (Some(floor), Some(roof), Some(door), Some(screen)) = (
        a.piece("floor_pan_c"),
        a.piece("roof_panel_c"),
        a.piece("door_front_outer_l"),
        a.piece("glass_windshield_c"),
    ) else {
        return;
    };
    let (lo, hi) = bounds(&surface(door).0);
    let roof_y = bounds(&surface(roof).0).1.y;
    let sill = floor.bbox().0.y;
    let (screen_lo, screen_hi) = bounds(&surface(screen).0);
    let width = screen_hi.x.min(-screen_lo.x);
    if !(0.52..1.0).contains(&width)
        || !(0.8..1.8).contains(&(hi.z - lo.z))
        || !(1.0..1.8).contains(&(roof_y - sill))
    {
        return;
    }
    let x = 0.52 * width;
    let seat_z = lo.z + 0.36 * (hi.z - lo.z);
    let seat_y = sill + 0.19 * (roof_y - sill);
    let height = 0.64 * (roof_y - seat_y);
    let leather = Mat::InteriorFabric;
    let trim = Mat::InteriorPlastic;
    for (side, s) in [("L", 1.0), ("R", -1.0)] {
        let c = V::new(s * x, seat_y, seat_z);
        let mut seat = rbox(
            c - V::Y * 0.055,
            V::new(0.32 * width, 0.072, 0.257),
            0.060,
            2,
            leather,
        );
        seat.add(&rbox(
            c - V::Y * 0.14,
            V::new(0.22 * width, 0.037, 0.202),
            0.023,
            1,
            trim,
        ));
        let mut back = rbox(
            V::ZERO,
            V::new(0.304 * width, height * 0.5, 0.065),
            0.058,
            3,
            leather,
        );
        for sign in [-1.0, 1.0] {
            back.add(&rbox(
                V::new(sign * 0.25 * width, -height * 0.06, 0.046),
                V::new(0.048, height * 0.40, 0.059),
                0.046,
                2,
                leather,
            ));
            back.add(&rbox(
                V::new(sign * 0.067, height * 0.5, 0.0),
                V::new(0.007, 0.061, 0.007),
                0.006,
                1,
                Mat::MetalBare,
            ));
        }
        back.add(&rbox(
            V::new(0.0, height * 0.5 + 0.127, 0.016),
            V::new(0.134, 0.095, 0.055),
            0.045,
            3,
            leather,
        ));
        back.transform(
            Some(rot_x(-0.23)),
            c + V::new(0.0, height * 0.5 - 0.035, -0.257),
        );
        seat.add(&back);
        out.push((format!("seat_front_{side}"), seat));
    }
    if let Some(rear) = a.piece("door_rear_outer_l") {
        let (rlo, rhi) = bounds(&surface(rear).0);
        if (0.65..1.65).contains(&(rhi.z - rlo.z)) {
            let c = V::new(0.0, seat_y + 0.075, 0.5 * (rlo.z + rhi.z));
            let mut bench = rbox(
                c - V::Y * 0.068,
                V::new(0.83 * width, 0.076, 0.235),
                0.062,
                2,
                leather,
            );
            let mut back = rbox(
                V::ZERO,
                V::new(0.81 * width, 0.42 * height, 0.062),
                0.055,
                2,
                leather,
            );
            for pos in [-x, 0.0, x] {
                back.add(&rbox(
                    V::new(pos, 0.42 * height + 0.060, 0.012),
                    V::new(0.125, 0.077, 0.055),
                    0.046,
                    2,
                    leather,
                ));
            }
            back.transform(Some(rot_x(-0.29)), c + V::new(0.0, 0.4 * height, -0.235));
            bench.add(&back);
            out.push(("seat_rear".into(), bench));
        }
    }
    let dash = V::new(0.0, screen_lo.y - 0.122, screen_hi.z - 0.263);
    let mut m = rbox(dash, V::new(0.96 * width, 0.102, 0.253), 0.074, 3, trim);
    m.add(&rbox(
        dash - V::Y * 0.100,
        V::new(0.95 * width, 0.115, 0.172),
        0.060,
        2,
        trim,
    ));
    m.add(&rbox(
        dash + V::new(x, 0.092, -0.126),
        V::new(0.181, 0.079, 0.118),
        0.076,
        3,
        trim,
    ));
    m.add(&rbox(
        dash + V::new(0.0, -0.194, -0.130),
        V::new(0.127, 0.212, 0.115),
        0.048,
        2,
        trim,
    ));
    out.push(("dashboard".into(), m));
    let wheel =
        crate::parts::steering_wheel(dash + V::new(x, -0.009, -0.392), 0.171, 20.0, trim, 0.29);
    out.push(("steering_wheel".into(), wheel));
}
