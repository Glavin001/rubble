//! An ordinary family sedan, all of it written here: its shape, its structure, what drives it and how it is
//! drawn. No drawing or measurement of any other car is in it.
//!
//! Four doors and a boot, 4.73 by 1.84 by 1.45 m on a wheelbase of 2.76 m, 1,450 kg: engine across the nose,
//! driven front wheels, a welded body of steel in which each part is as strong as what it is for asks, and
//! covers of plastic. To make another car, change [`shape::Body`] (the outside), the paths in [`frame`] and
//! the list in [`gear`]; the panels, their liners, the glass and the shut lines follow.

pub mod draw;
pub mod frame;
pub mod gear;
pub mod loose;
pub mod shape;
pub mod skin;

use crate::kit::asm::{Assembly, Role};
use crate::kit::part::HardPoint;
use crate::kit::written::member::{member, Cut};
use crate::kit::written::panel::{FINE, PANEL};
use crate::kit::written::patch;
use glam::DVec3;
use shape::{Body, DOOR};
use skin::Skin;

pub const NAME: &str = "kit_sedan";

pub fn build(_params: &str) -> Result<Assembly, String> {
    let s = Skin(Body::new());
    let mut a = Assembly::new(NAME);
    frame::add(&mut a, &s.0);
    skin::add(&mut a, &s);
    door(&mut a, &s, false);
    door(&mut a, &s, true);
    gear::add(&mut a, &s.0);
    stations(&mut a);
    a.mirror_left();
    gear::rest(&mut a);
    Ok(a)
}

/// Where the coarse car must have nodes: along the sills, the tunnel and its feet, wherever a rail bends, in
/// the middle of each bar across the car, and where the pillars stand. Without them a member between two
/// nodes is one straight rod, which can shorten and never bend.
fn stations(a: &mut Assembly) {
    let at: &[(&str, f64, f64, f64)] = &[
        ("sill_l", 0.838, 0.262, 0.900), ("sill_l", 0.838, 0.262, 0.620), ("sill_l", 0.838, 0.262, 0.250),
        ("sill_l", 0.838, 0.262, -0.200), ("sill_l", 0.838, 0.262, -0.560), ("sill_l", 0.838, 0.262, -0.900),
        ("rail_front_l", 0.475, 0.505, 1.980), ("rail_front_l", 0.475, 0.505, 1.790), ("rail_front_l", 0.471, 0.487, 1.490),
        ("rail_drop_l", 0.470, 0.425, 1.180), ("rail_drop_l", 0.470, 0.350, 0.955),
        ("rail_root_l", 0.476, 0.268, 0.700), ("rail_root_l", 0.480, 0.268, 0.200), ("floor_longeron_l", 0.480, 0.252, -0.100), ("floor_longeron_l", 0.480, 0.252, -0.350),
        ("rail_kick_l", 0.480, 0.320, -0.690), ("rail_kick_l", 0.497, 0.400, -1.020), ("rail_kick_l", 0.500, 0.440, -1.500), ("rail_rear_l", 0.500, 0.440, -1.900), ("rail_rear_l", 0.500, 0.440, -2.250),
        ("tunnel_rail_l", 0.182, 0.246, 0.860), ("tunnel_rail_l", 0.182, 0.246, 0.420), ("tunnel_rail_l", 0.182, 0.246, -0.100), ("tunnel_rail_l", 0.182, 0.246, -0.500), ("tunnel_rail_l", 0.182, 0.246, -0.820),
        ("tunnel_c", 0.0, 0.402, 0.850), ("tunnel_c", 0.0, 0.402, 0.350), ("tunnel_c", 0.0, 0.402, -0.200), ("tunnel_c", 0.0, 0.402, -0.700),
        ("bumper_beam_front", 0.0, 0.505, 2.215), ("bumper_beam_rear", 0.0, 0.455, -2.340), ("toe_cross_member", 0.470, 0.480, 0.968), ("toe_cross_member", 0.0, 0.480, 0.968), ("roof_bow_1", 0.0, 1.410, -0.200),
        ("header_front", 0.0, 1.400, 0.210), ("dash_beam", 0.0, 0.800, 0.720), ("shelf_rear", 0.0, 1.000, -1.895), ("shelf_front", 0.0, 0.925, -1.300),
        ("heel_kick_c", 0.0, 0.470, -0.838), ("heel_kick_c", 0.370, 0.470, -0.838), ("boot_cross_member", 0.0, 0.462, -1.740), ("seat_cross_member", 0.0, 0.462, -1.170), ("rear_panel_top", 0.0, 0.632, -2.270),
        ("roof_rail_l", 0.690, 1.130, 0.560), ("roof_rail_l", 0.565, 1.370, -0.150), ("roof_rail_l", 0.560, 1.375, -0.620), ("roof_rail_l", 0.600, 1.230, -1.360),
        ("upper_rail_l", 0.665, 0.835, 1.600), ("upper_rail_l", 0.675, 0.875, 1.200),
        ("hinge_pillar_l", 0.785, 0.560, 0.900), ("b_pillar_l", 0.790, 0.640, -0.202), ("c_post_l", 0.800, 0.760, -1.085),
        ("lump_subframe_front", 0.0, 0.225, 1.140), ("radiator_support", 0.0, 0.775, 2.030), ("strut_tower_l", 0.565, 0.845, 1.400),
    ];
    for (k, &(sheet, x, y, z)) in at.iter().enumerate() {
        let side = if x > 0.0 { "_l" } else { "" };
        a.points.push(HardPoint { name: format!("station_{k}{side}"), sheet: sheet.into(), pos: DVec3::new(x, y, z) });
    }
}

/// A door's bar against a blow from the side, and the frame round its window.
fn door(a: &mut Assembly, s: &Skin, last: bool) {
    let b = &s.0;
    let end = if last { "rear" } else { "front" };
    let at = |y: f64, z: f64| b.on_side(y, z) - DVec3::X * 0.028;
    let bar = if last { [at(0.63, DOOR[1] - 0.045), at(0.62, -0.60), at(0.61, -1.000)] } else { [at(0.64, DOOR[0] - 0.045), at(0.58, 0.33), at(0.53, DOOR[1] + 0.045)] };
    a.add(member(&format!("door_{end}_beam_l"), Role::Closure, &bar, Cut::Round(0.032), DVec3::X, frame::HARD, 2.0e-3));
    let f = s.door_frame(last);
    let on = |u: f64, v: f64| (f.at)(u, v) - DVec3::X * 0.018;
    let mut path: Vec<DVec3> = (0..=6).map(|k| on(0.026, 0.155 * f64::from(k))).collect();
    path.extend((0..=5).map(|k| on(0.05 + 0.186 * f64::from(k), 0.965)));
    path.extend((1..=6).map(|k| on(0.982, 0.965 - 0.155 * f64::from(k))));
    // Its feet stand in the door.
    let first = path[0].z.min(if last { DOOR[1] - 0.03 } else { DOOR[0] - 0.03 });
    path.insert(0, b.on_side(0.890, first) - DVec3::X * 0.032);
    let mut p = member(&format!("door_{end}_frame_l"), Role::Closure, &path, Cut::Box(0.022, 0.032), DVec3::X, PANEL, 1.2e-3);
    p.drawn = Some(patch::hem(&f.cut(FINE), 0.012));
    a.add(p);
}
