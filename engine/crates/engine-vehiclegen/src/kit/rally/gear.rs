//! What is bolted into the rally car: engine, tanks, coolers, its wing and plates, the masses that
//! ride along; and how all of it is fastened together.

use super::frame::{member, Cut, MILD};
use super::patch::Patch;
use super::shape::{Body, DOOR, SEAM};
use super::skin::ALU;
use crate::kit::shape::Tri;
use crate::kit::asm::{Assembly, Axle, Piece, Place, Role};
use crate::kit::JoinKind::{self, Bolt, Bond, Hinge, Latch, Weld};
use crate::kit::{prim, Material};
use glam::DVec3;
use std::collections::{BTreeMap, BTreeSet};

/// How heavy it is on the start line, with its crew of two in their kit (kg).
pub const KG: f64 = 1230.0;
const CREW: f64 = 75.0;

fn p(x: f64, y: f64, z: f64) -> DVec3 {
    DVec3::new(x, y, z)
}

/// The wing's two planes: across (-1 to 1), and from its front edge (0) to its back (1).
pub const SPAN: f64 = 0.735;
pub fn wing(upper: bool, u: f64, v: f64) -> DVec3 {
    let (y, z, long, rise) = if upper { (1.530, -1.715, 0.135, 0.085) } else { (1.443, -1.500, 0.270, 0.055) };
    p(SPAN * u, y + rise * v * v - 0.020 * (1.0 - u * u) * (1.0 - v), z - long * v)
}
/// The plate at the wing's end.
pub const PLATE: [[f64; 2]; 6] = [[1.375, -1.540], [1.410, -1.455], [1.515, -1.475], [1.660, -1.680], [1.655, -1.885], [1.425, -1.830]];

/// A flat plate to an outline about its middle, as rings that shrink towards it.
fn plate(x: f64) -> Tri {
    let n = PLATE.len();
    let mid = PLATE.iter().fold([0.0; 2], |m, q| [m[0] + q[0] / n as f64, m[1] + q[1] / n as f64]);
    Patch::new(&(0..=n).map(|k| k as f64).collect::<Vec<_>>(), &[0.0, 1.0], move |u, v| {
        let k = (u as usize).min(n - 1);
        let f = u - k as f64;
        let (a, b) = (PLATE[k], PLATE[(k + 1) % n]);
        let on = |c: usize| mid[c] + (a[c] + (b[c] - a[c]) * f - mid[c]) * v;
        p(x, on(0), on(1))
    })
    .cut(0.05)
}

fn block(a: &mut Assembly, name: &str, lo: [f64; 3], hi: [f64; 3], kg: f64) {
    a.add(Piece::block(name, kg, prim::cuboid(lo.into(), hi.into())));
}

/// The wing is moulded round foam: it keeps its shape, and goes as a whole when its bolts do.
/// Its piece is the skin `of` its middle made `deep`, half of that to each side of it.
fn solid(name: &str, of: Tri, deep: DVec3, kg: f64) -> Piece {
    let mut at: BTreeMap<[i64; 3], u32> = BTreeMap::new();
    let mut x = Vec::new();
    let one: Vec<u32> = (of.0.iter())
        .map(|q| {
            let key = (*q * 1e6).round().as_i64vec3().to_array();
            *at.entry(key).or_insert_with(|| {
                x.push(*q);
                x.len() as u32 - 1
            })
        })
        .collect();
    let n = x.len() as u32;
    let top: Vec<[u32; 3]> = (of.1.iter()).map(|t| t.map(|i| one[i as usize])).filter(|t| t[0] != t[1] && t[1] != t[2] && t[2] != t[0]).collect();
    let sides: BTreeSet<[u32; 2]> = top.iter().flat_map(|t| [[t[0], t[1]], [t[1], t[2]], [t[2], t[0]]]).collect();
    let mut all = top.clone();
    all.extend(top.iter().map(|&[a, b, c]| [a + n, c + n, b + n]));
    for &[a, b] in sides.iter().filter(|s| !sides.contains(&[s[1], s[0]])) {
        all.extend([[b, a, a + n], [b, a + n, b + n]]);
    }
    let points: Vec<DVec3> = (x.iter().map(|q| *q + 0.5 * deep)).chain(x.iter().map(|q| *q - 0.5 * deep)).collect();
    let volume: f64 = all.iter().map(|t| t.map(|i| points[i as usize])).map(|[a, b, c]| a.cross(b).dot(c)).sum();
    if volume < 0.0 {
        all.iter_mut().for_each(|t| t.swap(1, 2));
    }
    Piece::block(name, kg, (points, all))
}

pub fn add(a: &mut Assembly, b: &Body) {
    let bolted = |a: &mut Assembly, name: &str, of, gauge, s: &Patch, rides| {
        a.add(Piece { mass: rides, ..Piece::sheet(name, Role::Bolted, of, gauge, s.cut(0.05)) });
    };
    // The splitter reaches out from under the nose; the diffuser rises to the tail.
    let lip = Patch::new(&[-1.0, 0.0, 1.0], &[0.0, 1.0], |t, v| {
        let q = b.nose(t * 0.97, 0.215);
        let s = 0.028 + 0.018 * (1.0 - t * t);
        let front = p(q.x * 1.012, 0.203, q.z + s);
        p(front.x * (1.0 - 0.10 * v), 0.203 + 0.004 * v, front.z + (1.60 - front.z) * v)
    });
    bolted(a, "splitter", Material::Plastic, 4.0e-3, &lip, 0.6);
    for (name, upper, deep, kg) in [("trunk_wing_c", false, 0.024, 2.2), ("trunk_wing_c_upper", true, 0.015, 1.2)] {
        let plane = Patch::new(&[-1.0, 0.0, 1.0], &[0.0, 1.0], |u, v| wing(upper, u, v)).cut(0.05);
        a.add(solid(name, plane, DVec3::Y * deep, kg));
    }
    a.add(solid("trunk_wing_c_end_l", plate(SPAN + 0.003), DVec3::X * 0.006, 0.5));
    let foot = b.hatch(0.70, 0.985);
    let post = [p(0.375, foot.y + 0.006, foot.z + 0.004), p(0.375, 1.405, -1.480), p(0.375, 1.443, -1.580)];
    let strip = Patch::new(&[0.0, 1.0, 2.0], &[-1.0, 1.0], |u, v| {
        let k = (u as usize).min(1);
        let along = |k: usize| (post[k + 1] - post[k]).normalize();
        let way = if u == 1.0 { (along(0) + along(1)).normalize() } else { along(k) };
        post[k].lerp(post[k + 1], u - k as f64) + way.cross(DVec3::X) * 0.045 * v
    });
    a.add(solid("trunk_wing_c_post_l", strip.cut(0.05), DVec3::X * 0.014, 0.6));
    bolted(a, "radiator", ALU, 1.5e-3, &Patch::new(&[-0.36, 0.0, 0.36], &[0.0, 1.0], |x, v| p(x, 0.300 + 0.350 * v, 1.755)), 9.0);
    bolted(a, "intercooler", ALU, 1.5e-3, &Patch::new(&[-0.32, 0.0, 0.32], &[0.0, 1.0], |x, v| p(x, 0.300 + 0.180 * v, 1.835)), 5.0);
    a.add(Piece { mass: 4.0, ..member("driveshaft", Role::Bolted, &[p(0.0, 0.330, 1.03), p(0.0, 0.330, -1.09)], Cut::Round(0.065), DVec3::X, MILD, 2.0e-3) });
    block(a, "lump_powertrain", [-0.35, 0.29, 1.09], [0.37, 0.745, 1.56], 200.0);
    // The battery is a small dry one on a tray of the rail, within the reach of the engine's frame:
    // its case is a part of the bay, not a block of its own beside the engine.
    let case = prim::cuboid([0.235, 0.555, 1.590].into(), [0.405, 0.655, 1.730].into());
    a.add(Piece { mass: 8.6, ..Piece::sheet("lump_battery", Role::Bolted, Material::Plastic, 4.0e-3, case) });
    block(a, "lump_airbox", [-0.41, 0.605, 1.590], [-0.255, 0.760, 1.735], 2.5);
    block(a, "lump_fuel", [-0.35, 0.545, -1.68], [0.35, 0.795, -1.44], 62.0);
    block(a, "lump_diff", [-0.13, 0.275, -1.35], [0.13, 0.430, -1.125], 28.0);
    a.axles = [1.275, -1.275].map(|z| Axle { z, track: 1.62, wheel_y: 0.325, tyre_r: 0.325, tyre_w: 0.20, wheel_kg: 19.5, hub_kg: 22.0 }).into();
    fasten(a, b);
}

/// The left side's fastenings, and the middle's on both sides.
struct Tools<'a>(&'a mut Assembly);

impl Tools<'_> {
    /// Welded wherever the two are within `reach` (mm) of each other.
    fn weld(&mut self, x: &str, y: &str, reach: f64) {
        self.0.fasten(x, y, Weld, Place::Touch { reach: reach * 1e-3, pitch: 0.055 });
    }
    fn touch(&mut self, x: &str, y: &str, kind: JoinKind, reach: f64, pitch: f64) {
        self.0.fasten(x, y, kind, Place::Touch { reach: reach * 1e-3, pitch });
    }
    fn at(&mut self, x: &str, y: &str, kind: JoinKind, at: &[DVec3]) {
        self.0.fasten(x, y, kind, Place::Points(at.into()));
    }
    /// Between two that are in the middle: here and across.
    fn mid(&mut self, x: &str, y: &str, kind: JoinKind, at: &[DVec3]) {
        self.at(x, y, kind, at);
        let other: Vec<DVec3> = at.iter().map(|q| p(-q.x, q.y, q.z)).collect();
        self.at(x, y, kind, &other);
    }
    /// Things that are not drawn as metal of their own weigh on what they are bolted to, evenly.
    fn carry(&mut self, kg: f64, on: &[&str]) {
        for name in on {
            let p = self.0.pieces.iter_mut().find(|p| p.name == *name).unwrap_or_else(|| panic!("no {name} to carry"));
            p.mass += kg / on.len() as f64;
        }
    }
}

fn fasten(a: &mut Assembly, b: &Body) {
    let mut t = Tools(a);
    body(&mut t);
    skin(&mut t, b);
    bolted(&mut t, b);
    masses(&mut t);
}

fn body(t: &mut Tools) {
    let welds: &[(&str, &str, f64)] = &[
        ("crash_can_l", "rail_front_l", 20.0),
        ("crash_can_l", "bumper_beam_front", 25.0),
        ("subframe_leg_a_l", "rail_drop_l", 20.0),
        ("subframe_leg_b_l", "rail_front_l", 20.0),
        ("subframe_leg_c_l", "rail_rear_l", 20.0),
        ("subframe_leg_d_l", "rail_rear_l", 20.0),
        ("upper_rail_l", "radiator_support", 45.0),
        ("upper_rail_l", "hinge_pillar_l", 75.0),
        ("apron_l", "rail_front_l", 20.0),
        ("apron_l", "rail_drop_l", 20.0),
        ("apron_l", "upper_rail_l", 20.0),
        ("apron_l", "firewall", 50.0),
        ("strut_tower_l", "apron_l", 40.0),
        ("strut_tower_l", "upper_rail_l", 20.0),
        ("strut_tower_l", "rail_front_l", 60.0),
        ("arch_front_l", "upper_rail_l", 60.0),
        ("arch_front_l", "sill_l", 45.0),
        ("rail_drop_l", "rail_front_l", 25.0),
        ("rail_drop_l", "firewall", 15.0),
        ("rail_root_l", "rail_drop_l", 35.0),
        ("toe_cross_member", "rail_drop_l", 30.0),
        ("toe_cross_member", "firewall", 15.0),
        ("toe_cross_member", "hinge_pillar_l", 35.0),
        ("rail_root_l", "floor", 15.0),
        ("torque_box_l", "rail_root_l", 15.0),
        ("torque_box_l", "sill_l", 15.0),
        ("torque_box_l", "firewall", 25.0),
        ("torque_box_l", "hinge_pillar_l", 25.0),
        ("hinge_pillar_l", "sill_l", 15.0),
        ("hinge_pillar_l", "firewall", 25.0),
        ("hinge_pillar_l", "roof_rail_l", 25.0),
        ("upper_rail_l", "firewall", 20.0),
        ("cowl", "hinge_pillar_l", 25.0),
        ("cowl", "firewall", 25.0),
        ("b_pillar_l", "sill_l", 15.0),
        ("b_pillar_l", "roof_rail_l", 25.0),
        ("header_front", "roof_rail_l", 25.0),
        ("header_rear", "roof_rail_l", 25.0),
        ("header_front", "roof_panel_c", 12.0),
        ("header_rear", "roof_panel_c", 12.0),
        ("roof_rail_l", "roof_panel_c", 20.0),
        ("sill_l", "floor", 12.0),
        ("sill_l", "firewall", 25.0),
        ("sill_l", "bulkhead", 15.0),
        ("floor_cross_member_1_l", "sill_l", 15.0),
        ("floor_cross_member_2_l", "sill_l", 15.0),
        ("floor_cross_member_1_l", "floor", 12.0),
        ("floor_cross_member_2_l", "floor", 12.0),
        ("floor_cross_member_3_l", "sill_l", 15.0),
        ("floor_cross_member_3_l", "floor", 12.0),
        ("floor_cross_member_1_l", "tunnel_rail_l", 20.0),
        ("floor_cross_member_2_l", "tunnel_rail_l", 20.0),
        ("floor_cross_member_3_l", "tunnel_rail_l", 20.0),
        ("tunnel_brace_1", "tunnel_rail_l", 20.0),
        ("tunnel_brace_2", "tunnel_rail_l", 20.0),
        ("tunnel_brace_3", "tunnel_rail_l", 20.0),
        ("tunnel_rail_l", "floor", 12.0),
        ("tunnel_rail_l", "firewall", 15.0),
        ("tunnel_rail_l", "bulkhead", 15.0),
        ("floor_longeron_l", "rail_root_l", 35.0),
        ("floor_longeron_l", "floor", 15.0),
        ("rail_rear_l", "floor", 15.0),
        ("floor_longeron_l", "rail_rear_l", 60.0),
        ("tunnel_c", "floor", 12.0),
        ("floor", "firewall", 12.0),
        ("floor", "bulkhead", 12.0),
        ("heel_kick_c", "sill_l", 25.0),
        ("heel_kick_c", "bulkhead", 12.0),
        ("heel_kick_c", "rear_floor_c", 25.0),
        ("bulkhead", "rear_floor_c", 12.0),
        ("rail_rear_l", "bulkhead", 15.0),
        ("rail_rear_l", "rear_floor_c", 15.0),
        ("rail_rear_l", "rear_panel", 15.0),
        ("rail_rear_l", "bumper_beam_rear", 25.0),
        ("rear_floor_c", "rear_panel", 12.0),
        ("rear_panel_top", "rear_panel", 12.0),
        ("rear_corner_l", "rear_panel", 15.0),
        ("rear_corner_l", "body_side_outer_l", 15.0),
        ("rear_strut_l", "rail_rear_l", 60.0),
        ("rear_strut_l", "rear_floor_c", 15.0),
        ("arch_rear_l", "rear_floor_c", 12.0),
        ("arch_rear_l", "rear_strut_l", 25.0),
        ("arch_rear_l", "body_side_outer_l", 35.0),
        ("arch_rear_l", "sill_l", 45.0),
        ("body_side_outer_l", "sill_l", 45.0),
        ("body_side_outer_l", "b_pillar_l", 60.0),
        ("body_side_outer_l", "roof_rail_l", 30.0),
        // The cage to itself, where its tubes meet, and by its feet to the shell.
        ("cage_leg_l", "cage_hoop", 15.0),
        ("cage_door_a_l", "cage_hoop", 15.0),
        ("cage_door_b_l", "cage_hoop", 15.0),
        ("cage_door_a_l", "cage_leg_l", 15.0),
        ("cage_door_b_l", "cage_leg_l", 15.0),
        ("cage_door_a_l", "cage_door_b_l", 12.0),
        ("cage_dash", "cage_leg_l", 15.0),
        ("cage_across", "cage_hoop", 15.0),
        ("cage_header", "cage_leg_l", 15.0),
        ("cage_brace_a", "cage_hoop", 15.0),
        ("cage_brace_a", "cage_across", 15.0),
        ("cage_stay_l", "cage_hoop", 15.0),
        ("cage_stay_l", "cage_rear", 15.0),
        ("cage_rear_x", "cage_stay_l", 25.0),
        ("cage_rear_x", "cage_rear", 25.0),
        ("cage_roof_a", "cage_hoop", 15.0),
        ("cage_roof_a", "cage_header", 25.0),
        ("cage_front_a_l", "cage_leg_l", 15.0),
        ("cage_front_b_l", "cage_leg_l", 15.0),
        ("cage_front_a_l", "strut_tower_l", 40.0),
        ("cage_front_b_l", "strut_tower_l", 60.0),
        ("cage_low_l", "cage_hoop", 15.0),
        ("cage_low_l", "rear_floor_c", 25.0),
        ("cage_low_l", "rail_rear_l", 45.0),
        ("cage_hoop", "floor", 30.0),
        ("cage_leg_l", "floor", 30.0),
        ("cage_leg_l", "hinge_pillar_l", 95.0),
        ("cage_leg_l", "roof_rail_l", 60.0),
        ("cage_hoop", "roof_rail_l", 60.0),
        ("cage_hoop", "b_pillar_l", 75.0),
        ("cage_stay_l", "rear_strut_l", 110.0),
        ("lump_subframe_front_tail", "lump_subframe_front", 12.0),
        ("lump_subframe_rear_nose", "lump_subframe_rear", 12.0),
    ];
    for (x, y, reach) in welds {
        t.weld(x, y, *reach);
    }
}

fn skin(t: &mut Tools, b: &Body) {
    // The front wings.
    let top = |z: f64| b.fender(z, 0.98);
    t.at("fender_l", "upper_rail_l", Bolt, &[top(0.88), top(1.20), top(1.55)]);
    t.at("fender_l", "hinge_pillar_l", Bolt, &[b.fender(0.70, 0.66), b.fender(0.70, 0.30)]);
    t.at("fender_l", "sill_l", Bolt, &[b.fender(0.74, 0.02)]);
    t.at("fender_l", "bumper_cover_front_c", Bond, &[b.on_side(0.68, SEAM), b.on_side(0.54, SEAM)]);
    // The doors, hung on two hinges and one latch.
    let side = |y: f64, z: f64| b.on_side(y, z) - DVec3::X * 0.045;
    t.at("door_front_inner_l", "hinge_pillar_l", Hinge, &[side(0.82, DOOR[0]), side(0.48, DOOR[0])]);
    t.at("door_front_inner_l", "b_pillar_l", Latch, &[side(0.72, DOOR[1])]);
    t.touch("door_front_outer_l", "door_front_inner_l", Weld, 6.0, 0.06);
    t.touch("door_front_beam_l", "door_front_inner_l", Weld, 45.0, 0.10);
    t.touch("door_front_frame_l", "door_front_outer_l", Weld, 45.0, 0.05);
    t.touch("door_front_frame_l", "door_front_inner_l", Weld, 55.0, 0.05);
    t.touch("glass_door_front_l", "door_front_frame_l", Bond, 40.0, 0.06);
    t.touch("glass_door_front_l", "door_front_inner_l", Bond, 40.0, 0.10);
    t.touch("glass_quarter_l", "body_side_outer_l", Bond, 12.0, 0.05);
    // The bonnet on its pins, the hatch on its hinges.
    t.touch("hood_outer_c", "hood_inner_c", Weld, 8.0, 0.08);
    t.mid("hood_inner_c", "cowl", Hinge, &[p(0.52, b.hood_y(0.52, 0.84) - 0.02, 0.82)]);
    t.mid("hood_inner_c", "radiator_support", Latch, &[p(0.42, b.hood_y(0.42, 1.80) - 0.02, 1.80)]);
    t.touch("trunk_outer_c", "trunk_inner_c", Weld, 8.0, 0.08);
    let up = b.hatch(0.72, 0.985);
    t.mid("trunk_inner_c", "header_rear", Hinge, &[up]);
    let low = b.hatch(0.42, 0.08);
    t.mid("trunk_inner_c", "rear_panel_top", Latch, &[p(low.x, 0.735, -1.850)]);
    t.touch("glass_rear_c", "trunk_outer_c", Bond, 12.0, 0.05);
    t.touch("glass_windshield_c", "header_front", Bond, 60.0, 0.05);
    t.touch("glass_windshield_c", "cowl", Bond, 60.0, 0.05);
    t.touch("glass_windshield_c", "roof_rail_l", Bond, 40.0, 0.05);
}

fn bolted(t: &mut Tools, b: &Body) {
    // The nose and the tail.
    let nose = |x: f64, y: f64| b.nose(x, y);
    t.mid("bumper_cover_front_c", "radiator_support", Bolt, &[b.front(0.55, 0.97), b.front(0.22, 0.97)]);
    t.mid("bumper_cover_front_c", "bumper_beam_front", Bolt, &[nose(0.30, 0.56), nose(0.52, 0.56)]);
    t.at("bumper_cover_front_c", "arch_front_l", Bolt, &[b.nose(0.99, 0.36), b.nose(0.99, 0.60)]);
    let tail = |x: f64, y: f64| b.tail(x, y);
    t.at("bumper_cover_rear_c", "body_side_outer_l", Bolt, &[tail(0.98, 0.625), tail(0.93, 0.632)]);
    t.at("bumper_cover_rear_c", "rear_corner_l", Bolt, &[tail(0.75, 0.632)]);
    t.mid("bumper_cover_rear_c", "bumper_beam_rear", Bolt, &[tail(0.48, 0.50), tail(0.20, 0.50)]);
    t.mid("bumper_cover_rear_c", "rear_panel", Bolt, &[tail(0.30, 0.632)]);
    t.at("skirt_l", "sill_l", Bolt, &[-0.75, -0.40, 0.0, 0.40, 0.75].map(|z| b.on_side(0.34, z)));
    t.mid("splitter", "bumper_cover_front_c", Bolt, &[nose(0.25, 0.218), nose(0.65, 0.218)]);
    t.mid("splitter", "skid_plate", Bolt, &[p(0.30, 0.200, 1.66), p(0.10, 0.200, 1.66)]);
    t.mid("skid_plate", "lump_subframe_front", Bolt, &[p(0.33, 0.205, 1.0), p(0.33, 0.205, 1.3), p(0.345, 0.205, 1.62)]);
    t.at("headlamp_l", "radiator_support", Bolt, &[b.front(0.60, 0.64) - DVec3::Z * 0.07, b.front(0.60, 0.74) - DVec3::Z * 0.07]);
    t.at("headlamp_l", "bumper_cover_front_c", Bolt, &[b.front(0.90, 0.74) - DVec3::new(0.02, 0.0, 0.03), b.front(0.90, 0.61) - DVec3::new(0.02, 0.0, 0.03)]);
    t.at("tail_lamp_l", "rear_corner_l", Bolt, &[tail(0.66, 0.69), tail(0.88, 0.72), tail(0.78, 0.90)]);
    // The wing.
    let foot = b.hatch(0.70, 0.985);
    t.at("trunk_wing_c_post_l", "trunk_inner_c", Bolt, &[p(0.375 + 0.03, foot.y, foot.z), p(0.375 - 0.03, foot.y, foot.z)]);
    t.at("trunk_wing_c_post_l", "trunk_wing_c", Bolt, &[p(0.40, 1.443, -1.540), p(0.35, 1.443, -1.580)]);
    t.at("trunk_wing_c_end_l", "trunk_wing_c", Bolt, &[wing(false, 1.0, 0.1), wing(false, 1.0, 0.5), wing(false, 1.0, 0.9)]);
    t.at("trunk_wing_c_end_l", "trunk_wing_c_upper", Bolt, &[wing(true, 1.0, 0.2), wing(true, 1.0, 0.8)]);
    // What drives it and cools it.
    t.mid("radiator", "radiator_support", Bolt, &[p(0.34, 0.655, 1.768)]);
    t.mid("radiator", "lump_subframe_front", Bolt, &[p(0.34, 0.285, 1.735)]);
    t.mid("intercooler", "bumper_beam_front", Bolt, &[p(0.28, 0.490, 1.865)]);
    t.mid("intercooler", "lump_subframe_front", Bolt, &[p(0.30, 0.285, 1.780)]);
    t.at("lump_powertrain", "rail_front_l", Bolt, &[p(0.395, 0.56, 1.33)]);
    t.at("lump_powertrain", "lump_subframe_front_tail", Bolt, &[p(0.15, 0.270, 1.09), p(-0.05, 0.270, 1.09)]);
    t.mid("lump_fuel", "rear_floor_c", Bolt, &[p(0.31, 0.535, -1.64), p(0.31, 0.535, -1.48)]);
    t.mid("lump_diff", "lump_subframe_rear", Bolt, &[p(0.13, 0.270, -1.40)]);
    t.at("lump_diff", "lump_subframe_rear_nose", Bolt, &[p(0.05, 0.265, -1.12), p(-0.05, 0.265, -1.12)]);
    t.at("driveshaft", "lump_powertrain", Bolt, &[p(0.0, 0.330, 1.06), p(0.0, 0.360, 1.06)]);
    t.at("driveshaft", "lump_diff", Bolt, &[p(0.0, 0.330, -1.11), p(0.0, 0.360, -1.11)]);
    t.at("strut_brace", "strut_tower_l", Bolt, &[p(0.535, 0.762, 1.255), p(0.535, 0.762, 1.295)]);
    for (leg, frame) in [("a", "front"), ("b", "front"), ("c", "rear"), ("d", "rear")] {
        t.touch(&format!("subframe_leg_{leg}_l"), &format!("lump_subframe_{frame}"), Bolt, 35.0, 0.05);
    }
}

fn masses(t: &mut Tools) {
    // A seat with who sits in it, belted to the floor's two members and the hoop.
    t.carry(16.0 + CREW, &["floor_cross_member_1_l", "floor_cross_member_1_l", "floor_cross_member_2_l", "floor_cross_member_2_l", "b_pillar_l"]);
    // Arms, rods and shafts on their frames; the dash; tools and a jack; levers and their rods.
    t.carry(22.0, &["lump_subframe_front"]);
    t.carry(22.0, &["lump_subframe_rear"]);
    t.carry(14.0, &["cage_dash"]);
    t.carry(20.0, &["rear_floor_c"]);
    t.carry(16.0, &["tunnel_c"]);
}

/// What is on one side only, and what the car weighs besides: wiring, extinguishers, pipes, paint.
/// Asked for when both sides are there.
pub fn rest(a: &mut Assembly) {
    let gear: f64 = a.axles.iter().map(|x| 2.0 * (x.wheel_kg + x.hub_kg)).sum();
    let own = |p: &Piece| p.own_mass() + if p.role == Role::Block { 0.0 } else { p.mass };
    let all: f64 = a.pieces.iter().map(own).sum();
    let left = KG - gear - all;
    a.notes.push(format!("{all:.0} kg of parts, {gear:.0} kg of wheels and hubs, {left:.0} kg of wiring, pipes and paint"));
    let mut t = Tools(a);
    t.at("lump_battery", "rail_front_l", Bolt, &[p(0.41, 0.60, 1.60), p(0.41, 0.60, 1.70)]);
    t.at("lump_airbox", "rail_front_r", Bolt, &[p(-0.42, 0.605, 1.60), p(-0.42, 0.605, 1.70)]);
    t.carry(left.max(1.0), &["floor", "floor", "firewall", "tunnel_c", "sill_l", "sill_r"]);
}
