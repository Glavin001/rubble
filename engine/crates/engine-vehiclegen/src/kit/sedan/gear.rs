//! What is bolted into the sedan: engine, tank, cooler, the masses that ride along; and how all of it is
//! fastened together.

use super::shape::{Body, DOOR};
use crate::kit::asm::{Assembly, Axle, Piece, Role};
use crate::kit::written::panel::ALU;
use crate::kit::written::patch::Patch;
use crate::kit::written::tools::{block, Tools};
use crate::kit::JoinKind::{Bolt, Bond, Hinge, Latch, Weld};
use crate::kit::{prim, Material};
use glam::DVec3;

/// How heavy it is, ready to drive and empty (kg).
pub const KG: f64 = 1450.0;

fn p(x: f64, y: f64, z: f64) -> DVec3 {
    DVec3::new(x, y, z)
}

pub fn add(a: &mut Assembly, b: &Body) {
    let tray = Patch::new(&[-0.50, 0.0, 0.50], &[0.0, 1.0], |x, v| p(x, 0.192, 2.190 - 0.10 * (x / 0.5).powi(2) - 0.60 * v));
    a.add(Piece { mass: 0.3, ..Piece::sheet("undertray", Role::Bolted, Material::Plastic, 2.5e-3, tray.cut(0.05)) });
    let core = Patch::new(&[-0.345, 0.0, 0.345], &[0.0, 1.0], |x, v| p(x, 0.300 + 0.390 * v, 1.985));
    a.add(Piece { mass: 11.0, ..Piece::sheet("radiator", Role::Bolted, ALU, 1.5e-3, core.cut(0.05)) });
    block(a, "lump_powertrain", [-0.34, 0.285, 1.300], [0.33, 0.750, 1.700], 230.0);
    // The battery stands on a tray of the rail: its case is a part of the bay, not a block of its own.
    let case = prim::cuboid([0.335, 0.590, 1.715].into(), [0.510, 0.780, 1.940].into());
    a.add(Piece { mass: 12.0, ..Piece::sheet("lump_battery", Role::Bolted, Material::Plastic, 4.0e-3, case) });
    block(a, "lump_airbox", [-0.515, 0.600, 1.715], [-0.345, 0.790, 1.930], 2.8);
    // Under the rear seat, ahead of the axle, clear of the bulkhead and of the frame behind it, and low enough
    // that the coarse floor, which runs from rail to rail, passes over it: 24 l.
    block(a, "lump_fuel", [-0.36, 0.230, -1.115], [0.36, 0.400, -0.920], 30.0);
    a.axles = [super::shape::FRONT, super::shape::REAR].map(|z| Axle { z, track: 1.58, wheel_y: 0.332, tyre_r: 0.332, tyre_w: 0.215, wheel_kg: 20.0, hub_kg: 19.0 }).into();
    let mut t = Tools(a);
    body(&mut t);
    skin(&mut t, b);
    bolted(&mut t, b);
    masses(&mut t);
}

fn body(t: &mut Tools) {
    let welds: &[(&str, &str, f64)] = &[
        // Ahead.
        ("crash_can_l", "rail_front_l", 20.0),
        ("crash_can_l", "bumper_beam_front", 30.0),
        ("subframe_leg_a_l", "rail_drop_l", 25.0),
        ("subframe_leg_b_l", "rail_front_l", 20.0),
        ("upper_rail_l", "radiator_support", 50.0),
        ("upper_rail_l", "hinge_pillar_l", 60.0),
        ("apron_l", "rail_front_l", 20.0),
        ("apron_l", "rail_drop_l", 20.0),
        ("apron_l", "upper_rail_l", 20.0),
        ("apron_l", "firewall", 50.0),
        ("strut_tower_l", "apron_l", 40.0),
        ("strut_tower_l", "upper_rail_l", 30.0),
        ("strut_tower_l", "rail_drop_l", 60.0),
        ("arch_front_l", "apron_l", 65.0),
        ("arch_front_l", "sill_l", 45.0),
        ("rail_drop_l", "rail_front_l", 25.0),
        ("rail_drop_l", "firewall", 20.0),
        ("rail_root_l", "rail_drop_l", 35.0),
        ("toe_cross_member", "rail_drop_l", 50.0),
        ("toe_cross_member", "firewall", 25.0),
        ("toe_cross_member", "hinge_pillar_l", 45.0),
        // The floor.
        ("rail_root_l", "floor", 15.0),
        ("torque_box_l", "rail_root_l", 15.0),
        ("torque_box_l", "sill_l", 15.0),
        ("torque_box_l", "firewall", 25.0),
        ("torque_box_l", "hinge_pillar_l", 40.0),
        ("sill_l", "floor", 15.0),
        ("sill_l", "firewall", 30.0),
        ("sill_l", "bulkhead", 15.0),
        ("floor_longeron_l", "rail_root_l", 35.0),
        ("floor_longeron_l", "floor", 15.0),
        ("floor_longeron_l", "rail_kick_l", 60.0),
        ("rail_kick_l", "floor", 15.0),
        ("floor_cross_member_1_l", "sill_l", 15.0),
        ("floor_cross_member_2_l", "sill_l", 15.0),
        ("floor_cross_member_3_l", "sill_l", 15.0),
        ("floor_cross_member_1_l", "floor", 12.0),
        ("floor_cross_member_2_l", "floor", 12.0),
        ("floor_cross_member_3_l", "floor", 12.0),
        ("floor_cross_member_1_l", "tunnel_rail_l", 20.0),
        ("floor_cross_member_2_l", "tunnel_rail_l", 20.0),
        ("floor_cross_member_3_l", "tunnel_rail_l", 20.0),
        ("tunnel_brace_1", "tunnel_rail_l", 20.0),
        ("tunnel_brace_2", "tunnel_rail_l", 20.0),
        ("tunnel_brace_3", "tunnel_rail_l", 20.0),
        ("tunnel_rail_l", "floor", 12.0),
        ("tunnel_rail_l", "firewall", 20.0),
        ("tunnel_rail_l", "bulkhead", 15.0),
        ("tunnel_c", "floor", 15.0),
        ("floor", "firewall", 12.0),
        ("floor", "bulkhead", 12.0),
        ("heel_kick_c", "sill_l", 30.0),
        ("heel_kick_c", "bulkhead", 15.0),
        ("heel_kick_c", "rear_floor_c", 25.0),
        ("bulkhead", "rear_floor_c", 12.0),
        ("rail_kick_l", "bulkhead", 15.0),
        // Behind.
        ("rail_kick_l", "rail_rear_l", 25.0), ("rail_kick_l", "rear_floor_c", 15.0), ("rail_rear_l", "rear_floor_c", 15.0),
        ("rail_rear_l", "rear_panel", 15.0),
        ("rail_rear_l", "bumper_beam_rear", 30.0),
        ("seat_cross_member", "rail_kick_l", 20.0),
        ("seat_cross_member", "rear_floor_c", 15.0),
        ("boot_cross_member", "rail_rear_l", 20.0),
        ("boot_cross_member", "rear_floor_c", 15.0),
        ("subframe_leg_c_l", "rail_kick_l", 25.0),
        ("subframe_leg_d_l", "rail_kick_l", 25.0),
        ("rear_floor_c", "rear_panel", 12.0),
        ("rear_panel_top", "rear_panel", 15.0),
        ("rear_corner_l", "rear_panel", 15.0),
        ("rear_corner_l", "body_side_outer_l", 20.0),
        ("gutter_l", "body_side_outer_l", 45.0),
        ("gutter_l", "shelf_rear", 30.0),
        ("gutter_l", "rear_corner_l", 30.0),
        ("rear_strut_l", "rail_kick_l", 60.0),
        ("rear_strut_l", "rear_floor_c", 20.0),
        ("arch_rear_l", "rear_floor_c", 15.0),
        ("arch_rear_l", "rear_strut_l", 30.0),
        ("arch_rear_l", "body_side_outer_l", 35.0),
        ("arch_rear_l", "sill_l", 45.0),
        ("arch_rear_l", "c_post_l", 45.0),
        ("parcel_shelf", "shelf_front", 15.0),
        ("parcel_shelf", "shelf_rear", 50.0),
        ("shelf_front", "c_post_l", 110.0),
        ("shelf_front", "rear_strut_l", 110.0),
        ("shelf_rear", "roof_rail_l", 45.0),
        ("seat_brace_l", "shelf_front", 20.0),
        ("seat_brace_l", "rear_floor_c", 20.0),
        // The cabin.
        ("hinge_pillar_l", "sill_l", 15.0),
        ("hinge_pillar_l", "firewall", 35.0),
        ("hinge_pillar_l", "roof_rail_l", 35.0),
        ("upper_rail_l", "firewall", 30.0),
        ("cowl", "hinge_pillar_l", 30.0),
        ("cowl", "firewall", 45.0),
        ("dash_beam", "hinge_pillar_l", 60.0),
        ("b_pillar_l", "sill_l", 20.0),
        ("b_pillar_l", "roof_rail_l", 25.0),
        ("c_post_l", "sill_l", 25.0),
        ("c_post_l", "roof_rail_l", 35.0),
        ("c_post_l", "body_side_outer_l", 60.0),
        ("header_front", "roof_rail_l", 30.0),
        ("header_rear", "roof_rail_l", 30.0),
        ("roof_bow_1", "roof_rail_l", 30.0),
        ("roof_bow_2", "roof_rail_l", 30.0),
        ("header_front", "roof_panel_c", 15.0),
        ("header_rear", "roof_panel_c", 15.0),
        ("roof_bow_1", "roof_panel_c", 15.0),
        ("roof_bow_2", "roof_panel_c", 15.0),
        ("roof_rail_l", "roof_panel_c", 25.0),
        ("body_side_outer_l", "roof_rail_l", 35.0),
        ("lump_subframe_front_tail", "lump_subframe_front", 15.0),
        ("lump_subframe_rear_nose", "lump_subframe_rear", 15.0),
    ];
    for (x, y, reach) in welds {
        t.weld(x, y, *reach);
    }
}

fn skin(t: &mut Tools, b: &Body) {
    t.at("fender_l", "upper_rail_l", Bolt, &[b.fender(0.3, 0.98), b.fender(1.25, 0.98), b.fender(1.75, 0.98)]);
    t.at("fender_l", "hinge_pillar_l", Bolt, &[b.fender(0.10, 0.62), b.fender(0.10, 0.30)]);
    t.at("fender_l", "sill_l", Bolt, &[b.fender(0.45, 0.02)]);
    t.at("fender_l", "arch_front_l", Bolt, &[b.fender(1.2, 0.01), b.fender(1.5, 0.01), b.fender(1.8, 0.01)]);
    t.at("fender_l", "bumper_cover_front_c", Bond, &[b.nose(0.995, 0.60), b.nose(0.995, 0.68)]);
    // The doors, each hung on two hinges and one latch.
    let side = |y: f64, z: f64| b.on_side(y, z) - DVec3::X * 0.050;
    t.at("door_front_inner_l", "hinge_pillar_l", Hinge, &[side(0.82, DOOR[0]), side(0.46, DOOR[0])]);
    t.at("door_front_inner_l", "b_pillar_l", Latch, &[side(0.70, DOOR[1])]);
    t.at("door_rear_inner_l", "b_pillar_l", Hinge, &[side(0.82, DOOR[1]), side(0.46, DOOR[1])]);
    t.at("door_rear_inner_l", "c_post_l", Latch, &[side(0.74, b.last_door(0.74))]);
    for end in ["front", "rear"] {
        let of = |part: &str| format!("door_{end}_{part}_l");
        let (outer, inner, frame, glass) = (of("outer"), of("inner"), of("frame"), format!("glass_door_{end}_l"));
        t.touch(&outer, &inner, Weld, 6.0, 0.06);
        t.touch(&of("beam"), &inner, Weld, 45.0, 0.10);
        t.touch(&frame, &outer, Weld, 45.0, 0.05);
        t.touch(&frame, &inner, Weld, 60.0, 0.05);
        t.touch(&glass, &frame, Bond, 40.0, 0.06);
        t.touch(&glass, &inner, Bond, 45.0, 0.10);
    }
    // The bonnet and the boot's lid, each on two hinges and a latch in its middle.
    t.touch("hood_outer_c", "hood_inner_c", Weld, 8.0, 0.08);
    t.mid("hood_inner_c", "cowl", Hinge, &[p(0.60, b.hood_y(0.60, 1.05) - 0.02, 1.05)]);
    t.mid("hood_inner_c", "radiator_support", Latch, &[p(0.04, b.hood_y(0.04, 2.04) - 0.03, 2.04)]);
    t.touch("trunk_outer_c", "trunk_inner_c", Weld, 8.0, 0.08);
    t.mid("trunk_inner_c", "shelf_rear", Hinge, &[b.lid(0.78, 0.03) - DVec3::Y * 0.022]);
    t.mid("trunk_inner_c", "rear_panel_top", Latch, &[p(0.04, 0.690, -2.340)]);
    t.touch("glass_windshield_c", "header_front", Bond, 60.0, 0.05);
    t.touch("glass_windshield_c", "cowl", Bond, 60.0, 0.05);
    t.touch("glass_windshield_c", "roof_rail_l", Bond, 45.0, 0.05);
    t.touch("glass_rear_c", "header_rear", Bond, 60.0, 0.05);
    t.touch("glass_rear_c", "shelf_rear", Bond, 60.0, 0.05);
    t.touch("glass_rear_c", "roof_rail_l", Bond, 50.0, 0.05);
}

fn bolted(t: &mut Tools, b: &Body) {
    // The nose and the tail.
    let (nose, tail) = (|x: f64, y: f64| b.nose(x, y), |x: f64, y: f64| b.rear(x, y));
    t.mid("bumper_cover_front_c", "radiator_support", Bolt, &[b.front(0.50, 0.97), b.front(0.20, 0.97)]);
    t.mid("bumper_cover_front_c", "bumper_beam_front", Bolt, &[nose(0.22, 0.53), nose(0.44, 0.53)]);
    t.at("bumper_cover_front_c", "arch_front_l", Bolt, &[nose(0.99, 0.30), nose(0.99, 0.48)]);
    t.at("bumper_cover_rear_c", "body_side_outer_l", Bolt, &[tail(0.95, 0.645), tail(0.80, 0.645), tail(0.66, 0.645)]);
    t.at("bumper_cover_rear_c", "arch_rear_l", Bolt, &[tail(0.985, 0.34), tail(0.985, 0.50)]);
    t.mid("bumper_cover_rear_c", "bumper_beam_rear", Bolt, &[tail(0.36, 0.48), tail(0.14, 0.48)]);
    t.mid("bumper_cover_rear_c", "rear_panel", Bolt, &[tail(0.24, 0.645)]);
    t.at("skirt_l", "sill_l", Bolt, &[-0.86, -0.50, -0.05, 0.45, 0.90].map(|z| b.on_side(0.320, z)));
    t.mid("undertray", "bumper_cover_front_c", Bolt, &[nose(0.14, 0.205), nose(0.36, 0.205)]);
    t.mid("undertray", "lump_subframe_front", Bolt, &[p(0.365, 0.203, 1.62)]);
    t.at("headlamp_l", "radiator_support", Bolt, &[b.front(0.46, 0.67) - DVec3::Z * 0.07, b.front(0.46, 0.77) - DVec3::Z * 0.07]);
    t.at("headlamp_l", "upper_rail_l", Bolt, &[b.front(0.89, 0.77) - DVec3::new(0.03, 0.0, 0.05)]);
    t.at("headlamp_l", "bumper_cover_front_c", Bolt, &[b.front(0.87, 0.67) - DVec3::new(0.02, 0.0, 0.03)]);
    t.at("tail_lamp_l", "rear_corner_l", Bolt, &[b.quarter(2.30, 0.12), b.quarter(2.90, 0.16), b.quarter(2.60, 0.36)]);
    // What drives it and cools it.
    t.mid("radiator", "radiator_support", Bolt, &[p(0.31, 0.710, 2.000)]);
    t.mid("radiator", "lump_subframe_front", Bolt, &[p(0.33, 0.280, 1.910)]);
    t.at("lump_powertrain", "rail_drop_l", Bolt, &[p(0.400, 0.540, 1.420), p(0.400, 0.540, 1.495)]);
    // Its torque rod holds on the bar across the firewall, not on the frame below: a frame that is bolted to
    // the engine is one lump with it, which cannot fold.
    t.at("lump_powertrain", "toe_cross_member", Bolt, &[p(0.0, 0.480, 1.100)]);
    t.mid("lump_fuel", "rear_floor_c", Bolt, &[p(0.33, 0.447, -1.08), p(0.33, 0.447, -0.95)]);
    for (leg, frame) in [("a", "front"), ("b", "front"), ("c", "rear"), ("d", "rear")] {
        t.touch(&format!("subframe_leg_{leg}_l"), &format!("lump_subframe_{frame}"), Bolt, 40.0, 0.05);
    }
}

fn masses(t: &mut Tools) {
    // The front seats on the floor's members, the bench, its back and the spare wheel on the floor behind.
    t.carry(21.0, &["floor_cross_member_1_l", "floor_cross_member_2_l"]);
    t.carry(30.0, &["rear_floor_c", "seat_cross_member"]);
    t.carry(22.0, &["rear_floor_c", "boot_cross_member"]);
    // Arms, rods, shafts and the steering on their frames.
    t.carry(44.0, &["lump_subframe_front"]);
    t.carry(26.0, &["lump_subframe_rear"]);
    // Dash, heater and column; the exhaust and its shields, the lever and the console.
    t.carry(42.0, &["dash_beam"]);
    t.carry(28.0, &["tunnel_c"]);
}

/// What is on one side only, and what the car weighs besides: wiring, carpets, fluids, paint. Asked for when
/// both sides are there.
pub fn rest(a: &mut Assembly) {
    let gear: f64 = a.axles.iter().map(|x| 2.0 * (x.wheel_kg + x.hub_kg)).sum();
    let own = |p: &Piece| p.own_mass() + if p.role == Role::Block { 0.0 } else { p.mass };
    let all: f64 = a.pieces.iter().map(own).sum();
    let left = KG - gear - all;
    a.notes.push(format!("{all:.0} kg of parts, {gear:.0} kg of wheels and hubs, {left:.0} kg of wiring, carpets, fluids and paint"));
    let mut t = Tools(a);
    t.at("lump_battery", "rail_front_l", Bolt, &[p(0.475, 0.575, 1.75), p(0.475, 0.575, 1.90)]);
    t.at("lump_airbox", "rail_front_r", Bolt, &[p(-0.475, 0.580, 1.75), p(-0.475, 0.580, 1.90)]);
    t.carry(left.max(1.0), &["floor", "floor", "floor", "firewall", "rear_floor_c", "sill_l", "sill_r"]);
}
