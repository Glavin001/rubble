//! The vehicles written with the kit.

use super::PartDef;

/// A vehicle: the design its outer surface, closures and mechanical parts come from, that
/// design's parameters, and the kit parts that are its body.
pub struct Vehicle {
    pub name: &'static str,
    pub title: &'static str,
    /// a design of [`crate::designs::REGISTRY`]
    pub design: &'static str,
    /// the design's parameters (JSON; fields left out are the design's defaults)
    pub params: &'static str,
    pub parts: fn() -> Vec<Box<dyn PartDef>>,
}

/// The sedan's kit parts so far (the cowl, strut tower and wheel-house inner of the catalog
/// are not in it: measured on this design, lessons 30.13):
///  the front rails, upper rails and the rear structure (order matters where
/// a part stands on another: the cross member spans the design's rail line, the same the
/// kit's rail follows).
fn sedan_parts() -> Vec<Box<dyn PartDef>> {
    use super::front::{FrontRail, UpperRail};
    use super::rear::{LockPillar, RearCrossMember, RearRail, RearWheelHouse};
    vec![Box::new(FrontRail::default()), Box::new(UpperRail::default()), Box::new(RearCrossMember::default()), Box::new(RearWheelHouse::default()), Box::new(LockPillar::default()), Box::new(RearRail::default())]
}

/// The mid-size twin's parts: every part of the catalog, each at its reference's steel and
/// extent. A part the kit does not draw yet keeps the design's geometry at the reference's
/// gauge and grade ([`Resheet`]); `twin_parts.py` lists what still differs, worst first.
fn twin_parts() -> Vec<Box<dyn PartDef>> {
    use super::front::{cross::Firewall, cross::RadiatorSupport, root::RailRoot, upper::Shotgun, Cowl, FrontRail};
    use super::rear::{RearCrossMember, RearRail, RearWheelHouse};
    use super::rear_body::{CPillarLower, ParcelShelf, RearPanel, TrunkSide};
    use super::tower::{StrutTower, WheelHouseInner};
    use super::Resheet;
    use crate::structure::Grade::{Bh, Dp600, Hsla};
    let re = |slot, names, mm: f64, grade| -> Box<dyn PartDef> { Box::new(Resheet { slot, names, gauge: mm * 1e-3, grade }) };
    // front: the rail runs to the bumper beam and is level to 0.10 of the wheelbase behind the
    // axle, its root a part of its own; the upper rail is on the hinge pillars' line
    let rail = FrontRail { wide: 0.075, deep: 0.17, gauge: 1.95e-3, to_bumper: true, root_from: Some(0.10), ..FrontRail::default() };
    let upper = Shotgun { gauge: 1.15e-3, grade: Bh, ..Shotgun::default() };
    vec![
        // front
        Box::new(Firewall { gauge: 1.15e-3, grade: Bh }),
        Box::new(RadiatorSupport { rail, low: 0.215, gauge: 1.4e-3, ..RadiatorSupport::default() }),
        Box::new(rail),
        Box::new(RailRoot { rail, to: 0.45, gauge: 1.72e-3, ..RailRoot::default() }),
        Box::new(upper),
        Box::new(Cowl { open_front: true, upper: Some(upper), ..Cowl::default() }),
        Box::new(WheelHouseInner { rail_ends: rail.root_from, ..WheelHouseInner::default() }),
        Box::new(StrutTower { gauge: 1.55e-3, upper: Some(upper), ..StrutTower::default() }),
        // cabin
        Box::new(super::cabin::Sill::default()),
        Box::new(super::cabin_floor::FloorPan::default()),
        Box::new(super::cabin_floor::Tunnel::default()),
        re("floor_cross_member", &["seat_crossmember_*"], 1.5, Dp600),
        Box::new(super::cabin_floor::FloorLongitudinal::default()),
        Box::new(super::cabin_floor::HeelKick::default()),
        Box::new(super::cabin::HingePillar::default()),
        Box::new(super::greenhouse::APillar::default()),
        Box::new(super::greenhouse::BPillar::default()),
        Box::new(super::cabin_side::BodySideOuter::default()),
        Box::new(super::greenhouse::RoofRail::default()),
        re("header_front", &["windscreen_header"], 1.32, Dp600),
        re("header_rear", &["rear_header"], 0.63, Bh),
        re("roof_panel", &["roof_panel"], 1.0, Bh),
        re("c_pillar", &["c_pillar_*"], 0.75, Bh),
        // rear
        re("rear_floor", &["rear_floor"], 0.82, Bh),
        Box::new(TrunkSide { floor_gauge: 0.82e-3, ..TrunkSide::default() }),
        // (a folding seat back: the shelf with the opening's frame, no bulkhead)
        Box::new(ParcelShelf { gauge: 1.07e-3, ..ParcelShelf::default() }),
        Box::new(RearPanel { gauge: 0.67e-3, ..RearPanel::default() }),
        // (a light hat at the floor's step, its ends on the rails' outer faces)
        Box::new(RearCrossMember { station: 0.95, wide: 0.07, deep: 0.03, gauge: 1.3e-3, reach: 0.05, ..RearCrossMember::default() }),
        // (the door opening's ring below the belt is the wheel house's leg and the
        // C-pillar's lower part standing on its crown, not a lock pillar)
        Box::new(RearWheelHouse { gauge: 0.8e-3, sill_leg: true, ..RearWheelHouse::default() }),
        Box::new(CPillarLower::default()),
        Box::new(RearRail { gauge: 1.58e-3, grade: Dp600, tail_deep: 0.08, ..RearRail::default() }),
    ]
}

pub static VEHICLES: &[Vehicle] = &[
    // The sedan design with the kit's parts in the place of its own members, group by group.
    Vehicle { name: "sedan_kit", title: "Mid-size four-door sedan (kit body)", design: "sedan", params: "{}", parts: sedan_parts },
    // A twin: a reference mid-size front-drive sedan recreated in kit source, measured part by
    // part against that car's own model (`tools/vehicle-kit/twin_parts.py`). Its dimensions
    // are the published ones: wheelbase 2.775 m, 4.805 m long, 1.820 m wide, 1.470 m high,
    // track 1.575 m.
    Vehicle {
        name: "twin_midsize",
        title: "Mid-size sedan twin (kit body)",
        design: "sedan",
        params: r#"{"wheelbase": 2.775, "front_overhang": 0.955, "rear_overhang": 1.075, "width": 1.820, "height": 1.470, "track": 1.575}"#,
        parts: twin_parts,
    },
];

pub fn find(name: &str) -> Option<&'static Vehicle> {
    VEHICLES.iter().find(|v| v.name == name)
}
