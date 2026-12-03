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

/// The mid-size twin's parts: every part of the catalog, each at its reference's extent.
fn twin_parts() -> Vec<Box<dyn PartDef>> {
    use super::front::{Cowl, FrontRail, UpperRail};
    use super::rear::{LockPillar, RearCrossMember, RearRail, RearWheelHouse};
    use super::tower::{StrutTower, WheelHouseInner};
    vec![
        Box::new(FrontRail::default()),
        Box::new(UpperRail::default()),
        Box::new(Cowl::default()),
        Box::new(WheelHouseInner::default()),
        Box::new(StrutTower::default()),
        Box::new(RearCrossMember::default()),
        Box::new(RearWheelHouse::default()),
        Box::new(LockPillar::default()),
        Box::new(RearRail::default()),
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
