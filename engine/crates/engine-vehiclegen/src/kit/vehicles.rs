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

pub static VEHICLES: &[Vehicle] = &[
    // The sedan design with the kit's parts in the place of its own members, group by group.
    Vehicle { name: "sedan_kit", title: "Mid-size four-door sedan (kit body)", design: "sedan", params: "{}", parts: sedan_parts },
];

pub fn find(name: &str) -> Option<&'static Vehicle> {
    VEHICLES.iter().find(|v| v.name == name)
}
