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

fn none() -> Vec<Box<dyn PartDef>> {
    Vec::new()
}

pub static VEHICLES: &[Vehicle] = &[
    // The sedan design with the kit's parts as its body (empty until the catalog's first
    // group: then it is the design's own body, byte for byte).
    Vehicle { name: "sedan_kit", title: "Mid-size four-door sedan (kit body)", design: "sedan", params: "{}", parts: none },
];

pub fn find(name: &str) -> Option<&'static Vehicle> {
    VEHICLES.iter().find(|v| v.name == name)
}
