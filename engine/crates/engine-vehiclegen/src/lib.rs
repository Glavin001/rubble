//! Procedural part-based vehicle models to the vehicle art spec
//! (`docs/vehicle-art-spec.md`): the Rust generator behind the CLI
//! (`vehiclegen`) and the browser configurator (`engine-vehiclegen-wasm`).
//!
//! A port of the Python generator in `engine/tools/vehicle-gen` (which keeps
//! the photo-matching and offline-render tools): one parametric skin surface
//! ([`tube`]), a block-structured panel mesher ([`layout`], [`carbody`]),
//! panel finishing ([`panels`]), a parts library ([`parts`]), assembly
//! ([`assemble`]), UV packing ([`uvpack`]) and glTF export ([`export`]).

pub mod curves;
pub mod fx;
pub mod mesh;
pub mod tube;
pub mod layout;
pub mod carbody;
pub mod panels;
pub mod solid;
pub mod structure;
pub mod mechanical;
pub mod heavy;
pub mod parts;
pub mod frame;
pub mod uvpack;
pub mod assemble;
pub mod export;
pub mod designs;
pub mod physics;
pub mod front_rules;
pub mod crush_law;
pub mod crash;
pub mod thin_wall;
pub mod kit;

pub use assemble::{build, build_with_body, AxleWheel, BuildOpts, Built, Design, Pose, RigSpec};

/// Build a design by name from JSON parameters (missing fields take the
/// design's defaults). The names come from [`designs::REGISTRY`].
pub fn design_from_json(name: &str, params: &str) -> Result<Box<dyn Design>, String> {
    let params = if params.trim().is_empty() { "{}" } else { params };
    (designs::find(name)?.build)(params).map_err(|e| format!("{name} {e}"))
}

/// A design's default parameters as JSON.
pub fn default_params_json(name: &str) -> Result<String, String> {
    Ok((designs::find(name)?.defaults)())
}

/// Every registered design's name.
pub fn design_names() -> Vec<&'static str> {
    designs::names()
}

/// A vehicle the project supports: what every page and tool lists ([`vehicles`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Vehicle {
    pub name: &'static str,
    pub title: &'static str,
    /// Built by the vehicle kit from its committed design (`kit::wholes::SHIPPED`, through
    /// `fe_import::kit_car`), not by a generated design's code.
    pub kit: bool,
}

/// Every vehicle the project supports, the one list the pages and tools read: the generated
/// designs in registry order, then the vehicle kit's shipped designs. The web build writes it as
/// `__mods/designs.json` (`vehicle_gen_rig --list-json`), which the vehicle lab, the crash lab
/// and the reference studio list their cars from; a vehicle added to either registry appears in
/// all of them. (Not for the wasm crates: naming a kit design's title reaches its build.)
pub fn vehicles() -> Vec<Vehicle> {
    let generated = designs::REGISTRY.iter().map(|e| Vehicle { name: e.name, title: e.title, kit: false });
    let kit = kit::wholes::SHIPPED.iter().filter_map(|n| kit::wholes::whole(n)).map(|w| Vehicle { name: w.name, title: w.title, kit: true });
    generated.chain(kit).collect()
}

/// Every registered design's (name, one-line title), in registry order.
pub fn design_titles() -> Vec<(&'static str, &'static str)> {
    designs::REGISTRY.iter().map(|e| (e.name, e.title)).collect()
}

/// The configurator's controls for a design (numbers with their validated ranges, choices,
/// switches, colours) as JSON; see [`designs::schema_json`].
pub fn param_schema_json(name: &str) -> Result<String, String> {
    designs::schema_json(name)
}

/// Check a design's parameters (the `validate()` of its parameter struct) without building it.
pub fn validate_params(name: &str, params: &str) -> Result<(), String> {
    design_from_json(name, params).map(|_| ())
}
