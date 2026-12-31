//! FE import's back end: the **coarse car** ([`coarse`]), the format a converter of
//! finite-element car models writes (every node, mass, beam, yield, break and group it
//! decides, and nothing the emitter derives), its checks ([`validate`]), the springs and
//! dampers fitted to the 2 kHz step by the generator's fit ([`fit`]), the vehicle folder the
//! generated cars have ([`emit`]), and the gate: the folder reloaded and linted ([`gate`]).
//!
//! ```text
//! coarse.json --CoarseCar::from_json--> fit::fit --emit::files--> <name>/... --gate::gate--> lint
//! ```
//!
//! CLI: `cargo run --release -p engine-softbody-lab --example fe_emit -- COARSE.json --out DIR`.
//! Guide: `engine/docs/fe-import.md`, "The coarse car".

pub mod audit;
pub mod bind;
mod bind_draw;
pub mod budget;
pub mod bumper;
pub mod classify;
mod classify_gear;
mod classify_parts;
pub mod coarse;
pub mod connect;
pub mod cut;
pub mod cut_graph;
pub mod draft;
pub mod emit;
pub mod fit;
pub mod gate;
pub mod glass;
pub mod hardware;
pub mod joined_cells;
pub mod kit_car;
pub mod local_points;
pub mod lump_sag;
pub mod mass;
pub mod member_gaps;
pub mod members;
pub mod mount_check;
pub mod mount_share;
pub mod nodes;
mod optics;
mod panels;
pub mod place_dump;
pub mod reduce;
pub mod rule_gate;
pub mod report;
pub mod seed_cut;
pub mod seed_takes;
pub mod skin;
pub mod skin_checks;
pub mod skin_ends;
pub mod skin_hull;
pub mod skin_front;
pub mod skin_mesh;
pub mod skin_nodes;
pub mod skin_fit;
pub mod skin_snap;
pub mod skin_surface;
pub mod skin_voxels;
pub mod strength;
pub mod strength_wire;
pub mod strength_cabin;
pub mod strength_plan;
pub mod summary;
pub mod symmetry;
pub mod validate;
pub mod wheels;

pub use coarse::CoarseCar;

/// A coarse car converted: the car, its files (path relative to the output directory,
/// bytes), what the fit did, and the gate's verdict on the files.
pub struct Converted {
    pub car: CoarseCar,
    pub files: Vec<(String, Vec<u8>)>,
    pub fit: fit::FitReport,
    pub gate: gate::Gate,
    /// The visual mesh's binding, when one was given ([`convert_with`]).
    pub bind: Option<bind::BindReport>,
}

/// Everything from a coarse car's JSON to the gated files. Err: the coarse car is invalid,
/// or its files do not load.
pub fn convert(text: &str) -> Result<Converted, String> {
    convert_with(text, None)
}

/// [`convert`] with the visual mesh (`fe_visual.py`'s `.glb` as `glb::read` gives it, and its
/// `visual.json` meshes) bound to the car's nodes ([`bind`]) and written into the folder.
pub fn convert_with(text: &str, visual: Option<(&crate::glb::Glb, &[bind::MeshInfo])>) -> Result<Converted, String> {
    convert_drawn(text, visual, &bind::DrawOpts::default())
}

/// [`convert_with`] with the drawing's options from a car's hints ([`bind::DrawOpts`]).
pub fn convert_drawn(text: &str, visual: Option<(&crate::glb::Glb, &[bind::MeshInfo])>, draw: &bind::DrawOpts) -> Result<Converted, String> {
    convert_over_openings(text, visual, draw, None, super::gen2::export::ContactProfile::Default)
}

/// Optional fitted glazing supplies the physical frame landmarks even when
/// the displayed panes have different edges and tessellation.
fn convert_over_openings(
    text: &str,
    visual: Option<(&crate::glb::Glb, &[bind::MeshInfo])>,
    draw: &bind::DrawOpts,
    openings: Option<&crate::glb::Glb>,
    profile: super::gen2::export::ContactProfile,
) -> Result<Converted, String> {
    let mut car = CoarseCar::from_json(text)?;
    // each pane's ring beams carry its deform group before the fit (the JBeam writes them)
    let mut rings = visual.map(|(g, info)| glass::ring_panes(&mut car, openings.unwrap_or(g), info)).unwrap_or_default();
    if let (Some((g, info)), Some(_)) = (visual, openings) {
        glass::local_triggers(&mut car, &mut rings)?;
        optics::assign(&mut car, g, info)?;
    }
    let fitted = fit::fit(&car);
    // The kit's fitted panel landmarks and damage groups are already in the
    // rig. Reject a bad physical export before binding the full drawing.
    // Keep the final gate on the actual emitted files as well.
    if openings.is_some() {
        let check = gate::gate(&car, &emit::files_with_contact(&car, &fitted, None, profile))?;
        if check.hard > 0 {
            return Err(format!("{} failed before skin binding\n{}", car.name, check.failure_detail()));
        }
    }
    let bound = match visual {
        Some((g, info)) => Some(bind::bind(&car, &fitted.rig.car, &|p| fitted.rig.to_jbeam(p), g, info, &rings, draw)?),
        None => None,
    };
    let files = emit::files_with_contact(&car, &fitted, bound.as_ref(), profile);
    let gate = gate::gate(&car, &files)?;
    Ok(Converted {
        car,
        files,
        fit: fitted.report,
        gate,
        bind: bound.map(|b| b.report),
    })
}
