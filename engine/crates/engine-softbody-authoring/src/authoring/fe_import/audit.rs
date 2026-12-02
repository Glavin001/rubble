//! Conversion audits: the conversion faults found on the real models (rulebook 12.ak-12.am),
//! each as a detector over the classification and the reduced car, so a conversion that has one
//! says so before any crash is run, and a test can build the fault on a synthetic deck.
//!
//! - **A1, a cover off the car's face** ([`covers_off_the_face`]): a part classed as a bumper
//!   cover that ends more than `bumper::COVER_FACE` behind its end's outermost cover part (the
//!   2001 Taurus's composite radiator support, the 2020 Rogue's radiator housing).
//! - **A2, a beam group deeper than a beam** ([`deep_beam_groups`]): a bumper beam group whose
//!   median depth is past `bumper::BEAM_DEPTH_MOST` also holds a radiator support (the 2010
//!   Yaris, the 2007 Silverado); `bumper::front_seeds` gives it no front-wall seeds.
//! - **A3, a light node loaded with mounts** ([`loaded_light_nodes`]): a node under
//!   [`MOUNT_NODE_KG`] holding more than [`MOUNTS_MOST`] mounts of other parts (the Yaris's
//!   `b8l`: 0.29 kg, an engine mount, a battery mount and four bumper bolts).
//!
//! And the layer a crash's created energy belongs to ([`layer`]): the same car run under the
//! default contact and under velocity contact (`energy_probe --contact`), which has no position
//! step. Findings are reported, never judged: none is a rulebook band.

use super::bumper::{is_beam, is_cover, BEAM_DEPTH_MOST, WALL_STRIP};
use super::classify::Classification;
use super::coarse::{BeamRole, CoarseCar, PartClass};
use super::summary::Summary;

/// How far (m) behind its end's face a plastic part in a bumper's place may end and still be
/// a cover (a grille insert, a valance). Past it the part is not the car's face: the 2001
/// Taurus's composite `tie bar module` (the radiator support, 6.3 kg, its front 0.21 m behind
/// the fascia's) rode the front cover's group, 37 light skin nodes holding a structure, which
/// the wall crash threw (rulebook 12.am); its `trunk trim` 0.18 m inside the rear cover likewise.
pub const COVER_FACE: f64 = 0.10;

/// Keeps in `slots` (slot name, part, reason) only the bumper covers that reach their end's
/// face: the outermost z of every candidate of the slot, less [`COVER_FACE`]. `z`: a part's
/// least and greatest z. A part dropped here is classified by the rules that follow, as any
/// plastic part behind the skin is. OFF by default (`FE_COVER_FACE=1`): the Rogue then creates
/// up to 711 J in a step in S11 and its paint goes 102 mm into the wall (rulebook 12.am).
pub fn face_only(slots: &mut Vec<(String, usize, String)>, on: bool, z: impl Fn(usize) -> (f64, f64)) {
    if !on {
        return;
    }
    for slot in ["bumper_F", "bumper_R"] {
        let out = |p: usize| if slot.ends_with('F') { z(p).1 } else { -z(p).0 };
        let Some(face) = slots.iter().filter(|x| x.0 == slot).map(|x| out(x.1)).reduce(f64::max) else { continue };
        slots.retain(|x| x.0 != slot || face - out(x.1) <= COVER_FACE);
    }
}

/// Whether the cover-face rule is on (`FE_COVER_FACE=1`; off by default, rulebook 12.am).
pub fn cover_face_on() -> bool {
    std::env::var("FE_COVER_FACE").is_ok_and(|v| v == "1")
}

/// One audit finding: its code (A1, A2, A3) and what was found, in words.
#[derive(Clone, Debug, PartialEq)]
pub struct Finding {
    pub code: &'static str,
    pub what: String,
}

/// A node lighter than this (kg) is light for a mount (N5's least body node is 2.4 kg, a
/// bumper's 0.3; the nodes thrown in 12.ak-12.am weigh 0.20-0.94 kg).
pub const MOUNT_NODE_KG: f64 = 0.5;
/// The most mounts of other parts such a node may hold unreported.
pub const MOUNTS_MOST: usize = 2;

/// A1: the bumper cover parts that end more than `COVER_FACE` behind their group's face.
pub fn covers_off_the_face(s: &Summary, cls: &Classification) -> Vec<Finding> {
    let mut out = Vec::new();
    for gr in cls.groups.iter().filter(|g| is_cover(g.kind, &g.name)) {
        let front = gr.name.ends_with('F');
        let ends: Vec<(usize, f64)> = gr
            .parts
            .iter()
            .filter_map(|&p| {
                let fp = &s.model.parts[p];
                Some((p, if front { fp.box_hi_m?[2] } else { -fp.box_lo_m?[2] }))
            })
            .collect();
        let Some(face) = ends.iter().map(|x| x.1).reduce(f64::max) else { continue };
        for &(p, z) in ends.iter().filter(|x| face - x.1 > COVER_FACE) {
            let fp = &s.model.parts[p];
            out.push(Finding { code: "A1", what: format!("{}: `{}` ({:.1} kg) ends {:.2} m behind the cover's face: not the car's face (FE_COVER_FACE=1 classes it by its joins)", gr.name, fp.name, fp.total_kg(), face - z) });
        }
    }
    out
}

/// A group's depth along the car (m): the median, over its `WALL_STRIP` lateral bins (|x|
/// folded), of each bin's extent in z. None with no node.
pub fn group_depth(s: &Summary, parts: &[usize]) -> Option<f64> {
    let mut bins: std::collections::BTreeMap<i64, (f64, f64)> = Default::default();
    for i in parts.iter().flat_map(|&p| s.part_nodes(p)) {
        let p = s.pos(i);
        let e = bins.entry((p.x.abs() / WALL_STRIP).floor() as i64).or_insert((p.z, p.z));
        *e = (e.0.min(p.z), e.1.max(p.z));
    }
    let mut d: Vec<f64> = bins.values().map(|(lo, hi)| hi - lo).collect();
    d.sort_by(f64::total_cmp);
    d.get(d.len() / 2).copied()
}

/// A2: the bumper beam groups deeper than a beam.
pub fn deep_beam_groups(s: &Summary, cls: &Classification) -> Vec<Finding> {
    cls.groups
        .iter()
        .filter(|g| is_beam(&g.name))
        .filter_map(|g| group_depth(s, &g.parts).filter(|&d| d > BEAM_DEPTH_MOST).map(|d| (g, d)))
        .map(|(g, d)| Finding { code: "A2", what: format!("{}: median depth {d:.3} m, past a beam's {BEAM_DEPTH_MOST} m: the group holds more than the beam (a radiator support); no front-wall seeds", g.name) })
        .collect()
}

/// A3: the nodes under [`MOUNT_NODE_KG`] holding more than [`MOUNTS_MOST`] mount beams (a lump's
/// mounts, a bumper's bolts) to nodes of other parts, on the carrier's side (the body, a
/// frame, a subframe). Hinges and latches are not counted: a
/// door's hinge node holds its hinge's six beams by design.
pub fn loaded_light_nodes(car: &CoarseCar) -> Vec<Finding> {
    let part: std::collections::HashMap<&str, &str> = car.nodes.iter().map(|n| (n.name.as_str(), n.part.as_str())).collect();
    let mut held: std::collections::BTreeMap<&str, usize> = Default::default();
    for b in car.beams.iter().filter(|b| b.role == BeamRole::Mount) {
        if part.get(b.a.as_str()) != part.get(b.b.as_str()) {
            *held.entry(b.a.as_str()).or_default() += 1;
            *held.entry(b.b.as_str()).or_default() += 1;
        }
    }
    // the carrier's side: a lump's, a hub's or a bumper's own node is what is mounted
    let carrier = |part: &str| car.parts.iter().any(|p| p.name == part && matches!(p.class, PartClass::Body | PartClass::Other));
    car.nodes
        .iter()
        .filter(|n| carrier(&n.part))
        .filter_map(|n| held.get(n.name.as_str()).filter(|&&k| k > MOUNTS_MOST && n.mass < MOUNT_NODE_KG).map(|&k| (n, k)))
        .map(|(n, k)| Finding { code: "A3", what: format!("{} ({}): {:.2} kg holds {k} mounts of other parts", n.name, n.part, n.mass) })
        .collect()
}

/// Every audit on a classified, reduced car.
pub fn run(s: &Summary, cls: &Classification, car: &CoarseCar) -> Vec<Finding> {
    let mut out = covers_off_the_face(s, cls);
    out.extend(deep_beam_groups(s, cls));
    out.extend(loaded_light_nodes(car));
    out
}

/// Where a crash's created energy belongs.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Layer {
    /// No run creates energy under either contact.
    None,
    /// Created under the default contact, none under velocity contact: the contact position
    /// step (the solver), on a layout of the car that exposes it.
    ContactStep,
    /// Created under both alike: not the position step (the wheels' drive pass, a beam law, the
    /// conversion's own beams).
    NotContact,
    /// Created under velocity contact only, or more with it: velocity contact's own fault.
    VelocityContact,
}

/// The layer, from the synchronised energy created a step (J, one value a run, `energy_probe`'s
/// `sync_step_j`) under the default contact (`edge`) and under velocity contact (`vel`). A
/// run counts past `floor_j`.
pub fn layer(edge: &[f64], vel: &[f64], floor_j: f64) -> Layer {
    let most = |v: &[f64]| v.iter().copied().fold(0.0, f64::max);
    let (e, v) = (most(edge), most(vel));
    match (e > floor_j, v > floor_j) {
        (false, false) => Layer::None,
        (true, false) => Layer::ContactStep,
        (false, true) => Layer::VelocityContact,
        (true, true) if v > 2.0 * e => Layer::VelocityContact,
        (true, true) if v < 0.5 * e => Layer::ContactStep,
        (true, true) => Layer::NotContact,
    }
}
