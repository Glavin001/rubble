//! The coarse car: everything a converter decides about a node–beam car, and nothing the
//! emitter derives (springs, damping, file layout). JSON (`"format": 1`), SI units, Rubble's
//! axes: +X left, +Y up, +Z forward, the ground at y = 0, the front axle at z = 0.
//!
//! What the emitter derives, and so a coarse car never says: each beam's spring (from the
//! node budget and the explicit step's bound, [`super::fit`], unless the beam asks for less),
//! every damper (the generator's ratio, `gen2::build::ZETA`), the JBeam parts, slots, node
//! groups and `.pc` ([`super::emit`]). Guide: `engine/docs/fe-import.md`, "The coarse car".

use engine_vehiclegen::crash::Zone;
use serde::{Deserialize, Serialize};

/// The only format this emitter reads.
pub const FORMAT: u32 = 1;

/// A converted car, as a converter writes it.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct CoarseCar {
    /// Always [`FORMAT`].
    pub format: u32,
    /// The vehicle's folder and JBeam name: lowercase letters, digits and `_`, starting
    /// with a letter (it prefixes every JBeam part: `<name>_<part>`).
    pub name: String,
    /// Where the car came from (the model, the converter and its version): written into
    /// the JBeam `information` as data, never read back.
    #[serde(default)]
    pub source: String,
    pub parts: Vec<CoarsePart>,
    pub nodes: Vec<CoarseNode>,
    pub beams: Vec<CoarseBeam>,
    /// The collision skin.
    pub triangles: Vec<CoarseTri>,
    pub wheels: Vec<CoarseWheel>,
    /// The JBeam reference nodes.
    pub refs: Refs,
    /// Named node pairs the crash reference measures (`crash.json`).
    #[serde(default)]
    pub gauges: Vec<CoarseGauge>,
    pub expect: Expect,
    /// The collision triangles' aerodynamics, JBeam `dragCoef` and `liftCoef` of every
    /// outer triangle; absent: the JBeam defaults (`dragCoef` 100, `liftCoef` = `dragCoef`).
    #[serde(default)]
    pub tri_aero: Option<[f64; 2]>,
    /// The nodes' JBeam `frictionCoef`; absent: the generator's 0.7.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub friction: Option<f64>,
    /// The render model, carried for the paint binding (another stage's): not read here.
    #[serde(default)]
    pub visual: Option<Visual>,
}

/// What a part is.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PartClass {
    /// The body-in-white (the structure the rest hangs on).
    Body,
    /// A door, the bonnet, the boot lid or a tailgate: on hinges and latches.
    Closure,
    /// A heavy carried mass (engine, transmission, battery): on mounts.
    Lump,
    /// A bumper beam or cover.
    Bumper,
    /// A wheel's hub: the nodes a raycast wheel mounts on.
    Wheel,
    /// The points round a raycast wheel's tread that walls and other cars meet. They do not turn
    /// with it, so they drag on nothing.
    Tyre,
    Other,
}

/// A part: one JBeam part (`<car>_<name>`) and its node group.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct CoarsePart {
    /// Lowercase letters, digits and `_`, or one of the generator's part names
    /// (`body`, `engine`, `door_FL` ... `bumper_R`, written into that standard part).
    pub name: String,
    pub class: PartClass,
    /// Its nodes' crash zone (`crash.json`), unless a node says its own.
    pub zone: Zone,
    /// Its nodes' self-collision group: parts in one group do not collide with each other.
    /// Absent: the part's own name.
    #[serde(default)]
    pub self_group: Option<String>,
}

/// A node.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct CoarseNode {
    /// Unique; letters, digits and `_` (no `gen2`).
    pub name: String,
    /// Its part's name.
    pub part: String,
    /// Position (m), Rubble's axes.
    pub pos: [f64; 3],
    /// Mass (kg), the real mass it stands for: positive.
    pub mass: f64,
    /// It collides (with the ground, other vehicles and the car's other self-collision
    /// groups). False: it only carries mass and beams.
    pub contact: bool,
    /// Its crash zone when it differs from its part's.
    #[serde(default)]
    pub zone: Option<Zone>,
}

/// How a beam acts.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case", deny_unknown_fields)]
pub enum BeamKind {
    /// Pulls and pushes.
    Normal,
    /// Pushes only (a stop, a seat on a rest); lets go past 101 lengths.
    Support,
    /// A rubber mount: its spring within `travel` (a share of its length either way), then
    /// a limit spring `limit_k` (N/m; absent: the larger of `gen2::body2::MOUNT_LIMIT_K` and
    /// the beam's fitted spring, so the bound is never a drop in force).
    Bounded {
        travel: f64,
        #[serde(default)]
        limit_k: Option<f64>,
    },
}

/// What a beam is for (a tag: reports, and the JBeam rows' order).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum BeamRole {
    /// A member of the load-carrying structure.
    Structure,
    /// A diagonal that holds a member's or a face's shape.
    Brace,
    /// A sheet's edge or diagonal.
    Panel,
    /// A lump's or a hub's attachment.
    Mount,
    Hinge,
    Latch,
    /// A gapped or push-only stop.
    Stop,
}

/// A beam between two nodes.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct CoarseBeam {
    /// Node names.
    pub a: String,
    pub b: String,
    /// The part whose JBeam part lists it.
    pub part: String,
    pub kind: BeamKind,
    pub role: BeamRole,
    /// Yield force (N): the force at which it starts to deform for good (a member's mean
    /// crush force). Absent: it never yields (a lump's own beams).
    #[serde(default)]
    pub yield_n: Option<f64>,
    /// Independent tensile yield for a plain link (N). If absent both
    /// directions continue to use yield_n.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tension_yield_n: Option<f64>,
    /// Break force (N). Absent: it never breaks on its own (it may break with its group).
    #[serde(default)]
    pub break_n: Option<f64>,
    /// The spring asked for (N/m): the fit gives it this or what the step allows, whichever
    /// is lower. Absent: as stiff as the step allows.
    #[serde(default)]
    pub k: Option<f64>,
    /// JBeam `deformLimit`: its plastic shortening as a share of its length, at most
    /// (0 to 1; `jbeam-semantics-spec.md` "Deform limits").
    #[serde(default)]
    pub deform_limit: Option<f64>,
    /// JBeam `deformLimitExpansion` (absent: `deform_limit`).
    #[serde(default)]
    pub deform_limit_expansion: Option<f64>,
    /// Tension-only fracture at a plastic extension limit. Independent of force failure.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub break_at_expansion: bool,
    /// Optional local sheet failure sites, independent of mount break groups.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub sheet_sites: Option<SheetSites>,
    /// JBeam `breakGroup`: when one beam of the group breaks, all of them do (a hinge, a
    /// latch, a mount).
    #[serde(default)]
    pub break_group: Option<String>,
    /// JBeam `deformGroup` and its `deformationTriggerRatio` (a pane or lamp that breaks
    /// when this beam deforms that much).
    #[serde(default)]
    pub deform_group: Option<DeformGroup>,
    /// JBeam `beamPrecompression`: the rest length's share of the built length. A gapped
    /// stop's is 1 - gap / L: it pushes only once it has closed the gap (rulebook P8).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub precompression: Option<f64>,
}

/// A surface edge initiates a failure. An embedded tie follows the
/// independent sites, but cannot break any of them when it fails on its own.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SheetSites {
    Edge(String),
    Follows(Vec<String>),
}

/// A deform group trigger.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct DeformGroup {
    pub name: String,
    pub trigger_ratio: f64,
}

/// A collision triangle, wound so its normal (a→b × a→c) faces out of the part.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct CoarseTri {
    pub nodes: [String; 3],
    pub part: String,
    /// Inside the car (a floor pan, a lump's solid): it collides and has no air on it.
    #[serde(default)]
    pub inner: bool,
    /// JBeam `breakGroup`: the triangle goes with that group (a triangle bridging a seam).
    #[serde(default)]
    pub break_group: Option<String>,
}

/// A raycast wheel (the generated cars' wheels).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct CoarseWheel {
    /// Unique: `FL`, `FR`, `RL`, `RR` for a car. A name starting with `R` has the parking
    /// brake (the exporter's rule).
    pub name: String,
    /// The wheel's centre (m): the midpoint of its hub nodes (within 1 cm).
    pub center: [f64; 3],
    pub radius: f64,
    pub width: f64,
    /// The rim and tyre (kg), carried by the raycast wheel on its two hub nodes (half each),
    /// not on any node of the coarse car.
    pub mass: f64,
    /// Its axle: the inner and the outer hub node.
    pub hub: [String; 2],
    /// The node the steering acts through (absent: the inner hub node).
    #[serde(default)]
    pub arm: Option<String>,
    pub driven: bool,
    /// Steered: the front axle's wheels, the only steering the files can say (no steering
    /// hydro is written).
    pub steered: bool,
}

/// The JBeam reference nodes: the car's origin node, one behind it, one to its left, one
/// above it.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Refs {
    #[serde(rename = "ref")]
    pub origin: String,
    pub back: String,
    pub left: String,
    pub up: String,
}

/// A tape measure between two nodes (the crash reference's names: `wheelbase_left`,
/// `wheelbase_right`, `door_left`, `door_right`, `cabin_width`, `roof_height`,
/// `front_overhang`, or any other).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct CoarseGauge {
    pub name: String,
    pub a: String,
    pub b: String,
}

/// What the car should be, for the lint.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Expect {
    /// The whole car (kg): every node and every wheel.
    pub total_mass: f64,
}

/// The render model (carried, not read here).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Visual {
    /// The `.glb`, relative to the coarse car's file.
    pub glb: String,
    pub meshes: Vec<VisualMesh>,
}

/// A render mesh and the part whose nodes it binds to.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct VisualMesh {
    pub mesh: String,
    pub part: String,
}

impl CoarseCar {
    /// Read and validate ([`CoarseCar::validate`]).
    pub fn from_json(text: &str) -> Result<CoarseCar, String> {
        let car: CoarseCar = serde_json::from_str(text).map_err(|e| format!("coarse car: {e}"))?;
        car.validate()?;
        Ok(car)
    }

    /// The car as JSON (two-space indent, a trailing newline).
    pub fn to_json(&self) -> String {
        let mut s = serde_json::to_string_pretty(self).expect("a coarse car serialises");
        s.push('\n');
        s
    }

    /// Total mass (kg): nodes and wheels.
    pub fn total_mass(&self) -> f64 {
        self.nodes.iter().map(|n| n.mass).sum::<f64>()
            + self.wheels.iter().map(|w| w.mass).sum::<f64>()
    }
}
