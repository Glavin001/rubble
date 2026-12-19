//! `SoftVehicleDesc`: the engine-neutral intermediate form both importers lower
//! into (nodes, beams with resolved properties, collision triangles, wheels,
//! drivetrain). Positions are in Rubble's frame (Y up, metres).

use serde::{Deserialize, Deserializer, Serialize, Serializer};

/// JSON has no infinity: write ±∞ thresholds as ±f32::MAX (which every
/// comparison treats the same) and read `null` back as +∞.
mod inf_f32 {
    use super::*;
    pub fn serialize<S: Serializer>(v: &f32, s: S) -> Result<S::Ok, S::Error> {
        s.serialize_f32(if v.is_infinite() {
            f32::MAX.copysign(*v)
        } else {
            *v
        })
    }
    pub fn deserialize<'de, D: Deserializer<'de>>(d: D) -> Result<f32, D::Error> {
        Ok(Option::<f32>::deserialize(d)?.unwrap_or(f32::INFINITY))
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum BeamKind {
    /// ½k(ℓ − L)² with axial damping; yields and breaks.
    #[default]
    Normal,
    /// Compression only (RoR `s`, JBeam SUPPORT); breaks past a long bound.
    Support,
    /// Tension only (RoR `r`, ropes).
    Rope,
    /// Spring-damper inside [short, long] bounds, stiff limit spring outside
    /// (RoR shocks, JBeam BOUNDED). Never deforms.
    Bounded,
    /// Rest length follows an input: L = L₀(1 − input·factor). Never deforms.
    Hydro,
    /// Normal, with its own spring and damping while longer than rest (JBeam
    /// ANISOTROPIC: `springExpansion`, `dampExpansion`).
    Anisotropic,
}

impl BeamKind {
    pub fn code(self) -> u32 {
        match self {
            BeamKind::Normal => 0,
            BeamKind::Support => 1,
            BeamKind::Rope => 2,
            BeamKind::Bounded => 3,
            BeamKind::Hydro => 4,
            BeamKind::Anisotropic => 5,
        }
    }
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct SoftNode {
    pub name: String,
    pub position: [f32; 3],
    /// kg (after the format's mass rules).
    pub mass: f32,
    /// Gets a sphere collider (world and other vehicles).
    pub collision: bool,
    /// Immovable (RoR `fixes`, JBeam `fixed`).
    pub fixed: bool,
    /// Contacter: collides with other vehicles' triangles (BeamNG `collision`).
    pub contacter: bool,
    /// Collides with its own vehicle's triangles (BeamNG `selfCollision`; Rigs of
    /// Rods contacters and the procedural cars self-collide).
    pub self_collision: bool,
    /// BeamNG self-collision group: the node's first JBeam `group` (index + 1
    /// into [`SoftVehicleDesc::node_groups`], 0 = none). When the vehicle has
    /// groups, a node skips its own triangles whose three nodes share its group;
    /// without, the rest-distance rule (decision s18) applies.
    pub self_group: u32,
    pub friction: f32,
    /// Part of the rigid core attachment set (filled by the lowering).
    pub frame: bool,
    /// Its contact surface's outward offset (m; Rubble's JBeam option
    /// `rubbleContactOffset`): `ExplicitBeams::contact_offset`.
    pub contact_offset: f32,
}

impl Default for SoftNode {
    fn default() -> Self {
        Self {
            name: String::new(),
            position: [0.0; 3],
            mass: 0.0,
            collision: true,
            fixed: false,
            contacter: false,
            self_collision: true,
            self_group: 0,
            friction: 0.8,
            frame: false,
            contact_offset: 0.0,
        }
    }
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct SoftBeam {
    pub a: u32,
    pub b: u32,
    pub kind: BeamKind,
    /// N/m.
    pub spring: f32,
    /// N·s/m.
    pub damp: f32,
    /// Deform (yield) threshold, N. `f32::INFINITY` = elastic only.
    #[serde(with = "inf_f32")]
    pub deform: f32,
    /// Break strength, N. `f32::INFINITY` = unbreakable.
    #[serde(with = "inf_f32")]
    pub strength: f32,
    /// RoR plastic coefficient 0..1 (0 = the beam ends exactly on its threshold).
    pub plastic_coef: f32,
    /// Bounded / support bounds as fractions of L₀ (short = compression, long = extension).
    pub short_bound: f32,
    pub long_bound: f32,
    /// Rest length scale at spawn (RoR shock precompression, JBeam beamPrecompression).
    pub precompression: f32,
    /// Hydro: L = L₀(1 − input·factor).
    pub hydro_factor: f32,
    /// Break group (0 = none). Breaking any beam of a group breaks the whole group.
    pub break_group: u32,
    pub visible: bool,
    /// Anisotropic beams (JBeam ANISOTROPIC): spring and damping while longer
    /// than rest (0 = the same as in compression).
    pub spring_expansion: f32,
    pub damp_expansion: f32,
    /// Ceiling on the compression yield threshold as it hardens (JBeam
    /// `deformLimitStress`, N). `f32::INFINITY` = none.
    #[serde(with = "inf_f32")]
    pub deform_limit_stress: f32,
    /// Breaking does not set off its break group, though the group still breaks it
    /// (JBeam `breakGroupType` 1).
    pub break_group_passive: bool,
    /// Additional passive dependencies after the three inline JBeam groups.
    /// These can break the beam but a broken beam never propagates to them.
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub passive_break_groups: Vec<u32>,
    /// Bounded (shock) beams: damping toward which a beam past its bounds moves
    /// (Rigs of Rods `sbd_damp`, the beam defaults' damping; 0 = the default damping).
    /// The matching spring is `deform` (RoR `sbd_spring`, JBeam `beamLimitSpring`).
    pub limit_damp: f32,
    /// The JBeam values only the explicit solver's JBeam mode reads
    /// ([`crate::explicit_beams::ExplicitBeams::from_desc_jbeam`],
    /// `engine/docs/jbeam-semantics-spec.md`); `None` for other loaders.
    pub jbeam: Option<JbeamBeam>,
}

/// A JBeam beam's values as the file gives them, for the explicit solver's JBeam
/// mode (`engine/docs/jbeam-semantics-spec.md`). The other fields of [`SoftBeam`]
/// keep the meanings the other paths give them.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct JbeamBeam {
    /// `beamDeform` (N; [`SoftBeam::deform`] holds other values for SUPPORT,
    /// BOUNDED and HYDRO beams).
    #[serde(with = "inf_f32")]
    pub deform: f32,
    /// Optional NORMAL `rubbleTensionYield` (N). Compression keeps
    /// `beamDeform`. The CPU crush law stores its own tensile threshold.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub tension_yield: Option<f32>,
    /// `beamPrecompression` as a rest-length factor (after `precompressionRange`).
    pub precompression: f32,
    /// SUPPORT: `beamLongBound` (break past (1 + bound) × spawn length).
    /// BOUNDED: `beamLongBound` / `beamShortBound` as fractions of the rest length
    /// (after `longBoundRange` / `shortBoundRange`).
    #[serde(with = "inf_f32")]
    pub long_bound: f32,
    pub short_bound: f32,
    /// BOUNDED: `boundZone` (m), `beamLimitSpring` (N/m), `beamLimitDamp` (N·s/m).
    pub bound_zone: f32,
    pub limit_spring: f32,
    pub limit_damp: f32,
    /// BOUNDED: `beamDampFast` (N·s/m) above `beamDampVelocitySplit` (m/s).
    pub damp_fast: f32,
    #[serde(with = "inf_f32")]
    pub damp_velocity_split: f32,
    /// `deformLimit` / `deformLimitExpansion`: the plastic change of rest length in
    /// compression / extension as a fraction of the spawn rest length
    /// (`f32::INFINITY` = none).
    #[serde(with = "inf_f32")]
    pub deform_limit: f32,
    #[serde(with = "inf_f32")]
    pub deform_limit_expansion: f32,
    /// Rubble's tension-only fracture switch. Expansion by itself only caps plastic set.
    #[serde(skip_serializing_if = "std::ops::Not::not")]
    pub break_at_expansion: bool,
    /// `dampCutoffHz` (Hz; 0 = none): damping only below this frequency.
    pub damp_cutoff_hz: f32,
    // --- Part II of the spec (§16–§24); the defaults mean "unused". ---
    /// The second and third break groups of a `breakGroup` table (0 none; §17).
    pub extra_break_groups: [u32; 2],
    /// `disableTriangleBreaking` (§18).
    pub disable_triangle_breaking: bool,
    /// Deform groups (index + 1 into [`SoftVehicleDesc::deform_groups`], 0 none;
    /// §19) and `deformationTriggerRatio` (`f32::INFINITY`: breaking only).
    pub deform_groups: [u32; 2],
    #[serde(with = "inf_f32")]
    pub deformation_trigger_ratio: f32,
    /// ANISOTROPIC (§20): `springExpansion`, `dampExpansion` (None: the
    /// compression values), `transitionZone` (fraction of the spawn length).
    pub anisotropic: bool,
    pub spring_expansion: Option<f32>,
    pub damp_expansion: Option<f32>,
    pub transition_zone: f32,
    /// `beamLongExtent` (m; SUPPORT and ANISOTROPIC break length, §23).
    pub long_extent: Option<f32>,
    /// PRESSURED (§21): gauge pressure (Pa), `surface` (m²), `volumeCoef`, gauge
    /// `pressureLimit` and `maxPressure` (Pa; ∞ none).
    pub pressured: bool,
    pub pressure: f32,
    pub surface: f32,
    pub volume_coef: f32,
    #[serde(with = "inf_f32")]
    pub pressure_limit: f32,
    #[serde(with = "inf_f32")]
    pub max_pressure: f32,
    /// BOUNDED rebound damping (§22): `beamDampRebound`, `beamDampReboundFast`,
    /// `beamDampVelocitySplitRebound`, `beamLimitDampRebound` (None: unset).
    pub damp_rebound: Option<f32>,
    pub damp_rebound_fast: Option<f32>,
    pub damp_velocity_split_rebound: Option<f32>,
    pub limit_damp_rebound: Option<f32>,
    /// `beamPrecompressionTime` (s; 0 none, §23).
    pub precompression_time: f32,
    /// Rubble's crush law and crush cells (`rubbleCrushPlateau` …, CPU reference only;
    /// [`crate::explicit_crush`], `engine/docs/beam-yield-law.md`). None: the JBeam rule.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub crush: Option<crate::explicit_crush::CrushLaw>,
}

impl JbeamBeam {
    /// CPU and GPU share the signed limit used by rubble_jbeam_plastic.
    pub(crate) fn expansion_bound(&self, rest: f32) -> f32 {
        let limit = (1.0 + self.deform_limit_expansion) * rest;
        if self.break_at_expansion { -limit } else { limit }
    }

    /// Whether the beam uses any Part II feature that needs an extension record
    /// (spec §16; triangle breaking and `beamLongExtent` need none).
    pub fn needs_ext(&self) -> bool {
        self.extra_break_groups != [0, 0]
            || self.deform_groups != [0, 0]
            || self.anisotropic
            || self.pressured
            || self.damp_rebound.is_some()
            || self.damp_rebound_fast.is_some()
            || self.damp_velocity_split_rebound.is_some()
            || self.limit_damp_rebound.is_some()
            || self.precompression_time > 0.0
            || self.crush.is_some()
    }
}

impl Default for JbeamBeam {
    fn default() -> Self {
        Self {
            deform: 220_000.0,
            tension_yield: None,
            precompression: 1.0,
            long_bound: 1.0,
            short_bound: 1.0,
            bound_zone: 1.0,
            limit_spring: 1.0,
            limit_damp: 1.0,
            damp_fast: 0.0,
            damp_velocity_split: f32::INFINITY,
            deform_limit: f32::INFINITY,
            deform_limit_expansion: f32::INFINITY,
            break_at_expansion: false,
            damp_cutoff_hz: 0.0,
            extra_break_groups: [0, 0],
            disable_triangle_breaking: false,
            deform_groups: [0, 0],
            deformation_trigger_ratio: f32::INFINITY,
            anisotropic: false,
            spring_expansion: None,
            damp_expansion: None,
            transition_zone: 0.0,
            long_extent: None,
            pressured: false,
            pressure: 0.0,
            surface: 1.0,
            volume_coef: 1.0,
            pressure_limit: f32::INFINITY,
            max_pressure: f32::INFINITY,
            damp_rebound: None,
            damp_rebound_fast: None,
            damp_velocity_split_rebound: None,
            limit_damp_rebound: None,
            precompression_time: 0.0,
            crush: None,
        }
    }
}

impl Default for SoftBeam {
    fn default() -> Self {
        Self {
            a: 0,
            b: 0,
            kind: BeamKind::Normal,
            spring: 9.0e6,
            damp: 12000.0,
            deform: 400_000.0,
            strength: 1.0e6,
            plastic_coef: 0.0,
            short_bound: 0.0,
            long_bound: 0.0,
            precompression: 1.0,
            hydro_factor: 0.0,
            break_group: 0,
            visible: true,
            spring_expansion: 0.0,
            damp_expansion: 0.0,
            deform_limit_stress: f32::INFINITY,
            break_group_passive: false,
            passive_break_groups: Vec::new(),
            limit_damp: 0.0,
            jbeam: None,
        }
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ElementKind {
    /// Three nodes a, m, b: resists change of the angle at m (JBeam LBEAM).
    #[default]
    Lbeam,
    /// Four nodes: resists twist about the 2–3 axis (JBeam torsionbars).
    Torsion,
}

/// A multi-node element ([`crate::elements`]). Unused node slots are `u32::MAX`.
/// Stiffness in N·m/rad, damping in N·m·s/rad, deform and strength as moments
/// (N·m); the rest angle is the spawn shape's.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct SoftElement {
    pub kind: ElementKind,
    pub nodes: [u32; 4],
    pub spring: f32,
    pub damp: f32,
    #[serde(with = "inf_f32")]
    pub deform: f32,
    #[serde(with = "inf_f32")]
    pub strength: f32,
    pub break_group: u32,
    /// Torsion bars: `precompressionAngle` (rad) added to the spawn angle.
    pub precompression_angle: f32,
}

impl Default for SoftElement {
    fn default() -> Self {
        Self {
            kind: ElementKind::Lbeam,
            nodes: [u32::MAX; 4],
            spring: 0.0,
            damp: 0.0,
            deform: f32::INFINITY,
            strength: f32::INFINITY,
            break_group: 0,
            precompression_angle: 0.0,
        }
    }
}

/// A rail: a polyline of nodes slidenodes ride on (JBeam rails).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, Default)]
#[serde(default)]
pub struct SoftRail {
    pub name: String,
    pub nodes: Vec<u32>,
    pub looped: bool,
    /// The ends hold the slidenode (else it runs off and detaches).
    pub capped: bool,
}

/// A node held to a rail, free along it (JBeam slidenodes).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct SoftSlideNode {
    pub node: u32,
    pub rail: u32,
    pub attached: bool,
    /// Distance from the rail before it pulls (m).
    pub tolerance: f32,
    pub spring: f32,
    pub damp: f32,
    /// Force at which the node comes off the rail; at the caps, `cap_strength`.
    #[serde(with = "inf_f32")]
    pub strength: f32,
    #[serde(with = "inf_f32")]
    pub cap_strength: f32,
    /// `fixToRail`: moved onto its rail at spawn (default true).
    pub fix_to_rail: bool,
}

impl Default for SoftSlideNode {
    fn default() -> Self {
        Self {
            node: 0,
            rail: 0,
            attached: true,
            tolerance: 0.0,
            spring: 4_300_000.0,
            damp: 0.0,
            strength: f32::INFINITY,
            cap_strength: f32::INFINITY,
            fix_to_rail: true,
        }
    }
}

/// Collision (and render) triangle, counter-clockwise front face (BeamNG:
/// two-sided, but the front face should point outward).
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct SoftTriangle {
    pub nodes: [u32; 3],
    /// Collision force and anti-clip (BeamNG `NORMALTYPE`). False: anti-clip only
    /// (`NONCOLLIDABLE`): a node that comes from one side is kept on it, with no
    /// force in front of the face.
    pub collision: bool,
    /// Extra contact thickness over the vehicle's (BeamNG `externalCollisionBias`,
    /// m): thicker triangles clip less at speed.
    pub bias: f32,
    /// Break group (index into the beams' groups, 0 = none): the triangle stops
    /// colliding once that group breaks, as it does once a beam along an edge
    /// breaks.
    pub break_group: u32,
    /// Which of its edges (bit k: nodes k to k+1) stop it colliding once
    /// their beam breaks (spec §18). JBeam triangles: all three (7); a
    /// `.truck` cab line: none, or with Rubble's extension (a fifth field, its
    /// break group, and a sixth, this mask, 7 if absent) the ones given.
    pub break_sides: u8,
    /// JBeam aerodynamics (`engine/docs/jbeam-semantics-spec.md` §31): `dragCoef`,
    /// `liftCoef`, `stallAngle` (rad), `skinDragCoef` (BeamNG defaults 100,
    /// `dragCoef`, 0.58, 0).
    pub aero: [f32; 4],
}

impl Default for SoftTriangle {
    fn default() -> Self {
        Self {
            nodes: [0; 3],
            collision: true,
            bias: 0.0,
            break_group: 0,
            break_sides: 0,
            aero: [100.0, 100.0, 0.58, 0.0],
        }
    }
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct SoftWheel {
    /// Axle node pair (n1 → n2 is the axle).
    pub node1: u32,
    pub node2: u32,
    /// Rigidity / steering arm node (`None` = none).
    pub arm: Option<u32>,
    pub radius: f32,
    pub width: f32,
    pub mass: f32,
    pub braked: bool,
    /// 0 = free, 1 = forward, -1 = backward.
    pub propulsion: i32,
    pub steerable: bool,
    pub max_steer: f32,
    /// The raycast suspension sized for this wheel's own static load
    /// (`rubbleSuspensionByLoad`, Rubble's key; `pack::raycast_core`); false: for the
    /// mean wheel load.
    pub load_sized: bool,
}

impl Default for SoftWheel {
    fn default() -> Self {
        Self {
            node1: 0,
            node2: 0,
            arm: None,
            radius: 0.35,
            width: 0.2,
            mass: 20.0,
            braked: true,
            propulsion: 0,
            steerable: false,
            max_steer: 0.0,
            load_sized: false,
        }
    }
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct SoftEngine {
    pub shift_down_rpm: f32,
    pub shift_up_rpm: f32,
    pub max_torque: f32,
    /// Differential (global) ratio.
    pub diff_ratio: f32,
    pub reverse_ratio: f32,
    pub gear_ratios: Vec<f32>,
    pub max_rpm: f32,
}

impl Default for SoftEngine {
    fn default() -> Self {
        Self {
            shift_down_rpm: 1500.0,
            shift_up_rpm: 4500.0,
            max_torque: 400.0,
            diff_ratio: 3.5,
            reverse_ratio: 3.2,
            gear_ratios: vec![3.4, 2.2, 1.5, 1.1, 0.9],
            max_rpm: 6000.0,
        }
    }
}

/// Vehicle reference frame from the file (RoR `cameras`, JBeam `refNodes`).
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct RefNodes {
    pub center: u32,
    pub back: u32,
    pub left: u32,
}

/// An authored rigid core (instead of the one derived from the wheels): a
/// complete raycast vehicle, ball-jointed to `nodes`. Its wheels, drivetrain and
/// parts (with their `MountDesc`s) are used as given; node masses are not shared
/// with it. Positions are in the soft vehicle's desc space.
///
/// The core's body origin (its centre of mass in the solver) is placed at the
/// centre of mass of the core vehicle (parts and wheels), the nodes and the bolted
/// parts together: in rigid mode the core carries all of that mass, so its inertia and gravity
/// act about the point the whole car does. The vehicle's own
/// `center_of_mass_offset` shifts that point (a handling assist, as the rigid
/// presets use); `auto_center_of_mass` is ignored.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, Default)]
#[serde(default)]
pub struct SoftCore {
    pub vehicle: engine_vehicle::VehicleDesc,
    pub nodes: Vec<u32>,
}

/// One ball joint of a rigid part to a node (at the node), breaking past either
/// limit (≤ 0 = unbreakable), as `JointDesc::with_break`.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize, Default)]
#[serde(default)]
pub struct SoftAttach {
    pub node: u32,
    pub break_force: f32,
    pub break_torque: f32,
}

/// A rigid body bolted to the node–beam structure (a seat, a lamp): its
/// colliders (desc space) and the breakable ball joints that hold it. When they
/// have all broken it is loose.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, Default)]
#[serde(default)]
pub struct SoftRigidPart {
    pub name: String,
    pub mass: f32,
    pub colliders: Vec<engine_vehicle::PartColliderDesc>,
    pub attach: Vec<SoftAttach>,
}

impl SoftRigidPart {
    /// Volume-weighted centre of the colliders (desc space): the body origin.
    pub fn center(&self) -> glam::Vec3 {
        let vol: f32 = self
            .colliders
            .iter()
            .map(|c| c.shape.volume())
            .sum::<f32>()
            .max(1e-9);
        self.colliders
            .iter()
            .map(|c| glam::Vec3::from_array(c.position) * (c.shape.volume() / vol))
            .sum()
    }

    /// Principal inertia (body axes = desc axes) about [`Self::center`].
    pub fn inertia(&self) -> glam::Vec3 {
        let vol: f32 = self
            .colliders
            .iter()
            .map(|c| c.shape.volume())
            .sum::<f32>()
            .max(1e-9);
        let o = self.center();
        let mut i = glam::Vec3::splat(1e-6);
        for c in &self.colliders {
            let m = self.mass * c.shape.volume() / vol;
            let d = glam::Vec3::from_array(c.position) - o;
            i += glam::Vec3::from_array(c.shape.inertia(m))
                + m * glam::Vec3::new(
                    d.y * d.y + d.z * d.z,
                    d.x * d.x + d.z * d.z,
                    d.x * d.x + d.y * d.y,
                );
        }
        i
    }
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, Default)]
#[serde(default)]
pub struct SoftVehicleDesc {
    /// Gen2 projected skin. The live triangle mesh defines the entire
    /// continuous position surface. Internal supports still hit the ground.
    #[serde(skip_serializing_if = "std::ops::Not::not")]
    pub projected_shell: bool,
    /// Use the Vehicle Lab wall rules for authored static obstacle crashes.
    #[serde(skip_serializing_if = "std::ops::Not::not")]
    pub wall_contact: bool,
    pub name: String,
    pub nodes: Vec<SoftNode>,
    pub beams: Vec<SoftBeam>,
    pub triangles: Vec<SoftTriangle>,
    /// Intact panes bound to the material frame of their supports.
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub laminates: Vec<crate::skin_point::Laminate>,
    /// LBEAMs and torsion bars.
    pub elements: Vec<SoftElement>,
    pub rails: Vec<SoftRail>,
    pub slidenodes: Vec<SoftSlideNode>,
    pub wheels: Vec<SoftWheel>,
    pub engine: Option<SoftEngine>,
    pub brake_torque: Option<f32>,
    pub refs: Option<RefNodes>,
    /// Triangle collision thickness δ (RoR `set_collision_range`).
    pub collision_range: f32,
    /// Authored rigid core (default: derived from `wheels`).
    pub core: Option<SoftCore>,
    /// Rigid parts bolted to nodes by breakable joints.
    pub rigid_parts: Vec<SoftRigidPart>,
    /// Sections or options the importer skipped.
    pub warnings: Vec<String>,
    /// BeamNG node group names, for [`SoftNode::self_group`] (group g is
    /// `node_groups[g - 1]`). Empty: no groups (the rest-distance rule applies).
    pub node_groups: Vec<String>,
    /// Named node sets (a bonnet, a door, an engine): what an integration binds
    /// its render meshes to, and what [`crate::host::PieceDetached`] reports.
    /// A node may be in several parts.
    pub parts: Vec<SoftPart>,
    /// Node pairs coupled at spawn (JBeam latches: advanced coupler controllers'
    /// `couplerNodes` within their `couplingStartRadius`). Only the explicit
    /// solver's JBeam mode simulates them.
    pub couplers: Vec<SoftCoupler>,
    /// JBeam deform group names (`JbeamBeam::deform_groups` g is
    /// `deform_groups[g - 1]`; spec §19).
    pub deform_groups: Vec<String>,
    /// JBeam pressure wheels' parameters, one per `wheels` entry they made
    /// (`wheel` its index; spec §25). Only the explicit solver's JBeam mode reads
    /// them, and only when asked for pressure wheels.
    pub pressure_wheels: Vec<JbeamPressureWheel>,
    /// JBeam break group names: [`SoftBeam::break_group`] g (and
    /// `JbeamBeam::extra_break_groups`, [`SoftTriangle::break_group`]) is
    /// `break_groups[g - 1]`.
    pub break_groups: Vec<String>,
    /// JBeam node groups (each node `group`, all of them) and their nodes in node
    /// order: what flexbodies bind to.
    pub node_group_nodes: Vec<(String, Vec<u32>)>,
}

impl SoftVehicleDesc {
    /// Node name (JBeam id) → node index. The explicit solver's JBeam mode keeps
    /// the desc's node order and its beam order (desc beams first, anything it adds
    /// after them: `ExplicitBeams::from_desc_jbeam_with`).
    pub fn node_index(&self) -> std::collections::HashMap<String, u32> {
        self.nodes
            .iter()
            .enumerate()
            .map(|(i, n)| (n.name.clone(), i as u32))
            .collect()
    }

    /// Beam `i`'s deform group names and break group names (JBeam beams; empty for
    /// others). Deform groups: at most two per beam, active break groups three.
    pub fn beam_group_names(&self, i: usize) -> (Vec<&str>, Vec<&str>) {
        let b = &self.beams[i];
        let deform = b
            .jbeam
            .map(|j| j.deform_groups.to_vec())
            .unwrap_or_default()
            .into_iter()
            .filter(|&g| g != 0)
            .filter_map(|g| self.deform_groups.get(g as usize - 1).map(String::as_str))
            .collect();
        let mut gs = vec![b.break_group];
        if let Some(j) = b.jbeam {
            gs.extend(j.extra_break_groups);
        }
        gs.extend_from_slice(&b.passive_break_groups);
        let breaks = gs
            .into_iter()
            .filter(|&g| g != 0)
            .filter_map(|g| self.break_groups.get(g as usize - 1).map(String::as_str))
            .collect();
        (deform, breaks)
    }
}

/// A JBeam `pressureWheels` row as the file gives it (spec §25): its nodes and its
/// numeric and boolean fields by their JBeam names (after modifiers).
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct JbeamPressureWheel {
    pub wheel: u32,
    pub name: String,
    pub node1: u32,
    pub node2: u32,
    pub arm: Option<u32>,
    pub values: std::collections::BTreeMap<String, f32>,
    pub flags: std::collections::BTreeMap<String, bool>,
}

/// Two nodes held together (BeamNG: "considered one" while coupled) until the
/// force between them passes `strength` or their break group breaks.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct SoftCoupler {
    pub a: u32,
    pub b: u32,
    /// N (`autoCouplingStrength`; `f32::INFINITY` = unbreakable).
    #[serde(with = "inf_f32")]
    pub strength: f32,
    /// Break group as the beams' (0 = none) and whether it is passive
    /// (`breakGroupType` 1).
    pub break_group: u32,
    pub break_group_passive: bool,
    /// Further break groups (0 = none; a node coupler whose nodes name several,
    /// `jbeam-semantics-spec.md` §7.1), with `break_group_passive`'s type.
    pub extra_break_groups: [u32; 2],
}

impl Default for SoftCoupler {
    fn default() -> Self {
        Self {
            a: 0,
            b: 0,
            strength: f32::INFINITY,
            break_group: 0,
            break_group_passive: false,
            extra_break_groups: [0, 0],
        }
    }
}

/// A named set of nodes (indices into [`SoftVehicleDesc::nodes`]).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(default)]
pub struct SoftPart {
    pub name: String,
    pub nodes: Vec<u32>,
}

impl SoftVehicleDesc {
    /// The part called `name`.
    pub fn part(&self, name: &str) -> Option<&SoftPart> {
        self.parts.iter().find(|p| p.name == name)
    }

    pub fn total_mass(&self) -> f32 {
        self.nodes.iter().map(|n| n.mass).sum()
    }

    pub fn rest_length(&self, beam: &SoftBeam) -> f32 {
        let a = glam::Vec3::from_array(self.nodes[beam.a as usize].position);
        let b = glam::Vec3::from_array(self.nodes[beam.b as usize].position);
        (a - b).length()
    }

    /// JSON form (infinite thresholds as ±f32::MAX), e.g. for hosts that pass
    /// descriptors across a language boundary.
    pub fn to_json(&self) -> String {
        serde_json::to_string(self).expect("desc serialises")
    }

    pub fn bounds(&self) -> ([f32; 3], [f32; 3]) {
        let mut mn = glam::Vec3::splat(f32::MAX);
        let mut mx = glam::Vec3::splat(f32::MIN);
        for n in &self.nodes {
            let p = glam::Vec3::from_array(n.position);
            mn = mn.min(p);
            mx = mx.max(p);
        }
        (mn.to_array(), mx.to_array())
    }

    /// Validate and repair (design step 3): drop zero-length and duplicate beams
    /// and beams with out-of-range nodes, flag isolated nodes, apply a mass floor.
    pub fn repair(&mut self, min_mass: f32) {
        let n = self.nodes.len() as u32;
        let mut seen = std::collections::HashSet::new();
        let before = self.beams.len();
        let nodes = &self.nodes;
        self.beams.retain(|b| {
            if b.a >= n || b.b >= n || b.a == b.b {
                return false;
            }
            let pa = glam::Vec3::from_array(nodes[b.a as usize].position);
            let pb = glam::Vec3::from_array(nodes[b.b as usize].position);
            if (pa - pb).length() < 1.0e-4 {
                return false;
            }
            seen.insert((b.a.min(b.b), b.a.max(b.b), b.kind.code()))
        });
        let dropped = before - self.beams.len();
        if dropped > 0 {
            self.warnings.push(format!(
                "dropped {dropped} duplicate, zero-length or invalid beams"
            ));
        }
        self.triangles.retain(|t| {
            t.nodes.iter().all(|&i| i < n)
                && t.nodes[0] != t.nodes[1]
                && t.nodes[1] != t.nodes[2]
                && t.nodes[0] != t.nodes[2]
        });
        let mut degree = vec![0u32; self.nodes.len()];
        for b in &self.beams {
            degree[b.a as usize] += 1;
            degree[b.b as usize] += 1;
        }
        let isolated = degree.iter().filter(|&&d| d == 0).count();
        if isolated > 0 {
            self.warnings
                .push(format!("{isolated} isolated nodes (no beams)"));
        }
        for node in &mut self.nodes {
            if node.mass < min_mass {
                node.mass = min_mass;
            }
        }
    }
}

/// The contact surface's offsets (`rubbleContactOffset`), when the desc has any.
pub(crate) fn desc_contact_offsets(desc: &SoftVehicleDesc) -> Vec<f32> {
    // (`CONTACT_OFFSET_SCALE=s`, a measurement: every offset times s; 0 puts contact on the node triangles.)
    let s = std::env::var("CONTACT_OFFSET_SCALE").ok().and_then(|v| v.parse::<f32>().ok()).unwrap_or(1.0);
    if s > 0.0 && desc.nodes.iter().any(|n| n.contact_offset > 0.0) { desc.nodes.iter().map(|n| n.contact_offset * s).collect() } else { Vec::new() }
}
