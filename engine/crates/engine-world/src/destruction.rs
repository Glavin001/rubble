//! Destructibles: an immutable asset (chunks, bonds) and placed instances.
//!
//! The asset is built from a [`DestructibleAssetDesc`], after Blast's
//! `NvBlastAssetDesc`; loaders turn every source into one (Shardwright GLB,
//! vibe-city / blast-stress packs, procedural cuboid houses, any
//! `engine_fracture::Scene`), so no input is special.
//!
//! **Render contract.** Every piece body uses the instance's frame as its
//! body origin; its centre of mass and principal axes are its solver frame.
//! A chunk's world transform is therefore `body_transform * chunk_local`
//! with `chunk_local` fixed per chunk (`World::destructible_chunk_local`), so
//! a renderer never rebuilds meshes when pieces split.
//!
//! Strength models: `Bonds` (breakable AVBD bond joints; every chunk is a
//! body; the fracture lab's model) and `Threshold` (the lab's GPU-resident
//! splitter, `GpuFracture`: bonded clusters are bodies that split on the GPU;
//! `crate::threshold`, with the `stress` feature).

use crate::defs::{BodyDef, BodyType, Geometry, MassData, ShapeDef};
use crate::error::unsupported;
use crate::events::DestructionEvent;
use crate::math::SolverFrame;
use crate::{BodyId, JointId, Transform, World};
use engine_fracture::Scene;
use engine_schema::convex::{convex_params_base, ConvexHull};
use engine_schema::{BondSpec, JointDesc, ShapeType};
use glam::{Mat3, Quat, Vec3};
use std::collections::HashMap;
use std::sync::Arc;

/// One chunk of a destructible asset.
#[derive(Clone, Debug, PartialEq)]
pub struct ChunkDesc {
    /// The chunk's principal frame (centre of mass and principal axes) in the
    /// asset frame.
    pub pose: Transform,
    /// kg; 0 makes the chunk static (part of the world).
    pub mass: f32,
    /// Principal moments (kg m²) about `pose`.
    pub inertia: [f32; 3],
    /// Collision geometry in the chunk's principal frame.
    pub shapes: Vec<Geometry>,
    /// The source fragment id (Shardwright), if any.
    pub fragment: Option<u32>,
    /// The glTF node that renders this chunk, if any.
    pub node: Option<u32>,
    /// For a pack chunk: its node's frame in the asset frame (the frame its pack collider's
    /// points and half extents are in; `pose` is its centre of mass and principal axes).
    pub node_frame: Option<Transform>,
}

/// One bond between two chunks, or between a chunk and the world.
#[derive(Clone, Debug, PartialEq)]
pub struct BondDesc {
    pub a: u32,
    /// `None`: bonded to the world (an anchor).
    pub b: Option<u32>,
    /// Bond point in A's principal frame.
    pub anchor_a: [f32; 3],
    /// Bond point in B's principal frame (in the asset frame for world bonds).
    pub anchor_b: [f32; 3],
    /// Rest relative rotation `conj(qA) * qB`.
    pub rest: [f32; 4],
    /// Bond normal (A to B) and in-plane axis, in A's principal frame.
    pub normal: [f32; 3],
    pub frame_u: [f32; 3],
    /// Tension N, compression N, shear N, bending N m (<= 0: never breaks).
    pub strength: [f32; 4],
    /// Penalties: normal, u, v, about u, about v, about normal.
    pub stiffness: [f32; 6],
}

/// A destructible asset (Blast `NvBlastAssetDesc`).
#[derive(Clone, Debug, Default, PartialEq)]
pub struct DestructibleAssetDesc {
    pub name: Option<String>,
    pub chunks: Vec<ChunkDesc>,
    pub bonds: Vec<BondDesc>,
    /// Settled under its own weight ([`World::preload_destructible_asset`]):
    /// instances start asleep at these poses.
    pub preload: Option<Preload>,
    /// The solver settings the source was tuned with (the fracture lab's:
    /// 120 Hz, 8 iterations, its contact and sleep flags). A world built with
    /// them (`WorldDef::solver`, and `gravity` from `gravity_y`) behaves as
    /// the lab does; the asset works in any world.
    pub solver: Option<engine_schema::AvbdParams>,
    /// The stress oracle's import of the same source, for the stress-solver models
    /// (`StrengthModel::Threshold`). The loaders fill it with the `stress` feature;
    /// its chunks (and their indices in a placed instance) are the oracle's.
    pub stress: Option<crate::StressSource>,
}

/// The fracture lab's scene parameters as world solver settings.
pub fn lab_solver(p: &engine_fracture::scene::SceneParams) -> engine_schema::AvbdParams {
    engine_schema::AvbdParams {
        dt: p.dt,
        gravity_y: p.gravity_y,
        iterations: p.iterations,
        flags: p.flags,
        alpha: p.alpha,
        gamma: p.gamma,
        beta_lin: p.beta_lin,
        beta_ang: p.beta_ang,
        k_start: p.k_start,
        k_max_n: p.k_max_n,
        k_max_t: p.k_max_t,
        contact_offset: p.contact_offset,
        sleep_lin: p.sleep_lin,
        sleep_ang: p.sleep_ang,
        sleep_time: p.sleep_time,
        residual_exit: p.residual_exit,
        trust_lin: p.trust_lin,
        trust_ang: p.trust_ang,
        pivot_floor: p.pivot_floor,
        grid_cell_size: p.grid_cell_size,
        ..engine_schema::AvbdParams::default()
    }
}

/// The fracture lab's bond preloading. Elastic bonds carry load only once
/// they deform, so a structure released at its baked rest pose drops onto
/// its springs and the transient overloads bonds that would hold it at rest.
/// A preloaded asset was settled once under gravity with breaking off; every
/// instance then starts asleep at the settled, statically loaded poses.
#[derive(Clone, Debug, PartialEq)]
pub struct Preload {
    /// Each chunk body's origin pose in the asset frame.
    pub body_poses: Vec<Transform>,
    pub steps: u32,
    /// It fell asleep (else it gave up after 600 steps).
    pub settled: bool,
}

impl DestructibleAssetDesc {
    /// One hierarchy level of a Shardwright fracture GLB.
    pub fn from_glb(bytes: &[u8], level: u8) -> anyhow::Result<Self> {
        let asset = engine_fracture::parse_fracture_glb(bytes)?;
        let scene = engine_fracture::build_scene(&asset, level, None)?;
        Self::from_parsed(&asset, &scene, level)
    }

    /// [`Self::from_glb`] from a GLB already parsed (`engine_fracture::parse_fracture_glb`)
    /// and its render scene at `level` (`engine_fracture::build_scene(asset, level, None)`):
    /// a host that draws the scene parses the GLB once.
    pub fn from_parsed(
        asset: &engine_fracture::FractureAsset,
        scene: &engine_fracture::Scene,
        level: u8,
    ) -> anyhow::Result<Self> {
        let mut desc = Self::from_scene(scene)?;
        #[cfg(feature = "stress")]
        {
            desc.stress = Some(crate::StressSource::from_glb(asset, level, scene.placement));
        }
        let nodes: HashMap<u32, (u32, Option<u32>)> = scene
            .body_of
            .iter()
            .map(|&(fragment, body)| {
                let node = asset
                    .physics
                    .fragments
                    .get(fragment as usize)
                    .and_then(|f| u32::try_from(f.node).ok());
                (body, (fragment, node))
            })
            .collect();
        // Chunks follow scene bodies in order, skipping the ground (body 0)
        // and the parked projectiles.
        let shots = scene.projectile_start..scene.projectile_start + scene.projectile_count;
        let bodies = (1..scene.bodies.len() as u32).filter(|b| !shots.contains(b));
        for (chunk, body) in desc.chunks.iter_mut().zip(bodies) {
            if let Some(&(fragment, node)) = nodes.get(&body) {
                chunk.fragment = Some(fragment);
                chunk.node = node;
            }
        }
        Ok(desc)
    }

    /// A vibe-city / blast-stress-solver JSON pack.
    pub fn from_pack(bytes: &[u8]) -> anyhow::Result<Self> {
        let (scene, info) = engine_fracture::pack::build_pack_scene(bytes)?;
        let mut desc = Self::from_scene(&scene)?;
        // One body per pack node, in order (build_pack_scene), so chunk k is node k: hosts
        // read each chunk's collider and material from the pack (rbDestructible_GetChunkNode).
        anyhow::ensure!(
            desc.chunks.len() == info.nodes,
            "pack {}: {} chunks for {} nodes",
            info.key,
            desc.chunks.len(),
            info.nodes
        );
        anyhow::ensure!(info.node_frames.len() == info.nodes, "pack {}: node frames", info.key);
        for (k, c) in desc.chunks.iter_mut().enumerate() {
            c.node = Some(k as u32);
            let f = info.node_frames[k];
            c.node_frame = Some(Transform::new([f[0] as f32, f[1] as f32, f[2] as f32], [0.0, 0.0, 0.0, 1.0]));
        }
        #[cfg(feature = "stress")]
        {
            desc.stress = Some(crate::StressSource::from_pack(
                bytes,
                &info.key,
                scene.placement,
            ));
        }
        desc.name = Some(info.title);
        Ok(desc)
    }

    /// A procedural house of boxes (the fracture lab's cuboid scenes).
    pub fn cuboid_house(options: &engine_fracture::cuboid::CuboidOptions) -> anyhow::Result<Self> {
        let scene = engine_fracture::cuboid::build_cuboid_house(options)?;
        #[allow(unused_mut)]
        let mut desc = Self::from_scene(&scene)?;
        #[cfg(feature = "stress")]
        {
            desc.stress = Some(crate::StressSource::cuboid_house(options, scene.placement));
        }
        Ok(desc)
    }

    /// The solver settings the source was tuned with for `model`: the lab's for
    /// `Bonds` ([`Self::solver`]); for `Threshold`, the lab's threshold mode's
    /// (never asleep, zero-gap contact, world inertia, 4 iterations, the stress
    /// scene's 60 Hz frame); every stress model takes the same.
    pub fn solver_for(&self, model: StrengthModel) -> Option<engine_schema::AvbdParams> {
        match model {
            StrengthModel::Bonds => self.solver,
            #[cfg(feature = "stress")]
            _ => self.stress.as_ref().and_then(|s| s.threshold_solver()),
            #[cfg(not(feature = "stress"))]
            _ => None,
        }
    }

    /// [`Self::solver_for`] with bodies allowed to sleep, for worlds whose cost must
    /// follow what moves (large maps). `Threshold`: the engine's default sleep speeds and
    /// time, and `FLAG_WAKE_ON_TOUCH` (any touch from an awake body wakes a sleeper, so
    /// a sleeper never stands as a static wall to slow debris). Threshold worlds keep
    /// resting contacts through sleep (`WgpuSim::enable_sleep_archive`): a woken
    /// cluster carries its weight from its first step. The cuboid-house shot is chaotic
    /// (0.1 mm moves 47 broken bonds to 20); over 21 nudged shots this policy breaks
    /// 38.7 ± 11.6 bonds into 101.1 ± 3.9 bodies against never-asleep's 38.8 ± 16.5 and
    /// 101.4 ± 5.8 (`tests/threshold.rs` `sleep_policy_ensemble`). Create the world with
    /// `enable_sleep: true`.
    pub fn sleeping_solver_for(&self, model: StrengthModel) -> Option<engine_schema::AvbdParams> {
        let mut p = self.solver_for(model)?;
        let d = engine_schema::AvbdParams::default();
        p.sleep_lin = d.sleep_lin;
        p.sleep_ang = d.sleep_ang;
        p.sleep_time = d.sleep_time;
        if model.is_stress() {
            p.flags |= engine_schema::FLAG_WAKE_ON_TOUCH;
        }
        Some(p)
    }

    /// Any fracture-lab scene (`engine_fracture::Scene`): body 0 is its
    /// ground, the rest become chunks; joints become bonds.
    pub fn from_scene(scene: &Scene) -> anyhow::Result<Self> {
        let f3 = |v: [f64; 3]| [v[0] as f32, v[1] as f32, v[2] as f32];
        let f4 = |v: [f64; 4]| [v[0] as f32, v[1] as f32, v[2] as f32, v[3] as f32];
        // Scene body -> chunk: body 0 is the ground; the lab's parked
        // projectiles are not part of the structure.
        let shots = scene.projectile_start..scene.projectile_start + scene.projectile_count;
        let mut chunk_of = vec![None; scene.bodies.len()];
        let mut next = 0u32;
        for (i, slot) in chunk_of.iter_mut().enumerate().skip(1) {
            if !shots.contains(&(i as u32)) {
                *slot = Some(next);
                next += 1;
            }
        }
        let mut chunks: Vec<ChunkDesc> = scene
            .bodies
            .iter()
            .enumerate()
            .filter(|(i, _)| chunk_of[*i].is_some())
            .map(|(_, b)| {
                let inv = |x: f64| if x > 0.0 { (1.0 / x) as f32 } else { 0.0 };
                ChunkDesc {
                    pose: Transform::new(f3(b.p), f4(b.q)),
                    mass: inv(b.inv_mass),
                    inertia: [inv(b.inv_i[0]), inv(b.inv_i[1]), inv(b.inv_i[2])],
                    shapes: Vec::new(),
                    fragment: None,
                    node: None,
                    node_frame: None,
                }
            })
            .collect();
        for c in &scene.colliders {
            let Some(Some(k)) = chunk_of.get(c.body as usize) else {
                continue;
            };
            let chunk = &mut chunks[*k as usize];
            let local = Transform::new(f3(c.local_pos), f4(c.local_rot));
            let p = c.params;
            let geometry = match c.shape {
                s if s == ShapeType::Box as u32 => Geometry::Box {
                    half: [p[0] as f32, p[1] as f32, p[2] as f32],
                    transform: local,
                },
                s if s == ShapeType::Sphere as u32 => Geometry::Sphere {
                    center: local.position,
                    radius: p[0] as f32,
                },
                s if s == ShapeType::Capsule as u32 => Geometry::Capsule {
                    center: local.position,
                    radius: p[0] as f32,
                    half_len: p[1] as f32,
                },
                s if s == ShapeType::ConvexHull as u32 => {
                    let params = [p[0] as f32, p[1] as f32, p[2] as f32, p[3] as f32];
                    let base = convex_params_base(params);
                    let mut hull = ConvexHull::unpack(&scene.hull_data, base)
                        .map_err(|e| anyhow::anyhow!("hull at {base}: {e:?}"))?;
                    let scale = params[1];
                    if scale != 1.0 {
                        let pts: Vec<Vec3> = hull.vertices.iter().map(|v| *v * scale).collect();
                        hull =
                            ConvexHull::from_points(&pts).map_err(|e| anyhow::anyhow!("{e:?}"))?;
                    }
                    Geometry::Hull {
                        hull,
                        transform: local,
                    }
                }
                other => anyhow::bail!("unsupported chunk shape type {other}"),
            };
            chunk.shapes.push(geometry);
        }
        let bonds = scene
            .joints
            .iter()
            .map(|j| {
                let chunk = |body: u32| chunk_of.get(body as usize).copied().flatten();
                let a =
                    chunk(j.body_a).ok_or_else(|| anyhow::anyhow!("bond on body {}", j.body_a))?;
                let b = if j.world || j.body_b == 0 {
                    None
                } else {
                    Some(
                        chunk(j.body_b)
                            .ok_or_else(|| anyhow::anyhow!("bond on body {}", j.body_b))?,
                    )
                };
                Ok(BondDesc {
                    a,
                    b,
                    anchor_a: f3(j.anchor_a),
                    anchor_b: f3(j.anchor_b),
                    rest: f4(j.rest),
                    normal: f3(j.normal),
                    frame_u: f3(j.frame_u),
                    strength: f4(j.strength),
                    stiffness: j.k.map(|x| x as f32),
                })
            })
            .collect::<anyhow::Result<Vec<_>>>()?;
        let desc = Self {
            name: None,
            chunks,
            bonds,
            preload: None,
            solver: Some(lab_solver(&scene.params)),
            stress: None,
        };
        desc.validate()?;
        Ok(desc)
    }

    /// Indices in range, shapes present, masses sane. Invalid assets are
    /// refused, never repaired.
    pub fn validate(&self) -> anyhow::Result<()> {
        anyhow::ensure!(!self.chunks.is_empty(), "a destructible asset needs chunks");
        for (k, c) in self.chunks.iter().enumerate() {
            anyhow::ensure!(!c.shapes.is_empty(), "chunk {k} has no shapes");
            anyhow::ensure!(
                c.mass >= 0.0 && c.mass.is_finite(),
                "chunk {k} mass {}",
                c.mass
            );
            anyhow::ensure!(
                c.mass == 0.0 || c.inertia.iter().all(|&i| i > 0.0 && i.is_finite()),
                "chunk {k} inertia {:?}",
                c.inertia
            );
        }
        let n = self.chunks.len() as u32;
        for (k, b) in self.bonds.iter().enumerate() {
            anyhow::ensure!(
                b.a < n && b.b.is_none_or(|x| x < n),
                "bond {k} ends out of range"
            );
            anyhow::ensure!(Some(b.a) != b.b, "bond {k} joins a chunk to itself");
        }
        Ok(())
    }
}

/// A bond preload in progress (`World::begin_destructible_preload`): the helper
/// world settling one copy of the asset.
pub struct DestructiblePreload {
    asset: DestructibleAssetId,
    desc: DestructibleAssetDesc,
    helper: Box<World>,
    placed: DestructibleId,
    /// Steps of the settle whose awake count was checked.
    steps: u32,
}

impl DestructiblePreload {
    /// Settle steps taken and checked so far.
    pub fn steps(&self) -> u32 {
        self.steps
    }
}

/// An asset in a world (`World::create_destructible_asset`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct DestructibleAssetId(pub u32);

/// How a destructible's bonds fail.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum StrengthModel {
    /// Breakable AVBD bond joints in the rigid solve (the fracture lab's
    /// model): every chunk is a body; bonds break by their tension,
    /// compression, shear and bending capacities.
    #[default]
    Bonds,
    /// The fracture lab's `threshold` mode, GPU-resident (`GpuFracture`):
    /// bonded clusters are single bodies; contact and impact loads (with
    /// strike prediction for projectiles, `World::body_set_projectile`) break
    /// bonds whose tensile capacity they exceed, and bodies split on the GPU
    /// into slots reserved at placement. Needs the asset's stress source and
    /// the `stress` feature.
    Threshold,
    /// The load path (stress-ref `Profile::LoadPath`): `Threshold`'s GPU fracture with its
    /// contact-force test replaced by gravity and the contact loads carried through the
    /// bond graph to the supports (a warm-started relaxation of its quasi-static
    /// equilibrium, a fixed number of sweeps a step), each bond checked against its
    /// tension, shear, compression and bending capacities. The bonds' geometric sections
    /// and stiffnesses. By default its in-step contact fracture is on and strikes are not
    /// also predicted ([`FractureOptions`]).
    LoadPath,
    /// The analytic local impact (stress-ref `Profile::ImpactLocal`): `Threshold`'s model
    /// with a predicted strike decided by Hertz contact, an energy ballistic limit with a
    /// plug cone, the wave's back-face spall and strain-rate strength.
    ImpactLocal,
    /// vibe-land's GPU stress solver (stress-ref `Profile::BlastGpu`): Blast's bond-impulse
    /// solve decides the bonds each step (gravity, the contact forces and the centrifugal
    /// load in) in place of the contact-force test; strikes predicted as `Threshold`'s. A
    /// pack's Blast authoring is its input; other assets derive it from their bonds.
    BlastGpu,
}

impl StrengthModel {
    /// Every model, in the order of the C ABI's values.
    pub const ALL: [StrengthModel; 5] = [
        StrengthModel::Bonds,
        StrengthModel::Threshold,
        StrengthModel::LoadPath,
        StrengthModel::ImpactLocal,
        StrengthModel::BlastGpu,
    ];

    /// Whether the model runs on the GPU fracture (`GpuFracture`): every model but
    /// `Bonds`. These need the asset's stress source and the `stress` feature.
    pub fn is_stress(self) -> bool {
        self != StrengthModel::Bonds
    }

    /// The model's name, as the fracture lab and the stress oracle's profiles call it.
    pub fn name(self) -> &'static str {
        match self {
            StrengthModel::Bonds => "bonds",
            StrengthModel::Threshold => "threshold",
            StrengthModel::LoadPath => "load_path",
            StrengthModel::ImpactLocal => "impact_local",
            StrengthModel::BlastGpu => "blast_gpu",
        }
    }

    /// The model named `name` ([`Self::name`]).
    pub fn parse(name: &str) -> Option<StrengthModel> {
        Self::ALL.into_iter().find(|m| m.name() == name)
    }
}

/// How a stress model's fracture runs (`DestructibleDef::fracture`): the same switches,
/// with the same meaning, for every stress model. `None` takes the model's own.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct FractureOptions {
    /// The in-step contact fracture: within each step, after its contacts are made and
    /// before it solves them, a contact closing on a structure faster than the strike
    /// speed has its load solved by the model, its bonds break by that verdict and the
    /// structure splits, so the step solves the striker's contact with the pieces. `None`:
    /// on for `LoadPath`, off for the others.
    pub contact_fracture: Option<bool>,
    /// Strike prediction: a projectile's strike (`World::body_set_projectile`) is
    /// predicted at the end of the step before it and its breaks made before the next
    /// step, so the step meets the pieces. `None`: on, unless the in-step contact fracture
    /// is (it then takes the strikes).
    pub strike_prediction: Option<bool>,
    /// How a predicted strike's breaks are decided. `None`: the model's own (`Analytic`
    /// for `ImpactLocal`, `Hertz` for the others). `LoadPath` with `Analytic` (and strike
    /// prediction on) is the quasi-static load solve and the dynamic impact together.
    /// `BlastGpu` takes `Hertz` or `Radial` (`Analytic` is an error there).
    pub strike: Option<StrikeRule>,
    /// A strike's structural response, `LoadPath` only (an error on another model). `None`:
    /// off. See [`ImpactResponse`].
    pub impact_response: Option<ImpactResponse>,
}

/// A strike's structural response ([`FractureOptions::impact_response`]): what the whole
/// member does when a shot's momentum goes into it, beside the local outcome at the point
/// struck. The impulse the strike leaves in the structure (all of it when the shot stops;
/// what the shot and its plug do not carry on with when it goes through) is a force pulse,
/// solved through the bonds by the load path; a bond breaks under the structure's standing
/// load plus the strike's.
///
/// With `StrikeRule::Analytic` and strike prediction it is what a predicted strike does
/// past the point struck: without it a shot that does not get through breaks nothing
/// beyond its crater, however heavy. With the in-step contact fracture it replaces the
/// contact's static peak.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ImpactResponse {
    pub pulse: ImpactPulse,
    /// A factor on the structural load, percent (100: as computed). A tuning knob, not
    /// physics.
    pub scale_pct: u32,
}

impl Default for ImpactResponse {
    fn default() -> Self {
        ImpactResponse { pulse: ImpactPulse::Dynamic, scale_pct: 100 }
    }
}

/// How the structure takes a strike's force pulse ([`ImpactResponse::pulse`]).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum ImpactPulse {
    /// The pulse's peak force as a static load: a quasi-static solver's treatment of a
    /// contact force. It ignores how long the pulse lasts against how fast the structure
    /// can answer, so a short hard knock counts like a sustained push.
    Static,
    /// The structure's dynamic response: the static solution times the dynamic load factor
    /// of the pulse at the structure's own frequency (Rayleigh's quotient of the solved
    /// shape). A pulse much shorter than the structure's period loads it by its impulse;
    /// a long one by its peak; up to 1.77 times the peak between.
    #[default]
    Dynamic,
    /// No pulse: the hit itself, in the step it happens (in-step contact fracture only). The
    /// struck structures' pieces and what strikes them move by their own short dynamics
    /// through the step (stress-ref `strike_window`), joints holding, softening and breaking
    /// and pieces touching as they go, and all of them leave the step with the speeds that
    /// gave: a striker loses what the breaking and the pushing took. Balls, boxes,
    /// bodies made of several, and flying pieces; a striker of another shape is an error.
    Window,
}

impl ImpactPulse {
    pub const ALL: [ImpactPulse; 3] = [ImpactPulse::Static, ImpactPulse::Dynamic, ImpactPulse::Window];

    pub fn name(self) -> &'static str {
        match self {
            ImpactPulse::Static => "static",
            ImpactPulse::Dynamic => "dynamic",
            ImpactPulse::Window => "window",
        }
    }

    pub fn parse(name: &str) -> Option<ImpactPulse> {
        Self::ALL.into_iter().find(|m| m.name() == name)
    }
}

/// How a predicted strike breaks bonds ([`FractureOptions::strike`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StrikeRule {
    /// Every bond whose share of the impact's Hertz peak force beats its tensile capacity.
    Hertz,
    /// The analytic local impact (`StrengthModel::ImpactLocal`'s): Hertz contact, an
    /// energy ballistic limit with a plug cone, back-face spall, strain-rate strength;
    /// a perforating shot gives up the limit's energy and leaves with its plug.
    Analytic,
    /// Radial damage, the common game rule, kept for comparison: every bond within
    /// `radius_mm` millimetres of the point struck breaks, whatever the shot's speed or
    /// mass and whatever the bond's strength. The radius is the weapon's. Not `Analytic`'s
    /// physics: a setting to show what that rule looks like.
    Radial { radius_mm: u32 },
}

impl StrikeRule {
    /// Radial damage's radius where a host gives none (0.5 m).
    pub const RADIAL_DEFAULT_MM: u32 = 500;
    pub const ALL: [StrikeRule; 3] = [StrikeRule::Hertz, StrikeRule::Analytic, StrikeRule::Radial { radius_mm: Self::RADIAL_DEFAULT_MM }];

    pub fn name(self) -> &'static str {
        match self {
            StrikeRule::Hertz => "hertz",
            StrikeRule::Analytic => "analytic",
            StrikeRule::Radial { .. } => "radial",
        }
    }

    pub fn parse(name: &str) -> Option<StrikeRule> {
        Self::ALL.into_iter().find(|m| m.name() == name)
    }
}

/// How a destructible is anchored to the world.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Anchors {
    /// The asset's world bonds.
    #[default]
    AssetWorldBonds,
    /// None: the whole structure is free.
    None,
}

/// A material's crush parameters (engine/docs/destruction-reactions.md section 1;
/// ScenePack v3 `materials[].crush`; stress-ref `crush::CrushParams`, whose `presets`
/// derive them from compressive strengths with their sources). SI units.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CrushMaterial {
    /// Hydrostatic cap (Pa). > 0.
    pub cap_pressure: f64,
    /// Drucker-Prager intercept at p = 0 (Pa). >= 0.
    pub cohesion: f64,
    /// dq/dp of the cone. >= 0.
    pub friction_slope: f64,
    /// Specific comminution energy (J/m^3). > 0.
    pub crush_energy: f64,
    /// Perzyna viscosity (Pa s). > 0.
    pub crush_viscosity: f64,
}

/// The collision group of every crush particle ([`CrushMass::Particles`]): negative, so
/// two particles never collide. Reserved: a crushing destructible's particles take it in
/// place of its shapes' own group.
pub const CRUSH_PARTICLE_GROUP: i16 = i16::MIN;

/// What becomes of a crushed chunk's mass.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum CrushMass {
    /// Kept: the chunk leaves its structure as `fragments` small rigid boxes (a power of
    /// two, at most 64) inside its volume, carrying its mass and momentum, so its weight
    /// still loads what is below. `budget` fragment bodies are reserved when the
    /// destructible is placed (the engine never allocates during a step); a crush past
    /// them fails the step with an error naming this budget, never a silent drop.
    Conserve { fragments: u32, budget: u32 },
    /// Kept as particles: the chunk becomes about `volume / size³` small spheres (at least
    /// 1, at most `max_per_chunk`, at most 4096) spread through its volume, carrying its
    /// mass and momentum. A particle never rotates and never collides with another
    /// particle (their shapes share the group [`CRUSH_PARTICLE_GROUP`]); it collides with
    /// every other shape the destructible's filter allows, so the crushed wood lands, slides
    /// and rests on what is there and still loads it. `budget` particle bodies are reserved
    /// when the destructible is placed; a crush past them fails the step with an error
    /// naming this budget, never a silent drop.
    ///
    /// `continuous`: a particle has continuous collision while it moves fast
    /// (`BodyDef::ccd_when_fast`), so it never passes through a plank. Those bodies share
    /// the engine's `CCD_BODY_CAP` slots a step (more fails the step); off, a fast
    /// particle may pass through thin shapes.
    Particles {
        size: f32,
        max_per_chunk: u32,
        budget: u32,
        continuous: bool,
    },
    /// Removed (dust): the chunk's mass leaves the simulation. The host draws the dust
    /// from `ChunkCrushed`.
    Remove,
}

impl Default for CrushMass {
    fn default() -> Self {
        CrushMass::Conserve {
            fragments: 4,
            budget: 256,
        }
    }
}

/// Chunk crushing for a `StrengthModel::Threshold` destructible, opt-in
/// (`DestructibleDef::crush`): a chunk hit hard enough (a predicted strike, sustained
/// contact pressure, or the reactions through its bonds) is crushed, reported as
/// `DestructionEvent::ChunkCrushed`, and leaves its structure.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Crush {
    pub mass: CrushMass,
    /// Crush parameters by the stress import's chunk material name, supplying (or
    /// replacing) the import's own (a v3 pack's `materials[].crush`). A chunk whose
    /// material has none never crushes; enabling crushing where no chunk can crush is an
    /// error, never a guessed value.
    pub materials: Vec<(String, CrushMaterial)>,
    /// Crushes one step reports at most (0: 256); more fail the step with an error.
    pub max_per_step: u32,
}

/// A placed destructible (`World::create_destructible`).
#[derive(Clone, Debug, PartialEq)]
pub struct DestructibleDef {
    pub asset: DestructibleAssetId,
    /// Where the asset frame goes in the world.
    pub transform: Transform,
    pub model: StrengthModel,
    /// Multiplies every bond capacity.
    pub strength_scale: f32,
    pub anchors: Anchors,
    /// Start asleep (woken by contact), as the lab does.
    pub asleep: bool,
    pub shape: ShapeDef,
    pub user_data: u64,
    /// Blasts (`World::detonate`) load its exposed chunk faces with the stress oracle's
    /// face pressures (`StrengthModel::Threshold` only). Off by default.
    pub blast_loading: bool,
    /// Threshold model only: support loss (`support_loss.rs`). After a frame's breaks, each
    /// anchored piece's weight flows down its intact bonds to its anchors, and a bond
    /// carrying more than its compressive capacity breaks the next frame, so a structure
    /// whose supports are shot away collapses. Off: the threshold model as the lab runs it.
    pub support_loss: bool,
    /// With `support_loss`: the dynamic factor `k` on the increase of load in a piece whose
    /// supports changed this frame (a sudden loss; `support_loss.rs`): a bond that carried
    /// `before` and carries `after` is held to `before + k (after - before)`, the step
    /// response of a suddenly applied load (which peaks at twice the step undamped). This
    /// amplifies the change of load, not the whole post-loss demand as the linear static
    /// procedure of progressive-collapse guidance does (GSA 2003, UFC 4-023-03: up to 2 on
    /// the gravity load over a removed column). 1 (the default) is the quasi-static flow;
    /// the range is 1 to 2, anything else is an error.
    pub support_loss_dynamic_factor: f32,
    /// Chunk crushing (stress models only); `None`, the default: off, and nothing
    /// differs from a world without it.
    pub crush: Option<Crush>,
    /// The stress model's fracture switches (stress models only).
    pub fracture: FractureOptions,
}

impl DestructibleDef {
    pub fn new(asset: DestructibleAssetId) -> Self {
        Self {
            asset,
            transform: Transform::IDENTITY,
            model: StrengthModel::Bonds,
            strength_scale: 1.0,
            anchors: Anchors::AssetWorldBonds,
            asleep: true,
            shape: ShapeDef {
                update_body_mass: false,
                ..ShapeDef::default()
            },
            user_data: 0,
            blast_loading: false,
            support_loss: false,
            support_loss_dynamic_factor: 1.0,
            crush: None,
            fracture: FractureOptions::default(),
        }
    }
}

crate::handles::handle!(
    /// A placed destructible.
    DestructibleId
);

/// A connected group of chunks: one rigid actor in Blast's terms.
#[derive(Clone, Debug, PartialEq)]
pub struct ActorInfo {
    /// Chunk indices, ascending.
    pub chunks: Vec<u32>,
    /// The bodies those chunks are (one per chunk in the `Bonds` model).
    pub bodies: Vec<BodyId>,
    /// Still bonded to the world.
    pub anchored: bool,
    pub mass: f32,
}

/// An analytic strike's verdict (`StrikeRule::Analytic`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct StrikeReport {
    /// The target's thickness along the shot's path (m).
    pub thickness: f32,
    /// The speed at and above which this shot goes through (m/s), and the speed it leaves
    /// with (Recht and Ipson's; 0 when it does not go through).
    pub ballistic_speed: f32,
    pub residual_speed: f32,
    pub crater: bool,
    pub spall: bool,
    pub perforation: bool,
}

/// What a stress destructible's fracture has decided (`World::destructible_fracture_report`).
#[derive(Clone, Debug, Default, PartialEq)]
pub struct FractureReport {
    /// Analytic strikes by outcome, in all.
    pub bounces: u32,
    pub craters: u32,
    pub spalls: u32,
    pub perforations: u32,
    /// The load path's largest failure index so far (1: a bond at its strength).
    pub peak_utilization: f32,
    /// The in-step contact fracture's strikes solved and the bonds they broke.
    pub contact_strikes: u32,
    pub contact_breaks: u32,
    /// The analytic strikes of the last frame that had one.
    pub strikes: Vec<StrikeReport>,
}

/// Counts for one destructible.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DestructibleStats {
    pub chunks: u32,
    pub bonds: u32,
    pub bonds_intact: u32,
    pub actors: u32,
    /// Chunks crushed (`DestructibleDef::crush`).
    pub crushed: u32,
}

#[derive(Clone)]
pub(crate) struct DestructibleSlot {
    pub generation: u32,
    pub alive: bool,
    pub asset: u32,
    pub user_data: u64,
    pub chunk_bodies: Vec<BodyId>,
    /// Static body world bonds attach to.
    pub anchor_body: Option<BodyId>,
    pub bond_joints: Vec<Option<JointId>>,
    pub bond_intact: Vec<bool>,
    /// Chunk -> actor label (the lowest chunk index in its component).
    pub actor: Vec<u32>,
    pub model: StrengthModel,
    /// The threshold model's fracture slot (`World::fracture`).
    pub threshold: Option<u32>,
    /// Per chunk: crushed (threshold model with crushing).
    pub crushed: Vec<bool>,
}

impl DestructibleSlot {
    fn empty() -> Self {
        Self {
            generation: 0,
            alive: false,
            asset: 0,
            user_data: 0,
            chunk_bodies: Vec::new(),
            anchor_body: None,
            bond_joints: Vec::new(),
            bond_intact: Vec::new(),
            actor: Vec::new(),
            model: StrengthModel::Bonds,
            threshold: None,
            crushed: Vec::new(),
        }
    }
}

impl World {
    /// The fracture lab's bond preloading for an asset: settle one copy on a
    /// ground plane (the asset frame's y = 0, as the lab's scenes stand) with
    /// this world's solver settings and breaking off, until it sleeps (checked
    /// every 60 steps, at most 600). Instances placed afterwards start asleep at
    /// the settled poses. Runs in a helper world on this world's device and
    /// blocks until done. Returns whether it settled. Hosts that must not block
    /// (the browser) run the same settle with [`Self::begin_destructible_preload`].
    pub fn preload_destructible_asset(&mut self, id: DestructibleAssetId) -> anyhow::Result<bool> {
        let Some(mut job) = self.begin_destructible_preload(id)? else {
            return Ok(true);
        };
        loop {
            if let Some(settled) = self.advance_destructible_preload(&mut job, true)? {
                return Ok(settled);
            }
        }
    }

    /// [`Self::preload_destructible_asset`] as a job that never waits: advance it
    /// with [`Self::advance_destructible_preload`] (e.g. once per browser frame)
    /// until it reports done. `None`: the asset has no bonds, nothing to settle.
    pub fn begin_destructible_preload(
        &mut self,
        id: DestructibleAssetId,
    ) -> anyhow::Result<Option<DestructiblePreload>> {
        let mut desc = self.destructible_asset(id)?.clone();
        if desc.bonds.is_empty() {
            return Ok(None);
        }
        desc.preload = None;
        let shapes: usize = desc.chunks.iter().map(|c| c.shapes.len()).sum();
        let hull_vertices: usize = desc
            .chunks
            .iter()
            .flat_map(|c| &c.shapes)
            .map(|g| match g {
                Geometry::Hull { hull, .. } => hull.vertices.len(),
                _ => 0,
            })
            .sum();
        let n = desc.chunks.len() as u32;
        let colliders = shapes as u32 + 8;
        let contacts = (colliders * 64).max(32_768);
        let def = crate::WorldDef {
            capacity: engine_schema::WorldCapacity {
                max_bodies: n + 8,
                max_colliders: colliders,
                max_contacts: contacts,
                max_joints: desc.bonds.len() as u32 + 8,
                max_candidates: contacts * 2,
                max_colors: 32,
                max_commands: 64,
                max_hull_vertices: (hull_vertices as u32 + 64).max(1024),
            },
            ..crate::WorldDef::default()
        };
        let gpu = crate::GpuContext::Shared {
            info: self.adapter.clone(),
            device: self.sim.device().clone(),
            queue: self.sim.queue().clone(),
        };
        let mut helper = World::new(gpu, &def)?;
        let mut params = self.sim.params();
        params.flags |= engine_fracture::scene::FLAG_BOND_PRELOAD;
        helper.sim.set_params(params);
        let ground = helper.create_body(&BodyDef::default())?;
        helper.create_shape(
            ground,
            &ShapeDef::default(),
            Geometry::Plane {
                normal: [0.0, 1.0, 0.0],
                offset: 0.0,
            },
        )?;
        let asset = helper.create_destructible_asset(&desc)?;
        let placed = helper.create_destructible(&DestructibleDef {
            asleep: false,
            ..DestructibleDef::new(asset)
        })?;
        Ok(Some(DestructiblePreload {
            asset: id,
            desc,
            helper: Box::new(helper),
            placed,
            steps: 0,
        }))
    }

    /// Advance a preload job: steps of 4, the awake count of each 4th step checked
    /// as [`Self::preload_destructible_asset`] does. Without `block` it never waits:
    /// it takes the steps a free readback slot allows and returns `None` until the
    /// settle is decided; then the asset's preload is set (instances placed from
    /// now on start at the settled poses) and it returns whether it settled.
    pub fn advance_destructible_preload(
        &mut self,
        job: &mut DestructiblePreload,
        block: bool,
    ) -> anyhow::Result<Option<bool>> {
        anyhow::ensure!(
            self.destructible_asset(job.asset).is_ok(),
            "preload of an unknown asset"
        );
        let helper = &mut job.helper;
        // Steps of 4, each round's awake count read from its last step's frame.
        loop {
            let taken = helper.step_count() as u32;
            if taken < job.steps + 4 {
                if !block && !helper.can_step_without_waiting() {
                    helper.poll()?;
                    return Ok(None);
                }
                helper.step()?;
                continue;
            }
            let frames = if block {
                helper.poll_blocking()?
            } else {
                helper.poll()?
            };
            // The round's last step (0-based index steps + 3).
            let last = u64::from(job.steps) + 3;
            let Some(awake) = frames
                .iter()
                .find(|f| f.step == last)
                .map(|f| f.counters.map_or(0, |c| c.awake_count))
            else {
                anyhow::ensure!(!block, "preload: the frame of step {last} did not arrive");
                return Ok(None);
            };
            job.steps += 4;
            if Scene::preload_done(job.steps, awake) {
                let n = job.desc.chunks.len() as u32;
                let body_poses = (0..n)
                    .map(|k| {
                        let body = helper.destructible_chunk_body(job.placed, k)?;
                        // Blocking: the GPU's state. Otherwise the last frame's pose
                        // (every awake body reports each step: the same values).
                        if block {
                            return Ok(helper.read_body_state(body)?.transform);
                        }
                        Ok(match helper.body_transform(body)? {
                            Some(t) => t,
                            None => helper.body_initial_transform(body)?,
                        })
                    })
                    .collect::<anyhow::Result<Vec<_>>>()?;
                let mut desc = job.desc.clone();
                desc.preload = Some(Preload {
                    body_poses,
                    steps: job.steps,
                    settled: awake == 0,
                });
                self.assets[job.asset.0 as usize] = Arc::new(desc);
                return Ok(Some(awake == 0));
            }
        }
    }

    /// Register an asset (validated; shared by every instance of it).
    pub fn create_destructible_asset(
        &mut self,
        desc: &DestructibleAssetDesc,
    ) -> anyhow::Result<DestructibleAssetId> {
        desc.validate()?;
        self.assets.push(Arc::new(desc.clone()));
        Ok(DestructibleAssetId(self.assets.len() as u32 - 1))
    }

    pub fn destructible_asset(
        &self,
        id: DestructibleAssetId,
    ) -> anyhow::Result<&DestructibleAssetDesc> {
        self.assets
            .get(id.0 as usize)
            .map(|a| a.as_ref())
            .ok_or_else(|| anyhow::anyhow!("unknown destructible asset {}", id.0))
    }

    /// Place a destructible: one body per chunk (body origin = the instance
    /// frame), its shapes, and its bonds.
    pub fn create_destructible(&mut self, def: &DestructibleDef) -> anyhow::Result<DestructibleId> {
        def.shape.validate()?;
        anyhow::ensure!(
            !def.support_loss || def.model.is_stress(),
            "support_loss is a capability of the stress models (the Threshold strength model and LoadPath, ImpactLocal, BlastGpu); the Bonds model carries weight in its joints"
        );
        let k = def.support_loss_dynamic_factor;
        anyhow::ensure!(
            (1.0..=2.0).contains(&k),
            "support_loss_dynamic_factor {k} is outside 1 to 2 (1: quasi-static; 2: an undamped sudden load's peak)"
        );
        anyhow::ensure!(
            k == 1.0 || def.support_loss,
            "support_loss_dynamic_factor {k} needs support_loss (it scales the support-loss flow)"
        );
        anyhow::ensure!(
            def.crush.is_none() || def.model.is_stress(),
            "DestructibleDef::crush needs a stress model (StrengthModel::Threshold, LoadPath, ImpactLocal or BlastGpu)"
        );
        let asset = self
            .assets
            .get(def.asset.0 as usize)
            .cloned()
            .ok_or_else(|| anyhow::anyhow!("unknown destructible asset {}", def.asset.0))?;
        if def.model.is_stress() {
            return self.create_threshold_destructible(def, asset);
        }
        anyhow::ensure!(
            !def.blast_loading,
            "blast_loading needs a stress model (Threshold, LoadPath, ImpactLocal or BlastGpu); the {:?} model has no blast loads",
            def.model
        );
        anyhow::ensure!(
            def.fracture == FractureOptions::default(),
            "DestructibleDef::fracture sets a stress model's fracture; the {:?} model has none",
            def.model
        );
        let instance = def.transform;
        let body_defs: Vec<BodyDef> = asset
            .chunks
            .iter()
            .enumerate()
            .map(|(k, c)| {
                let start = match &asset.preload {
                    Some(p) => compose(instance, p.body_poses[k]),
                    None => instance,
                };
                (c, start)
            })
            .map(|(c, start)| BodyDef {
                body_type: if c.mass > 0.0 {
                    BodyType::Dynamic
                } else {
                    BodyType::Static
                },
                position: start.position,
                rotation: start.rotation,
                is_awake: !def.asleep && asset.preload.is_none(),
                user_data: def.user_data,
                ..BodyDef::default()
            })
            .collect();
        let bodies = self.create_bodies(&body_defs)?;
        let shape = ShapeDef {
            update_body_mass: false,
            ..def.shape.clone()
        };
        for (c, &id) in asset.chunks.iter().zip(&bodies) {
            let b = id.index() as usize;
            if c.mass > 0.0 {
                let frame = SolverFrame {
                    center: Vec3::from(c.pose.position),
                    axes: Quat::from_array(c.pose.rotation).normalize(),
                };
                let r = Mat3::from_quat(frame.axes);
                let tensor = r * Mat3::from_diagonal(Vec3::from(c.inertia)) * r.transpose();
                let mass = MassData {
                    mass: c.mass,
                    center: c.pose.position,
                    rotational_inertia: tensor.to_cols_array_2d(),
                };
                self.set_mass_frame(b, Some(mass), frame, Vec3::from(c.inertia))?;
            }
            // Shapes are given in the chunk's principal frame; the body frame
            // is the asset frame.
            let pose = c.pose;
            for g in &c.shapes {
                let placed = match g {
                    Geometry::Sphere { center, radius } => Geometry::Sphere {
                        center: compose(pose, Transform::new(*center, [0.0, 0.0, 0.0, 1.0]))
                            .position,
                        radius: *radius,
                    },
                    Geometry::Capsule {
                        center,
                        radius,
                        half_len,
                    } if pose.rotation == [0.0, 0.0, 0.0, 1.0] => Geometry::Capsule {
                        center: compose(pose, Transform::new(*center, [0.0, 0.0, 0.0, 1.0]))
                            .position,
                        radius: *radius,
                        half_len: *half_len,
                    },
                    Geometry::Capsule { .. } => {
                        return unsupported("rotated capsule chunks");
                    }
                    Geometry::Plane { .. } => return unsupported("plane chunks"),
                    Geometry::HeightField { .. } => return unsupported("heightfield chunks"),
                    Geometry::Box { half, transform } => Geometry::Box {
                        half: *half,
                        transform: compose(pose, *transform),
                    },
                    Geometry::Hull { hull, transform } => Geometry::Hull {
                        hull: hull.clone(),
                        transform: compose(pose, *transform),
                    },
                };
                self.create_shape(id, &shape, placed)?;
            }
        }
        let anchor_body = if def.anchors == Anchors::AssetWorldBonds
            && asset.bonds.iter().any(|b| b.b.is_none())
        {
            Some(self.create_body(&BodyDef {
                position: instance.position,
                rotation: instance.rotation,
                user_data: def.user_data,
                ..BodyDef::default()
            })?)
        } else {
            None
        };
        let index = match self.destructibles.iter().position(|d| !d.alive) {
            Some(i) => i,
            None => {
                self.destructibles.push(DestructibleSlot::empty());
                self.destructibles.len() - 1
            }
        };
        let mut bond_joints = Vec::with_capacity(asset.bonds.len());
        for (k, bond) in asset.bonds.iter().enumerate() {
            let a = bodies[bond.a as usize].index() as usize;
            let b = match (bond.b, anchor_body) {
                (Some(x), _) => bodies[x as usize].index() as usize,
                (None, Some(anchor)) => anchor.index() as usize,
                (None, None) => {
                    bond_joints.push(None);
                    continue;
                }
            };
            let s = def.strength_scale;
            // The bond's penalties run normal, u, v, about u, about v, about normal; the D6
            // bond rows normal, u, v, about normal, about u, about v (as the lab's planner).
            let p = bond.stiffness;
            let spec = BondSpec {
                k: [p[0], p[1], p[2], p[5], p[3], p[4]],
                strength: bond.strength.map(|x| x * s),
            };
            let desc = JointDesc::bond(
                0,
                0,
                Vec3::from(bond.anchor_a),
                Vec3::from(bond.anchor_b),
                Vec3::from(bond.normal),
                Vec3::from(bond.frame_u),
                Quat::from_array(bond.rest),
                spec,
            );
            let joint = self.add_joint_solver(desc, a, b, def.user_data);
            self.bond_owner
                .insert(joint.index(), (index as u32, k as u32));
            bond_joints.push(Some(joint));
        }
        let n = asset.chunks.len();
        let slot = &mut self.destructibles[index];
        slot.generation = slot.generation.wrapping_add(1).max(1);
        slot.alive = true;
        slot.asset = def.asset.0;
        slot.user_data = def.user_data;
        slot.chunk_bodies = bodies;
        slot.anchor_body = anchor_body;
        slot.bond_intact = bond_joints.iter().map(|j| j.is_some()).collect();
        slot.bond_joints = bond_joints;
        slot.actor = vec![0; n];
        slot.model = StrengthModel::Bonds;
        slot.threshold = None;
        let id = DestructibleId::new(index as u32, slot.generation);
        let actors = self.actors(index);
        self.destructibles[index].actor = actors;
        Ok(id)
    }

    #[cfg(feature = "stress")]
    fn create_threshold_destructible(
        &mut self,
        def: &DestructibleDef,
        asset: Arc<DestructibleAssetDesc>,
    ) -> anyhow::Result<DestructibleId> {
        let index = match self.destructibles.iter().position(|d| !d.alive) {
            Some(i) => i,
            None => {
                self.destructibles.push(DestructibleSlot::empty());
                self.destructibles.len() - 1
            }
        };
        self.create_threshold(def, asset, index)?;
        let slot = &mut self.destructibles[index];
        slot.generation = slot.generation.wrapping_add(1).max(1);
        slot.alive = true;
        slot.asset = def.asset.0;
        slot.user_data = def.user_data;
        slot.anchor_body = None;
        slot.actor = crate::threshold::actor_labels(
            &slot
                .chunk_bodies
                .iter()
                .map(|b| b.index())
                .collect::<Vec<_>>(),
        );
        Ok(DestructibleId::new(index as u32, slot.generation))
    }

    #[cfg(not(feature = "stress"))]
    fn create_threshold_destructible(
        &mut self,
        _def: &DestructibleDef,
        _asset: Arc<DestructibleAssetDesc>,
    ) -> anyhow::Result<DestructibleId> {
        unsupported("the stress strength models without the engine-world `stress` feature")
    }

    /// Remove a destructible: its bodies, shapes and bonds.
    pub fn destroy_destructible(&mut self, id: DestructibleId) -> anyhow::Result<()> {
        let i = self.live_destructible(id)?;
        #[cfg(feature = "stress")]
        if let Some(k) = self.destructibles[i].threshold.take() {
            let slot = &mut self.destructibles[i];
            slot.alive = false;
            slot.chunk_bodies.clear();
            return self.destroy_threshold(k as usize);
        }
        let slot = &mut self.destructibles[i];
        slot.alive = false;
        let bodies = std::mem::take(&mut slot.chunk_bodies);
        let anchor = slot.anchor_body.take();
        for j in std::mem::take(&mut slot.bond_joints).into_iter().flatten() {
            self.bond_owner.remove(&j.index());
        }
        let all: Vec<BodyId> = bodies.into_iter().chain(anchor).collect();
        self.destroy_bodies(&all)
    }

    pub fn destructible_is_valid(&self, id: DestructibleId) -> bool {
        self.live_destructible(id).is_ok()
    }

    /// The body chunk `chunk` currently belongs to.
    /// Every chunk's body, in chunk order.
    pub(crate) fn destructible_bodies(&self, id: DestructibleId) -> anyhow::Result<Vec<BodyId>> {
        Ok(self.destructibles[self.live_destructible(id)?].chunk_bodies.clone())
    }

    pub fn destructible_chunk_body(
        &self,
        id: DestructibleId,
        chunk: u32,
    ) -> anyhow::Result<BodyId> {
        let d = &self.destructibles[self.live_destructible(id)?];
        d.chunk_bodies
            .get(chunk as usize)
            .copied()
            .ok_or_else(|| anyhow::anyhow!("chunk {chunk} out of range"))
    }

    /// Whether a bond is intact as of the last polled frame (both models).
    pub fn destructible_bond_intact(&self, id: DestructibleId, bond: u32) -> anyhow::Result<bool> {
        let d = &self.destructibles[self.live_destructible(id)?];
        d.bond_intact
            .get(bond as usize)
            .copied()
            .ok_or_else(|| anyhow::anyhow!("bond {bond} out of range"))
    }

    /// The joint a `Bonds`-model bond is (`None`: a world bond placed without anchors,
    /// or the threshold model, whose bonds are no joints). Its index is the joint's slot
    /// in the sim's joint records, where a renderer reads its broken flag.
    pub fn destructible_bond_joint(
        &self,
        id: DestructibleId,
        bond: u32,
    ) -> anyhow::Result<Option<JointId>> {
        let d = &self.destructibles[self.live_destructible(id)?];
        if d.model != StrengthModel::Bonds {
            return Ok(None);
        }
        d.bond_joints
            .get(bond as usize)
            .copied()
            .ok_or_else(|| anyhow::anyhow!("bond {bond} out of range"))
    }

    /// The chunk's fixed transform relative to its body (render contract:
    /// chunk world transform = body transform * this). Identity in both
    /// models: every body origin is the instance frame (in `Threshold`, every
    /// piece's too) and chunk meshes are authored in the asset frame.
    pub fn destructible_chunk_local(
        &self,
        id: DestructibleId,
        chunk: u32,
    ) -> anyhow::Result<Transform> {
        let d = &self.destructibles[self.live_destructible(id)?];
        anyhow::ensure!(
            (chunk as usize) < d.chunk_bodies.len(),
            "chunk {chunk} out of range"
        );
        Ok(Transform::IDENTITY)
    }

    /// The glTF node that renders a chunk, if the asset has one.
    pub fn destructible_chunk_node(
        &self,
        id: DestructibleId,
        chunk: u32,
    ) -> anyhow::Result<Option<u32>> {
        let d = &self.destructibles[self.live_destructible(id)?];
        #[cfg(feature = "stress")]
        if let Some(k) = d.threshold {
            return self.threshold_chunk_node(k as usize, chunk);
        }
        Ok(self.assets[d.asset as usize]
            .chunks
            .get(chunk as usize)
            .ok_or_else(|| anyhow::anyhow!("chunk {chunk} out of range"))?
            .node)
    }

    /// A chunk's pose in its body's frame: its centre of mass and principal axes in the asset
    /// (every chunk body's origin is the destructible's frame). A host drawing a pack node's
    /// collider draws it at body transform × [`Self::destructible_chunk_node_frame`] instead:
    /// a hull's points are in its node's frame, not this one.
    /// The frame a pack chunk's node is drawn in, in its body's frame: the frame its pack
    /// collider's points (or a box's centre and axes) are given in. A chunk not from a pack
    /// has none: its pose.
    pub fn destructible_chunk_node_frame(&self, id: DestructibleId, chunk: u32) -> anyhow::Result<Transform> {
        let d = &self.destructibles[self.live_destructible(id)?];
        let c = self.assets[d.asset as usize]
            .chunks
            .get(chunk as usize)
            .ok_or_else(|| anyhow::anyhow!("chunk {chunk} out of range"))?;
        Ok(c.node_frame.unwrap_or(c.pose))
    }

    pub fn destructible_chunk_pose(&self, id: DestructibleId, chunk: u32) -> anyhow::Result<Transform> {
        let d = &self.destructibles[self.live_destructible(id)?];
        Ok(self.assets[d.asset as usize]
            .chunks
            .get(chunk as usize)
            .ok_or_else(|| anyhow::anyhow!("chunk {chunk} out of range"))?
            .pose)
    }

    /// The actor (connected chunks) a chunk is part of now.
    pub fn destructible_actor_of(
        &self,
        id: DestructibleId,
        chunk: u32,
    ) -> anyhow::Result<ActorInfo> {
        let i = self.live_destructible(id)?;
        let d = &self.destructibles[i];
        #[cfg(feature = "stress")]
        if let Some(k) = d.threshold {
            return self.threshold_actor(k as usize, chunk);
        }
        let label = *d
            .actor
            .get(chunk as usize)
            .ok_or_else(|| anyhow::anyhow!("chunk {chunk} out of range"))?;
        let chunks: Vec<u32> = (0..d.actor.len() as u32)
            .filter(|&c| d.actor[c as usize] == label)
            .collect();
        Ok(self.actor_info(i, chunks))
    }

    pub fn destructible_stats(&self, id: DestructibleId) -> anyhow::Result<DestructibleStats> {
        let d = &self.destructibles[self.live_destructible(id)?];
        // A crushed chunk is no actor.
        let crushed = |c: usize| d.crushed.get(c).copied().unwrap_or(false);
        let mut labels: Vec<u32> = (0..d.actor.len())
            .filter(|&c| !crushed(c))
            .map(|c| d.actor[c])
            .collect();
        labels.sort_unstable();
        labels.dedup();
        Ok(DestructibleStats {
            chunks: d.chunk_bodies.len() as u32,
            bonds: d.bond_joints.len() as u32,
            bonds_intact: d.bond_intact.iter().filter(|&&b| b).count() as u32,
            actors: labels.len() as u32,
            crushed: d.crushed.iter().filter(|&&c| c).count() as u32,
        })
    }

    pub(crate) fn live_destructible(&self, id: DestructibleId) -> anyhow::Result<usize> {
        let i = id.index() as usize;
        match self.destructibles.get(i) {
            Some(d) if d.alive && d.generation == id.generation() => Ok(i),
            _ => Err(crate::StaleHandle("destructible", id.to_bits()).into()),
        }
    }

    fn actor_info(&self, i: usize, chunks: Vec<u32>) -> ActorInfo {
        let d = &self.destructibles[i];
        let asset = &self.assets[d.asset as usize];
        let anchored = self.anchored(i);
        ActorInfo {
            bodies: chunks.iter().map(|&c| d.chunk_bodies[c as usize]).collect(),
            anchored: chunks.iter().any(|&c| anchored[c as usize]),
            mass: chunks.iter().map(|&c| asset.chunks[c as usize].mass).sum(),
            chunks,
        }
    }

    /// Per chunk: still connected to the world through intact bonds (or
    /// static itself).
    fn anchored(&self, i: usize) -> Vec<bool> {
        let d = &self.destructibles[i];
        let asset = &self.assets[d.asset as usize];
        let mut seed = vec![false; asset.chunks.len()];
        for (c, chunk) in asset.chunks.iter().enumerate() {
            seed[c] = chunk.mass == 0.0;
        }
        for (k, b) in asset.bonds.iter().enumerate() {
            if b.b.is_none() && d.bond_intact[k] {
                seed[b.a as usize] = true;
            }
        }
        let label = &d.actor;
        let mut anchored_labels: Vec<u32> = (0..seed.len())
            .filter(|&c| seed[c])
            .map(|c| label[c])
            .collect();
        anchored_labels.sort_unstable();
        (0..seed.len())
            .map(|c| anchored_labels.binary_search(&label[c]).is_ok())
            .collect()
    }

    /// Connected components over intact chunk-chunk bonds: each chunk's
    /// label is the lowest chunk index in its component.
    fn actors(&self, i: usize) -> Vec<u32> {
        let d = &self.destructibles[i];
        let asset = &self.assets[d.asset as usize];
        let n = asset.chunks.len();
        let mut parent: Vec<u32> = (0..n as u32).collect();
        fn find(p: &mut [u32], mut x: u32) -> u32 {
            while p[x as usize] != x {
                p[x as usize] = p[p[x as usize] as usize];
                x = p[x as usize];
            }
            x
        }
        for (k, b) in asset.bonds.iter().enumerate() {
            if let (true, Some(other)) = (d.bond_intact[k], b.b) {
                let (ra, rb) = (find(&mut parent, b.a), find(&mut parent, other));
                if ra != rb {
                    parent[ra.max(rb) as usize] = ra.min(rb);
                }
            }
        }
        (0..n as u32).map(|c| find(&mut parent, c)).collect()
    }

    /// Turn this frame's broken bond joints into destruction events: one
    /// `BondsBroken` per destructible, and a `Split` for every actor that came
    /// apart. Non-bond joint breaks pass through unchanged.
    pub(crate) fn destruction_events(
        &mut self,
        broken: Vec<DestructionEvent>,
    ) -> Vec<DestructionEvent> {
        let mut out = Vec::new();
        let mut by_destructible: Vec<(u32, Vec<u32>)> = Vec::new();
        for e in broken {
            if let DestructionEvent::JointBroke { joint, .. } = &e {
                if let Some(&(d, bond)) = self.bond_owner.get(&joint.index()) {
                    match by_destructible.iter_mut().find(|x| x.0 == d) {
                        Some(x) => x.1.push(bond),
                        None => by_destructible.push((d, vec![bond])),
                    }
                    continue;
                }
            }
            out.push(e);
        }
        for (d, mut bonds) in by_destructible {
            let i = d as usize;
            if !self.destructibles[i].alive {
                continue;
            }
            bonds.sort_unstable();
            bonds.dedup();
            for &b in &bonds {
                self.destructibles[i].bond_intact[b as usize] = false;
            }
            let id = DestructibleId::new(d, self.destructibles[i].generation);
            out.push(DestructionEvent::BondsBroken {
                destructible: id,
                bonds: bonds.clone(),
                cause: crate::BreakCause::Stress,
            });
            let before = self.destructibles[i].actor.clone();
            let anchored_before = self.anchored(i);
            let after = self.actors(i);
            self.destructibles[i].actor = after.clone();
            let mut parents: Vec<u32> = bonds
                .iter()
                .map(|&b| {
                    before[self.assets[self.destructibles[i].asset as usize].bonds[b as usize].a
                        as usize]
                })
                .collect();
            parents.sort_unstable();
            parents.dedup();
            for parent in parents {
                let members: Vec<u32> = (0..before.len() as u32)
                    .filter(|&c| before[c as usize] == parent)
                    .collect();
                let mut labels: Vec<u32> = members.iter().map(|&c| after[c as usize]).collect();
                labels.sort_unstable();
                labels.dedup();
                if labels.len() < 2 {
                    continue;
                }
                let asset = self.assets[self.destructibles[i].asset as usize].clone();
                let slot = &self.destructibles[i];
                let parent_info = ActorInfo {
                    bodies: members
                        .iter()
                        .map(|&c| slot.chunk_bodies[c as usize])
                        .collect(),
                    anchored: members.iter().any(|&c| anchored_before[c as usize]),
                    mass: members.iter().map(|&c| asset.chunks[c as usize].mass).sum(),
                    chunks: members.clone(),
                };
                let children = labels
                    .iter()
                    .map(|&l| {
                        let chunks: Vec<u32> = members
                            .iter()
                            .copied()
                            .filter(|&c| after[c as usize] == l)
                            .collect();
                        self.actor_info(i, chunks)
                    })
                    .collect();
                out.push(DestructionEvent::Split {
                    destructible: id,
                    parent: parent_info,
                    children,
                });
            }
        }
        out
    }
}

fn compose(a: Transform, b: Transform) -> Transform {
    let q = a.q();
    Transform::new(
        (a.p() + q * b.p()).to_array(),
        (q * b.q()).normalize().to_array(),
    )
}
