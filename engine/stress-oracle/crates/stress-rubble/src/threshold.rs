//! The threshold profile's world on the GPU alone (engine/docs/stress-threshold-gpu.md):
//! rubble steps, its contacts become chunk loads (stress-gpu `EngineIngest`), and bonds
//! break and bodies split in place (stress-gpu `GpuFracture`), one submission a frame and
//! nothing read back. The host sets it up once and then only launches shots and, when it
//! wants them, reads counters a frame or more late without waiting ([`ThresholdWorld::poll`]).
//!
//! Set-up: the scene's world (stress-ref, once) gives the clusters as engine bodies;
//! rubble cooks them (`create_body`: one collider per chunk part). Then every other body a
//! split can make gets an inert slot, and every shot its parked sphere, so the engine's
//! body and collider counts never change again.

use std::collections::HashMap;

use engine_schema::BodyState;
use stress_gpu::fracture::{self, FractureTables, GpuFracture, INFO_SUPPORT};
use stress_gpu::gpu::Gpu;
use stress_gpu::ingest::{ColliderInfo, EngineIngest, KIND_BODY, KIND_STATIC, NONE};
use stress_ref::capability::{LoadModel, Profile, PulseModel, StrikeModel};
use stress_ref::engine::{BodyGeometry, BodyKey, EngineBody, RigidEngine};
use stress_ref::math::{Pose, Quat, Vec3};
use stress_ref::scene::{ImpactorDesc, Scene, Support};

use crate::{to_rubble, Owner, RubbleEngine};

/// The shots a world holds (the fracture lab's 16).
pub const SHOTS: usize = 16;

/// How a fracture world is made, beyond its profile ([`ThresholdWorld::with_options`]).
#[derive(Clone, Copy, Debug, Default)]
pub struct FractureOptions {
    /// The in-step contact fracture on or off (`None`: the profile's own,
    /// `Profile::contact_fracture`).
    pub contact: Option<bool>,
    /// The shots as rubble TOI CCD bodies (`RubbleEngine::set_toi_ccd`; `None`: when the
    /// in-step contact fracture is on). Off, a shot faster than a wall's thickness per step
    /// can pass through it with no contact.
    pub toi_ccd: Option<bool>,
    /// Chunk crushing ([`ThresholdWorld::new_with_crush`]).
    pub crush: bool,
    /// Strike prediction on or off (`None`: on unless the in-step contact fracture is,
    /// which then takes the strikes). `STRESS_THRESHOLD_STRIKE=0` turns it off (a
    /// measurement).
    pub strike_prediction: Option<bool>,
    /// How a predicted strike's breaks are decided (`None`: the profile's own,
    /// `Profile::fracture_models`). The load model stays the profile's: `load_path` with
    /// `StrikeModel::Analytic` is the load path and the analytic local impact together.
    /// Not `blast_gpu`'s (an error).
    pub strike: Option<StrikeModel>,
    /// A strike's structural response through the load path (`None`: off;
    /// `capability::ImpactResponse`). Load-path profiles only (an error otherwise).
    pub impact_response: Option<stress_ref::capability::ImpactResponse>,
}

/// The fracture models a profile runs, with a world's options resolved: the one place a
/// profile's settings are decided, for `ThresholdWorld` and rubble's `World` alike.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ProfileSetup {
    pub profile: Profile,
    pub load_model: LoadModel,
    pub strike_model: StrikeModel,
    /// A strike's structural response (`FractureOptions::impact_response`).
    pub impact_response: Option<stress_ref::capability::ImpactResponse>,
    /// The in-step contact fracture's sweeps (0: off).
    pub contact_sweeps: u32,
    /// Whether a strike is predicted at the end of the frame before it.
    pub predict_strikes: bool,
}

impl ProfileSetup {
    /// `profile`'s models with `options` (its contact fracture and strike prediction; the
    /// profile's own where `None`, then the environment's measurement overrides).
    pub fn new(profile: Profile, options: &FractureOptions) -> Result<ProfileSetup, String> {
        if !matches!(profile, Profile::Threshold | Profile::LoadPath | Profile::ImpactLocal | Profile::BlastGpu) {
            return Err(format!("the fracture world runs threshold, load_path, impact_local or blast_gpu, not {}", profile.name()));
        }
        let (load_model, mut strike_model) = profile.fracture_models()?;
        if let Some(s) = options.strike {
            if profile == Profile::BlastGpu && matches!(s, StrikeModel::Analytic { .. }) {
                return Err("blast_gpu takes the Hertz or the radial strike, not the analytic one (its tables are the load path's)".into());
            }
            if let StrikeModel::Radial { radius_mm: 0 } = s {
                return Err("radial damage needs a radius above 0".into());
            }
            strike_model = s;
        }
        let contact_sweeps = match (options.contact, profile.contact_fracture()?) {
            (Some(false), _) => 0,
            (Some(true), 0) => stress_ref::capability::CONTACT_SWEEPS,
            (_, n) => n,
        };
        let strike_off = std::env::var("STRESS_THRESHOLD_STRIKE").is_ok_and(|v| v == "0");
        let predict_strikes = options.strike_prediction.unwrap_or(contact_sweeps == 0) && !strike_off;
        if options.impact_response.is_some() && (profile != Profile::LoadPath || load_model == LoadModel::Threshold) {
            return Err(format!("a strike's structural response is solved by the load path: the load_path profile, not {}", profile.name()));
        }
        Ok(ProfileSetup { profile, load_model, strike_model, impact_response: options.impact_response, contact_sweeps, predict_strikes })
    }

    /// Whether the tables need the per-bond and per-chunk records beyond the threshold
    /// rule's (`FractureTables::ext`): the load path, the analytic strike.
    pub fn needs_ext(&self) -> bool {
        self.load_model != LoadModel::Threshold || matches!(self.strike_model, StrikeModel::Analytic { .. })
    }

    /// Whether every one of the profile's records can be appended to a running fracture
    /// (`GpuFracture::append`): only the threshold rule's, with no in-step contact
    /// fracture (whose strike geometry and contact rows are laid out when it is made).
    pub fn appendable(&self) -> bool {
        !self.needs_ext() && self.contact_sweeps == 0 && self.profile != Profile::BlastGpu
    }
}

/// Blast's graph over a fracture's chunks and bonds, index for index (`blast_gpu`), as its
/// parts: several structures' graphs concatenate ([`BlastInputs::append`]).
#[derive(Clone, Debug, Default)]
pub struct BlastInputs {
    pub nodes: Vec<stress_ref::blast_bond::BlastNode>,
    pub bonds: Vec<stress_ref::blast_bond::BlastBond>,
    pub materials: Vec<stress_ref::blast_bond::BlastMaterial>,
}

impl BlastInputs {
    /// `other` after these: its nodes from `nodes.len()` on, its materials after these.
    pub fn append(&mut self, other: &BlastInputs) {
        let (n, m) = (self.nodes.len(), self.materials.len());
        self.nodes.extend(other.nodes.iter().copied());
        self.bonds.extend(other.bonds.iter().map(|b| {
            let mut b = *b;
            b.nodes = [b.nodes[0] + n, b.nodes[1] + n];
            b.material += m;
            b
        }));
        self.materials.extend(other.materials.iter().copied());
    }

    /// The solver's graph (the profile's Blast settings).
    pub fn graph(&self) -> Result<(stress_ref::blast_bond::BlastGraph, Vec<stress_ref::blast_bond::BlastMaterial>), String> {
        let graph = stress_ref::blast_bond::BlastGraph::new(self.nodes.clone(), self.bonds.clone(), blast_settings()?)?;
        Ok((graph, self.materials.clone()))
    }

    /// The fracture's Blast frame (`GpuFracture::set_blast`), gravity in the stress frame.
    pub fn frame(&self, gpu: &Gpu, gravity: [f64; 3]) -> Result<stress_gpu::blast::BlastFrame, String> {
        let (graph, materials) = self.graph()?;
        Ok(stress_gpu::blast::BlastFrame::new(gpu, graph, materials, Vec3::from_array(gravity)))
    }
}

/// A profile's records on fracture tables whose threshold-rule records are made: `t`'s
/// chunks (`chunk_of`'s order), info, geometry, chunk bodies, and bonds (`bond_source`'s
/// order: each table bond's (structure, bond) in `m`). Sets the load and strike models and
/// what they read (the load path's and analytic strike's tables, the load path's warm
/// start, gravity, the contact fracture's sweeps), and returns Blast's graph for
/// `blast_gpu`. The one source of a profile's fracture set-up: `ThresholdWorld` and rubble's
/// `World` both call it.
#[allow(clippy::too_many_arguments)]
pub fn apply_profile(t: &mut FractureTables, setup: &ProfileSetup, scene: &Scene, m: &stress_ref::solver::ReferenceSolver, chunk_of: &[(usize, usize)], bond_source: &[(usize, usize)], max_contacts: u32) -> Result<Option<BlastInputs>, String> {
    if t.bonds.len() != bond_source.len() || t.chunks.len() != chunk_of.len() {
        return Err(format!("profile set-up: {} bonds and {} chunks for {} bond sources and {} chunk sources", t.bonds.len(), t.chunks.len(), bond_source.len(), chunk_of.len()));
    }
    t.load_model = setup.load_model;
    t.strike_model = setup.strike_model;
    t.impact_response = setup.impact_response;
    t.contact_sweeps = setup.contact_sweeps;
    t.max_contacts = max_contacts;
    // The load path takes each impact's mean over the frame (a load, as Blast's solver
    // takes it); the contact test its peak.
    t.impact_peak = setup.load_model == LoadModel::Threshold;
    t.gravity = scene.gravity.map(|g| g as f32);
    let bond_data: Vec<&stress_ref::solver::RtBond> = bond_source.iter().map(|&(s, i)| &m.bonds[s][i]).collect();
    t.ext = Default::default();
    t.window = None;
    t.lp_init = Vec::new();
    if setup.needs_ext() {
        let mut materials = stress_gpu::joint::MaterialTable::default();
        for b in &bond_data {
            let g = &b.geometry;
            let law = stress_gpu::joint::bond_law(g, &b.stiffness, &b.strength, b.rebar.as_ref(), b.weibull, materials.index(&b.strength));
            let v = |x: Vec3| [x.x as f32, x.y as f32, x.z as f32, 0.0];
            let u = |w: [u32; 4]| w.map(f32::from_bits);
            t.ext.bonds.push([v(g.centroid), v(g.normal), v(g.t1), law.geom0, law.geom1, law.stiff0, law.stiff1, law.rebar0, law.rebar1, u(law.ids)]);
        }
        build_ext(t, chunk_of, m, scene, &bond_data, materials);
    }
    if setup.impact_response.map(|r| r.pulse) == Some(PulseModel::Window) {
        set_window(t, scene, m, chunk_of, bond_source);
    }
    if let LoadModel::LoadPath { .. } = setup.load_model {
        let net = load_path_network(t, &bond_data);
        t.lp_init = load_path_warm_start(t, &net);
    }
    if setup.profile != Profile::BlastGpu {
        return Ok(None);
    }
    let (graph, materials) = match &scene.blast {
        Some(_) => blast_graph(scene, t, bond_source)?,
        None => blast_graph_derived(m, chunk_of, t, bond_source)?,
    };
    Ok(Some(BlastInputs { nodes: graph.nodes, bonds: graph.bonds, materials }))
}

/// Coulomb friction between the scene's striker and what it strikes, as the reference has it.
fn strike_friction(scene: &Scene) -> f64 {
    let own = scene.impactors.first().map_or("projectile", |i| i.material.as_str());
    let struck = scene.bodies.first().and_then(|b| b.chunks.first()).map_or(0.6, |c| scene.material(&c.material).friction);
    scene.sim.contact_friction.unwrap_or_else(|| scene.material(own).friction.min(struck))
}

/// The strike window's safety on its stable substep, and the substep its smallest pieces'
/// inertia is eased to hold (s; stress-ref `strike_window`, engine/docs/load-based-destruction.md).
const WINDOW_SAFETY: f64 = 0.9;
const WINDOW_TARGET: f64 = 18e-6;
/// How long a hit's window lasts from its first touch, at least (s).
const WINDOW_SPAN: f64 = 5e-3;
const WINDOW_FEATURES: [&str; 3] = ["weibull", "buckling", "damping"];

/// How far apart two chunks of a structure may stand and still be listed as next to each other
/// (`ExtTables::near`, m): further than a hit moves one before it is a body of its own, which
/// the engine makes contacts for.
const BESIDE: f64 = 0.05;

/// Lists in `t` the chunks of each structure that stand next to each other with no joint
/// between.
fn beside(t: &mut FractureTables, structures: &[stress_ref::structure::Structure], chunk_of: &[(usize, usize)]) {
    use stress_ref::contact::OBox;
    let place: std::collections::HashMap<(usize, usize), u32> = chunk_of.iter().enumerate().map(|(k, &c)| (c, k as u32)).collect();
    let mut lists: Vec<Vec<u32>> = vec![Vec::new(); chunk_of.len()];
    for (s, st) in structures.iter().enumerate() {
        let joined: std::collections::HashSet<(usize, usize)> = st.bonds.iter().map(|b| (b.geometry.a.min(b.geometry.b), b.geometry.a.max(b.geometry.b))).collect();
        let boxes: Vec<OBox> = st.chunks.iter().map(|c| OBox { center: c.center, rotation: c.rotation, half: c.half_extents + stress_ref::math::Vec3::splat(0.5 * BESIDE), hull: None, parts: None }).collect();
        let radius: Vec<f64> = boxes.iter().map(|b| b.half.norm()).collect();
        // Along x, in order: only those whose spheres' spans overlap.
        let mut order: Vec<usize> = (0..boxes.len()).collect();
        order.sort_by(|&a, &b| (boxes[a].center.x - radius[a]).total_cmp(&(boxes[b].center.x - radius[b])));
        for (i, &a) in order.iter().enumerate() {
            for &b in &order[i + 1..] {
                if boxes[b].center.x - radius[b] > boxes[a].center.x + radius[a] {
                    break;
                }
                if (boxes[a].center - boxes[b].center).norm() < radius[a] + radius[b] && !joined.contains(&(a.min(b), a.max(b))) && boxes[a].may_overlap(&boxes[b]) {
                    let (ka, kb) = (place[&(s, a)], place[&(s, b)]);
                    lists[ka as usize].push(kb);
                    lists[kb as usize].push(ka);
                }
            }
        }
    }
    for (k, mut l) in lists.into_iter().enumerate() {
        l.sort_unstable();
        if let Some(last) = l.last_mut() {
            *last |= fracture::NEAR_LAST;
            t.ext.chunks[k][3][3] = f32::from_bits(t.ext.near.len() as u32 + 1);
            t.ext.near.extend(l);
        }
    }
}

/// The strike window's set-up on `t`'s tables: each chunk's eased inertia and each bond's
/// own strength, buckling load and dashpot in the `ext` records, and the substeps that hold
/// every structure's step. The bonds are the scene's with the features a profile's
/// quasi-static solve leaves out and a hit does not (`WINDOW_FEATURES`).
/// `STRESS_WINDOW_MS` (a measurement): the window's length at least.
/// Room for the window's joints (each on both its pieces), the engine's contacts and the pairs of
/// pieces a hit may drive into each other: all of them, as a 250 m/s shot reaches every piece of
/// two walls within its step.
fn sides(t: &FractureTables) -> u32 {
    let n = t.chunks.len() as u64;
    let all = 2 * t.bonds.len() as u64 + 8 * n + 1024 + n * n.saturating_sub(1);
    all.min(fracture::WINDOW_SIDES as u64) as u32
}

fn set_window(t: &mut FractureTables, scene: &Scene, m: &stress_ref::solver::ReferenceSolver, chunk_of: &[(usize, usize)], bonds: &[(usize, usize)]) {
    use stress_ref::strike_window as window;
    let mut whole = scene.clone();
    for f in WINDOW_FEATURES {
        whole.sim.features.set(f, true).expect("a SimFeatures name");
    }
    let structures: Vec<stress_ref::structure::Structure> = (0..m.structures.len()).map(|i| stress_ref::structure::Structure::from_scene(&whole, i)).collect();
    let tuned: Vec<(Vec<f32>, f64)> = structures.iter().map(|st| if st.bonds.is_empty() { (vec![1.0; st.chunks.len()], f64::INFINITY) } else { window::tune(st, scene.sim.stiffness_scale, WINDOW_TARGET) }).collect();
    for (k, &(s, c)) in chunk_of.iter().enumerate() {
        t.ext.chunks[k][0][2] = tuned[s].0[c];
        t.ext.chunks[k][0][3] = scene.material(&whole.bodies[s].chunks[c].material).friction as f32;
    }
    for (r, &(s, i)) in t.ext.bonds.iter_mut().zip(bonds) {
        let b = &structures[s].bonds[i];
        r[0][3] = if b.stiffness.kn > 0.0 { (b.damping.lin.z / b.stiffness.kn) as f32 } else { 0.0 };
        r[1][3] = b.weibull as f32;
        r[2][3] = b.strength.buckling_load.unwrap_or(0.0) as f32;
    }
    // A hit at v sends a wave of rho c v through what it strikes: slower than this and no
    // wave of it reaches the weakest joint's strength; it is a load (`STRESS_TIERED_SPEED`: a
    // measurement).
    if std::env::var("STRESS_TIERED_SPEED").is_err() {
        let slowest = t.ext.chunks.iter().filter(|c| c[0][1].to_bits() > 0).map(|c| c[1][1] / (c[1][0] * c[3][2]).sqrt()).fold(f32::INFINITY, f32::min);
        if slowest.is_finite() {
            t.strike_speed = slowest;
        }
    }
    beside(t, &structures, chunk_of);
    let span = std::env::var("STRESS_WINDOW_MS").ok().and_then(|v| v.parse::<f64>().ok()).filter(|v| *v > 0.0).map_or(WINDOW_SPAN, |v| v * 1e-3);
    let h = WINDOW_SAFETY * tuned.iter().map(|s| s.1).fold(WINDOW_TARGET, f64::min);
    let steps = ((span.max(t.dt as f64) / h).ceil() as u32).next_multiple_of(fracture::WINDOW_ROUND);
    t.window = Some(fracture::WindowTables {
        steps,
        substep: h as f32,
        span: span as f32,
        loose: window::contact_damping(scene.sim.contact_restitution) as f32,
        colliders: t.max_colliders,
        pieces: (t.chunks.len() as u32).min(fracture::WINDOW_PIECES),
        sides: sides(t),
    });
}

/// The engine of a world with the strike window: the contacts of a step are all those its hits are
/// worked out from (engine-schema `FLAGS_STRIKE_WINDOW`).
pub fn follow_strikes(sim: &mut engine_webgpu::WgpuSim) {
    let params = sim.params();
    let flags = params.flags | engine_schema::FLAGS_STRIKE_WINDOW;
    if params.flags != flags {
        sim.set_params(engine_schema::AvbdParams { flags, ..params });
        sim.set_spec_reach_max(engine_schema::STRIKE_WINDOW_REACH);
    }
}

/// Chunk crushing's per-chunk law (`fracture::CrushTables::chunks`), `chunk_of`'s order: a
/// chunk of a material with crush parameters, not a support and with mass, crushes; the
/// others have none. Also returns how many can crush, and the materials of chunks that
/// could but have no parameters.
pub fn crush_rows(t: &FractureTables, scene: &Scene, m: &stress_ref::solver::ReferenceSolver, chunk_of: &[(usize, usize)], particles: impl Fn(f64) -> Result<u32, String>) -> Result<(Vec<[[f32; 4]; 2]>, Vec<u32>, usize, std::collections::BTreeSet<String>), String> {
    let mut rows = Vec::with_capacity(chunk_of.len());
    let mut counts = Vec::with_capacity(chunk_of.len());
    let mut lacking = std::collections::BTreeSet::new();
    let mut crushable = 0;
    for (k, &(s, c)) in chunk_of.iter().enumerate() {
        let ch = &m.structures[s].chunks[c];
        let can = ch.support == Support::None && t.chunks[k][0][3] > 0.0;
        match (&scene.material(&ch.material).crush, can) {
            (Some(p), true) => {
                crushable += 1;
                let n = particles(ch.volume())?;
                counts.push(n);
                rows.push([[p.cap_pressure as f32, p.cohesion as f32, p.friction_slope as f32, p.crush_energy as f32], [p.crush_viscosity as f32, ch.volume() as f32, f32::from_bits(1), n as f32]]);
            }
            (None, true) => {
                lacking.insert(ch.material.clone());
                counts.push(0);
                rows.push([[0.0; 4]; 2]);
            }
            _ => {
                counts.push(0);
                rows.push([[0.0; 4]; 2]);
            }
        }
    }
    Ok((rows, counts, crushable, lacking))
}

/// Where in rubble's step the in-step contact fracture is encoded (`rigid_plan` phase):
/// after the narrowphase, the time-of-impact contacts and the warm start; before the
/// constraint graph, the colouring and the solve.
pub const CONTACT_PHASE: &str = "warm";

/// Carried impact pulses each half of the pool holds: two per contact the engine can hold
/// (a pulse comes from one and lasts its Hertz duration). A frame reserves room for each
/// chunk's carried pulses and one per manifold. `STRESS_PULSE_POOL` multiplies it (a
/// measurement).
pub fn pool_cap(max_contacts: u32) -> u32 {
    let k: u32 = std::env::var("STRESS_PULSE_POOL").ok().and_then(|v| v.parse().ok()).unwrap_or(1);
    2 * max_contacts * k.max(1)
}

/// The engine's contacts for a world of `chunks` chunks: a collapsed structure has every
/// piece resting on several others at a few points each (a whole suburb in a heap: about 8 a
/// chunk; 12 a chunk here), within 2^19 and what one binding of rubble's 256-byte contact
/// records can hold on this device (`max_binding` bytes). 2^19 is WebGPU's default binding
/// (128 MiB), so this fits any WebGPU device, and every buffer the world makes stays under
/// the default limits. More contacts than that in one step is an error the world reports
/// (rubble's overflow flags).
pub fn contact_capacity(chunks: usize, floor: u32, max_binding: u64) -> u32 {
    let device = (max_binding / 256).min(1 << 19) as u32;
    ((12 * chunks) as u32).next_power_of_two().max(floor).min(prev_power_of_two(device)).max(floor.min(device))
}

fn prev_power_of_two(n: u32) -> u32 {
    if n == 0 { 0 } else { 1 << (31 - n.leading_zeros()) }
}

/// What [`ThresholdWorld::poll`] reads (a frame or more late).
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct ThresholdStats {
    /// Frames stepped when it was read.
    pub frame: u64,
    pub broken: u32,
    /// Bodies the structures are now (chunks' bodies, without the shots and the ground).
    pub bodies: u32,
    pub split_frames: u32,
    /// `GpuFracture` error bits (stress-gpu `fracture::Counters::error`).
    pub error: u32,
    /// rubble's counters of its last step: overflow bits, contacts, awake bodies.
    pub engine_overflow: u32,
    pub contacts: u32,
    pub awake: u32,
    /// Analytic strikes by outcome (`impact_local`), in all.
    pub bounces: u32,
    pub craters: u32,
    pub spalls: u32,
    pub perforations: u32,
    /// The load path's largest failure index so far (`load_path`; 1 is a bond's strength).
    pub peak_utilization: f32,
    /// The in-step contact fracture's strikes and the bonds they broke, in all.
    pub contact_strikes: u32,
    pub contact_breaks: u32,
    /// Chunks crushed in all (`ThresholdWorld::new_with_crush`).
    pub crushed: u32,
}

/// A shot's parked sphere: its engine body and collider.
#[derive(Clone, Copy, Debug)]
struct Shot {
    body: u32,
    collider: u32,
}

pub struct ThresholdWorld {
    /// The capability profile it runs (`threshold`, `load_path` or `impact_local`).
    pub profile: Profile,
    /// The scene as the reference world set it up (structures, chunks: the renderer's
    /// meshes; read at set-up only, never stepped).
    pub mirror: stress_ref::solver::ReferenceSolver,
    pub scene: Scene,
    pub engine: RubbleEngine,
    pub ingest: EngineIngest,
    pub fracture: GpuFracture,
    pub tables: FractureTables,
    /// Each global chunk's (structure, chunk).
    pub chunk_of: Vec<(usize, usize)>,
    pub frame_dt: f64,
    pub frame: u64,
    shots: Vec<Shot>,
    fired: usize,
    /// Non-blocking counter reads: (buffer, frame it was copied after, mapped flag).
    ring: Vec<(wgpu::Buffer, u64, std::sync::Arc<std::sync::atomic::AtomicU8>)>,
    ring_next: usize,
    pub last: ThresholdStats,
    /// The structures' bodies at the start.
    initial_bodies: u32,
    /// `STRESS_THRESHOLD_PHASES=1`: each part's summed wall time (ms).
    pub phases: Vec<(&'static str, f64)>,
    /// Each frame's GPU time (timestamps around its one encoder), where the device has them.
    frame_timer: Option<stress_gpu::frame_timer::FrameTimer>,
    gpu_frame_ms: Option<f64>,
    /// The ground's Young's modulus (the ingest's static side).
    ground_modulus: f64,
    /// The shots' material's (the scene's "projectile").
    projectile_modulus: f64,
    shot_radius: f64,
    /// What strike prediction knows of each shot (`GpuFracture::set_shots`).
    strikes: Vec<fracture::Shot>,
    /// Each bond's index in the fracture's table, by the global chunks it joins (lower
    /// first).
    bond_of: HashMap<(u32, u32), u32>,
    /// Blasts waiting for their chunks to come free ([`ThresholdWorld::cut_bonds`]).
    kicks: Vec<Kick>,
    /// Each table bond's (structure, bond) in the mirror.
    pub bond_source: Vec<(usize, usize)>,
    /// The in-step contact fracture's sweeps (0 off; `Profile::contact_fracture`, set when
    /// the world is made).
    contact_sweeps: u32,
    /// Whether a shot's strike is predicted at the end of the frame before it and its
    /// breaks made before the engine steps (forward only: the shot meets the pieces). Off,
    /// bonds break only on the contact loads after a step ([`Self::set_strike_prediction`];
    /// `STRESS_THRESHOLD_STRIKE=0` starts it off).
    predict_strikes: bool,
    /// With crushing: each frame's crush events as the ring read them back (frame, event),
    /// for a host's dust; [`Self::take_crush_events`] drains them. A frame whose counters
    /// found no free ring slot is not read, so this can miss events (never the physics).
    crush_events: Vec<(u64, fracture::CrushEvent)>,
    /// Each frame's ingest merge and fracture frame behind the quiet gate
    /// (`GpuFracture::encode_frame_merged`, as engine-world's `World` runs them; one substep,
    /// no own rows). Off (the default): the merge, then the frame (`encode_frame`).
    pub gated: bool,
}

/// A charge's kick ([`ThresholdWorld::cut_bonds`]): the global chunks it throws and the
/// velocity it adds (rubble's frame), applied before the frame `due` (the one after the
/// cut's split).
#[derive(Clone, Debug)]
struct Kick {
    chunks: Vec<u32>,
    velocity: [f32; 3],
    due: u64,
}

const RING: usize = 4;
const COUNTER_BYTES: u64 = std::mem::size_of::<engine_schema::StepCounters>() as u64;
// Ring slot states.
/// Where a ring slot's crush events start (bytes): after the counters, 16-aligned.
const EVENTS_AT: u64 = (4 * fracture::COUNTER_WORDS as u64 + COUNTER_BYTES).div_ceil(16) * 16;
const IDLE: u8 = 0;
const PENDING: u8 = 1;
const READY: u8 = 2;

impl ThresholdWorld {
    /// The world of `scene` (its capability profile applied, `with_derived`), with
    /// [`SHOTS`] parked spheres of `shot` (radius, mass; its material the scene's
    /// "projectile").
    pub fn new(gpu: &Gpu, scene: &Scene, shot_radius: f64, shot_mass: f64) -> Result<ThresholdWorld, String> {
        ThresholdWorld::with_profile(gpu, scene, shot_radius, shot_mass, Profile::Threshold)
    }

    /// [`Self::new`], with chunk crushing when `crush` (engine/docs/destruction-reactions.md
    /// section 1): a chunk of a material with crush parameters (stress-ref `Material::crush`)
    /// whose stress leaves its crush surface is removed (its bonds broken, its body parked
    /// out of the world; the lab keeps no fragments). Crushing with no crushable chunk is
    /// an error.
    pub fn new_with_crush(gpu: &Gpu, scene: &Scene, shot_radius: f64, shot_mass: f64, crush: bool) -> Result<ThresholdWorld, String> {
        ThresholdWorld::with_options(gpu, scene, shot_radius, shot_mass, Profile::Threshold, FractureOptions { crush, ..FractureOptions::default() })
    }

    /// [`Self::new`] under `profile` (one the fracture world runs: `threshold`, `load_path`,
    /// `impact_local`; `Profile::fracture_models`, with their environment overrides; or
    /// `blast_gpu`, Blast's stress solver deciding the bonds, the scene with its Blast
    /// authoring, one structure).
    pub fn with_profile(gpu: &Gpu, scene: &Scene, shot_radius: f64, shot_mass: f64, profile: Profile) -> Result<ThresholdWorld, String> {
        ThresholdWorld::with_contact_fracture(gpu, scene, shot_radius, shot_mass, profile, None)
    }

    /// [`Self::with_profile`] with the in-step contact fracture on or off (`None`: the
    /// profile's own, `Profile::contact_fracture`). On, rubble's own contacts of each step
    /// are the strikes: inside the step, after its contacts are made and before it solves
    /// them ([`CONTACT_PHASE`]), a contact closing on a structure faster than
    /// `strike_speed` is judged by the profile's stress solver (the threshold rule, the
    /// load path or the analytic strike): the bonds break by its verdict and the structure
    /// splits, and the step solves the striker's contact with the pieces; or nothing breaks
    /// and the striker rebounds. The shots are then rubble CCD bodies (time-of-impact
    /// contacts: `RubbleEngine::set_toi_ccd`), and strikes are not also predicted at the
    /// end of a frame (`set_strike_prediction` turns that on again).
    pub fn with_contact_fracture(gpu: &Gpu, scene: &Scene, shot_radius: f64, shot_mass: f64, profile: Profile, contact: Option<bool>) -> Result<ThresholdWorld, String> {
        ThresholdWorld::with_options(gpu, scene, shot_radius, shot_mass, profile, FractureOptions { contact, ..FractureOptions::default() })
    }

    /// The world of `scene` under `profile` with the scene's first impactor launched at the
    /// start as its shot (its sphere's radius, or a box's smallest half extent, and its
    /// mass; the shots' material steel when the scene has no "projectile"): stress_bench's
    /// `--solver fracture-gpu` and the portable fixtures' scenes.
    pub fn with_first_shot(gpu: &Gpu, scene: &Scene, profile: Profile) -> Result<ThresholdWorld, String> {
        ThresholdWorld::with_impactors(gpu, scene, profile, FractureOptions::default(), false)
    }

    /// [`Self::with_first_shot`] with `options` (chunk crushing, ...), and with `all` every
    /// impactor of the scene launched at the start, in order (the shots made the first's
    /// size: radius and mass), not the first alone (the portable fixtures' scenes).
    pub fn with_impactors(gpu: &Gpu, scene: &Scene, profile: Profile, options: FractureOptions, all: bool) -> Result<ThresholdWorld, String> {
        ThresholdWorld::with_impactors_host(gpu, scene, profile, options, all, None)
    }

    /// [`Self::with_impactors`], taking the host's events when `host` is set (chunk removal,
    /// supports, per-chunk loads: `crate::host_events`; opt-in, off in every other maker).
    pub fn with_impactors_host(gpu: &Gpu, scene: &Scene, profile: Profile, options: FractureOptions, all: bool, host: Option<fracture::HostTables>) -> Result<ThresholdWorld, String> {
        let shot = scene.impactors.first();
        let (radius, mass) = shot.map_or((0.1, 1.0), |i| {
            let r = match i.shape {
                stress_ref::scene::ImpactorShape::Sphere { radius } => radius,
                stress_ref::scene::ImpactorShape::Box { half_extents } => half_extents.iter().copied().fold(f64::INFINITY, f64::min),
            };
            (r, i.mass)
        });
        let mut s = scene.clone();
        s.materials.entry("projectile".into()).or_insert_with(stress_ref::builders::elastic_steel);
        let mut w = ThresholdWorld::with_options_host(gpu, &s, radius, mass, profile, options, host)?;
        for i in scene.impactors.iter().take(if all { usize::MAX } else { 1 }) {
            w.launch(gpu, i);
        }
        Ok(w)
    }

    /// [`Self::with_contact_fracture`] with [`FractureOptions`].
    pub fn with_options(gpu: &Gpu, scene: &Scene, shot_radius: f64, shot_mass: f64, profile: Profile, options: FractureOptions) -> Result<ThresholdWorld, String> {
        ThresholdWorld::with_options_host(gpu, scene, shot_radius, shot_mass, profile, options, None)
    }

    /// [`Self::with_options`], taking the host's events when `host` is set.
    pub fn with_options_host(gpu: &Gpu, scene: &Scene, shot_radius: f64, shot_mass: f64, profile: Profile, options: FractureOptions, host: Option<fracture::HostTables>) -> Result<ThresholdWorld, String> {
        let crush = options.crush;
        let setup = ProfileSetup::new(profile, &options)?;
        let contact_sweeps = setup.contact_sweeps;
        let world = stress_ref::world::World::new(scene);
        let m = &world.solver;
        let chunk_count: usize = m.structures.iter().map(|s| s.chunks.len()).sum();
        // Capacity: a body per chunk at most, the shots, the ground.
        let mut capacity = crate::capacity_for(scene);
        let bodies_needed = (chunk_count + SHOTS + 4) as u32;
        capacity.max_bodies = capacity.max_bodies.max(bodies_needed.next_power_of_two());
        capacity.max_contacts = contact_capacity(chunk_count, capacity.max_contacts, gpu.device.limits().max_storage_buffer_binding_size as u64);
        capacity.max_candidates = capacity.max_candidates.max(capacity.max_contacts);
        let mut engine = RubbleEngine::with_device_capacity(Vec3::from_array(scene.gravity), gpu.adapter_info.clone(), gpu.device.clone(), gpu.queue.clone(), capacity.clone()).map_err(|e| format!("rubble: {e}"))?;
        let (iterations, substeps) = profile.engine_policy();
        engine.set_policy(iterations, substeps);
        if options.impact_response.is_some_and(|r| r.pulse == PulseModel::Window) {
            // The striker's friction as the scene gives it (world.rs `pair_friction`); the
            // engine takes the geometric mean of the two sides' (its table's default 0.5).
            let mu = strike_friction(scene);
            let own = engine_schema::Material { friction: (mu * mu / 0.5) as f32, restitution: 0.0, contact_offset: 0.01, _pad: 0.0 };
            engine.sim.set_material(crate::SPHERE_MATERIAL, own);
        }
        if options.toi_ccd.unwrap_or(contact_sweeps > 0) {
            // The shots meet what they strike at its time of impact: a contact in the step
            // they reach it (no tunnelling past a wall within a step).
            engine.set_toi_ccd(true);
        }
        if let Some(g) = &scene.ground {
            engine.add_ground(g.height);
        }
        let ground_modulus = scene.ground.as_ref().map(|g| scene.material(&g.material).youngs_modulus).unwrap_or(3e10);
        // The clusters as the reference world gives them, then the shots, parked.
        let mut bodies = world.initial_engine_bodies();
        bodies.retain(|b| matches!(b.key, BodyKey::Cluster(_)));
        let projectile = scene.material("projectile");
        let park = |i: usize| Pose::new(Vec3::new(1e4 + 10.0 * i as f64, 1e4, -1e4), Quat::IDENTITY);
        // `STRESS_THRESHOLD_NO_SHOTS=1`, `STRESS_THRESHOLD_NO_SPARE=1` (diagnostics): no
        // parked shots, no spare slots (no split can take one).
        let shot_count = if std::env::var("STRESS_THRESHOLD_NO_SHOTS").is_ok_and(|v| v == "1") { 0 } else { SHOTS };
        for i in 0..shot_count {
            bodies.push(EngineBody {
                key: BodyKey::Impactor(i),
                signature: 0,
                geometry: BodyGeometry::Sphere { radius: shot_radius, mass: shot_mass },
                fixed: true,
                // With TOI CCD (`set_toi_ccd`), BODY_CCD on the slot: a fired shot gets
                // time-of-impact contacts.
                ccd: engine.toi_ccd(),
                pose: park(i),
                velocity: Vec3::ZERO,
                angular_velocity: Vec3::ZERO,
                poses: None,
            });
        }
        engine.sync_bodies(&bodies);
        let shots: Vec<Shot> = (0..shot_count)
            .map(|i| {
                let e = &engine.bodies[&BodyKey::Impactor(i)];
                Shot { body: e.id, collider: e.colliders.start }
            })
            .collect();
        // Inert slots for every body a split can make (static, out of every pair: no
        // collider names them until a split re-parents one).
        let used = engine.sim.body_count() as usize;
        let spare = if std::env::var("STRESS_THRESHOLD_NO_SPARE").is_ok_and(|v| v == "1") { 0 } else { chunk_count.saturating_sub(m.clusters.len()) };
        let inert = BodyState { position: [0.0, -1e4, 0.0], orientation: [0.0, 0.0, 0.0, 1.0], ..bytemuck::Zeroable::zeroed() };
        engine.sim.add_bodies(&vec![inert; spare]);
        let body_count = engine.sim.body_count();

        // The chunks, numbered structure by structure.
        let mut offset = Vec::with_capacity(m.structures.len());
        let mut chunk_of = Vec::with_capacity(chunk_count);
        for (s, st) in m.structures.iter().enumerate() {
            offset.push(chunk_of.len() as u32);
            chunk_of.extend((0..st.chunks.len()).map(|c| (s, c)));
        }
        let global = |s: usize, c: usize| offset[s] + c as u32;
        // Each chunk's colliders (in part order) from rubble's owners.
        let mut chunk_cols: HashMap<(usize, usize), Vec<u32>> = HashMap::new();
        let mut collider_body: Vec<u32> = vec![u32::MAX; engine.owners.len()];
        for (i, o) in engine.owners.iter().enumerate() {
            if let Owner::Body { key, chunk } = o {
                collider_body[i] = engine.bodies[key].id;
                if let Some(sc) = chunk {
                    chunk_cols.entry(*sc).or_default().push(i as u32);
                }
            }
        }
        // Any chunk can split off onto a dynamic body, on the GPU alone (`fr_reparent`): the
        // host's mirror never sees it move, so the broadphase grid is sized for the largest
        // chunk collider moving from the start (else a larger freed piece takes the
        // oversized-static list, which never queries, and falls through every static).
        let reach = chunk_cols.values().flatten().map(|&c| engine_schema::convex::collider_radius(&engine.sim.collider(c))).fold(0.0f32, f32::max);
        engine.sim.reserve_movable_radius(reach);
        let mut t = FractureTables {
            max_bodies: engine.sim.capacity().max_bodies,
            pool_cap: pool_cap(capacity.max_contacts),
            band: (Vec3::from_array(scene.gravity).norm() * scene.sim.frame_dt) as f32,
            dt: scene.sim.frame_dt as f32,
            strike_speed: stress_ref::world::tiered_impact_speed() as f32,
            max_colliders: engine.sim.capacity().max_colliders,
            frames: vec![[[0.0; 4], [0.0, 0.0, 0.0, 1.0]]; body_count as usize],
            free: vec![0; body_count as usize],
            ..Default::default()
        };
        for s in used..body_count as usize {
            t.free[s] = 1;
        }
        // Per chunk: its parts' mass properties summed (as cook_with sums them), its
        // colliders, its material.
        for &(s, c) in &chunk_of {
            let ch = &m.structures[s].chunks[c];
            let parts = engine.chunk_parts.get(&(s, c)).ok_or_else(|| format!("chunk {s}/{c}: no parts cooked"))?;
            let cols = chunk_cols.get(&(s, c)).ok_or_else(|| format!("chunk {s}/{c}: no colliders"))?;
            if parts.len() != cols.len() {
                return Err(format!("chunk {s}/{c}: {} parts, {} colliders", parts.len(), cols.len()));
            }
            let mass: f64 = parts.iter().map(|p| p.mass).sum();
            let centre = parts.iter().fold(Vec3::ZERO, |a, p| a + p.center * p.mass) * (1.0 / mass.max(1e-300));
            let mut i = stress_ref::math::Mat3::ZERO;
            for p in parts {
                let d = p.center - centre;
                i += p.inertia + (stress_ref::math::Mat3::diag(Vec3::splat(d.norm2())) - stress_ref::math::Mat3::outer(d, d)) * p.mass;
            }
            let first = t.parts.len() as u32;
            for (p, &col) in parts.iter().zip(cols) {
                let q = p.rotation;
                t.parts.push([[p.origin.x as f32, p.origin.y as f32, p.origin.z as f32, f32::from_bits(col)], [q.x as f32, q.y as f32, q.z as f32, q.w as f32]]);
            }
            let f = |x: f64| x as f32;
            t.chunks.push([
                [f(centre.x), f(centre.y), f(centre.z), f(mass)],
                [f(i.m[0][0]), f(i.m[1][1]), f(i.m[2][2]), f(i.m[0][1])],
                [f(i.m[0][2]), f(i.m[1][2]), f32::from_bits(first), f32::from_bits(parts.len() as u32)],
                [f(ch.youngs_modulus), f(ch.poisson_ratio), f(ch.volume().cbrt()), f(ch.half_extents.min_elem())],
            ]);
            // Strike prediction: the chunk's box and its plane-strain modulus.
            let mat = scene.material(&ch.material);
            let e_plane = mat.youngs_modulus * scene.sim.stiffness_scale / (1.0 - mat.poisson_ratio * mat.poisson_ratio);
            let (bc, h, bq) = (ch.center, ch.half_extents, rotation_quat(&ch.rotation));
            t.geometry.push([[f(bc.x), f(bc.y), f(bc.z), f(h.norm())], [f(h.x), f(h.y), f(h.z), f(e_plane)], [f(bq.x), f(bq.y), f(bq.z), f(bq.w)]]);
            t.info.push(if ch.support != Support::None { INFO_SUPPORT } else { 0 });
            t.chunk_body.push(collider_body[cols[0] as usize]);
        }
        // Each cluster's body frame (its structure's frame: a cluster's shapes are its
        // chunks at their structure-frame poses) and its bonds (for crushing, each bond's
        // centroid and area).
        let mut bond_of = HashMap::new();
        let mut bond_source = Vec::new();
        let mut crush_bonds: Vec<[f32; 4]> = Vec::new();
        for cl in &m.clusters {
            let e = &engine.bodies[&BodyKey::Cluster(cl.id)];
            let p = e.principal;
            t.frames[e.id as usize] = [[e.com.x as f32, e.com.y as f32, e.com.z as f32, f32::from_bits(cl.structure as u32)], [p.x as f32, p.y as f32, p.z as f32, p.w as f32]];
            for &bi in &cl.bonds {
                let b = &m.bonds[cl.structure][bi];
                if !b.connected() {
                    continue;
                }
                let capacity = b.strength.tensile * b.geometry.area * b.weibull;
                let (ga, gb) = (global(cl.structure, b.geometry.a), global(cl.structure, b.geometry.b));
                bond_of.insert((ga.min(gb), ga.max(gb)), t.bonds.len() as u32);
                t.bonds.push([global(cl.structure, b.geometry.a), global(cl.structure, b.geometry.b), (capacity as f32).to_bits(), (b.geometry.area as f32).to_bits()]);
                bond_source.push((cl.structure, bi));
                let centroid = b.geometry.centroid;
                crush_bonds.push([centroid.x as f32, centroid.y as f32, centroid.z as f32, b.geometry.area as f32]);
            }
        }
        // The profile's models and their tables (the load path's and analytic strike's
        // records, the warm start, Blast's graph).
        let blast = apply_profile(&mut t, &setup, scene, m, &chunk_of, &bond_source, engine.sim.capacity().max_contacts)?;
        if crush {
            let (rows, _, crushable, _) = crush_rows(&t, scene, m, &chunk_of, |_| Ok(0))?;
            if crushable == 0 {
                return Err("crushing: no chunk's material has crush parameters (a ScenePack v3's materials[].crush, or the presets)".into());
            }
            t.crush = Some(fracture::CrushTables { chunks: rows, bonds: std::mem::take(&mut crush_bonds), normals: Vec::new(), flow: false, conserve: false, fragments: 0, particles: false, particle_ccd: false, pool: Vec::new(), max_events: 1024, park_y: -10_000.0, park_step: 8.0 });
        }
        // The ingest's collider table: chunks' colliders on their bodies, the shots, the
        // ground (static).
        let mut root_of_body: HashMap<u32, usize> = HashMap::new();
        for (k, &b) in t.chunk_body.iter().enumerate() {
            root_of_body.entry(b).or_insert(k);
        }
        let mut table = vec![ColliderInfo { a: [NONE, NONE, KIND_STATIC, 0], b: [f32::INFINITY, ground_modulus as f32, 1.0, 0.0] }; engine.owners.len()];
        for &(s, c) in &chunk_of {
            let k = global(s, c) as usize;
            let body = t.chunk_body[k];
            let root = root_of_body[&body];
            let inv = engine.bodies.values().find(|e| e.id == body).map_or(0.0, |e| e.inv_mass);
            let mass = if inv > 0.0 { 1.0 / inv } else { f32::INFINITY };
            let r = t.chunks[root][3];
            for &col in &chunk_cols[&(s, c)] {
                table[col as usize] = ColliderInfo { a: [k as u32, body, KIND_BODY, 1], b: [mass, r[0], r[3], 0.0] };
            }
        }
        for sh in &shots {
            table[sh.collider as usize] = ColliderInfo { a: [NONE, sh.body, KIND_BODY, 0], b: [shot_mass as f32, projectile.youngs_modulus as f32, shot_radius as f32, 0.0] };
        }
        let ingest = EngineIngest::new(gpu, capacity.max_contacts, 1, capacity.max_bodies, chunk_count as u32, &table);
        t.host = host;
        let mut fracture = GpuFracture::new(gpu, &t, &engine.engine_buffers_now(), &ingest)?;
        if let Some(blast) = &blast {
            fracture.set_blast(gpu, blast.frame(gpu, scene.gravity)?)?;
        }
        // The punch list's sphere (world_coupling.rs `predict_punch`): bounding radius
        // 1.01 r + 1e-3, face r.
        let e_shot = projectile.youngs_modulus * scene.sim.stiffness_scale / (1.0 - projectile.poisson_ratio * projectile.poisson_ratio);
        let strikes: Vec<fracture::Shot> = shots
            .iter()
            .map(|sh| fracture::Shot { body: sh.body, bound: (1.01 * shot_radius + 1e-3) as f32, face: shot_radius as f32, mass: shot_mass as f32, modulus: e_shot as f32, launch: 0, at: None, body_part: None })
            .collect();
        // With the in-step contact fracture, strikes are its, not predicted at the end of a
        // frame (unless the options turn prediction on).
        let predict_strikes = setup.predict_strikes;
        if predict_strikes {
            fracture.set_shots(gpu, &strikes)?;
        }
        // Nothing reads rubble's counters back each step, and a plan from counters read a
        // frame or two late would differ run to run (the warm-start hash's size, which
        // colours get their own dispatch: both change results). Fixed instead: the hash
        // sized for the contact capacity, every colour its own dispatch.
        if t.window.is_some() {
            follow_strikes(&mut engine.sim);
        }
        engine.sim.set_plan_hints(capacity.max_contacts, capacity.max_colors.min(32));
        let events_bytes = if fracture.crushes() { fracture.crush_events_range().1 } else { 0 };
        let ring = (0..RING)
            .map(|_| {
                let b = gpu.device.create_buffer(&wgpu::BufferDescriptor { label: Some("threshold stats"), size: EVENTS_AT + events_bytes, usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST, mapped_at_creation: false });
                (b, 0, std::sync::Arc::new(std::sync::atomic::AtomicU8::new(IDLE)))
            })
            .collect();
        let mirror = world.solver.clone();
        Ok(ThresholdWorld { profile, mirror, scene: scene.clone(), engine, ingest, fracture, tables: t, chunk_of, frame_dt: scene.sim.frame_dt, frame: 0, shots, fired: 0, ring, ring_next: 0, last: ThresholdStats::default(), initial_bodies: m.clusters.len() as u32, phases: Vec::new(), frame_timer: stress_gpu::frame_timer::FrameTimer::new(gpu, "threshold frame"), gpu_frame_ms: None, ground_modulus, projectile_modulus: projectile.youngs_modulus, shot_radius, strikes, bond_of, kicks: Vec::new(), bond_source, predict_strikes, contact_sweeps, crush_events: Vec::new(), gated: false })
    }

    /// Launch a shot (`desc`: the stress frame, its pose and velocity): its record written
    /// in both pose regions, its collider's mass in the ingest's table. No limit: past the
    /// [`SHOTS`] spheres, each shot reuses the oldest. False only for a world with none.
    pub fn launch(&mut self, gpu: &Gpu, desc: &ImpactorDesc) -> bool {
        let Some(sh) = self.shots.get(self.fired % self.shots.len().max(1)).copied() else { return false };
        self.fired += 1;
        let r = match desc.shape {
            stress_ref::scene::ImpactorShape::Sphere { radius } => radius,
            stress_ref::scene::ImpactorShape::Box { half_extents } => half_extents.iter().copied().fold(f64::INFINITY, f64::min),
        };
        let i = 0.4 * desc.mass * r * r;
        let p = to_rubble(Vec3::from_array(desc.position));
        let v = to_rubble(Vec3::from_array(desc.velocity));
        let w = to_rubble(Vec3::from_array(desc.angular_velocity));
        let ccd = if self.engine.toi_ccd() { engine_schema::BODY_CCD } else { 0 };
        let flags = engine_schema::BodyFlags::Dynamic as u32 | engine_schema::BodyFlags::Awake as u32 | ccd;
        let record = BodyState {
            position: p,
            inv_mass: (1.0 / desc.mass) as f32,
            orientation: [0.0, 0.0, 0.0, 1.0],
            inv_inertia: [(1.0 / i) as f32; 3],
            flags,
            linear_vel: v,
            angular_vel: w,
            ..bytemuck::Zeroable::zeroed()
        };
        let stride = std::mem::size_of::<BodyState>() as u64;
        let max = self.engine.sim.capacity().max_bodies as u64;
        for region in [0, max] {
            gpu.queue.write_buffer(self.engine.sim.body_buffer(), (region + sh.body as u64) * stride, bytemuck::bytes_of(&record));
        }
        // b.w: the launch (as bits; the in-step contact fracture's marks, as the shots
        // table's `launch` for the end-of-frame prediction's).
        let info = ColliderInfo { a: [NONE, sh.body, KIND_BODY, 0], b: [desc.mass as f32, self.projectile_modulus as f32, r as f32, f32::from_bits(self.fired as u32)] };
        gpu.queue.write_buffer(&self.ingest.collider_info, std::mem::size_of::<ColliderInfo>() as u64 * sh.collider as u64, bytemuck::bytes_of(&info));
        let k = (self.fired - 1) % self.shots.len();
        self.strikes[k].launch = self.fired as u32;
        self.strikes[k].mass = desc.mass as f32;
        self.strikes[k].face = r as f32;
        self.strikes[k].bound = match desc.shape {
            stress_ref::scene::ImpactorShape::Sphere { radius } => 1.01 * radius + 1e-3,
            stress_ref::scene::ImpactorShape::Box { half_extents } => 1.01 * Vec3::from_array(half_extents).norm() + 1e-3,
        } as f32;
        if self.predict_strikes {
            // The table is a few hundred bytes; its count is unchanged.
            let _ = self.fracture.set_shots(gpu, &self.strikes);
        }
        true
    }

    /// Cut bonds now, between frames (a demolition charge, `stress_ref::wrecking::Charge`):
    /// the bonds of structure `structure` joining each pair of its chunks in `pairs` break
    /// as if the last frame had broken them, so the next frame splits their bodies after
    /// its step, as it splits any frame's breaks (forward: nothing is stepped again). The
    /// chunks of `debris` that come free then (bodies of debris chunks alone) get `kick`
    /// (m/s, the stress frame) added to their motion before the frame after. Waits for
    /// the GPU (it reads the bonds' and chunks' state). Returns the bonds cut (those not
    /// already broken); an error names a pair no bond of the world joins.
    pub fn cut_bonds(&mut self, gpu: &Gpu, structure: usize, pairs: &[[usize; 2]], debris: &[usize], kick: [f64; 3]) -> Result<usize, String> {
        let offset = self.chunk_of.iter().position(|&(s, _)| s == structure).ok_or_else(|| format!("no structure {structure}"))? as u32;
        let mut cut = Vec::with_capacity(pairs.len());
        for &[a, b] in pairs {
            let (ga, gb) = (offset + a as u32, offset + b as u32);
            let i = self.bond_of.get(&(ga.min(gb), ga.max(gb))).copied().ok_or_else(|| format!("no bond joins chunks {a} and {b} of structure {structure}"))?;
            cut.push(i);
        }
        let _ = gpu.device.poll(wgpu::PollType::wait_indefinitely());
        let intact = self.fracture.bonds_intact(gpu);
        let bodies = self.fracture.chunk_bodies(gpu);
        let count = cut.iter().filter(|&&i| intact[i as usize]).count();
        if count > 0 {
            let total = self.fracture.counters(gpu).broken;
            self.fracture.break_bonds(gpu, &cut, &intact, &bodies, &self.tables.bonds);
            // The bonds broken in all (`C_BROKEN`) count the cut ones.
            let at = 4 * (self.fracture.layout.a_counters() as u64 + 1);
            gpu.queue.write_buffer(&self.fracture.atom, at, bytemuck::bytes_of(&(total + count as u32)));
        }
        if !debris.is_empty() && kick != [0.0; 3] {
            let v = to_rubble(Vec3::from_array(kick));
            self.kicks.push(Kick { chunks: debris.iter().map(|&c| offset + c as u32).collect(), velocity: v, due: self.frame + 1 });
        }
        Ok(count)
    }

    /// Set off a pack's charge (`stress_ref::wrecking::charges_of`) on the world's one
    /// structure: [`Self::cut_bonds`] of its bonds, debris and kick.
    pub fn detonate(&mut self, gpu: &Gpu, charge: &stress_ref::wrecking::PackCharge) -> Result<usize, String> {
        self.cut_bonds(gpu, 0, &charge.bonds, &charge.debris, charge.kick)
    }

    /// Launch a free bonded island of structure `structure` now, between frames (a pack's
    /// `defaults.launches`, `stress_ref::launch`): every body made of the launch's chunks
    /// alone gets the island's rigid motion, `velocity + w x (c - c_island)` at its centre
    /// `c` and the spin `w` (the stress frame), set in both pose regions, awake; the next
    /// frame steps it (forward: nothing is stepped again). Its strike spheres join the
    /// strike prediction's shots, fixed in the body that holds the island's chunk nearest
    /// each centre (with the island's mass and that chunk's plane-strain modulus). Waits for
    /// the GPU. Returns the bodies set moving; an error names a chunk the structure does not
    /// have, an island with no body of its own (bonded to something else), or a strike past
    /// the prediction's shots.
    pub fn launch_island(&mut self, gpu: &Gpu, structure: usize, launch: &stress_ref::launch::Launch) -> Result<usize, String> {
        let offset = self.chunk_of.iter().position(|&(s, _)| s == structure).ok_or_else(|| format!("no structure {structure}"))? as u32;
        let count = self.chunk_of.iter().filter(|&&(s, _)| s == structure).count();
        if let Some(&c) = launch.chunks.iter().find(|&&c| c >= count) {
            return Err(format!("launch {}: no chunk {c} in structure {structure}", launch.name));
        }
        let chunks: Vec<u32> = launch.chunks.iter().map(|&c| offset + c as u32).collect();
        let _ = gpu.device.poll(wgpu::PollType::wait_indefinitely());
        let owner = self.fracture.chunk_bodies(gpu);
        let mut members: HashMap<u32, usize> = HashMap::new();
        for &b in &owner {
            *members.entry(b).or_default() += 1;
        }
        let mut count: HashMap<u32, usize> = HashMap::new();
        for &c in &chunks {
            *count.entry(owner[c as usize]).or_default() += 1;
        }
        let mut moving: Vec<u32> = count.into_iter().filter(|(b, n)| members[b] == *n).map(|(b, _)| b).collect();
        moving.sort_unstable();
        let stride = std::mem::size_of::<BodyState>() as u64;
        let max = self.engine.sim.capacity().max_bodies as u64;
        let records: Vec<BodyState> = moving.iter().map(|&b| gpu.read_range::<BodyState>(self.engine.sim.body_buffer(), b as usize, 1)[0]).collect();
        if moving.is_empty() || records.iter().any(|r| r.inv_mass <= 0.0) {
            return Err(format!("launch {}: its chunks are not free bodies of their own", launch.name));
        }
        // The island's centre of mass (the stress frame).
        let mass: f64 = records.iter().map(|r| 1.0 / r.inv_mass as f64).sum();
        let com = records.iter().fold(Vec3::ZERO, |a, r| a + crate::from_rubble(r.position) * (1.0 / r.inv_mass as f64)) * (1.0 / mass);
        let (v, w) = (Vec3::from_array(launch.velocity), Vec3::from_array(launch.angular_velocity));
        for (&b, r) in moving.iter().zip(&records) {
            let c = crate::from_rubble(r.position);
            let vb = to_rubble(v + w.cross(c - com));
            let wb = to_rubble(w);
            for region in [0, max] {
                let mut rec: BodyState = gpu.read_range::<BodyState>(self.engine.sim.body_buffer(), (region + b as u64) as usize, 1)[0];
                rec.linear_vel = vb;
                rec.angular_vel = wb;
                rec.flags |= engine_schema::BodyFlags::Awake as u32;
                gpu.queue.write_buffer(self.engine.sim.body_buffer(), (region + b as u64) * stride, bytemuck::bytes_of(&rec));
            }
        }
        if !launch.strikes.is_empty() {
            if self.strikes.len() + launch.strikes.len() > fracture::MAX_SHOTS {
                return Err(format!("launch {}: {} strike spheres past the prediction's {} shots", launch.name, launch.strikes.len(), fracture::MAX_SHOTS - self.strikes.len()));
            }
            for s in &launch.strikes {
                let p = Vec3::from_array(s.centre);
                let k = *chunks
                    .iter()
                    .min_by(|&&a, &&b| {
                        let d = |k: u32| {
                            let c = self.tables.geometry[k as usize][0];
                            (Vec3::new(c[0] as f64, c[1] as f64, c[2] as f64) - p).norm2()
                        };
                        d(a).total_cmp(&d(b)).then(a.cmp(&b))
                    })
                    .expect("an island has chunks");
                let r = s.radius as f32;
                self.strikes.push(fracture::Shot {
                    body: owner[k as usize],
                    bound: 1.01 * r + 1e-3,
                    face: r,
                    mass: mass as f32,
                    modulus: self.tables.geometry[k as usize][1][3],
                    launch: 0,
                    at: Some([p.x as f32, p.y as f32, p.z as f32]),
                    body_part: None,
                });
            }
            if self.predict_strikes {
                self.fracture.set_shots(gpu, &self.strikes)?;
            }
        }
        Ok(moving.len())
    }

    /// The kicks due before this frame: each body made of a kick's chunks alone (its
    /// chunks came free) gets the kick's velocity added, in both pose regions.
    fn apply_kicks(&mut self, gpu: &Gpu) {
        if !self.kicks.iter().any(|k| k.due <= self.frame) {
            return;
        }
        let _ = gpu.device.poll(wgpu::PollType::wait_indefinitely());
        let owner = self.fracture.chunk_bodies(gpu);
        let mut members: HashMap<u32, usize> = HashMap::new();
        for &b in &owner {
            *members.entry(b).or_default() += 1;
        }
        let stride = std::mem::size_of::<BodyState>() as u64;
        let max = self.engine.sim.capacity().max_bodies as u64;
        let (due, later): (Vec<Kick>, Vec<Kick>) = std::mem::take(&mut self.kicks).into_iter().partition(|k| k.due <= self.frame);
        self.kicks = later;
        for k in due {
            let mut count: HashMap<u32, usize> = HashMap::new();
            for &c in &k.chunks {
                *count.entry(owner[c as usize]).or_default() += 1;
            }
            let mut thrown: Vec<u32> = count.into_iter().filter(|(b, n)| members[b] == *n).map(|(b, _)| b).collect();
            thrown.sort_unstable();
            for b in thrown {
                for region in [0, max] {
                    let mut rec: BodyState = gpu.read_range::<BodyState>(self.engine.sim.body_buffer(), (region + b as u64) as usize, 1)[0];
                    if rec.inv_mass <= 0.0 {
                        continue;
                    }
                    for (v, dv) in rec.linear_vel.iter_mut().zip(k.velocity) {
                        *v += dv;
                    }
                    rec.flags |= engine_schema::BodyFlags::Awake as u32;
                    gpu.queue.write_buffer(self.engine.sim.body_buffer(), (region + b as u64) * stride, bytemuck::bytes_of(&rec));
                }
            }
        }
    }

    /// Strike prediction on or off (on by default): off, a shot's breaks come only from the
    /// contact loads after the step that meets the wall, so the engine's contact sees the
    /// wall whole.
    pub fn set_strike_prediction(&mut self, gpu: &Gpu, on: bool) -> Result<(), String> {
        self.predict_strikes = on;
        self.fracture.set_shots(gpu, if on { &self.strikes } else { &[] })
    }

    pub fn strike_prediction(&self) -> bool {
        self.predict_strikes
    }

    /// The in-step contact fracture's sweeps, 0 off (set when the world is made:
    /// [`Self::with_contact_fracture`]).
    pub fn contact_fracture(&self) -> u32 {
        self.contact_sweeps
    }

    /// The engine's parameters each frame: a step of the frame's length, the resident
    /// frame's speculative contact range (`ResidentEngine::step_resident`).
    pub fn frame_params(&self) -> engine_schema::AvbdParams {
        let mut params = self.engine.sim.params();
        params.dt = self.frame_dt as f32;
        params.contact_offset = 0.01;
        params
    }

    /// One frame: rubble's step, its contacts ingested, the loads, breaks and splits. One
    /// submission; nothing waited for (but before the frame after a charge's cut, its
    /// kick: [`Self::cut_bonds`]).
    pub fn step_frame(&mut self, gpu: &Gpu) -> Result<(), String> {
        self.apply_kicks(gpu);
        // `STRESS_THRESHOLD_PHASES=1` (a diagnostic): each part submitted and waited for,
        // its wall time summed in `phases`.
        let timing = std::env::var("STRESS_THRESHOLD_PHASES").is_ok_and(|v| v == "1");
        let mut clock = web_time::Instant::now();
        let mut mark = |name: &'static str, enc: &mut wgpu::CommandEncoder, phases: &mut Vec<(&'static str, f64)>| {
            if !timing {
                return;
            }
            let done = std::mem::replace(enc, gpu.device.create_command_encoder(&Default::default()));
            gpu.queue.submit([done.finish()]);
            let _ = gpu.device.poll(wgpu::PollType::wait_indefinitely());
            let ms = clock.elapsed().as_secs_f64() * 1e3;
            match phases.iter_mut().find(|p| p.0 == name) {
                Some(p) => p.1 += ms,
                None => phases.push((name, ms)),
            }
            clock = web_time::Instant::now();
        };
        let mut enc = gpu.device.create_command_encoder(&Default::default());
        mark("(before)", &mut enc, &mut self.phases);
        if let Some(t) = &mut self.frame_timer {
            let e = self.engine.engine_buffers_now();
            t.begin(gpu, &mut enc, &[e.bodies, e.counters, &self.fracture.atom]);
        }
        let e = self.engine.engine_buffers_now();
        self.ingest.begin_frame(&mut enc, &e);
        let params = self.frame_params();
        self.engine.sim.set_params(params);
        // `STRESS_THRESHOLD_SUBMIT=1` (a diagnostic): rubble's step its own submission.
        if std::env::var("STRESS_THRESHOLD_SUBMIT").is_ok_and(|v| v == "1") {
            let done = std::mem::replace(&mut enc, gpu.device.create_command_encoder(&Default::default()));
            gpu.queue.submit([done.finish()]);
            self.engine.sim.step_submit().map_err(|e| format!("rubble step failed: {e:?}"))?;
        } else if self.contact_sweeps > 0 {
            // The in-step contact fracture where the step's contacts are made and kept,
            // before its solve.
            self.fracture.set_contact_rows(gpu, self.engine.sim.next_contact_offset());
            let fracture = &mut self.fracture;
            self.engine.sim.step_encode_with(&mut enc, CONTACT_PHASE, &mut |e| fracture.encode_contact_fracture(e)).map_err(|e| format!("rubble step failed: {e:?}"))?;
        } else {
            self.engine.sim.step_encode(&mut enc).map_err(|e| format!("rubble step failed: {e:?}"))?;
        }
        mark("rubble step", &mut enc, &mut self.phases);
        let e = self.engine.engine_buffers_now();
        self.ingest.substep(gpu, &mut enc, &e, self.engine.sim.last_contact_offset(), 0, self.frame_dt);
        if self.gated {
            self.fracture.encode_frame_merged(gpu, &mut enc, self.engine.sim.steps_done(), &self.ingest, &e, 1, None);
            mark("ingest and fracture", &mut enc, &mut self.phases);
        } else {
            self.ingest.merge(gpu, &mut enc, &e, 1);
            mark("ingest", &mut enc, &mut self.phases);
            self.fracture.encode_frame(gpu, &mut enc, self.engine.sim.steps_done());
            mark("fracture", &mut enc, &mut self.phases);
        }
        self.frame += 1;
        // The counters into the ring's next free slot (a read when the host polls).
        let slot = self.ring_next;
        if self.ring[slot].2.load(std::sync::atomic::Ordering::Acquire) == IDLE {
            enc.copy_buffer_to_buffer(&self.fracture.atom, 4 * self.fracture.layout.a_counters() as u64, &self.ring[slot].0, 0, 4 * fracture::COUNTER_WORDS as u64);
            enc.copy_buffer_to_buffer(self.engine.sim.counters_buffer(), 0, &self.ring[slot].0, 4 * fracture::COUNTER_WORDS as u64, COUNTER_BYTES);
            if self.fracture.crushes() {
                let (at, bytes) = self.fracture.crush_events_range();
                enc.copy_buffer_to_buffer(&self.fracture.crush_rw, at, &self.ring[slot].0, EVENTS_AT, bytes);
            }
            self.ring[slot].1 = self.frame;
            self.ring_next = (slot + 1) % RING;
            self.submit_frame(gpu, enc);
            let flag = self.ring[slot].2.clone();
            flag.store(PENDING, std::sync::atomic::Ordering::Release);
            self.ring[slot].0.slice(..).map_async(wgpu::MapMode::Read, move |r| {
                if r.is_ok() {
                    flag.store(READY, std::sync::atomic::Ordering::Release);
                }
            });
        } else {
            self.submit_frame(gpu, enc);
        }
        Ok(())
    }

    /// The frame's encoder submitted, its GPU time span closed around it.
    fn submit_frame(&mut self, gpu: &Gpu, mut enc: wgpu::CommandEncoder) {
        if let Some(t) = &mut self.frame_timer {
            // What the frame writes last: the bodies (the solve, the splits' frames), the
            // engine's and the fracture's counters.
            let e = self.engine.engine_buffers_now();
            t.end(gpu, &mut enc, &[e.bodies, e.counters, &self.fracture.atom]);
        }
        gpu.queue.submit([enc.finish()]);
        if let Some(t) = &mut self.frame_timer {
            t.submitted();
        }
    }

    /// The GPU time of a frame (ms, a running mean of the frames the GPU has finished), where
    /// the device has timestamp queries. Read after [`Self::poll`].
    pub fn gpu_frame_ms(&self) -> Option<f64> {
        self.gpu_frame_ms
    }

    /// The GPU time of the last frame it has finished, ms, as [`Self::gpu_frame_ms`].
    pub fn gpu_last_ms(&self) -> Option<f64> {
        self.frame_timer.as_ref().and_then(|t| t.newest)
    }

    /// The newest counters the GPU has finished, without waiting (`device.poll` without
    /// blocking); `last` keeps them.
    pub fn poll(&mut self, gpu: &Gpu) -> ThresholdStats {
        let _ = gpu.device.poll(wgpu::PollType::Poll);
        self.gpu_frame_ms = self.frame_timer.as_mut().and_then(|t| t.poll());
        for (buf, frame, flag) in &self.ring {
            if flag.load(std::sync::atomic::Ordering::Acquire) != READY {
                continue;
            }
            let c: Vec<u32> = match buf.slice(..).get_mapped_range() {
                Ok(view) => bytemuck::cast_slice(&view).to_vec(),
                Err(_) => continue,
            };
            buf.unmap();
            flag.store(IDLE, std::sync::atomic::Ordering::Release);
            if self.fracture.crushes() && c[fracture::C_CRUSH_EVENTS] > 0 {
                let words: &[[f32; 4]] = bytemuck::cast_slice(&c[EVENTS_AT as usize / 4..]);
                let max = words.len() as u32 / 6;
                for e in fracture::CrushEvent::decode(words, c[fracture::C_CRUSH_EVENTS].min(max)) {
                    self.crush_events.push((*frame, e));
                }
            }
            if *frame >= self.last.frame {
                let e: engine_schema::StepCounters = bytemuck::pod_read_unaligned(bytemuck::cast_slice(&c[fracture::COUNTER_WORDS..fracture::COUNTER_WORDS + COUNTER_BYTES as usize / 4]));
                self.last = ThresholdStats {
                    frame: *frame,
                    broken: c[1],
                    bodies: self.initial_bodies + c[2],
                    split_frames: c[4],
                    error: c[3],
                    engine_overflow: e.overflow_flags,
                    contacts: e.contact_count,
                    awake: e.awake_count,
                    bounces: c[11],
                    craters: c[12],
                    spalls: c[13],
                    perforations: c[14],
                    peak_utilization: f32::from_bits(c[15]),
                    contact_strikes: c[16],
                    contact_breaks: c[17],
                    crushed: c[9],
                };
            }
        }
        self.last
    }

    /// The crush events read back since the last call (frame, event), oldest first.
    pub fn take_crush_events(&mut self) -> Vec<(u64, fracture::CrushEvent)> {
        let mut e = std::mem::take(&mut self.crush_events);
        e.sort_by_key(|x| x.0);
        e
    }

    /// Diagnostic read (waits): every chunk's centre in the world (the stress frame), from
    /// its body's pose and the body's frame, and its body's speed (m/s).
    pub fn chunk_centres(&self, gpu: &Gpu) -> Vec<([f64; 3], f64)> {
        let bodies: Vec<BodyState> = gpu.read_range(self.engine.sim.body_buffer(), 0, self.tables.body_count() as usize);
        let frames = self.fracture.body_frames(gpu);
        let owner = self.fracture.chunk_bodies(gpu);
        let h = std::f64::consts::FRAC_1_SQRT_2;
        let axes = Quat { w: h, x: h, y: 0.0, z: 0.0 };
        (0..self.tables.chunk_count() as usize)
            .map(|k| {
                let b = &bodies[owner[k] as usize];
                let f = &frames[owner[k] as usize];
                let rot = (axes * Quat { x: b.orientation[0] as f64, y: b.orientation[1] as f64, z: b.orientation[2] as f64, w: b.orientation[3] as f64 }).normalized();
                let p = Quat { x: f[1][0] as f64, y: f[1][1] as f64, z: f[1][2] as f64, w: f[1][3] as f64 };
                let q = (rot * p.conjugate()).normalized();
                let pos = crate::from_rubble(b.position);
                let com = Vec3::new(f[0][0] as f64, f[0][1] as f64, f[0][2] as f64);
                let c = &self.tables.chunks[k][0];
                let world = pos + q.rotate(Vec3::new(c[0] as f64, c[1] as f64, c[2] as f64) - com);
                let v = Vec3::new(b.linear_vel[0] as f64, b.linear_vel[1] as f64, b.linear_vel[2] as f64).norm() + Vec3::new(b.angular_vel[0] as f64, b.angular_vel[1] as f64, b.angular_vel[2] as f64).norm() * 5.0;
                (world.to_array(), v)
            })
            .collect()
    }

    /// Diagnostic read (waits): whether each bond of structure `structure` is intact, in the
    /// scene's order (its body's `bonds`; one the world never had is not).
    pub fn scene_bonds_intact(&self, gpu: &Gpu, structure: usize) -> Vec<bool> {
        let intact = self.fracture.bonds_intact(gpu);
        let offset = self.chunk_of.iter().position(|&(s, _)| s == structure).unwrap_or(0) as u32;
        self.scene.bodies[structure]
            .bonds
            .iter()
            .map(|b| {
                let (a, c) = (offset + b.a as u32, offset + b.b as u32);
                self.bond_of.get(&(a.min(c), a.max(c))).is_some_and(|&i| intact[i as usize])
            })
            .collect()
    }

    /// The shots as impactors (their meshes, for a renderer's shot objects).
    /// Diagnostic read (waits): each shot's centre and velocity in the stress frame, and
    /// whether it is in flight (not parked).
    /// Engine body slot of shot `k`.
    pub fn shot_body(&self, k: usize) -> u32 {
        self.shots[k].body
    }

    pub fn shot_states(&self, gpu: &Gpu) -> Vec<([f64; 3], [f64; 3], bool)> {
        let bodies: Vec<BodyState> = gpu.read_range(self.engine.sim.body_buffer(), 0, self.tables.body_count() as usize);
        let z = |v: [f32; 3]| [v[0] as f64, -v[2] as f64, v[1] as f64];
        self.shots.iter().map(|sh| {
            let b = &bodies[sh.body as usize];
            (z(b.position), z(b.linear_vel), b.inv_mass > 0.0)
        }).collect()
    }

    pub fn shot_impactors(&self) -> Vec<stress_ref::world::Impactor> {
        (0..self.shots.len())
            .map(|k| {
                let desc = ImpactorDesc {
                    name: format!("shot{k}"),
                    shape: stress_ref::scene::ImpactorShape::Sphere { radius: self.shot_radius },
                    mass: 1.0,
                    position: [0.0; 3],
                    orientation: [1.0, 0.0, 0.0, 0.0],
                    velocity: [0.0; 3],
                    angular_velocity: [0.0; 3],
                    material: "projectile".into(),
                    crush: None,
                };
                stress_ref::world::Impactor::from_desc(&desc, &self.scene)
            })
            .collect()
    }

    /// The view's tables for `renderer` (made from [`Self::mirror`] and
    /// [`Self::shot_impactors`]): each chunk's object, render centre, rotation and colour.
    pub fn attach_view(&mut self, gpu: &Gpu, renderer: &crate::render::Renderer) {
        let (_, _, chunk_object, impactor_base) = renderer.resident_targets();
        let mut chunks = Vec::with_capacity(self.chunk_of.len());
        for &(s, c) in &self.chunk_of {
            let ch = &self.mirror.structures[s].chunks[c];
            let q = rotation_quat(&ch.rotation);
            let col = crate::render::material_color(&ch.material);
            chunks.push([
                [ch.center.x as f32, ch.center.y as f32, ch.center.z as f32, f32::from_bits(chunk_object[s][c])],
                [q.x as f32, q.y as f32, q.z as f32, q.w as f32],
                [col[0], col[1], col[2], crate::render::material_surface(&ch.material)],
            ]);
        }
        let shot_bodies = self.shots.iter().map(|s| s.body).collect();
        self.fracture.set_view(gpu, &stress_gpu::fracture::ViewTables { chunks, shot_bodies, impactor_base });
    }

    /// The renderer's objects and (with `bonds`) bond lines from the bodies as they are,
    /// recorded into `encoder` (then `Renderer::draw_resident`). Returns the line vertices.
    pub fn encode_view(&mut self, gpu: &Gpu, encoder: &mut wgpu::CommandEncoder, renderer: &crate::render::Renderer, mode: u32, bonds: bool) -> u32 {
        let (objects, lines, _, _) = renderer.resident_targets();
        let bonds = bonds && 2 * self.tables.bond_count() as usize <= renderer.line_capacity();
        self.fracture.encode_view(gpu, encoder, objects, lines, mode, bonds);
        if bonds { 2 * self.tables.bond_count() } else { 0 }
    }

    /// The spheres strike prediction checks: the shots', then the launched islands'.
    pub fn strike_count(&self) -> usize {
        self.strikes.len()
    }

    /// The load path's network as the tables give it (the host's twin; stress-ref
    /// load_path.rs), its bonds in table order.
    pub fn load_path_network(&self) -> stress_ref::load_path::Network {
        let bonds: Vec<&stress_ref::solver::RtBond> = self.bond_source.iter().map(|&(s, i)| &self.mirror.bonds[s][i]).collect();
        load_path_network(&self.tables, &bonds)
    }

    /// Each table bond's reference bond (its strength, geometry and stiffness), in table
    /// order: the host's twins judge the GPU's verdicts by them.
    pub fn bond_laws(&self) -> Vec<&stress_ref::solver::RtBond> {
        self.bond_source.iter().map(|&(s, i)| &self.mirror.bonds[s][i]).collect()
    }

    /// Shots launched so far.
    pub fn fired(&self) -> usize {
        self.fired
    }

    /// The ground's modulus (the ingest's static side).
    pub fn ground_modulus(&self) -> f64 {
        self.ground_modulus
    }
}

impl RubbleEngine {
    /// The engine's buffers as the ingest and the fracture bind them.
    pub fn engine_buffers_now(&self) -> stress_gpu::ingest::EngineBuffers<'_> {
        stress_gpu::ingest::EngineBuffers { bodies: self.sim.body_buffer(), colliders: self.sim.collider_buffer(), contacts: self.sim.contact_buffer(), counters: self.sim.counters_buffer(), scratch: self.sim.scratch_buffer() }
    }
}

/// The load path's and the analytic strike's per-chunk tables: each chunk's bonds (the
/// load path's adjacency) and the struck material (the entry chunk's, `impact_local`): its
/// density, elasticity and rate law from the scene's material, its strengths its bonds'
/// least (as the pack authored them), the material's where it has no bond.
fn build_ext(t: &mut FractureTables, chunk_of: &[(usize, usize)], m: &stress_ref::solver::ReferenceSolver, scene: &Scene, bonds: &[&stress_ref::solver::RtBond], materials: stress_gpu::joint::MaterialTable) {
    let n = chunk_of.len();
    let mut incident: Vec<Vec<u32>> = vec![Vec::new(); n];
    for (i, b) in t.bonds.iter().enumerate() {
        incident[b[0] as usize].push(i as u32);
        incident[b[1] as usize].push(i as u32);
    }
    let f = |x: f64| x as f32;
    for (k, &(s, c)) in chunk_of.iter().enumerate() {
        let ch = &m.structures[s].chunks[c];
        let mat = scene.material(&ch.material);
        let first = t.ext.adjacency.len() as u32;
        t.ext.adjacency.extend(&incident[k]);
        let (mut tensile, mut compressive, mut shear) = (f64::INFINITY, f64::INFINITY, f64::INFINITY);
        for &i in &incident[k] {
            let st = &bonds[i as usize].strength;
            tensile = tensile.min(st.tensile);
            compressive = compressive.min(if st.compressive.is_finite() { st.compressive } else { mat.compressive_strength });
            shear = shear.min(st.cohesion.min(st.shear_cap));
        }
        if incident[k].is_empty() {
            (tensile, compressive, shear) = (mat.tensile_strength, mat.compressive_strength, mat.cohesion.min(mat.shear_cap.unwrap_or(f64::INFINITY)));
        }
        let dif = mat.dif;
        let d = dif.unwrap_or(stress_ref::material::DifParams { reference_rate: 1.0, exponent: 0.0, transition_rate: 1.0, exponent_high: 0.0, max: 0.0 });
        t.ext.chunks.push([
            [f32::from_bits(first), f32::from_bits(incident[k].len() as u32), 0.0, 0.0],
            [f(mat.density), f(tensile), f(compressive), f(shear)],
            [f(d.reference_rate), f(d.exponent), f(d.transition_rate), f(d.exponent_high)],
            [if dif.is_some() { f(d.max) } else { 0.0 }, f(mat.poisson_ratio), f(mat.youngs_modulus * scene.sim.stiffness_scale), 0.0],
        ]);
    }
    t.ext.materials = materials.materials.iter().map(|g| [g.strength, g.energy, g.dif, g.misc, g.kind_flags.map(f32::from_bits)]).collect();
}

/// The load path's network of the tables (stress-ref load_path.rs): the chunks as the GPU
/// has them (centre, mass, inertia, body, support), the bonds in table order.
fn load_path_network(t: &FractureTables, bonds: &[&stress_ref::solver::RtBond]) -> stress_ref::load_path::Network {
    use stress_ref::load_path::{Bond, Chunk, Network};
    use stress_ref::math::Mat3;
    let chunks: Vec<Chunk> = t
        .chunks
        .iter()
        .enumerate()
        .map(|(k, c)| {
            let i = |a: f32| a as f64;
            let inertia = Mat3 { m: [[i(c[1][0]), i(c[1][3]), i(c[2][0])], [i(c[1][3]), i(c[1][1]), i(c[2][1])], [i(c[2][0]), i(c[2][1]), i(c[1][2])]] };
            Chunk { centre: Vec3::new(i(c[0][0]), i(c[0][1]), i(c[0][2])), mass: i(c[0][3]), inertia, body: t.chunk_body[k] as usize, support: t.info[k] & INFO_SUPPORT != 0 }
        })
        .collect();
    let net_bonds = t.bonds.iter().zip(bonds).map(|(b, d)| Bond::new(b[0] as usize, b[1] as usize, &d.geometry, &d.stiffness)).collect();
    Network::new(chunks, net_bonds)
}

/// The load path's warm start: every body settled under gravity (f64, solved to 1e-9 or
/// 20000 iterations), so frame 0 starts from equilibrium.
fn load_path_warm_start(t: &FractureTables, net: &stress_ref::load_path::Network) -> Vec<[[f32; 4]; 2]> {
    let g = Vec3::new(t.gravity[0] as f64, t.gravity[1] as f64, t.gravity[2] as f64);
    let loads: Vec<[f64; 6]> = net.chunks.iter().map(|c| [g.x * c.mass, g.y * c.mass, g.z * c.mass, 0.0, 0.0, 0.0]).collect();
    let loads = net.relieve(&loads);
    let fixed = net.fixed();
    let alive = vec![true; net.bonds.len()];
    let mut x = vec![[0.0; 6]; net.chunks.len()];
    net.solve(&loads, &fixed, &alive, &mut x, 1e-9, 20_000);
    x.iter().map(|d| [[d[0] as f32, d[1] as f32, d[2] as f32, 0.0], [d[3] as f32, d[4] as f32, d[5] as f32, 0.0]]).collect()
}

/// A rotation matrix's quaternion.
pub fn rotation_quat(m: &stress_ref::math::Mat3) -> Quat {
    let r = |i: usize, j: usize| m.m[i][j];
    let glam_m = glam::DMat3::from_cols(glam::DVec3::new(r(0, 0), r(1, 0), r(2, 0)), glam::DVec3::new(r(0, 1), r(1, 1), r(2, 1)), glam::DVec3::new(r(0, 2), r(1, 2), r(2, 2)));
    let q = glam::DQuat::from_mat3(&glam_m).normalize();
    Quat { w: q.w, x: q.x, y: q.y, z: q.z }
}

/// Blast's graph over the fracture's chunks and bonds, index for index, from the scene's Blast
/// authoring (one structure: the fracture's chunk `c` is the scene's chunk `c`, and each
/// fracture bond names the scene bond it came from).
fn blast_graph(scene: &Scene, t: &FractureTables, bond_source: &[(usize, usize)]) -> Result<(stress_ref::blast_bond::BlastGraph, Vec<stress_ref::blast_bond::BlastMaterial>), String> {
    use stress_ref::blast_bond::{BlastBond, BlastGraph, BlastNode};
    let a = scene.blast.as_ref().ok_or("blast_gpu: the scene has no Blast authoring (import its pack with the profile's import options)")?;
    let body = match scene.bodies.as_slice() {
        [body] => body,
        _ => return Err(format!("blast_gpu: Blast authoring covers one structure, the scene has {}", scene.bodies.len())),
    };
    if a.nodes.len() != t.chunks.len() || a.bonds.len() != body.bonds.len() {
        return Err(format!("blast_gpu: {} Blast nodes and {} bonds for {} chunks and {} bonds", a.nodes.len(), a.bonds.len(), t.chunks.len(), body.bonds.len()));
    }
    let nodes = a.nodes.iter().map(|n| BlastNode { position: Vec3::from_array(n.position), mass: n.mass, inertia: 0.0, volume: n.volume }).collect();
    let mut bonds = Vec::with_capacity(t.bonds.len());
    for (f, (&(s, bi), tb)) in bond_source.iter().zip(&t.bonds).enumerate() {
        let (d, sb) = (a.bonds[bi], &body.bonds[bi]);
        if s != 0 || [sb.a as u32, sb.b as u32] != [tb[0], tb[1]] {
            return Err(format!("blast_gpu: fracture bond {f} is structure {s} bond {bi}, chunks {:?}; the scene's is {:?}", [tb[0], tb[1]], [sb.a, sb.b]));
        }
        let material = a.materials.get(d.material).ok_or(format!("blast_gpu: bond {bi}: material {} of {}", d.material, a.materials.len()))?;
        bonds.push(BlastBond { nodes: [sb.a, sb.b], centroid: Vec3::from_array(d.centroid), normal: Vec3::from_array(d.normal), area: d.area, modulus: material.modulus, material: d.material });
    }
    Ok((BlastGraph::new(nodes, bonds, blast_settings()?)?, a.materials.clone()))
}

/// Blast's graph for a scene without Blast authoring (a GLB, the lab's cuboid houses): its
/// inputs taken from the structures as the threshold world resolved them, every structure in
/// one graph. A node is its chunk at its centre of mass (structure frame), with its mass and
/// solid volume; a support is static (mass 0). A bond is its patch's centroid, normal and area;
/// its material holds the bond's own strengths (Weibull factor applied) as both Blast limits,
/// so a bond breaks where rubble's strength puts it (no gradual damage, which needs elastic
/// limits the scene does not author), and Mohr-Coulomb off, as in vibe-land's native
/// configuration. One material per distinct set of strengths.
fn blast_graph_derived(m: &stress_ref::solver::ReferenceSolver, chunk_of: &[(usize, usize)], t: &FractureTables, bond_source: &[(usize, usize)]) -> Result<(stress_ref::blast_bond::BlastGraph, Vec<stress_ref::blast_bond::BlastMaterial>), String> {
    use stress_ref::blast_bond::{BlastBond, BlastGraph, BlastMaterial, BlastNode};
    let nodes = chunk_of
        .iter()
        .map(|&(s, c)| {
            let ch = &m.structures[s].chunks[c];
            BlastNode { position: ch.center, mass: if ch.support == Support::None { ch.mass } else { 0.0 }, inertia: 0.0, volume: ch.volume() }
        })
        .collect();
    let mut materials: Vec<BlastMaterial> = Vec::new();
    let mut bonds = Vec::with_capacity(t.bonds.len());
    for (&(s, bi), tb) in bond_source.iter().zip(&t.bonds) {
        let b = &m.bonds[s][bi];
        let (st, w) = (&b.strength, b.weibull);
        let material = BlastMaterial {
            compression_elastic: st.compressive * w,
            compression_fatal: st.compressive * w,
            tension_elastic: st.tensile * w,
            tension_fatal: st.tensile * w,
            shear_elastic: st.cohesion * w,
            shear_fatal: st.cohesion * w,
            residual_area_fraction: 0.0,
            modulus: st.youngs_modulus,
            shear_friction: 0.0,
            shear_capacity_limit: 0.0,
        };
        let index = match materials.iter().position(|x| *x == material) {
            Some(i) => i,
            None => {
                materials.push(material);
                materials.len() - 1
            }
        };
        let g = &b.geometry;
        bonds.push(BlastBond { nodes: [tb[0] as usize, tb[1] as usize], centroid: g.centroid, normal: g.normal, area: g.area, modulus: material.modulus, material: index });
    }
    Ok((BlastGraph::new(nodes, bonds, blast_settings()?)?, materials))
}

/// The profile's Blast solve: PhysX's native (resident) stage as vibe-land runs it on the Mac,
/// or `STRESS_BLAST_SOLVER=host` the CUDA host path (vibe-land's `blast` backend), for
/// comparison.
/// `STRESS_BLAST_FORCE_TOL=1e-3`: the native solve's force tolerance (vibe-land's
/// `VIBE_NATIVE_STRESS_FORCE_TOLERANCE`, off by default there too).
fn blast_settings() -> Result<stress_ref::blast_bond::BlastSettings, String> {
    use stress_ref::blast_bond::BlastSettings;
    let mut s = match std::env::var("STRESS_BLAST_SOLVER").as_deref() {
        Err(_) | Ok("native") => BlastSettings::native(),
        Ok("host") => BlastSettings::default(),
        Ok(other) => return Err(format!("STRESS_BLAST_SOLVER={other}: expected native or host")),
    };
    if let Ok(t) = std::env::var("STRESS_BLAST_FORCE_TOL") {
        s.force_tolerance = t.parse().map_err(|_| format!("STRESS_BLAST_FORCE_TOL={t}: expected a number"))?;
    }
    // `STRESS_BLAST_SECTION_BENDING=1` (a measurement, off by default): bending and twist
    // from each bond's own section (`BlastSettings::section_bending`: the square patch
    // `6 M / a^3` for a bond without an authored section) instead of the capped gain.
    match std::env::var("STRESS_BLAST_SECTION_BENDING").as_deref() {
        Err(_) | Ok("0") => {}
        Ok("1") => s.section_bending = true,
        Ok(other) => return Err(format!("STRESS_BLAST_SECTION_BENDING={other}: expected 0 or 1")),
    }
    Ok(s)
}
