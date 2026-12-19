//! The crash reference suite (`engine/docs/crash-reference.md`): real crash tests and their
//! BeamNG counterparts, staged once and run everywhere.
//!
//! A [`CrashScenario`] is defined once here, in host Rust, on the explicit 2 kHz solver:
//! its bodies (generated designs by name, each with its own pose and speed), its static
//! boxes, cameras, named moments and acceptance criteria. [`CrashScenario::build`] turns it
//! into a fleet of [`ExplicitBeams`], which is what every executor takes: the CPU reference
//! ([`CpuRunner`]), CUDA (`engine-cuda`), wgpu and the browser's WebGPU. [`run`] steps any
//! [`Runner`], samples the state and returns a [`CrashReport`]; the tests, the command line,
//! the recorder and the web page all read that report. Nothing about a scenario is described
//! a second time anywhere else.
//!
//! Adding a scenario: one file with a `pub(super) fn scenario() -> CrashScenario`, and one
//! line in [`all`]. Its layout is a preset of a scenario family ([`family`], [`families`]:
//! the family's id and values; every scenario is one today), or its own code
//! ([`LayoutSource::Code`]) for a crash no family stages.

pub mod criteria;
#[cfg(test)]
mod known_tests;
pub mod desc;
pub mod families;
pub mod family;
pub mod metrics;
pub mod outline;
pub mod recording;
pub mod registry;
pub mod shape;
pub mod studio;
pub mod types;
mod s01_offset;
mod s02_wall;
mod s03_side_barrier;
mod s04_underride;
mod s05_truck_tbone;
mod s06_sandwich;
mod s07_wall_190;
mod s08_head_on;
mod s09_car_vs_suv;
mod s10_block_200;
mod s11_ncap_frontal_56;
mod s12_frontal_40;
mod s13_side_pole;
mod s14_ncap_side_mdb;

use crate::desc::SoftVehicleDesc;
use crate::explicit_beams::{ExplicitBeams, ExplicitBeamsSettings, StaticBox, StaticShape};
use crate::explicit_contact::{Dat, ExplicitBeamsWorld};
pub use criteria::{Basis, Criterion, CriterionResult, KnownFailure, Occurs, Tier};
pub use desc::{BodyDesc, BoxDesc, ScenarioDesc};
use glam::Vec3;
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

/// The solver's step (2 kHz) and how often a run is sampled (every 4 ms).
pub const DT: f32 = 0.0005;
pub const SAMPLE_STEPS: u32 = 8;
/// Runs per scenario: a tier-1 criterion holds on every one.
pub const RUNS: usize = 8;

/// Which part of a vehicle a beam belongs to. The generator names each part's section
/// ([`ZoneMap::parts`]); left and right come from the node's side at rest.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Section {
    /// Bumper, crush rails, subframe: the low load path ahead of the firewall.
    FrontLower,
    /// Hood, fenders, cowl: the high load path ahead of the firewall.
    FrontUpper,
    /// Pillars, sills, roof rails, floor, firewall: the survival cell.
    Cabin,
    Door,
    /// Behind the rear seats: trunk, rear rails, rear bumper.
    Rear,
    Wheel,
    Other,
}

/// A tape measure between two named nodes (door opening, wheelbase, roof height...).
/// An end may name several nodes joined by `+` (`n1+n2+n3`): it is then their centroid.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Gauge {
    pub name: String,
    pub a: String,
    pub b: String,
}

/// What the generator says about a design for crash measurement (written by
/// `engine-vehiclegen` beside the JBeam as `crash.json`). `parts`: a node-name prefix and
/// its section, longest prefix wins.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct ZoneMap {
    pub parts: Vec<(String, Section)>,
    pub gauges: Vec<Gauge>,
}

/// A design ready to spawn.
#[derive(Clone)]
pub struct Template {
    pub desc: SoftVehicleDesc,
    pub settings: ExplicitBeamsSettings,
    pub zones: ZoneMap,
}

pub type Templates = BTreeMap<String, Template>;

/// A design's box at rest in its own frame (forward +Z, up +Y).
#[derive(Clone, Copy, Debug)]
pub struct Extent {
    pub lo: Vec3,
    pub hi: Vec3,
    /// Its front and rear axles along +Z (the wheels' hub midpoints, foremost and
    /// rearmost); None without wheels.
    pub axles: Option<(f32, f32)>,
    /// Its wheels' lowest point (the lowest hub's height less its radius); None without
    /// wheels.
    pub wheel_low: Option<f32>,
}

impl Extent {
    pub fn of(d: &SoftVehicleDesc) -> Self {
        let (mut lo, mut hi) = (Vec3::splat(f32::MAX), Vec3::splat(f32::MIN));
        for n in &d.nodes {
            lo = lo.min(Vec3::from(n.position));
            hi = hi.max(Vec3::from(n.position));
        }
        let hub = |i: u32| d.nodes[i as usize].position[2];
        let z: Vec<f32> = d.wheels.iter().map(|w| 0.5 * (hub(w.node1) + hub(w.node2))).collect();
        let axles = (!z.is_empty()).then(|| z.iter().fold((f32::MIN, f32::MAX), |(f, r), &x| (f.max(x), r.min(x))));
        let wheel_low = d.wheels.iter().map(|w| 0.5 * (d.nodes[w.node1 as usize].position[1] + d.nodes[w.node2 as usize].position[1]) - w.radius).reduce(f32::min);
        Self { lo, hi, axles, wheel_low }
    }
    pub fn width(&self) -> f32 {
        self.hi.x - self.lo.x
    }
    pub fn length(&self) -> f32 {
        self.hi.z - self.lo.z
    }
}

/// One vehicle in a scenario. `at`: where its own origin stands on the ground; `yaw`: its
/// heading from +Z toward +X (rad); `speed`: along its heading (m/s).
#[derive(Clone, Debug)]
pub struct Body {
    /// The name criteria and reports use (`car`, `truck`, `trailer`...).
    pub name: String,
    pub design: String,
    pub at: Vec3,
    pub yaw: f32,
    pub speed: f32,
    /// Its velocity when it does not move along its heading (a crabbed barrier, a car carried
    /// sideways); None: `heading() * speed`.
    pub vel: Option<Vec3>,
    /// It rides a side-impact carrier ([`crate::crash_rigs::on_carrier`]: its tyres on
    /// low-friction pads, as a car launched sideways into a pole is in the real test).
    pub carrier: bool,
}

impl Body {
    pub fn new(name: &str, design: &str, at: Vec3, yaw: f32, speed: f32) -> Self {
        Self { name: name.into(), design: design.into(), at, yaw, speed, vel: None, carrier: false }
    }
    /// The same body on a side-impact carrier ([`Body::carrier`]).
    pub fn on_carrier(mut self) -> Self {
        self.carrier = true;
        self
    }
    pub fn heading(&self) -> Vec3 {
        Vec3::new(self.yaw.sin(), 0.0, self.yaw.cos())
    }
    pub fn velocity(&self) -> Vec3 {
        self.vel.unwrap_or(self.heading() * self.speed)
    }
}

/// A scenario laid out for one run: its bodies, its static boxes (centre, half extents)
/// and when the first contact is due (s).
#[derive(Clone, Debug, Default)]
pub struct Layout {
    pub bodies: Vec<Body>,
    pub boxes: Vec<(Vec3, Vec3)>,
    /// Box `i`'s turn about +Y (rad), where this has an entry `i`: the others (and every box
    /// of the Rust scenarios) are axis-aligned.
    pub box_yaw: Vec<f32>,
    pub impact_s: f32,
}

impl Layout {
    /// Box `i`'s turn about +Y (rad; 0: axis-aligned).
    pub fn yaw_of(&self, i: usize) -> f32 {
        self.box_yaw.get(i).copied().unwrap_or(0.0)
    }
    /// Box `i`'s rotation (identity when axis-aligned).
    pub fn rotation_of(&self, i: usize) -> glam::Quat {
        glam::Quat::from_rotation_y(self.yaw_of(i))
    }
}

/// A run's small deviation from nominal, so that no criterion is tuned to one lucky run.
/// Run 0 is nominal.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Jitter {
    /// Multiplies every speed (within 2 %).
    pub speed: f32,
    /// Moves the striking body across its path (m, within 2 cm).
    pub lateral: f32,
    /// Turns the striking body (rad, within 0.5°).
    pub yaw: f32,
}

impl Jitter {
    pub fn run(k: usize) -> Self {
        // A fixed low-discrepancy table in [-1, 1]: the same eight runs everywhere.
        const H: [[f32; 3]; 8] = [
            [0.0, 0.0, 0.0],
            [1.0, -0.5, 0.33],
            [-1.0, 0.5, -0.33],
            [0.5, 1.0, -1.0],
            [-0.5, -1.0, 1.0],
            [0.25, 0.75, 0.66],
            [-0.75, -0.25, -0.66],
            [0.75, 0.25, 0.11],
        ];
        let h = H[k % H.len()];
        Self { speed: 1.0 + 0.02 * h[0], lateral: 0.02 * h[1], yaw: 0.5f32.to_radians() * h[2] }
    }
}

/// The three contact settings every scenario is run in.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize, ts_rs::TS)]
#[serde(rename_all = "snake_case")]
pub enum Contact {
    Discrete,
    Edge,
    /// Edge contact plus continuous contact.
    Continuous,
}

impl Contact {
    pub const ALL: [Contact; 3] = [Contact::Discrete, Contact::Edge, Contact::Continuous];
    pub fn name(self) -> &'static str {
        match self {
            Contact::Discrete => "discrete",
            Contact::Edge => "edge",
            Contact::Continuous => "continuous",
        }
    }
    pub fn from_name(s: &str) -> Option<Self> {
        Self::ALL.into_iter().find(|c| c.name() == s)
    }
}

/// A fixed camera for stills and video, relative to the scene's point of impact.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, ts_rs::TS)]
pub struct Camera {
    pub name: String,
    pub eye: [f32; 3],
    pub target: [f32; 3],
}

/// A named instant to compare with a reference frame (ms after first contact).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, ts_rs::TS)]
pub struct Moment {
    pub name: String,
    pub after_impact_ms: f32,
}

/// Where the reference footage is.
#[derive(Clone, Copy, Debug, Serialize)]
pub struct Reference {
    pub video: &'static str,
    /// Seconds into the video.
    pub at_s: &'static [u32],
    pub real_test: &'static str,
}

pub const VIDEO: &str = "https://www.youtube.com/watch?v=Lqx2KKWI8aM";

/// A Rust scenario's layout: a function of each design's extent and the run's jitter.
pub type CodeLayout = fn(&dyn Fn(&str) -> Extent, Jitter) -> Layout;

/// Where a scenario's layout comes from: Rust code, or data ([`ScenarioDesc`], a scenario
/// recreated in the Reference Studio). [`CrashScenario::build`] and every runner take either.
#[derive(Clone)]
pub enum LayoutSource {
    Code(CodeLayout),
    Data(Box<ScenarioDesc>),
    /// A preset of a scenario family ([`family`]): the family's one layout from these values
    /// (every parameter's, checked), its bodies renamed to `names` in order where given.
    Family { family: &'static family::Family, values: family::Values, names: Vec<String> },
}

#[derive(Clone)]
pub struct CrashScenario {
    pub id: String,
    pub title: String,
    pub reference: Reference,
    /// The designs it needs (the consumer loads these templates).
    pub designs: Vec<String>,
    /// The run's layout from each design's extent.
    pub layout: LayoutSource,
    /// Simulated seconds after first contact.
    pub secs_after_impact: f32,
    pub cameras: Vec<Camera>,
    pub moments: Vec<Moment>,
    pub criteria: fn() -> Vec<Criterion>,
    /// Recreated from data ([`ScenarioDesc::scenario`]), not defined in Rust: it carries the
    /// law-based criteria only ([`desc::law_criteria`]).
    pub recreated: bool,
    /// Laid out from values other than its preset's ([`CrashScenario::with_values`]): the id
    /// of the scenario it was modified from; it carries the law-based criteria only.
    pub modified_from: Option<String>,
}

/// `&["a", "b"]` as owned names (the Rust scenarios' design lists).
pub(crate) fn names(x: &[&str]) -> Vec<String> {
    x.iter().map(|s| s.to_string()).collect()
}

/// Every scenario, in order.
pub fn all() -> Vec<CrashScenario> {
    vec![
        s01_offset::scenario(),
        s02_wall::scenario(),
        s03_side_barrier::scenario(),
        s04_underride::scenario(),
        s05_truck_tbone::scenario(),
        s06_sandwich::scenario(),
        s07_wall_190::scenario(),
        s08_head_on::scenario(),
        s09_car_vs_suv::scenario(),
        s10_block_200::scenario(),
        s11_ncap_frontal_56::scenario(),
        s12_frontal_40::scenario(),
        s13_side_pole::scenario(),
        s14_ncap_side_mdb::scenario(),
    ]
}

pub fn get(id: &str) -> Option<CrashScenario> {
    all().into_iter().find(|s| s.id.eq_ignore_ascii_case(id))
}

/// A scenario built for one run.
pub struct Built {
    pub layout: Layout,
    pub fleet: Vec<ExplicitBeams>,
    pub contact: Contact,
}

fn turned(d: &SoftVehicleDesc, yaw: f32) -> SoftVehicleDesc {
    let (s, c) = yaw.sin_cos();
    let mut o = d.clone();
    for n in &mut o.nodes {
        let [x, y, z] = n.position;
        n.position = [x * c + z * s, y, -x * s + z * c];
    }
    o
}

impl CrashScenario {
    pub fn layout_for(&self, templates: &Templates, jitter: Jitter) -> Result<Layout, String> {
        for d in &self.designs {
            if !templates.contains_key(d) {
                return Err(format!("{}: no template for design {d}", self.id));
            }
        }
        let extent = |d: &str| Extent::of(&templates[d].desc);
        Ok(match &self.layout {
            LayoutSource::Code(f) => f(&extent, jitter),
            LayoutSource::Data(d) => d.resolve(&extent, jitter),
            LayoutSource::Family { family, values, names } => {
                let mut l = (family.layout)(values, &extent, jitter);
                for (b, n) in l.bodies.iter_mut().zip(names) {
                    b.name = n.clone();
                }
                l
            }
        })
    }

    /// The fleet for one run: each body spawned at its pose and speed with every static box,
    /// in the contact setting asked for.
    pub fn build(&self, templates: &Templates, jitter: Jitter, contact: Contact) -> Result<Built, String> {
        let layout = self.layout_for(templates, jitter)?;
        let mut fleet = Vec::new();
        for b in &layout.bodies {
            let t = templates.get(&b.design).ok_or_else(|| format!("{}: no template for design {}", self.id, b.design))?;
            let d = turned(&t.desc, b.yaw);
            // Standing on its wheels (their tread 2 cm up), or on its lowest node when that is lower
            // or it has none.
            let e = Extent::of(&d);
            let lift = 0.02 - e.wheel_low.map_or(e.lo.y, |w| w.min(e.lo.y));
            let (mut s, _) = ExplicitBeams::from_desc_jbeam_raycast(&d, b.at + Vec3::Y * lift, b.velocity(), t.settings)?;
            s.surface_contact = true;
            // Match Vehicle Lab wallContact for rigs that request it. A free
            // vehicle pair has no wall and keeps its own self-contact rules.
            if d.wall_contact && !layout.boxes.is_empty() {
                (s.weighted_split, s.static_guard, s.budgeted_shift) = (true, true, true);
            }
            s.edge_contact = contact != Contact::Discrete;
            if b.carrier {
                crate::crash_rigs::on_carrier(&mut s);
            }
            for (i, &(c, h)) in layout.boxes.iter().enumerate() {
                // Axis-aligned boxes stay `StaticBox`es (every Rust scenario's); a turned one
                // is an oriented box shape.
                if layout.yaw_of(i) == 0.0 {
                    s.boxes.push(StaticBox::centered(c, h));
                } else {
                    s.shapes.push(StaticShape::oriented_box(c, h, layout.rotation_of(i)));
                }
            }
            s.finish();
            fleet.push(s);
        }
        Ok(Built { layout, fleet, contact })
    }

    /// Frames of [`SAMPLE_STEPS`] steps in a whole run.
    /// `CRASH_AFTER_S=SECS` (unset by default, a measurement) ends every run that long after
    /// impact, for the state part way in (`CRASH_BEAM_WORK` at 30 ms: what has yielded by the peak).
    pub fn samples(&self, layout: &Layout) -> usize {
        let after = std::env::var("CRASH_AFTER_S").ok().and_then(|v| v.parse::<f32>().ok()).unwrap_or(self.secs_after_impact);
        ((layout.impact_s + after) / (DT * SAMPLE_STEPS as f32)).ceil() as usize
    }
}

/// A beam's changing state.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct BeamState {
    pub rest: f32,
    pub broken: bool,
}

/// The state read from an executor: per body, its nodes' world positions and velocities and
/// its beams.
#[derive(Clone, Debug, Default)]
pub struct Sample {
    pub t: f32,
    pub pos: Vec<Vec<Vec3>>,
    pub vel: Vec<Vec<Vec3>>,
    pub beams: Vec<Vec<BeamState>>,
    /// Per body, its raycast wheels' spin (rad/s, in `drive.config.wheels` order; empty
    /// without raycast wheels or when the executor does not read them back).
    pub wheel_spin: Vec<Vec<f32>>,
}

/// An executor running a built fleet: the only thing a backend provides.
pub trait Runner {
    fn frame(&mut self, steps: u32) -> Result<(), String>;
    /// Positions, velocities and beams now (`t` is filled in by [`run`]).
    fn sample(&mut self) -> Result<Sample, String>;
    /// Energy the contact response has removed so far (J), where the executor counts it.
    fn contact_removed(&mut self) -> Option<f64> {
        None
    }
    /// Optional breakdown beyond the historical CCD-only kinetic counter.
    fn contact_diagnostics(&self, _metrics: &mut BTreeMap<String, f64>) {}
    /// Start a per-step trace (the 2 kHz time history, [`metrics::series::Fine`]): after every
    /// step, the mean velocity of each location in `sets`, a body and its nodes (unweighted; no
    /// nodes: the body's centre of mass, mass-weighted). False when the executor cannot trace;
    /// the run then has its 4 ms series only.
    fn start_trace(&mut self, _sets: &[(usize, Vec<usize>)]) -> bool {
        false
    }
    /// The traced velocities since the last call: per step, per location.
    fn take_trace(&mut self) -> Vec<Vec<glam::DVec3>> {
        Vec::new()
    }
    /// Whether continuous contact ran on any frame so far, where the executor can tell
    /// (`all.continuous_engaged`): an executor may take the setting and not run it for a
    /// scene (CUDA runs it on the split group path, including groups of one).
    fn continuous_engaged(&mut self) -> Option<bool> {
        None
    }
}

/// The CPU reference (and its per-step trace, when one is started).
pub struct CpuRunner(pub ExplicitBeamsWorld, Option<Trace>);

/// A per-step trace's node sets and the velocities taken since the last [`Runner::take_trace`].
struct Trace {
    sets: Vec<(usize, Vec<usize>)>,
    buf: Vec<Vec<glam::DVec3>>,
}

impl CpuRunner {
    pub fn new(built: &Built) -> Self {
        let mut w = ExplicitBeamsWorld::new(built.fleet.clone());
        w.continuous = (built.contact == Contact::Continuous).then(|| Dat::new(0.08, 0.85));
        Self(w, None)
    }
}

/// Each location's traced velocity: the mean over its nodes, or its body's mass-weighted
/// centre of mass's.
fn traced(w: &ExplicitBeamsWorld, sets: &[(usize, Vec<usize>)]) -> Vec<glam::DVec3> {
    use glam::DVec3;
    sets.iter()
        .map(|(b, set)| {
            let Some(v) = w.vehicles.get(*b) else { return DVec3::ZERO };
            if set.is_empty() {
                let (p, m) = v.nodes.iter().fold((DVec3::ZERO, 0.0), |(p, m), n| (p + f64::from(n.mass) * n.vel.as_dvec3(), m + f64::from(n.mass)));
                p / f64::max(m, 1e-12)
            } else {
                set.iter().filter_map(|&i| v.nodes.get(i)).map(|n| n.vel.as_dvec3()).sum::<DVec3>() / set.len() as f64
            }
        })
        .collect()
}

impl Runner for CpuRunner {
    fn frame(&mut self, steps: u32) -> Result<(), String> {
        match &mut self.1 {
            // `ExplicitBeamsWorld::frame` without vehicle sleep (wings, rebase, the steps), each
            // step observed; `engine-softbody-lab/tests/crash_series_rate.rs` holds a traced run
            // and an untraced one to the same metrics, bit for bit.
            Some(tr) if self.0.sleep.is_none() => {
                for v in &mut self.0.vehicles {
                    v.check_wings();
                    v.rebase_origin();
                }
                for _ in 0..steps {
                    self.0.step();
                    tr.buf.push(traced(&self.0, &tr.sets));
                }
            }
            _ => self.0.frame(steps),
        }
        Ok(())
    }
    fn start_trace(&mut self, sets: &[(usize, Vec<usize>)]) -> bool {
        if self.0.sleep.is_some() || sets.iter().any(|(b, _)| *b >= self.0.vehicles.len()) {
            return false;
        }
        self.1 = Some(Trace { sets: sets.to_vec(), buf: Vec::new() });
        true
    }
    fn take_trace(&mut self) -> Vec<Vec<glam::DVec3>> {
        self.1.as_mut().map_or(Vec::new(), |t| std::mem::take(&mut t.buf))
    }
    fn sample(&mut self) -> Result<Sample, String> {
        let v = &self.0.vehicles;
        Ok(Sample {
            t: 0.0,
            pos: v.iter().map(|s| s.positions()).collect(),
            vel: v.iter().map(|s| s.nodes.iter().map(|n| n.vel).collect()).collect(),
            beams: v.iter().map(|s| s.beams.iter().map(|b| BeamState { rest: b.rest, broken: b.broken }).collect()).collect(),
            wheel_spin: v.iter().map(|s| s.drive.as_deref().map_or(Vec::new(), |d| d.wheels.iter().map(|w| w.omega).collect())).collect(),
        })
    }
    fn contact_removed(&mut self) -> Option<f64> {
        self.0.continuous.as_ref().map(|d| -d.total.ccd.ke)
    }
    fn contact_diagnostics(&self, metrics: &mut BTreeMap<String, f64>) {
        let Some(d) = self.0.continuous.as_ref() else { return };
        let stats = &d.total;
        // spec_ke compares the final applied velocities to the pre-pass ones.
        // It includes CCD and restitution. Enforced truncation comes afterwards.
        let cut = if d.enforce { stats.ke_removed } else { 0.0 };
        metrics.insert("all.dat_kinetic_removed_j".into(), -stats.spec_ke + cut);
        // A subset of CCD. Excludes earlier static forces and position steps.
        metrics.insert("all.dat_wall_removed_j".into(), -stats.wall_ke);
        metrics.insert("all.ccd_unresolved".into(), stats.ccd.unresolved as f64);
        // A subset of unresolved. The last wall reaction could not be
        // checked against moving contacts within the re-list budget.
        metrics.insert("all.dat_wall_limit".into(), stats.wall_limit as f64);
        if d.measure_energy {
            metrics.insert("all.dat_impulse_work_j".into(), stats.contact_work);
            metrics.insert("all.dat_mechanical_change_j".into(), stats.contact_de);
        }
    }
    fn continuous_engaged(&mut self) -> Option<bool> {
        Some(self.0.continuous.is_some())
    }
}

/// One run's result: every metric by name, and each criterion judged on it.
#[derive(Clone, Debug, Serialize, Deserialize, ts_rs::TS)]
pub struct CrashReport {
    pub id: String,
    pub contact: Contact,
    pub run: usize,
    pub metrics: BTreeMap<String, f64>,
    pub results: Vec<CriterionResult>,
    /// The run's time histories ([`metrics::series`]); None from an executor that keeps only
    /// the metrics.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    #[ts(optional, type = "unknown")]
    pub series: Option<metrics::Series>,
}

impl CrashReport {
    /// Asserted criteria (tier 0 or 1, with a basis) that did not hold and are not known
    /// failures in this contact setting: these fail the run.
    pub fn failures(&self) -> Vec<&CriterionResult> {
        self.results.iter().filter(|r| r.fails_run()).collect()
    }
    /// Asserted criteria that did not hold and are known failures in this setting.
    pub fn known_failures(&self) -> Vec<&CriterionResult> {
        self.results.iter().filter(|r| r.known_failed()).collect()
    }
    /// What a reader must know to read the report honestly: a continuous run in which the
    /// executor did not run continuous contact is an edge run.
    pub fn notes(&self) -> Vec<String> {
        let mut o = Vec::new();
        if self.contact == Contact::Continuous && self.metrics.get("all.continuous_engaged") == Some(&0.0) {
            o.push("continuous contact did not engage on this executor for this scene: this is an edge-contact run (with the continuous setting's other switches)".into());
        }
        o
    }
    pub fn table(&self) -> String {
        let mut o = format!("{} run {} ({})\n", self.id, self.run, self.contact.name());
        for n in self.notes() {
            o += &format!("  note: {n}\n");
        }
        for r in &self.results {
            let mark = match (r.pass, r.asserted, r.known) {
                (true, true, _) => "pass",
                (false, true, true) => "KNOWN",
                (false, true, false) => "FAIL",
                (true, false, _) => "in  ",
                (false, false, _) => "out ",
            };
            o += &format!("  {mark} [{}] {}: {} against {} ({})\n", if r.asserted { r.tier.name() } else { "reported" }, r.name, r.shown(), r.band(), r.basis.split(':').next().unwrap_or(""));
        }
        o
    }
}

/// The criteria of `s` judged on a run's metrics in `contact`, with their known failures.
pub fn judge(s: &CrashScenario, metrics: &BTreeMap<String, f64>, contact: Contact) -> Vec<CriterionResult> {
    (s.criteria)().iter().map(|c| c.judge_in(metrics, contact)).collect()
}

/// The verdict on one scenario's runs in one contact setting ([`verdict`]).
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Verdict {
    /// What fails it: an asserted criterion failing without a known failure, and a known
    /// failure recorded as failing in every run that passed in all of them.
    pub failed: Vec<String>,
    /// Known failures that failed, with how many runs.
    pub known: Vec<String>,
    /// Neither: a known intermittent failure that did not occur, or a failure recorded for
    /// every run that passed in some.
    pub notes: Vec<String>,
}

impl Verdict {
    pub fn ok(&self) -> bool {
        self.failed.is_empty()
    }
}

/// The verdict on one scenario's runs in one contact setting (`reports`: the same
/// scenario and setting, each judged by [`run`]). An unknown failure fails it; a known
/// failure does not; a known failure recorded as failing in every run that passes in all
/// of them fails it with "known failure now passes: remove the entry", so the recorded list
/// only shrinks. An intermittent one never fails it for passing.
pub fn verdict(reports: &[CrashReport]) -> Verdict {
    let mut v = Verdict::default();
    let Some(first) = reports.first() else { return v };
    let (id, contact, n) = (&first.id, first.contact.name(), reports.len());
    for r in reports {
        for f in r.failures() {
            v.failed.push(format!("{id} run {} ({contact}): {} = {} outside {}", r.run, f.name, f.shown(), f.band()));
        }
    }
    for (i, c) in first.results.iter().enumerate() {
        if !(c.asserted && c.known) {
            continue;
        }
        let failing: Vec<usize> = reports.iter().filter(|r| r.results.get(i).is_some_and(|x| !x.pass)).map(|r| r.run).collect();
        let k = failing.len();
        let note = c.known_note.as_deref().unwrap_or("");
        match (k, c.known_occurs) {
            (0, Some(Occurs::EveryRun)) => v.failed.push(format!("{id} ({contact}): {}: known failure now passes in all {n} runs: remove the entry ({note})", c.name)),
            (0, _) => v.notes.push(format!("{id} ({contact}): {}: known intermittent failure did not occur in {n} runs", c.name)),
            (k, occurs) => {
                v.known.push(format!("{id} ({contact}): {}: known failure in {k} of {n} runs {failing:?}", c.name));
                if occurs == Some(Occurs::EveryRun) && k < n {
                    v.notes.push(format!("{id} ({contact}): {}: recorded as failing in every run, passed in {} of {n}: now intermittent", c.name, n - k));
                }
            }
        }
    }
    v
}

/// Steps `runner` through the scenario, sampling every [`SAMPLE_STEPS`] steps (each sample
/// also handed to `each`: frames for a film, a page's drawing), and judges the result.
pub fn run(
    s: &CrashScenario,
    templates: &Templates,
    built: &Built,
    run: usize,
    runner: &mut dyn Runner,
    each: &mut dyn FnMut(&Sample),
) -> Result<CrashReport, String> {
    let mut rec = metrics::Recorder::new(templates, built);
    let n = s.samples(&built.layout);
    let fine = runner.start_trace(&rec.trace_sets());
    for k in 0..=n {
        let mut x = runner.sample()?;
        x.t = k as f32 * DT * SAMPLE_STEPS as f32;
        rec.push(&x);
        each(&x);
        if k < n {
            runner.frame(SAMPLE_STEPS)?;
            if fine {
                rec.push_trace(runner.take_trace());
            }
        }
    }
    let (mut metrics, series) = rec.finish_with_series();
    runner.contact_diagnostics(&mut metrics);
    if let Some(j) = runner.contact_removed() {
        metrics.insert("all.contact_removed_j".into(), j);
    }
    if let Some(on) = runner.continuous_engaged() {
        metrics.insert("all.continuous_engaged".into(), f64::from(u8::from(on)));
    }
    let results = judge(s, &metrics, built.contact);
    Ok(CrashReport { id: s.id.clone(), contact: built.contact, run, metrics, results, series: Some(series) })
}
