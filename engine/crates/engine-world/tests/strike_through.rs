//! End to end through the real `World` step: a ball or a box and one or two concrete walls, the hit
//! worked out in the step it happens (`ImpactPulse::Window`), against the reference on the same
//! scenes (`stress_rubble::scenes::world_hits`; its side in `data/strike_through.jsonl`,
//! written by stress-rubble's `examples/world_hits.rs`).
//!
//! What must hold (the owner's requirement, 2026-12-30): what a hit breaks, breaks in that step,
//! and the striker carries on with what the breaking and the pushing left it; it is never
//! stopped or pushed back as if the structure were one solid piece that then breaks. Each test
//! prints its table and fails on any row. The `caught_*` tests put an old bug back into the
//! shaders and must see rows fail.
//!
//! The tolerances were set before the first run (this file's first commit), from the reference
//! alone: it runs each scene at its own step, a half and a quarter of it, and its spread over
//! those is how far apart two right answers may be.
//!
//! A striker is a ball, a box, a body of several boxes, or a piece of another building that breaks
//! too. Not covered here: colliders of other shapes (an error, never a wrong answer) and joints
//! between bodies. They have no test and no claim.
#![cfg(feature = "stress")]

use rubble::*;
use stress_gpu::window_film::FilmFrame;
use stress_ref::scene::{ImpactorDesc, ImpactorShape, Scene};

type V3 = [f64; 3];

/// The speed after the engine's step against the speed the hit gave, of the impact speed.
const STEP_KEEPS: f64 = 0.01;
/// How far the ball gets in a step against its speeds before and after it (a sweep that holds it
/// back at its first touch leaves its speed alone), of the impact speed's.
const TRAVEL: f64 = 0.01;
/// The speed after each step against the reference's, of the impact speed; or twice the
/// reference's own spread at that step where that is more.
const SPEED: f64 = 0.10;
/// The same where the wall stops the ball (the rebound is small: all of it is spread).
const REBOUND: f64 = 0.25;
/// What the ball may lose after the hit's step beyond what the reference's loses.
const LATER_LOSS: f64 = 0.05;
/// Joints broken, against the reference's range: a factor.
const JOINTS: f64 = 2.0;
/// A closed system's momentum, of the ball's.
const MOMENTUM: f64 = 0.005;
/// Its angular momentum, of the ball's momentum a metre off (the walls are 2 m across).
const ANGULAR: f64 = 0.01;
/// How much further than its spin takes it the striker, or a fragment of [`LARGE`] pieces or
/// more, may turn in a step (rad). Small pieces may spin up and down again within one.
const TURN: f64 = 0.1;
const LARGE: usize = 10;
/// Kinetic energy gained in a step beyond gravity's work, of the ball's.
const ENERGY: f64 = 0.001;
/// How far a stopped ball's front may pass the wall's face (m).
const CROSSING: f64 = 0.02;

const DT: f64 = 1.0 / 60.0;

fn dot(a: V3, b: V3) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

fn norm(a: V3) -> f64 {
    dot(a, a).sqrt()
}

/// The reference's runs of a scene: at its own step, a half and a quarter of it.
struct Reference {
    ball: Vec<Vec<V3>>,
    broken: Vec<Vec<f64>>,
}

impl Reference {
    fn of(name: &str) -> Reference {
        let text = include_str!("data/strike_through.jsonl");
        let mut runs: Vec<serde_json::Value> = text.lines().map(|l| serde_json::from_str(l).unwrap()).filter(|v: &serde_json::Value| v["scene"] == name).collect();
        runs.sort_by(|a, b| b["safety"].as_f64().unwrap().total_cmp(&a["safety"].as_f64().unwrap()));
        assert_eq!(runs.len(), 3, "{name}: the reference at three steps");
        Reference {
            ball: runs.iter().map(|r| serde_json::from_value(r["ball"].clone()).unwrap()).collect(),
            broken: runs.iter().map(|r| serde_json::from_value(r["broken"].clone()).unwrap()).collect(),
        }
    }

    /// The ball's speed along `d` after step `k`: the finest run's, and the runs' spread.
    fn speed(&self, k: usize, d: V3) -> (f64, f64) {
        let v: Vec<f64> = self.ball.iter().map(|b| dot(b[k], d)).collect();
        let (lo, hi) = v.iter().fold((f64::MAX, f64::MIN), |a, x| (a.0.min(*x), a.1.max(*x)));
        (v[2], hi - lo)
    }

    fn joints(&self) -> (f64, f64) {
        let n: Vec<f64> = self.broken.iter().map(|b| *b.last().unwrap()).collect();
        (n.iter().copied().fold(f64::MAX, f64::min), n.iter().copied().fold(0.0, f64::max))
    }
}

/// A body's rotation in the World, of one turned `q` (w first) in the scene and with the scene
/// `turn` about the vertical.
fn spun(q: [f64; 4], turn: f64) -> [f32; 4] {
    assert!(q[1] == 0.0 && q[2] == 0.0, "turned about the vertical alone");
    let half = 0.5 * turn + q[3].atan2(q[0]);
    [0.0, half.sin() as f32, 0.0, half.cos() as f32]
}

/// The scene's striker: its impactor, or its last body (a piece of another building).
fn striker(scene: &Scene) -> (f64, V3, V3) {
    if let Some(k) = scene.impactors.first() {
        return (k.mass, k.position, k.velocity);
    }
    let b = scene.bodies.last().unwrap();
    let parts: Vec<(f64, V3)> = b.chunks.iter().map(|c| (8.0 * c.half_extents.iter().product::<f64>() * scene.material(&c.material).density, c.center)).collect();
    let mass: f64 = parts.iter().map(|p| p.0).sum();
    (mass, [0, 1, 2].map(|a| parts.iter().map(|p| p.0 * p.1[a]).sum::<f64>() / mass + b.position[a]), b.linear_velocity)
}

/// How far the striker's front is ahead of its middle, along `d`.
fn front(shot: &ImpactorDesc, d: V3) -> f64 {
    match shot.shape {
        ImpactorShape::Sphere { radius } => radius,
        ImpactorShape::Box { half_extents: h } => {
            let (s, c) = (2.0 * shot.orientation[3].atan2(shot.orientation[0])).sin_cos();
            (c * d[0] + s * d[1]).abs() * h[0] + (c * d[1] - s * d[0]).abs() * h[1] + d[2].abs() * h[2]
        }
    }
}

/// The world after a step, in the scene's frame.
#[derive(Clone, Debug)]
struct Step {
    ball: V3,
    at: V3,
    /// Joints broken so far, wall by wall.
    broken: Vec<usize>,
    /// The joints that broke in this step.
    let_go: Vec<u32>,
    /// Contacts taken as strikes and joints broken inside a step, so far.
    strikes: u32,
    in_step: u32,
    /// The ball's speed as this step's hit left it, had it one.
    hit: Option<V3>,
    /// Everything that moves: momentum, kinetic energy, and the most gravity gave it this step.
    momentum: V3,
    angular: V3,
    kinetic: f64,
    fell: f64,
    /// The furthest the striker or a large fragment turned beyond what its spin gives (rad).
    turned: f64,
    error: u32,
}

/// The angle between two rotations (rad).
fn between(a: [f32; 4], b: [f32; 4]) -> f64 {
    let q = glam::Quat::from_array(a).conjugate() * glam::Quat::from_array(b);
    2.0 * (q.xyz().length() as f64).atan2(q.w.abs() as f64)
}

/// Runs `scene` through the World, each wall a destructible of its own, all of it turned by
/// `turn` about the vertical (as a city places its buildings). `parts`: a box striker as so many
/// boxes on one body, side by side.
fn run(scene: &Scene, turn: f64, parts: usize, steps: usize) -> Vec<Step> {
    run_filmed(scene, turn, parts, steps, None)
}

/// [`run`], with the inside of each step filmed into `film` where asked.
fn run_filmed(scene: &Scene, turn: f64, parts: usize, steps: usize, mut film: Option<&mut Vec<Vec<FilmFrame>>>) -> Vec<Step> {
    let mut scene = scene.clone().with_derived();
    scene.sim.methods = stress_ref::scene::Methods::established();
    stress_ref::capability::Profile::LoadPath.apply_scene(&mut scene);
    let shot = scene.impactors.first().cloned();
    // The scene is Z up, the World Y up; `turn` about the vertical.
    let (s, c) = turn.sin_cos();
    let out = |p: V3| [(c * p[0] - s * p[1]) as f32, p[2] as f32, -(s * p[0] + c * p[1]) as f32];
    let back = |p: [f32; 3]| {
        let q = [p[0] as f64, -p[2] as f64, p[1] as f64];
        [c * q[0] + s * q[1], -s * q[0] + c * q[1], q[2]]
    };
    let level = |q: [f32; 3]| [c * q[0] as f64 + s * q[1] as f64, -s * q[0] as f64 + c * q[1] as f64, q[2] as f64];

    let mut capacity = stress_rubble::capacity_for(&scene);
    let chunks: usize = scene.bodies.iter().map(|b| b.chunks.len()).sum();
    capacity.max_contacts = stress_rubble::threshold::contact_capacity(chunks, capacity.max_contacts, 1 << 30);
    capacity.max_candidates = capacity.max_candidates.max(capacity.max_contacts);
    let walls: Vec<DestructibleAssetDesc> = scene
        .bodies
        .iter()
        .map(|b| {
            let mut one = scene.clone();
            one.bodies = vec![b.clone()];
            one.impactors.clear();
            one.probes.clear();
            DestructibleAssetDesc::from_stress_scene(&one).unwrap()
        })
        .collect();
    let solver = engine_schema::AvbdParams { gravity_y: scene.gravity[2] as f32, ..walls[0].solver_for(StrengthModel::LoadPath).unwrap() };
    assert!((solver.dt as f64 - DT).abs() < 1e-6, "a step of 1/60 s");
    let mut w = World::new(
        GpuContext::Default,
        &WorldDef { capacity, gravity: [0.0, scene.gravity[2] as f32, 0.0], solver, enable_sleep: false, contacts: ContactStorage::Canonical, ..WorldDef::default() },
    )
    .unwrap();
    let half = 0.5 * turn as f32;
    let placed: Vec<DestructibleId> = walls
        .iter()
        .map(|a| {
            let a = w.create_destructible_asset(a).unwrap();
            w.create_destructible(&DestructibleDef {
                model: StrengthModel::LoadPath,
                fracture: FractureOptions { impact_response: Some(ImpactResponse { pulse: ImpactPulse::Window, scale_pct: 100 }), ..FractureOptions::default() },
                transform: Transform::new([0.0; 3], [0.0, half.sin(), 0.0, half.cos()]),
                asleep: false,
                ..DestructibleDef::new(a)
            })
            .unwrap()
        })
        .collect();
    let ball = shot.as_ref().map(|shot| {
        let ball = w.create_body(&BodyDef { linear_velocity: out(shot.velocity), rotation: spun(shot.orientation, turn), is_bullet: true, ..BodyDef::dynamic(out(shot.position)) }).unwrap();
        // The scene's friction between ball and wall; the engine takes the two sides' geometric mean.
        let mu = scene.material(&shot.material).friction.min(scene.material(&scene.bodies[0].chunks[0].material).friction);
        let material = SurfaceMaterial { friction: (mu * mu / 0.5) as f32, ..SurfaceMaterial::default() };
        let shape = ShapeDef { update_body_mass: false, material, ..ShapeDef::default() };
        let i = match shot.shape {
            ImpactorShape::Sphere { radius } => {
                w.create_sphere_shape(ball, &shape, [0.0; 3], radius as f32).unwrap();
                [0.4 * shot.mass * radius * radius; 3]
            }
            ImpactorShape::Box { half_extents: [x, y, z] } => {
                let half = [x / parts as f64, z, y].map(|h| h as f32);
                for p in 0..parts {
                    // Every other part the same box given lying a quarter turn round.
                    let at = [(2 * p + 1) as f32 * half[0] - x as f32, 0.0, 0.0];
                    let (half, q) = if p % 2 == 0 { (half, [0.0, 0.0, 0.0, 1.0]) } else { ([half[2], half[1], half[0]], [0.0, 0.5f32.sqrt(), 0.0, 0.5f32.sqrt()]) };
                    w.create_transformed_box_shape(ball, &shape, half, Transform::new(at, q)).unwrap();
                }
                [y * y + z * z, x * x + y * y, x * x + z * z].map(|r2| shot.mass / 3.0 * r2)
            }
        }
        .map(|i| i as f32);
        w.body_set_mass_data(ball, MassData { mass: shot.mass as f32, center: [0.0; 3], rotational_inertia: [[i[0], 0.0, 0.0], [0.0, i[1], 0.0], [0.0, 0.0, i[2]]] }).unwrap();
        w.body_set_projectile(ball, Some(Projectile::default())).unwrap();
        ball
    });
    for (d, b) in placed.iter().zip(&scene.bodies).filter(|(_, b)| b.linear_velocity != [0.0; 3]) {
        let body = w.destructible_chunk_body(*d, 0).unwrap();
        w.body_set_linear_velocity(body, out(b.linear_velocity)).unwrap();
    }

    // Each piece's and the striker's rotation and spin.
    let pieces: Vec<(DestructibleId, u32)> = placed.iter().zip(&scene.bodies).flat_map(|(&d, b)| (0..b.chunks.len() as u32).map(move |c| (d, c))).collect();
    let mut turns: Vec<([f32; 4], f64)> = Vec::new();
    let mut broken = vec![0; placed.len()];
    let mut strikes = 0;
    (0..steps)
        .map(|_| {
            if film.is_some() {
                w.film_stress_window(64, chunks as u32, 32 * chunks as u32).unwrap();
            }
            let mut let_go = Vec::new();
            let frame = w.step_sync().unwrap();
            if let Some(film) = &mut film {
                film.push(w.stress_window_film().unwrap());
            }
            for e in &frame.destruction_events {
                if let DestructionEvent::BondsBroken { destructible, bonds, .. } = e {
                    broken[placed.iter().position(|d| d == destructible).unwrap()] += bonds.len();
                    let_go.extend(bonds.iter().map(|&b| b as u32));
                }
            }
            let runs = w.stress_runs();
            assert_eq!(runs.len(), 1, "one fracture for the walls");
            let r = &runs[0];
            assert!(r.profile == "load_path" && r.in_step && !r.predicted && r.impact == Some(stress_ref::capability::PulseModel::Window), "the model asked for: {r:?}");
            let struck = std::mem::replace(&mut strikes, r.strikes) != r.strikes;
            let hit = r.window.as_ref().filter(|_| struck).and_then(|h| h.strikers.iter().find(|s| ball.is_some_and(|b| s.body == b.index())).map(|s| level(s.after)));
            let (mut momentum, mut angular, mut kinetic, mut fell) = ([0.0; 3], [0.0; 3], 0.0, 0.0);
            let of: Vec<BodyId> = pieces.iter().map(|&(d, c)| w.destructible_chunk_body(d, c).unwrap()).collect();
            // The striker's own bodies: the ball, or what is left of the piece that flew in.
            let own: std::collections::HashSet<u32> = match ball {
                Some(b) => [b.index()].into(),
                None => pieces.iter().zip(&of).filter(|(p, _)| p.0 == *placed.last().unwrap()).map(|(_, b)| b.index()).collect(),
            };
            let (mut weight, mut at, mut went) = (0.0, [0.0; 3], [0.0; 3]);
            for (i, b) in w.sim().download_bodies().iter().enumerate().filter(|(_, b)| b.inv_mass > 0.0) {
                let (m, v) = (1.0 / b.inv_mass as f64, back(b.linear_vel));
                let q = glam::Quat::from_array(b.orientation);
                let spin = (q.conjugate() * glam::Vec3::from_array(b.angular_vel)).as_dvec3();
                let inertia = glam::Vec3::from_array(b.inv_inertia).as_dvec3();
                let by = glam::DVec3::from_array([0, 1, 2].map(|a| if inertia[a] > 0.0 { spin[a] / inertia[a] } else { 0.0 }));
                let (x, spin_of) = (back(b.position), back((q * by.as_vec3()).to_array()));
                if own.contains(&(i as u32)) {
                    weight += m;
                    (0..3).for_each(|a| (at[a] += m * x[a], went[a] += m * v[a]).0);
                }
                for a in 0..3 {
                    momentum[a] += m * v[a];
                    angular[a] += m * (x[(a + 1) % 3] * v[(a + 2) % 3] - x[(a + 2) % 3] * v[(a + 1) % 3]) + spin_of[a];
                    kinetic += 0.5 * if inertia[a] > 0.0 { spin[a] * spin[a] / inertia[a] } else { 0.0 };
                }
                kinetic += 0.5 * m * dot(v, v);
                fell += m * -scene.gravity[2] * DT * (-v[2]).max(0.0);
            }
            let mut count = std::collections::HashMap::new();
            of.iter().for_each(|b| *count.entry(b.index()).or_insert(0) += 1);
            let states: std::collections::HashMap<u32, ([f32; 4], f64)> = of.iter().chain(&ball).map(|&b| (b.index(), w.read_body_state(b).unwrap())).map(|(i, b)| (i, (b.transform.rotation, glam::Vec3::from_array(b.angular_velocity).length() as f64))).collect();
            let now: Vec<([f32; 4], f64)> = of.iter().chain(&ball).map(|b| states[&b.index()]).collect();
            // At rest where placed before the first step.
            let before = |i: usize| turns.get(i).copied().unwrap_or((if i < of.len() { [0.0, half.sin(), 0.0, half.cos()] } else { spun(shot.as_ref().unwrap().orientation, turn) }, 0.0));
            let turned = (0..now.len())
                .filter(|&i| i == of.len() || count[&of[i].index()] >= LARGE)
                .map(|i| between(before(i).0, now[i].0) - DT * before(i).1.max(now[i].1))
                .fold(0.0, f64::max);
            turns = now;
            Step { ball: went.map(|p| p / weight), at: at.map(|p| p / weight), broken: broken.clone(), let_go, strikes: r.strikes, in_step: r.in_step_breaks, hit, momentum, angular, kinetic, fell, turned, error: r.error }
        })
        .collect()
}

struct Row {
    what: &'static str,
    expected: String,
    actual: String,
    ok: bool,
}

fn row(what: &'static str, expected: String, actual: String, ok: bool) -> Row {
    Row { what, expected, actual, ok }
}

#[derive(Clone, Copy, PartialEq)]
enum Ends {
    Through,
    Held,
}

/// Every requirement of a run, as a table.
fn judge(name: &str, scene: &Scene, steps: &[Step], ends: Ends) -> Vec<Row> {
    let (mass, from, velocity) = striker(scene);
    let block = scene.impactors.is_empty();
    let v0 = norm(velocity);
    let d = velocity.map(|x| x / v0);
    let reference = Reference::of(name);
    let closed = scene.gravity == [0.0; 3];
    let speed = |k: usize| dot(steps[k].ball, d);
    let total = |k: usize| steps[k].broken.iter().sum::<usize>();
    let start = |k: usize| if k == 0 { (0, 0, 0) } else { (total(k - 1), steps[k - 1].strikes, steps[k - 1].in_step) };
    let last = steps.len() - 1;
    let mut rows = Vec::new();

    let error = steps[last].error;
    rows.push(row("the fracture's error bits", "0".into(), error.to_string(), error == 0));

    // The speed after the engine's step is the one the hit gave (and the step's weight).
    let hits: Vec<(usize, V3)> = steps.iter().enumerate().filter_map(|(k, s)| s.hit.map(|h| (k, h))).collect();
    let kept = hits.iter().map(|&(k, h)| (norm([0, 1, 2].map(|a| steps[k].ball[a] - h[a] - scene.gravity[a] * DT)), k)).fold((0.0, 0), |a, b| if b.0 > a.0 { b } else { a });
    if ends == Ends::Through && !block {
        rows.push(row("steps the ball's hit was worked out in", "1 or more".into(), hits.len().to_string(), !hits.is_empty()));
    }
    if !block {
        rows.push(row("speed after the step - speed the hit gave (m/s)", format!("<= {:.2}", STEP_KEEPS * v0), format!("{:.3} (step {})", kept.0, kept.1), kept.0 <= STEP_KEEPS * v0));
    }

    // It goes as far as its speed takes it.
    let gone = (0..steps.len())
        .map(|k| {
            let (from, came) = if k == 0 { (from, v0) } else { (steps[k - 1].at, speed(k - 1)) };
            let went = dot([0, 1, 2].map(|a| steps[k].at[a] - from[a]), d) / DT;
            ((came.min(speed(k)) - went).max(went - came.max(speed(k))), k, went, came)
        })
        .fold((f64::MIN, 0, 0.0, 0.0), |a, b| if b.0 > a.0 { b } else { a });
    rows.push(row(
        "distance gone in a step / its time, the furthest off (m/s)",
        format!("{:.2} to {:.2}, +- {:.2} (step {})", gone.3.min(speed(gone.1)), gone.3.max(speed(gone.1)), TRAVEL * v0, gone.1),
        format!("{:.2}", gone.2),
        gone.0 <= TRAVEL * v0,
    ));

    // Step by step against the reference.
    let slack = |k: usize| (if ends == Ends::Held { REBOUND } else { SPEED } * v0).max(2.0 * reference.speed(k, d).1);
    let (off, k) = (0..steps.len()).map(|k| ((speed(k) - reference.speed(k, d).0).abs() / slack(k), k)).fold((0.0, 0), |a, b| if b.0 > a.0 { b } else { a });
    rows.push(row(
        "speed after every step, the furthest off (m/s)",
        format!("{:.2} +- {:.2} (step {k})", reference.speed(k, d).0, slack(k)),
        format!("{:.2}", speed(k)),
        off <= 1.0,
    ));
    rows.push(row("speed at the end (m/s)", format!("{:.2} +- {:.2}", reference.speed(last, d).0, slack(last)), format!("{:.2}", speed(last)), (speed(last) - reference.speed(last, d).0).abs() <= slack(last)));

    let (lo, hi) = reference.joints();
    if ends == Ends::Held {
        rows.push(row("joints broken", format!("{lo:.0} to {hi:.0}"), total(last).to_string(), total(last) as f64 <= hi));
        let deepest = steps.iter().map(|s| dot(s.at, d) + front(&scene.impactors[0], d)).fold(f64::MIN, f64::max);
        rows.push(row("the ball's front past the wall's face (m)", format!("<= {CROSSING}"), format!("{deepest:.3}"), deepest <= CROSSING));
    } else {
        rows.push(row("joints broken", format!("{:.0} to {:.0}", lo / JOINTS, hi * JOINTS), total(last).to_string(), (lo / JOINTS..=hi * JOINTS).contains(&(total(last) as f64))));
        // The first touch is the step the ball first slows in.
        let touch = (0..steps.len()).find(|&k| speed(k) < v0 * (1.0 - STEP_KEEPS)).unwrap_or(usize::MAX);
        let first = (0..steps.len()).find(|&k| total(k) > 0).unwrap_or(usize::MAX);
        let inside = first <= last && steps[first].in_step > start(first).2;
        rows.push(row("the wall breaks in the step the ball touches it", format!("step {touch}, inside the step"), format!("step {first}, {}", if inside { "inside the step" } else { "after it" }), touch == first && inside));
        let slowest = (0..steps.len()).map(speed).fold(f64::MAX, f64::min);
        rows.push(row("never stopped or pushed back: slowest (m/s)", "> 0".into(), format!("{slowest:.2}"), slowest > 0.0));
        // The steps after: nothing left over from before the break slows it.
        if touch < last {
            let (lost, own) = (speed(touch) - speed(last), reference.speed(touch, d).0 - reference.speed(last, d).0);
            let room = (LATER_LOSS * v0).max(2.0 * reference.speed(last, d).1.max(reference.speed(touch, d).1));
            rows.push(row("speed lost in the steps after the first hit (m/s)", format!("{own:.2}, at most {room:.2} more"), format!("{lost:.2}"), lost <= own + room));
        }
        for (i, n) in steps[last].broken.iter().enumerate() {
            rows.push(row(if block && i + 1 == steps[last].broken.len() { "the block itself broken" } else { ["first wall broken", "second wall broken"][i] }, "1 joint or more".into(), n.to_string(), *n > 0));
        }
    }

    // Nothing made: momentum and energy.
    let p0 = mass * v0;
    if closed {
        let off = steps.iter().map(|s| norm([0, 1, 2].map(|a| s.momentum[a] - mass * velocity[a]))).fold(0.0, f64::max);
        rows.push(row("momentum off, all bodies (of the ball's)", format!("<= {MOMENTUM}"), format!("{:.5}", off / p0), off <= MOMENTUM * p0));
        let l0 = { let (x, v) = (from, velocity); [0, 1, 2].map(|a| mass * (x[(a + 1) % 3] * v[(a + 2) % 3] - x[(a + 2) % 3] * v[(a + 1) % 3])) };
        let off = steps.iter().map(|s| norm([0, 1, 2].map(|a| s.angular[a] - l0[a]))).fold(0.0, f64::max);
        rows.push(row("angular momentum off, all bodies (of the ball's at 1 m)", format!("<= {ANGULAR}"), format!("{:.5}", off / p0), off <= ANGULAR * p0));
    } else {
        let most = steps.iter().map(|s| dot(s.momentum, d)).fold(f64::MIN, f64::max);
        rows.push(row("momentum along the hit, all bodies (of the ball's)", format!("<= {}", 1.0 + MOMENTUM), format!("{:.5}", most / p0), most <= p0 * (1.0 + MOMENTUM)));
    }
    let (most, k) = steps.iter().enumerate().map(|(k, s)| (s.turned, k)).fold((0.0, 0), |a, b| if b.0 > a.0 { b } else { a });
    rows.push(row("turned beyond its spin, striker or large fragment (rad)", format!("<= {TURN}"), format!("{most:.3} (step {k})"), most <= TURN));
    let e0 = 0.5 * mass * v0 * v0;
    let made = (0..steps.len()).map(|k| (steps[k].kinetic - if k == 0 { e0 } else { steps[k - 1].kinetic } - steps[k].fell, k)).fold((f64::MIN, 0), |a, b| if b.0 > a.0 { b } else { a });
    rows.push(row("energy made in a step (of the ball's)", format!("<= {ENERGY}"), format!("{:.5} (step {})", made.0 / e0, made.1), made.0 <= ENERGY * e0));
    rows
}

fn print(name: &str, rows: &[Row]) {
    println!("\n{name}");
    println!("  {:58} | {:36} | {:28} |", "what", "expected", "actual");
    for r in rows {
        println!("  {:58} | {:36} | {:28} | {}", r.what, r.expected, r.actual, if r.ok { "pass" } else { "FAIL" });
    }
}

fn scene(name: &str) -> Scene {
    stress_rubble::scenes::world_hits(0.25).into_iter().find(|(n, _)| *n == name).unwrap().1
}

fn steps_of(name: &str) -> usize {
    Reference::of(name).ball[0].len()
}

fn hold(name: &str, turn: f64, ends: Ends) -> Vec<Step> {
    hold_as(name, turn, 1, ends)
}

fn hold_as(name: &str, turn: f64, parts: usize, ends: Ends) -> Vec<Step> {
    let s = scene(name);
    let steps = run(&s, turn, parts, steps_of(name));
    let rows = judge(name, &s, &steps, ends);
    print(&format!("{name}, turned {:.0} degrees, striker of {parts} part(s)", turn.to_degrees()), &rows);
    let failed: Vec<&str> = rows.iter().filter(|r| !r.ok).map(|r| r.what).collect();
    assert!(failed.is_empty(), "{name}: {failed:?}\n{:?}", steps.iter().map(|s| (dot(s.ball, [0.0, 1.0, 0.0]), s.broken.clone())).collect::<Vec<_>>());
    steps
}

#[test]
fn a_ball_goes_through_a_free_wall() {
    hold("through_free", 0.0, Ends::Through);
}

#[test]
fn a_ball_goes_through_a_wall_placed_at_an_angle() {
    hold("through_free", 30f64.to_radians(), Ends::Through);
}

#[test]
fn a_ball_goes_through_a_standing_wall() {
    hold("through_standing", 0.0, Ends::Through);
}

/// The view of a hit's inside (`World::film_stress_window`): the solver's own state, each joint
/// once with the force it carries, and the step no different for being watched.
#[test]
fn a_hits_film_shows_each_joint_once_and_changes_nothing() {
    let (name, mut film) = ("through_standing", Vec::new());
    let s = scene(name);
    let (plain, watched) = (run(&s, 0.0, 1, steps_of(name)), run_filmed(&s, 0.0, 1, steps_of(name), Some(&mut film)));
    for (k, (a, b)) in plain.iter().zip(&watched).enumerate() {
        assert_eq!((a.ball, &a.broken, a.in_step), (b.ball, &b.broken, b.in_step), "step {k}, not filmed and filmed");
    }
    let (mut before, mut held, mut pulling) = (0, 0, 0);
    let mut gone = std::collections::HashSet::new();
    for (k, (frames, step)) in film.iter().zip(&watched).enumerate() {
        let new = std::mem::replace(&mut before, step.in_step);
        let already = gone.clone();
        gone.extend(step.let_go.iter().copied());
        let Some(last) = frames.last() else {
            assert_eq!(step.in_step, new, "step {k} broke joints inside it and has no film");
            continue;
        };
        println!("step {k}: {} moments, {} pieces, {} joints, {} let go, {} strikers", frames.len(), last.pieces.len(), last.joints.len(), last.joints.iter().filter(|j| j.broken).count(), last.strikers.len());
        for f in frames {
            let bonds: std::collections::HashSet<u32> = f.joints.iter().map(|j| j.bond).collect();
            assert_eq!(bonds.len(), f.joints.len(), "step {k}, {} s: each joint once", f.time);
            assert!(f.joints.iter().all(|j| j.a != j.b && j.force.iter().all(|x| x.is_finite())));
        }
        // (The faces of a joint broken in an earlier step still meet, and are shown as broken.)
        let seen: Vec<u32> = last.joints.iter().filter(|j| j.broken && !already.contains(&j.bond)).map(|j| j.bond).collect();
        assert_eq!(seen.len() as u32, step.in_step - new, "step {k}: the joints seen to let go are the ones it broke");
        assert!(seen.iter().all(|b| step.let_go.contains(b)), "step {k}: and the world says so");
        let still = |p: u32| last.pieces[p as usize].motion.moved == [0.0; 3];
        pulling += last.joints.iter().filter(|j| !j.broken && j.load > 0.0 && j.force != [0.0; 3]).count();
        held += last.joints.iter().filter(|j| (still(j.a) || still(j.b)) && j.load > 0.0).count();
    }
    assert!(film.iter().any(|f| !f.is_empty()), "the hit was filmed");
    assert!(held > 0, "joints to the held pieces, with what they carried");
    assert!(pulling > 100, "the force each joint carries: {pulling} have one");
}

#[test]
fn two_walls_reached_in_one_step_both_break_in_it() {
    let steps = hold("two_in_a_step", 0.0, Ends::Through);
    let first = |i: usize| steps.iter().position(|s| s.broken[i] > 0).unwrap();
    assert_eq!(first(0), first(1), "both walls break in the step that reaches both");
}

#[test]
fn a_second_wall_further_on_breaks_in_its_own_step() {
    let steps = hold("two_apart", 0.0, Ends::Through);
    let first = |i: usize| steps.iter().position(|s| s.broken[i] > 0).unwrap();
    assert!(first(1) > first(0) + 1, "the second wall is reached later: {} and {}", first(0), first(1));
    let k = first(1);
    assert!(steps[k].ball[1] < steps[k - 1].ball[1], "it breaks in the step the ball reaches it");
}

/// 4.1 kg at 250 m/s: what is left in the engine's step from before the break weighs most on it.
#[test]
fn a_light_shot_goes_through_a_wall() {
    hold("light_through", 0.0, Ends::Through);
}

/// The same shot at two walls it reaches within one step: it can hit any of their 440 pieces.
#[test]
fn a_light_shot_breaks_two_walls_in_one_step() {
    let steps = hold("light_two", 0.0, Ends::Through);
    let first = steps.iter().position(|s| s.broken[0] > 0).unwrap();
    assert!(steps[first].broken[1] > 0, "both walls in the step it reaches them");
}

#[test]
fn a_tap_the_wall_can_stop_breaks_nothing() {
    hold("held_tap", 0.0, Ends::Held);
}

#[test]
fn a_ball_rolling_up_to_a_wall_breaks_nothing() {
    hold("held_lean", 0.0, Ends::Held);
}

#[test]
fn a_box_goes_through_a_free_wall() {
    hold("box_free", 0.0, Ends::Through);
}

/// Everything turned, so that neither box lies along the World's axes.
#[test]
fn a_box_goes_through_a_wall_placed_at_an_angle() {
    hold("box_free", 30f64.to_radians(), Ends::Through);
}

#[test]
fn a_box_goes_through_a_wall_edge_first() {
    hold("box_corner", 0.0, Ends::Through);
}

#[test]
fn a_box_breaks_two_walls_in_one_step() {
    let steps = hold("box_two", 0.0, Ends::Through);
    let first = |i: usize| steps.iter().position(|s| s.broken[i] > 0).unwrap();
    assert_eq!(first(0), first(1), "both walls break in the step that reaches both");
}

/// A small vehicle's body: a tonne at 15 m/s.
#[test]
fn a_vehicle_sized_box_goes_through_a_standing_wall() {
    hold("box_standing", 0.0, Ends::Through);
}

#[test]
fn a_box_the_wall_can_stop_breaks_nothing() {
    hold("box_tap", 0.0, Ends::Held);
}

/// `box_free`'s and `box_corner`'s box made of three boxes on one body, as a vehicle's is.
#[test]
fn a_body_of_several_boxes_goes_through_a_wall() {
    hold_as("box_free", 0.7, 3, Ends::Through);
    hold_as("box_corner", 0.0, 3, Ends::Through);
}

/// A piece of a building thrown into a wall: both break.
#[test]
fn a_flying_block_goes_through_a_wall() {
    hold("block_free", 0.0, Ends::Through);
}

#[test]
fn a_flying_block_breaks_two_walls_in_one_step() {
    let steps = hold("block_two", 0.4, Ends::Through);
    let first = (0..steps.len()).find(|&k| steps[k].broken[0] > 0).unwrap();
    assert!(steps[first].broken[1] > 0, "both walls in the step it reaches them");
}

/// Puts a bug back (`edit` on the fracture's WGSL) and checks the table sees it.
fn caught(what: &str, name: &'static str, edit: impl Fn(&str) -> String + 'static) {
    let s = scene(name);
    let steps = stress_gpu::gpu::with_wgsl_edit(move |set, wgsl| if set == "fracture" { edit(wgsl) } else { wgsl.to_string() }, || run(&s, 0.0, 1, steps_of(name)));
    let rows = judge(name, &s, &steps, Ends::Through);
    print(&format!("{name}, with {what} put back"), &rows);
    assert!(rows.iter().any(|r| !r.ok), "{what} put back, and every check still passes");
}

fn replace_once(wgsl: &str, from: &str, to: &str) -> String {
    assert_eq!(wgsl.matches(from).count(), 1, "one `{from}` in the shader");
    wgsl.replace(from, to)
}

/// Puts an early return at the top of an entry point.
fn disable(wgsl: &str, entry: &str) -> String {
    let at = wgsl.find(&format!("fn {entry}(")).unwrap_or_else(|| panic!("no {entry}"));
    let open = at + wgsl[at..].find('{').unwrap() + 1;
    format!("{}\n    if (true) {{ return; }}\n{}", &wgsl[..open], &wgsl[open..])
}

/// WebGPU's and Metal's compare-and-exchange is the weak one: it may find the value it wants and
/// still store nothing. Here every joint's first one does, as the split finds its pieces.
#[test]
fn an_exchange_that_fails_for_nothing_changes_no_split() {
    let s = scene("light_through");
    let few = |steps: Vec<Step>| steps.into_iter().map(|s| (s.ball, s.at, s.let_go)).collect::<Vec<_>>();
    let as_it_is = few(run(&s, 0.0, 1, 12));
    let flaky = |w: &str| {
        let at = w.find("fn fr_uf_union(").expect("the split's union");
        let from = at + w[at..].find("atomicCompareExchangeWeak(&(atom_0[").expect("its exchange");
        let end = from + w[from..].find(").old_value").unwrap();
        let (slot, values) = w[from..end].split_once("[").unwrap().1.rsplit_once("]), ").unwrap();
        let turn = w[at..from].rsplit("guard_").next().unwrap().split(' ').next().unwrap();
        format!(
            "{}flaky({slot}, {values}, guard_{turn}{}\nfn flaky(at: u32, was: u32, to: u32, turn: u32) -> u32 {{\n    if (turn == 0u) {{ return was; }}\n    return atomicCompareExchangeWeak(&(atom_0[at]), was, to).old_value;\n}}\n",
            &w[..from],
            &w[end..].replacen(").old_value", ")", 1)
        )
    };
    let failing = stress_gpu::gpu::with_wgsl_edit(move |set, wgsl| if set == "fracture" { flaky(wgsl) } else { wgsl.to_string() }, || few(run(&s, 0.0, 1, 12)));
    assert!(as_it_is.iter().any(|s| !s.2.is_empty()), "the shot breaks the wall");
    assert_eq!(as_it_is, failing);
}

/// The step's contacts between the ball and what it broke, left in the engine's solve as they
/// were made before the break.
#[test]
fn caught_stale_contacts() {
    caught("the stale contacts", "light_through", |w| disable(w, "fr_sw_rows_b"));
}

/// The engine's continuous-collision sweep stopping the ball at where it first touched.
#[test]
fn caught_sweep_clamp() {
    caught("the sweep's clamp", "light_through", |w| replace_once(w, "(u32(65536))", "(u32(0))"));
}

/// A hit's turn given to the bodies as if it were a pose: each of them, the striker too, tipped
/// a quarter turn in every step with a hit (a ball shows nothing of it).
#[test]
fn caught_tipped_bodies() {
    caught("the tipped bodies", "box_free", |w| {
        let at = w.find("fn sw_turn_to_rubble_0(").expect("the turn's change of frame");
        let from = at + w[at..].find("return ").unwrap();
        let end = from + w[from..].find(';').unwrap();
        let name = w[at..].split('(').nth(1).unwrap().split(':').next().unwrap().trim().to_string();
        format!("{}return rot_to_rubble_0({name}){}", &w[..from], &w[end..])
    });
}
