//! End to end through the real `World` step: a ball and one or two concrete walls, the hit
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
//! Not covered here, because the window does not work them out yet: box strikers, vehicles and
//! joints between bodies. They have no test and no claim.
#![cfg(feature = "stress")]

use rubble::*;
use stress_ref::scene::{ImpactorShape, Scene};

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

/// The world after a step, in the scene's frame.
#[derive(Clone, Debug)]
struct Step {
    ball: V3,
    at: V3,
    /// Joints broken so far, wall by wall.
    broken: Vec<usize>,
    /// Contacts taken as strikes and joints broken inside a step, so far.
    strikes: u32,
    in_step: u32,
    /// The ball's speed as this step's hit left it, had it one.
    hit: Option<V3>,
    /// Everything that moves: momentum, kinetic energy, and the most gravity gave it this step.
    momentum: V3,
    kinetic: f64,
    fell: f64,
    error: u32,
}

/// Runs `scene` through the World, each wall a destructible of its own, all of it turned by
/// `turn` about the vertical (as a city places its buildings).
fn run(scene: &Scene, turn: f64, steps: usize) -> Vec<Step> {
    let mut scene = scene.clone().with_derived();
    scene.sim.methods = stress_ref::scene::Methods::established();
    stress_ref::capability::Profile::LoadPath.apply_scene(&mut scene);
    let shot = scene.impactors[0].clone();
    let ImpactorShape::Sphere { radius } = shot.shape else { panic!("a ball") };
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
    let ball = w.create_body(&BodyDef { linear_velocity: out(shot.velocity), is_bullet: true, ..BodyDef::dynamic(out(shot.position)) }).unwrap();
    // The scene's friction between ball and wall; the engine takes the two sides' geometric mean.
    let mu = scene.material(&shot.material).friction.min(scene.material(&scene.bodies[0].chunks[0].material).friction);
    let material = SurfaceMaterial { friction: (mu * mu / 0.5) as f32, ..SurfaceMaterial::default() };
    w.create_sphere_shape(ball, &ShapeDef { update_body_mass: false, material, ..ShapeDef::default() }, [0.0; 3], radius as f32).unwrap();
    let i = (0.4 * shot.mass * radius * radius) as f32;
    w.body_set_mass_data(ball, MassData { mass: shot.mass as f32, center: [0.0; 3], rotational_inertia: [[i, 0.0, 0.0], [0.0, i, 0.0], [0.0, 0.0, i]] }).unwrap();
    w.body_set_projectile(ball, Some(Projectile::default())).unwrap();

    let mut broken = vec![0; placed.len()];
    let mut strikes = 0;
    (0..steps)
        .map(|_| {
            let frame = w.step_sync().unwrap();
            for e in &frame.destruction_events {
                if let DestructionEvent::BondsBroken { destructible, bonds, .. } = e {
                    broken[placed.iter().position(|d| d == destructible).unwrap()] += bonds.len();
                }
            }
            let runs = w.stress_runs();
            assert_eq!(runs.len(), 1, "one fracture for the walls");
            let r = &runs[0];
            assert!(r.profile == "load_path" && r.in_step && !r.predicted && r.impact == Some(stress_ref::capability::PulseModel::Window), "the model asked for: {r:?}");
            let struck = std::mem::replace(&mut strikes, r.strikes) != r.strikes;
            let hit = r.window.as_ref().filter(|_| struck).and_then(|h| h.strikers.iter().find(|s| s.body == ball.index()).map(|s| level(s.after)));
            let (mut momentum, mut kinetic, mut fell) = ([0.0; 3], 0.0, 0.0);
            for b in w.sim().download_bodies().iter().filter(|b| b.inv_mass > 0.0) {
                let (m, v) = (1.0 / b.inv_mass as f64, back(b.linear_vel));
                let q = glam::Quat::from_array(b.orientation);
                let spin = (q.conjugate() * glam::Vec3::from_array(b.angular_vel)).as_dvec3();
                let inertia = glam::Vec3::from_array(b.inv_inertia).as_dvec3();
                for a in 0..3 {
                    momentum[a] += m * v[a];
                    kinetic += 0.5 * if inertia[a] > 0.0 { spin[a] * spin[a] / inertia[a] } else { 0.0 };
                }
                kinetic += 0.5 * m * dot(v, v);
                fell += m * -scene.gravity[2] * DT * (-v[2]).max(0.0);
            }
            let b = w.read_body_state(ball).unwrap();
            Step { ball: back(b.linear_velocity), at: back(b.transform.position), broken: broken.clone(), strikes: r.strikes, in_step: r.in_step_breaks, hit, momentum, kinetic, fell, error: r.error }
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
    let shot = &scene.impactors[0];
    let ImpactorShape::Sphere { radius } = shot.shape else { panic!("a ball") };
    let v0 = norm(shot.velocity);
    let d = shot.velocity.map(|x| x / v0);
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
    if ends == Ends::Through {
        rows.push(row("steps the ball's hit was worked out in", "1 or more".into(), hits.len().to_string(), !hits.is_empty()));
    }
    rows.push(row("speed after the step - speed the hit gave (m/s)", format!("<= {:.2}", STEP_KEEPS * v0), format!("{:.3} (step {})", kept.0, kept.1), kept.0 <= STEP_KEEPS * v0));

    // It goes as far as its speed takes it.
    let gone = (0..steps.len())
        .map(|k| {
            let (from, came) = if k == 0 { (shot.position, v0) } else { (steps[k - 1].at, speed(k - 1)) };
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
        let deepest = steps.iter().map(|s| dot(s.at, d) + radius).fold(f64::MIN, f64::max);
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
            rows.push(row(["first wall broken", "second wall broken"][i], "1 joint or more".into(), n.to_string(), *n > 0));
        }
    }

    // Nothing made: momentum and energy.
    let p0 = shot.mass * v0;
    if closed {
        let off = steps.iter().map(|s| norm([0, 1, 2].map(|a| s.momentum[a] - shot.mass * shot.velocity[a]))).fold(0.0, f64::max);
        rows.push(row("momentum off, all bodies (of the ball's)", format!("<= {MOMENTUM}"), format!("{:.5}", off / p0), off <= MOMENTUM * p0));
    } else {
        let most = steps.iter().map(|s| dot(s.momentum, d)).fold(f64::MIN, f64::max);
        rows.push(row("momentum along the hit, all bodies (of the ball's)", format!("<= {}", 1.0 + MOMENTUM), format!("{:.5}", most / p0), most <= p0 * (1.0 + MOMENTUM)));
    }
    let e0 = 0.5 * shot.mass * v0 * v0;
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
    let s = scene(name);
    let steps = run(&s, turn, steps_of(name));
    let rows = judge(name, &s, &steps, ends);
    print(&if turn == 0.0 { name.to_string() } else { format!("{name}, turned {:.0} degrees", turn.to_degrees()) }, &rows);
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

/// Puts a bug back (`edit` on the fracture's WGSL) and checks the table sees it.
fn caught(what: &str, name: &'static str, edit: impl Fn(&str) -> String + 'static) {
    let s = scene(name);
    let steps = stress_gpu::gpu::with_wgsl_edit(move |set, wgsl| if set == "fracture" { edit(wgsl) } else { wgsl.to_string() }, || run(&s, 0.0, steps_of(name)));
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
