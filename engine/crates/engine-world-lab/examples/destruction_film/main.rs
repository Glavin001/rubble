//! Films of the real `World` step breaking buildings: `StrengthModel::LoadPath` with the hit
//! worked out in the step it happens (`ImpactPulse::Window`), as `World` runs it. Nothing is
//! scripted: a take is buildings, what is thrown at them and a camera (`takes.rs`).
//!
//!   cargo run --release -p engine-world-lab --example destruction_film -- run TAKE OUT.take [--steps N] [--forces] [--inside STEP]
//!   cargo run --release -p engine-world-lab --example destruction_film -- draw OUT.take OUT.mp4 [--view load] [--slow N] [--still STEP]
//!
//!   cargo run --release -p engine-world-lab --example destruction_film -- inside OUT.take OUT.mp4 [--each N] [--still MOMENT]
//!
//! `run` steps the World and writes what it did, step by step: every piece's pose, its load
//! against its strength as the solver has it, the strikers, the joints broken. `draw` makes a
//! film of that file, offscreen (stress-rubble `render`), so a camera or a view can change
//! without running the physics again. `--slow N` draws N pictures a step, the poses in between
//! interpolated, and says so in the picture. `--dust` adds dust drawn from the pieces' sudden changes
//! of speed; it is not simulated.
//!
//! `run --forces` keeps what every joint carries in every step; `draw --view forces` draws it as
//! lines from piece to piece, `--since STEP` as the change since that step.
//!
//! `run --inside STEP` also keeps what the solver does within that step, every 4 (`--every`)
//! of its substeps of some 16 us, in OUT.hit; `inside` draws it (`hit.rs`): the force in every joint,
//! the joints letting go, the ball's speed.

mod draw;
mod forces;
mod hit;
mod take;
mod takes;

use rubble::*;
use take::{Recorded, Step};

pub const DT: f64 = 1.0 / 60.0;

/// The stress frame is Z up, the World Y up.
pub fn to_world(p: [f64; 3]) -> [f32; 3] {
    [p[0] as f32, p[2] as f32, -p[1] as f32]
}

pub fn from_world(p: [f32; 3]) -> [f64; 3] {
    [p[0] as f64, -p[2] as f64, p[1] as f64]
}

fn run(name: &str, out: &str, options: &[String]) -> anyhow::Result<()> {
    let value = |name: &str| options.iter().position(|o| o == name).and_then(|i| options.get(i + 1));
    let steps: Option<usize> = value("--steps").map(|v| v.parse()).transpose()?;
    let inside: Option<usize> = value("--inside").map(|v| v.parse()).transpose()?;
    let every: u32 = value("--every").map_or(Ok(4), |v| v.parse())?;
    let forces = options.iter().any(|o| o == "--forces");
    let take = takes::take(name)?;
    let steps = steps.unwrap_or((take.seconds / DT).round() as usize);
    let parts = take.parts.iter().map(|p| takes::load(&p.pack)).collect::<anyhow::Result<Vec<_>>>()?;
    let mut capacity = stress_rubble::default_capacity();
    let (mut pieces, mut hulls) = (0, 0);
    for p in &parts {
        let c = stress_rubble::capacity_for(&p.scene);
        capacity.max_hull_vertices = capacity.max_hull_vertices.max(c.max_hull_vertices);
        pieces += p.desc.chunks.len();
        hulls += p.desc.chunks.iter().map(|c| c.shapes.len()).sum::<usize>();
    }
    capacity.max_bodies = capacity.max_bodies.max((3 * (pieces + 20)).next_power_of_two() as u32);
    capacity.max_colliders = capacity.max_colliders.max((3 * (hulls + 20)).next_power_of_two() as u32);
    capacity.max_contacts = stress_rubble::threshold::contact_capacity(pieces, capacity.max_contacts, 1 << 30);
    capacity.max_candidates = capacity.max_candidates.max(4 * capacity.max_colliders);
    let solver = parts[0].desc.solver_for(StrengthModel::LoadPath).expect("a stress source");
    let mut w = World::new(
        GpuContext::Default,
        &WorldDef { capacity, gravity: [0.0, -9.81, 0.0], solver, enable_sleep: false, contacts: ContactStorage::Canonical, ..WorldDef::default() },
    )?;
    w.set_stress_view(true);
    let ground = w.create_body(&BodyDef { position: [0.0, -0.5, 0.0], ..BodyDef::default() })?;
    w.create_box_shape(ground, &ShapeDef::default(), [200.0, 0.5, 200.0])?;
    let mut placed = Vec::new();
    for (p, l) in take.parts.iter().zip(&parts) {
        let asset = w.create_destructible_asset(&l.desc)?;
        let half = 0.5 * p.heading as f32;
        let id = w.create_destructible(&DestructibleDef {
            model: StrengthModel::LoadPath,
            fracture: FractureOptions { impact_response: Some(ImpactResponse { pulse: ImpactPulse::Window, scale_pct: 100 }), ..FractureOptions::default() },
            transform: Transform::new(to_world(p.at), [0.0, half.sin(), 0.0, half.cos()]),
            asleep: false,
            ..DestructibleDef::new(asset)
        })?;
        if p.velocity != [0.0; 3] {
            w.body_set_linear_velocity(w.destructible_chunk_body(id, 0)?, to_world(p.velocity))?;
        }
        placed.push(id);
    }
    w.set_stress_forces(forces)?;
    let mut shots: Vec<Option<BodyId>> = vec![None; take.shots.len()];
    let mut record = Recorded::new(name, stress_gpu::gpu::describe(&w.device().adapter_info()), parts.iter().map(|p| p.desc.chunks.len() as u32).collect(), take.shots.len() as u32);
    let mut broken = 0;
    let started = std::time::Instant::now();
    for k in 0..steps {
        for (slot, s) in shots.iter_mut().zip(&take.shots).filter(|(_, s)| s.step == k) {
            let [x, y, z, r] = s.turn.map(|v| v as f32);
            let place = BodyDef { position: to_world(s.at), rotation: [x, z, -y, r], ..BodyDef::default() };
            let b = if s.mass > 0.0 {
                w.create_body(&BodyDef { linear_velocity: to_world(s.velocity), angular_velocity: to_world(s.spin), is_bullet: true, rotation: place.rotation, ..BodyDef::dynamic(place.position) })?
            } else {
                w.create_body(&place)?
            };
            let shape = ShapeDef { update_body_mass: false, ..ShapeDef::default() };
            // Its inertia about its own axes: the World's x, y and z are the stress frame's x, z and -y.
            let i = match s.form {
                takes::Form::Ball(r) => {
                    w.create_sphere_shape(b, &shape, [0.0; 3], r as f32)?;
                    [0.4 * s.mass * r * r; 3]
                }
                takes::Form::Box([hx, hy, hz]) => {
                    w.create_box_shape(b, &shape, [hx as f32, hz as f32, hy as f32])?;
                    [hz * hz + hy * hy, hx * hx + hy * hy, hx * hx + hz * hz].map(|i| s.mass / 3.0 * i)
                }
            }
            .map(|i| i as f32);
            if s.mass > 0.0 {
                w.body_set_mass_data(b, MassData { mass: s.mass as f32, center: [0.0; 3], rotational_inertia: [[i[0], 0.0, 0.0], [0.0, i[1], 0.0], [0.0, 0.0, i[2]]] })?;
                w.body_set_projectile(b, Some(Projectile::default()))?;
            }
            *slot = Some(b);
        }
        if inside == Some(k) {
            let joints: usize = parts.iter().map(|p| p.scene.bodies.iter().map(|b| b.bonds.len()).sum::<usize>()).sum();
            // Each joint on both its pieces, and as many contacts and pairs again.
            w.film_stress_window(every, pieces as u32, (6 * joints) as u32)?;
        }
        let t = std::time::Instant::now();
        let frame = w.step_sync()?;
        if inside == Some(k) {
            let hit = hit::record(&mut w, k, &placed, &record.chunks, &shots)?;
            println!("step {k}: {} moments of its hit", hit.moments.len());
            hit.save(&format!("{}.hit", out.trim_end_matches(".take")))?;
        }
        for e in &frame.destruction_events {
            if let DestructionEvent::BondsBroken { bonds, .. } = e {
                broken += bonds.len();
            }
        }
        let runs = w.stress_runs();
        anyhow::ensure!(runs.len() == 1 && runs[0].in_step && runs[0].profile == "load_path" && !runs[0].predicted, "the model asked for: {runs:?}");
        anyhow::ensure!(runs[0].error == 0, "step {k}: the fracture's error {}", runs[0].error);
        let mut step = Step { broken: broken as u32, strikes: runs[0].strikes, ..Step::default() };
        for &d in &placed {
            let n = record.chunks[step_part(&step, &record)] as usize;
            let load = w.destructible_chunk_stress(d)?;
            let base = step.pieces.len();
            for c in 0..n {
                let body = w.destructible_chunk_body(d, c as u32)?;
                let x = w.body_transform(body)?.map_or_else(|| w.body_initial_transform(body), Ok)?;
                step.pieces.push([x.position[0], x.position[1], x.position[2], x.rotation[0], x.rotation[1], x.rotation[2], x.rotation[3], load.map_or(0.0, |l| l[c].iter().copied().fold(0.0, f32::max))]);
                step.body.push(body.index());
            }
            debug_assert_eq!(step.pieces.len(), base + n);
        }
        if forces {
            for &d in &placed {
                step.joints.extend(w.destructible_joint_forces(d)?.unwrap_or_default().iter().map(|j| [j.shear[0], j.shear[1], j.normal, j.load]));
                for p in w.destructible_balance(d)?.unwrap_or_default() {
                    step.balance[0] += p.left;
                    step.balance[1] += p.load;
                }
            }
            anyhow::ensure!(k == 0 || step.joints.len() == record.joints, "step {k}: the forces of {} joints", step.joints.len());
            record.joints = step.joints.len();
        }
        for (s, shot) in shots.iter().zip(&take.shots) {
            step.shots.push(match s {
                None => [0.0; 8],
                Some(b) if shot.mass == 0.0 => {
                    let (p, q) = (w.body_initial_transform(*b)?.position, w.body_initial_transform(*b)?.rotation);
                    [p[0], p[1], p[2], q[0], q[1], q[2], q[3], -1.0]
                }
                Some(b) => {
                    let x = w.read_body_state(*b)?;
                    let v = x.linear_velocity.iter().map(|v| v * v).sum::<f32>().sqrt();
                    let (p, q) = (x.transform.position, x.transform.rotation);
                    [p[0], p[1], p[2], q[0], q[1], q[2], q[3], v.max(f32::MIN_POSITIVE)]
                }
            });
        }
        let most = step.pieces.iter().map(|p| p[7]).fold(0.0, f32::max);
        println!(
            "step {k}: {:.2} s; {broken} joints broken, {} hits, most loaded {most:.3}; shots {:?}",
            t.elapsed().as_secs_f64(),
            step.strikes,
            step.shots.iter().map(|s| (s[7] * 100.0).round() / 100.0).collect::<Vec<_>>()
        );
        record.steps.push(step);
        // Kept as it goes: a long take that stops still leaves its film.
        if k % 60 == 59 || k + 1 == steps {
            record.save(out)?;
        }
    }
    println!("{steps} steps in {:.0} s", started.elapsed().as_secs_f64());
    Ok(())
}

/// The part the next pieces of `step` belong to.
fn step_part(step: &Step, r: &Recorded) -> usize {
    let mut left = step.pieces.len();
    r.chunks
        .iter()
        .position(|&n| {
            let here = left == 0;
            left = left.saturating_sub(n as usize);
            here
        })
        .expect("a part")
}

fn main() -> anyhow::Result<()> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let arg = |i: usize| args.get(i).map(String::as_str);
    match (arg(0), arg(1), arg(2)) {
        (Some("run"), Some(name), Some(out)) => run(name, out, &args[3..]),
        (Some("inside"), Some(from), Some(to)) => hit::draw(from, &format!("{}.hit", from.trim_end_matches(".take")), to, &args[3..]),
        (Some("draw"), Some(from), Some(out)) => draw::draw(from, out, &args[3..]),
        (Some("sizes"), ..) => {
            for key in &args[1..] {
                let pack = match key.as_str() {
                    "car" => takes::Pack::Car,
                    "bus" => takes::Pack::Bus,
                    k if k.starts_with("file:") => takes::Pack::File(Box::leak(k[5..].to_string().into_boxed_str())),
                    k => takes::Pack::Built(Box::leak(k.to_string().into_boxed_str())),
                };
                let l = takes::load(&pack)?;
                let at: Vec<[f64; 3]> = l.desc.chunks.iter().map(|c| from_world(c.pose.position)).collect();
                let range = |i: usize| at.iter().map(|p| p[i]).fold((f64::MAX, f64::MIN), |(a, b), v| (a.min(v), b.max(v)));
                println!("{key}: {} pieces, {} joints, {} bodies, x {:.1?} y {:.1?} z {:.1?}", at.len(), l.scene.bodies.iter().map(|b| b.bonds.len()).sum::<usize>(), l.scene.bodies.len(), range(0), range(1), range(2));
            }
            Ok(())
        }
        _ => anyhow::bail!("run TAKE OUT.take [--steps N] [--forces] [--inside STEP [--every SUBSTEPS]] | draw IN.take OUT.mp4 [options] | inside IN.take OUT.mp4 [options]; takes: {}", takes::NAMES.join(", ")),
    }
}
