//! The fracture lab's `threshold` mode in the world API (`StrengthModel::Threshold`):
//! the masonry arch and a cuboid house, each shot as the lab shoots, break bonds and
//! split into new bodies, as the lab's own `ThresholdWorld` does on the same scene.
#![cfg(feature = "stress")]

use rubble::*;

/// The capacity the lab's `ThresholdWorld::new` gives the scene (its plan hints follow
/// the contact capacity).
fn capacity(asset: &DestructibleAssetDesc) -> WorldCapacity {
    let stress = asset.stress.as_ref().unwrap();
    let solver = asset.solver_for(StrengthModel::Threshold).unwrap();
    let scene = stress.threshold_scene(1.0, solver.dt).unwrap();
    let chunks: usize = scene.bodies.iter().map(|b| b.chunks.len()).sum();
    let mut c = stress_rubble::capacity_for(&scene);
    c.max_bodies = c
        .max_bodies
        .max(((chunks + 16 + 4) as u32).next_power_of_two());
    c.max_contacts = stress_rubble::threshold::contact_capacity(chunks, c.max_contacts, 1 << 30);
    c.max_candidates = c.max_candidates.max(c.max_contacts);
    c
}

/// A world with the asset's threshold solver and the stress scene's ground, `offset`
/// placing the asset.
fn world_for(asset: &DestructibleAssetDesc, offset: [f32; 3]) -> World {
    let mut solver = asset
        .solver_for(StrengthModel::Threshold)
        .expect("threshold solver");
    // THRESHOLD_SLEEP=1 (probe): the engine's default sleep thresholds instead of never.
    let sleep = std::env::var("THRESHOLD_SLEEP").is_ok();
    if sleep {
        if std::env::var("THRESHOLD_WAKE_ON_TOUCH").is_ok() {
            solver = asset.sleeping_solver_for(StrengthModel::Threshold).unwrap();
        } else {
            let d = AvbdParams::default();
            solver.sleep_lin = d.sleep_lin;
            solver.sleep_ang = d.sleep_ang;
            solver.sleep_time = d.sleep_time;
        }
    }
    let def = WorldDef {
        capacity: capacity(asset),
        gravity: [0.0, solver.gravity_y, 0.0],
        solver,
        enable_sleep: sleep,
        contacts: ContactStorage::Canonical,
        ..WorldDef::default()
    };
    // THRESHOLD_CARRY=on|off (probe): force the resting-pair carry (`EngineFeatures::carry_rest`).
    let mut def = def;
    // THRESHOLD_FEATURES_ENV=1: the `ENGINE_*` feature controls (A/B runs).
    if std::env::var("THRESHOLD_FEATURES_ENV").is_ok() {
        def.features = engine_webgpu::EngineFeatures::from_env();
    }
    match std::env::var("THRESHOLD_CARRY").as_deref() {
        Ok("on") => {
            def.features.carry_rest = true;
            def.features.carry_with_archive = true;
        }
        Ok("off") => def.features.carry_rest = false,
        _ => {}
    }
    let mut w = World::new(GpuContext::Default, &def).unwrap();
    let stress = asset.stress.as_ref().expect("stress source");
    if let Some(h) = stress.ground_height() {
        let g = w.create_body(&BodyDef::default()).unwrap();
        w.create_shape(g, &ShapeDef::default(), Geometry::Plane { normal: [0.0, 1.0, 0.0], offset: h + offset[1] }).unwrap();
    }
    w
}

/// The lab's shot at its scene's centre from straight in front (`stress_shoot` through
/// the middle of the view): origin, velocity, radius and mass, in the asset frame.
fn lab_shot(
    lab: &engine_fracture::Scene,
    target: Option<[f64; 3]>,
) -> ([f64; 3], [f64; 3], f64, f64) {
    let c = target.unwrap_or(lab.center);
    let origin = [c[0], c[1], c[2] + 3.0 * lab.extent.max(1.0)];
    let dir = [0.0, 0.0, -1.0];
    let speed = engine_fracture::plan::default_shot_speed(lab.extent, lab.projectile_speed);
    let v = engine_fracture::plan::shot_velocity(
        c,
        lab.extent,
        lab.projectile_radius,
        origin,
        dir,
        Some(speed),
        lab.projectile_arc,
    );
    (origin, v, lab.projectile_radius, lab.projectile_mass)
}

struct Outcome {
    broken: u32,
    bodies: u32,
    splits: usize,
    /// Bonds broken by each frame's end.
    timeline: Vec<u32>,
}

/// Place `asset` as a threshold destructible, fire the lab's shot, step `frames`.
fn run_world(asset: &DestructibleAssetDesc, lab: &engine_fracture::Scene, frames: u32) -> Outcome {
    run_world_among(asset, lab, frames, false, None).unwrap()
}

/// `run_world`, with `neighbours`: copies of the asset placed 80 m and 160 m along x in
/// the same world (one more placed and destroyed before the shot's target, whose freed
/// tables the target then takes), and the first neighbour destroyed at the end. The
/// neighbours never break, and the target breaks as it does alone.
fn run_world_among(
    asset: &DestructibleAssetDesc,
    lab: &engine_fracture::Scene,
    frames: u32,
    neighbours: bool,
    pool: Option<u32>,
) -> anyhow::Result<Outcome> {
    let placement = asset.stress.as_ref().unwrap().placement();
    // The lab's stress world is the asset frame less its placement.
    let offset = placement.map(|x| -x as f32);
    let mut w = if neighbours {
        let mut def = asset.solver_for(StrengthModel::Threshold).unwrap();
        def.sleep_lin = -1.0;
        let mut c = capacity(asset);
        c.max_bodies *= 4;
        c.max_colliders = c.max_colliders.max(1 << 14) * 4;
        c.max_hull_vertices *= 4;
        let mut w = World::new(
            GpuContext::Default,
            &WorldDef {
                capacity: c,
                gravity: [0.0, def.gravity_y, 0.0],
                solver: def,
                enable_sleep: false,
                contacts: ContactStorage::Canonical,
                fracture_pieces: pool,
                ..WorldDef::default()
            },
        )
        .unwrap();
        let stress = asset.stress.as_ref().unwrap();
        let h = stress.ground_height().unwrap();
        let g = w.create_body(&BodyDef::default()).unwrap();
        w.create_shape(g, &ShapeDef::default(), Geometry::Plane { normal: [0.0, 1.0, 0.0], offset: h + offset[1] }).unwrap();
        w
    } else {
        world_for(asset, offset)
    };
    let a = w.create_destructible_asset(asset).unwrap();
    let place = |w: &mut World, dx: f32| {
        w.create_destructible(&DestructibleDef {
            model: StrengthModel::Threshold,
            transform: Transform::new([offset[0] + dx, offset[1], offset[2]], [0.0, 0.0, 0.0, 1.0]),
            asleep: false,
            ..DestructibleDef::new(a)
        })
        .unwrap()
    };
    let mut others = Vec::new();
    if neighbours {
        others.push(place(&mut w, 80.0));
        let gone = place(&mut w, 240.0);
        w.destroy_destructible(gone).unwrap();
    }
    let id = w
        .create_destructible(&DestructibleDef {
            model: StrengthModel::Threshold,
            transform: Transform::new(offset, [0.0, 0.0, 0.0, 1.0]),
            asleep: std::env::var("THRESHOLD_START_ASLEEP").is_ok(),
            ..DestructibleDef::new(a)
        })
        .unwrap();
    if neighbours {
        others.push(place(&mut w, 160.0));
    }
    let stats = w.destructible_stats(id).unwrap();
    assert!(stats.chunks > 10 && stats.bonds > 10, "{stats:?}");
    // THRESHOLD_SHOT_DELAY=n (probe): the structure stands n steps before the shot.
    let delay: u32 = std::env::var("THRESHOLD_SHOT_DELAY")
        .map(|v| v.parse().unwrap())
        .unwrap_or(0);
    for _ in 0..delay {
        // A pool too small fails the step that splits.
        w.step()?;
        w.poll_blocking().unwrap();
    }
    let (origin, v, r, m) = lab_shot(lab, target(asset));
    // THRESHOLD_NUDGE=dx (probe): the shot's origin moved dx metres along x.
    let nudge: f64 = std::env::var("THRESHOLD_NUDGE")
        .map(|v| v.parse().unwrap())
        .unwrap_or(0.0);
    // THRESHOLD_SHOT_DY=dy (probe): the shot's origin moved dy metres up.
    let dy: f64 = std::env::var("THRESHOLD_SHOT_DY")
        .map(|v| v.parse().unwrap())
        .unwrap_or(0.0);
    // THRESHOLD_SHOT_SPEED=s (probe): the shot's velocity scaled by s.
    let speed: f64 = std::env::var("THRESHOLD_SHOT_SPEED")
        .map(|v| v.parse().unwrap())
        .unwrap_or(1.0);
    let v = v.map(|x| x * speed);
    let origin = [origin[0] + nudge, origin[1] + dy, origin[2]];
    let at = [0, 1, 2].map(|k| (origin[k] + offset[k] as f64) as f32);
    let ball = w
        .create_body(&BodyDef {
            linear_velocity: v.map(|x| x as f32),
            ..BodyDef::dynamic(at)
        })
        .unwrap();
    w.create_sphere_shape(ball, &ShapeDef { update_body_mass: false, ..ShapeDef::default() }, [0.0; 3], r as f32).unwrap();
    let i = (0.4 * m * r * r) as f32;
    w.body_set_mass_data(
        ball,
        MassData {
            mass: m as f32,
            center: [0.0; 3],
            rotational_inertia: [[i, 0.0, 0.0], [0.0, i, 0.0], [0.0, 0.0, i]],
        },
    )
    .unwrap();
    w.body_set_projectile(ball, Some(Projectile::default()))
        .unwrap();
    let mut broken = 0;
    let mut settled_breaks = 0u32;
    let mut timeline = Vec::new();
    let mut splits = 0;
    let mut new_bodies = Vec::new();
    // Splits to check a frame later: (frame, parent body, its pose then, children).
    let mut fresh: Vec<(u32, BodyId, Transform, Vec<BodyId>)> = Vec::new();
    let dt = asset.solver_for(StrengthModel::Threshold).unwrap().dt;
    let wake_at: Option<u32> = std::env::var("THRESHOLD_WAKE_AT")
        .ok()
        .map(|v| v.parse().unwrap());
    for n in 0..frames {
        if Some(n) == wake_at {
            for c in 0..stats.chunks {
                let b = w.destructible_chunk_body(id, c).unwrap();
                if w.body_type(b).unwrap() == BodyType::Dynamic {
                    w.body_set_awake(b, true).unwrap();
                }
            }
        }
        w.step().unwrap();
        // THRESHOLD_TRACE=path (probe): every body's GPU record after each step, one line
        // a body (`frame body flags position orientation linear angular`, f32 bits), to
        // find where two policies' runs of one shot first differ.
        if let Ok(path) = std::env::var("THRESHOLD_TRACE") {
            use std::io::Write;
            let mut f = std::fs::OpenOptions::new()
                .create(true)
                .append(true)
                .open(&path)
                .unwrap();
            let bits = |v: &[f32]| {
                v.iter()
                    .map(|x| format!("{:08x}", x.to_bits()))
                    .collect::<Vec<_>>()
                    .join(",")
            };
            let mut touched = w.sim().sleep_archive_touched();
            touched.sort();
            writeln!(f, "{n} touched {touched:?}").unwrap();
            // THRESHOLD_TRACE_CONTACTS=a..b: the contact rows of those frames
            // (`frame contact bodyA bodyB lambdaN`).
            if let Some((a, b)) = std::env::var("THRESHOLD_TRACE_CONTACTS")
                .ok()
                .and_then(|v| v.split_once("..").map(|(a, b)| (a.parse::<u32>().unwrap(), b.parse::<u32>().unwrap())))
            {
                if (a..=b).contains(&n) {
                    let cols = w.sim().download_colliders();
                    // THRESHOLD_TRACE_ARCHIVE=b1,b2: those bodies' archived rows.
                    for body in std::env::var("THRESHOLD_TRACE_ARCHIVE")
                        .unwrap_or_default()
                        .split(',')
                        .filter_map(|x| x.parse::<u32>().ok())
                    {
                        for c in w.sim().sleep_archive_rows(body) {
                            writeln!(
                                f,
                                "{n} archive {body} {} {} {:.4}",
                                cols[c.collider_a as usize].body,
                                cols[c.collider_b as usize].body,
                                c.lambda_n
                            )
                            .unwrap();
                        }
                    }
                    for c in w.sim().last_contacts().unwrap().iter().filter(|c| c.alive != 0) {
                        writeln!(
                            f,
                            "{n} contact {} {} {:.4} k {:.0} c0 {:.4} cols {} {} f {:x}",
                            cols[c.collider_a as usize].body,
                            cols[c.collider_b as usize].body,
                            c.lambda_n,
                            c.k_n,
                            c.c0_n,
                            c.collider_a,
                            c.collider_b,
                            c.feature_id
                        )
                        .unwrap();
                    }
                }
            }
            for (i, b) in w.sim().download_bodies().iter().enumerate() {
                writeln!(
                    f,
                    "{n} {i} {:x} {} {} {} {}",
                    b.flags,
                    bits(&b.position),
                    bits(&b.orientation),
                    bits(&b.linear_vel),
                    bits(&b.angular_vel)
                )
                .unwrap();
            }
        }
        // A piece starts with its parent's rigid motion: right after the split its
        // origin (the instance frame carried along) is where its parent's was.
        for (at, parent, pose, children) in fresh.iter().filter(|s| s.0 + 1 == n) {
            for c in children.iter().filter(|c| *c != parent) {
                // Compared at the piece's centre of mass, within one step of its motion.
                let st = w.read_body_state(*c).unwrap();
                let centre = glam::Vec3::from(w.body_local_center(*c).unwrap());
                let at_now = glam::Quat::from_array(st.transform.rotation) * centre
                    + glam::Vec3::from(st.transform.position);
                let at_split = glam::Quat::from_array(pose.rotation) * centre
                    + glam::Vec3::from(pose.position);
                let d = (at_now - at_split).length();
                let a = glam::Quat::from_array(st.transform.rotation)
                    .angle_between(glam::Quat::from_array(pose.rotation));
                let v = glam::Vec3::from(st.linear_velocity).length();
                let spin = glam::Vec3::from(st.angular_velocity).length();
                assert!(d < 2.0 * v * dt + 0.02 && a < 2.0 * spin * dt + 0.01, "frame {at}: piece {c:?} starts {d} m and {a} rad from where its parent was (v {v} m/s, w {spin} rad/s)");
            }
        }
        for f in w.poll_blocking()? {
            for e in &f.destruction_events {
                match e {
                    DestructionEvent::BondsBroken {
                        destructible,
                        bonds,
                        ..
                    } => {
                        if *destructible != id && n < 10 {
                            // A house settling under its own weight can break a bond or two
                            // at the edge of its capacity; the shot is what is checked.
                            settled_breaks += bonds.len() as u32;
                            continue;
                        }
                        assert_eq!(
                            *destructible, id,
                            "only the shot's target breaks after settling"
                        );
                        broken += bonds.len() as u32;
                    }
                    DestructionEvent::Split {
                        parent, children, ..
                    } => {
                        splits += 1;
                        let pose = w.read_body_state(parent.bodies[0]).unwrap().transform;
                        fresh.push((
                            n,
                            parent.bodies[0],
                            pose,
                            children.iter().map(|c| c.bodies[0]).collect(),
                        ));
                        // The children partition the parent.
                        let mut chunks: Vec<u32> =
                            children.iter().flat_map(|c| c.chunks.clone()).collect();
                        chunks.sort_unstable();
                        assert_eq!(chunks, parent.chunks);
                        let mass: f32 = children.iter().map(|c| c.mass).sum();
                        assert!(
                            (mass - parent.mass).abs() <= 1e-3 * parent.mass.max(1.0),
                            "{mass} vs {}",
                            parent.mass
                        );
                        for c in children {
                            assert_eq!(c.bodies.len(), 1);
                            assert!(
                                w.body_is_valid(c.bodies[0]),
                                "a split's piece is a live body"
                            );
                            new_bodies.push(c.bodies[0]);
                        }
                    }
                    _ => {}
                }
            }
            timeline.push(broken);
        }
    }
    for f in w.poll_blocking().unwrap() {
        for e in &f.destruction_events {
            if let DestructionEvent::BondsBroken { bonds, .. } = e {
                broken += bonds.len() as u32;
            }
        }
    }
    let stats = w.destructible_stats(id).unwrap();
    assert_eq!(
        stats.bonds - stats.bonds_intact,
        broken,
        "events report every broken bond"
    );
    // Every chunk's body is the one its actor names, and pieces move as bodies.
    for c in 0..stats.chunks {
        let body = w.destructible_chunk_body(id, c).unwrap();
        assert!(w.body_is_valid(body));
        assert_eq!(w.destructible_actor_of(id, c).unwrap().bodies, vec![body]);
    }
    // ENSEMBLE_LENIENT (the ensemble probe): pieces of a split asleep cluster may report
    // no pose (a known gap of the start-asleep path); the probe counts breaks only.
    let lenient = std::env::var("ENSEMBLE_LENIENT").is_ok();
    for b in new_bodies
        .iter()
        .filter(|b| w.body_is_valid(**b) && !lenient)
    {
        assert!(
            w.body_transform(*b).unwrap().is_some(),
            "piece {b:?} has a reported pose"
        );
    }
    if neighbours {
        let lost: u32 = others
            .iter()
            .map(|o| {
                let s = w.destructible_stats(*o).unwrap();
                s.bonds - s.bonds_intact
            })
            .sum();
        assert_eq!(
            lost, settled_breaks,
            "neighbours lose only what they broke settling"
        );
        // The first neighbour goes; the target's pieces (some on spare slots it reserved)
        // stay valid and the world keeps stepping.
        w.destroy_destructible(others[0]).unwrap();
        for _ in 0..10 {
            w.step().unwrap();
            w.poll_blocking().unwrap();
        }
        for c in 0..stats.chunks {
            assert!(w.body_is_valid(w.destructible_chunk_body(id, c).unwrap()));
        }
    }
    w.destroy_destructible(id).unwrap();
    Ok(Outcome {
        broken,
        bodies: stats.actors,
        splits,
        timeline,
    })
}

/// `asset` placed as a threshold destructible (at the lab's stress world) with the lab's
/// shot fired at it: the world, the destructible and its instance transform.
fn shoot(
    asset: &DestructibleAssetDesc,
    lab: &engine_fracture::Scene,
) -> (World, DestructibleId, Transform) {
    let placement = asset.stress.as_ref().unwrap().placement();
    // The lab's stress world is the asset frame less its placement.
    let offset = placement.map(|x| -x as f32);
    let mut w = world_for(asset, offset);
    let a = w.create_destructible_asset(asset).unwrap();
    let id = w
        .create_destructible(&DestructibleDef {
            model: StrengthModel::Threshold,
            transform: Transform::new(offset, [0.0, 0.0, 0.0, 1.0]),
            asleep: false,
            ..DestructibleDef::new(a)
        })
        .unwrap();
    let stats = w.destructible_stats(id).unwrap();
    assert!(stats.chunks > 10 && stats.bonds > 10, "{stats:?}");
    let (origin, v, r, m) = lab_shot(lab, target(asset));
    let at = [0, 1, 2].map(|k| (origin[k] + offset[k] as f64) as f32);
    let ball = w
        .create_body(&BodyDef {
            linear_velocity: v.map(|x| x as f32),
            ..BodyDef::dynamic(at)
        })
        .unwrap();
    w.create_sphere_shape(ball, &ShapeDef { update_body_mass: false, ..ShapeDef::default() }, [0.0; 3], r as f32).unwrap();
    let i = (0.4 * m * r * r) as f32;
    w.body_set_mass_data(
        ball,
        MassData {
            mass: m as f32,
            center: [0.0; 3],
            rotational_inertia: [[i, 0.0, 0.0], [0.0, i, 0.0], [0.0, 0.0, i]],
        },
    )
    .unwrap();
    w.body_set_projectile(ball, Some(Projectile::default()))
        .unwrap();
    (w, id, Transform::new(offset, [0.0, 0.0, 0.0, 1.0]))
}

/// The lab's `ThresholdWorld` on the same scene and shot (stress frame: the asset frame
/// less its placement, turned Z up).
fn run_lab(
    asset: &DestructibleAssetDesc,
    lab: &engine_fracture::Scene,
    frames: u32,
) -> (u32, u32, Vec<u32>) {
    let (info, device, queue) = engine_webgpu::default_device().unwrap();
    let gpu = stress_gpu::gpu::Gpu::from_device(info, device, queue);
    let stress = asset.stress.as_ref().unwrap();
    let solver = asset.solver_for(StrengthModel::Threshold).unwrap();
    let scene = stress.threshold_scene(1.0, solver.dt).unwrap();
    let (origin, v, r, m) = lab_shot(lab, target(asset));
    let p = stress.placement();
    let zup = |v: [f64; 3]| [v[0], -v[2], v[1]];
    let mut world = stress_rubble::threshold::ThresholdWorld::new(&gpu, &scene, r, m).unwrap();
    world.launch(
        &gpu,
        &stress_ref::scene::ImpactorDesc {
            name: "shot0".into(),
            shape: stress_ref::scene::ImpactorShape::Sphere { radius: r },
            mass: m,
            position: zup([0, 1, 2].map(|k| origin[k] - p[k])),
            orientation: [1.0, 0.0, 0.0, 0.0],
            velocity: zup(v),
            angular_velocity: [0.0; 3],
            material: "projectile".into(),
            crush: None,
        },
    );
    let mut timeline = Vec::new();
    for _ in 0..frames {
        world.step_frame(&gpu).unwrap();
        let _ = gpu.device.poll(wgpu::PollType::wait_indefinitely());
        timeline.push(world.fracture.counters(&gpu).broken);
    }
    let _ = gpu.device.poll(wgpu::PollType::wait_indefinitely());
    let c = world.fracture.counters(&gpu);
    assert_eq!(c.error, 0);
    let bodies = {
        let mut owners = world.fracture.chunk_bodies(&gpu);
        owners.sort_unstable();
        owners.dedup();
        owners.len() as u32
    };
    (c.broken, bodies, timeline)
}

/// Where the shot aims: the scene's centre, or for an arch (open at its centre) its
/// highest chunk, the keystone.
fn target(asset: &DestructibleAssetDesc) -> Option<[f64; 3]> {
    if asset.chunks.iter().any(|c| c.node.is_some()) {
        let top = asset
            .chunks
            .iter()
            .max_by(|a, b| a.pose.position[1].total_cmp(&b.pose.position[1]))?;
        return Some(top.pose.position.map(|x| x as f64));
    }
    None
}

/// The first frame whose step may bring the lab's shot to a chunk, and the scene's bonds.
/// Stress frame: the ball on its ballistic path, a frame's travel early; every chunk
/// within its centre's distance plus its half diagonal of its body's origin.
fn shot_reach(asset: &DestructibleAssetDesc, lab: &engine_fracture::Scene) -> (usize, usize) {
    let (stress, dt) = (asset.stress.as_ref().unwrap(), asset.solver_for(StrengthModel::Threshold).unwrap().dt);
    let scene = stress.threshold_scene(1.0, dt).unwrap();
    let (origin, v, r, _) = lab_shot(lab, target(asset));
    let (p, zup) = (stress.placement(), |v: [f64; 3]| glam::DVec3::new(v[0], -v[2], v[1]));
    let (x0, v0, g, dt) = (zup([0, 1, 2].map(|k| origin[k] - p[k])), zup(v), glam::DVec3::from(scene.gravity), dt as f64);
    let n = |a: [f64; 3]| glam::DVec3::from(a).length();
    let bodies: Vec<_> = scene.bodies.iter().map(|b| (glam::DVec3::from(b.position), b.chunks.iter().map(|c| n(c.center) + n(c.half_extents)).fold(0.0, f64::max))).collect();
    let near = |t: f64| bodies.iter().any(|&(o, rad)| (x0 + v0 * t + 0.5 * g * t * t - o).length() <= rad + r + (v0 + g * t).length() * dt);
    let frame = (0..1_000_000).find(|&f| near((f + 1) as f64 * dt)).expect("the shot reaches the structure");
    (frame, scene.bodies.iter().map(|b| b.bonds.len()).sum())
}

fn arch() -> (DestructibleAssetDesc, engine_fracture::Scene) {
    let glb = include_bytes!("../../engine-webgpu/fracture/assets/masonry-arch.glb");
    let asset = DestructibleAssetDesc::from_glb(glb, 1).unwrap();
    let parsed = engine_fracture::parse_fracture_glb(glb).unwrap();
    let lab = engine_fracture::build_scene(&parsed, 1, None).unwrap();
    (asset, lab)
}

fn house() -> (DestructibleAssetDesc, engine_fracture::Scene) {
    house_with(&Default::default())
}

fn house_with(o: &engine_fracture::cuboid::CuboidOptions) -> (DestructibleAssetDesc, engine_fracture::Scene) {
    (DestructibleAssetDesc::cuboid_house(o).unwrap(), engine_fracture::samples::cuboid_stress_scene_with(None, o).unwrap().0)
}

/// Holds two runs' (or hosts') strikes to the same first break, by the rule in [`check`]: from
/// the first frame the shot can touch a chunk, the structure standing until then in both. The
/// bonds each broke before it.
fn same_strike(name: &str, (asset, lab): (&DestructibleAssetDesc, &engine_fracture::Scene), a: (&str, &[u32]), b: (&str, &[u32])) -> [u32; 2] {
    let (reach, bonds) = shot_reach(asset, lab);
    let strike = |t: &[u32]| {
        let settled = if reach == 0 { 0 } else { t[reach - 1] };
        (settled, (reach..t.len()).find(|&f| t[f] > settled).map(|f| (f, t[f] - settled)))
    };
    let ((settled_a, strike_a), (settled_b, strike_b)) = (strike(a.1), strike(b.1));
    eprintln!("{name}: the shot can reach it in frame {reach}; settling broke {settled_a} bonds in {}, {settled_b} in {}", a.0, b.0);
    assert!(settled_a.max(settled_b) as usize * 100 <= bonds, "{name}: the structure stands before the shot");
    assert_eq!(strike_a, strike_b, "{name}: the strike's first break");
    [settled_a, settled_b]
}

/// The lab agreement below; the bonds each host broke before the shot could arrive.
fn check(name: &str, (asset, lab): (DestructibleAssetDesc, engine_fracture::Scene)) -> [u32; 2] {
    let frames = 120;
    let world = run_world(&asset, &lab, frames);
    if std::env::var("THRESHOLD_TIMELINE").is_ok() {
        eprintln!("{name} timeline {:?}", world.timeline.iter().enumerate().skip(88).step_by(2).collect::<Vec<_>>());
    }
    let (lab_broken, lab_bodies, lab_timeline) = run_lab(&asset, &lab, frames);
    eprintln!("{name}: world broke {} bonds into {} bodies ({} splits); the lab {lab_broken} into {lab_bodies}", world.broken, world.bodies, world.splits);
    assert!(world.broken > 0 && world.splits > 0, "{name}: the shot breaks bonds and splits the structure");
    // The same pipeline on the same scene: the strike breaks the same bonds in the same
    // frame. Before the shot can reach the structure its loose parts settle, and a bond
    // loaded within a few % of its capacity breaks in one host and holds in the other (the
    // house's ridge beam under its landing roof, frame 2: 97.1 % of its 12 kN in the World,
    // 100.6 % in the lab; 2026-12-01), so the settling is held only to the structure
    // standing (at most 1 % of its bonds) and the strike is compared from the first frame
    // the shot can touch a chunk. After the first split the cascade follows which body
    // slots the pieces take (the lab parks its 16 shots between the clusters and the spare
    // slots), so totals are compared loosely.
    let [world_settled, lab_settled] = same_strike(name, (&asset, &lab), ("the world", &world.timeline), ("the lab", &lab_timeline));
    let ratio = world.bodies as f64 / lab_bodies as f64;
    assert!((0.75..=1.33).contains(&ratio), "{name}: {} bodies against the lab's {lab_bodies}", world.bodies);
    [world_settled, lab_settled]
}

/// A world piece pool (`WorldDef::fracture_pieces`): no destructible reserves a slot per
/// chunk; the house among neighbours breaks as alone, its pieces in pool slots, and a
/// destroyed destructible's pieces go back to the pool. Too small a pool fails the split.
#[test]
fn a_piece_pool_serves_every_destructible() {
    let (asset, lab) = house();
    let frames = 120;
    let alone = run_world(&asset, &lab, frames);
    let pooled = run_world_among(&asset, &lab, frames, true, Some(256)).unwrap();
    eprintln!(
        "alone {} bonds into {} bodies; pooled {} into {}",
        alone.broken, alone.bodies, pooled.broken, pooled.bodies
    );
    same_strike("pooled", (&asset, &lab), ("the pool", &pooled.timeline), ("the house alone", &alone.timeline));
    let ratio = pooled.bodies as f64 / alone.bodies as f64;
    assert!((0.75..=1.33).contains(&ratio), "{} bodies against {} alone", pooled.bodies, alone.bodies);
    let e = run_world_among(&asset, &lab, frames, true, Some(4))
        .err()
        .expect("4 slots cannot hold the pieces");
    assert!(e.to_string().contains("no free body slot"), "{e}");
}

/// Destructibles share one fracture per world: the cuboid house breaks among neighbours as
/// it does alone (in tables placed after others, into a destroyed one's freed range).
#[test]
fn a_house_among_neighbours_breaks_as_alone() {
    let (asset, lab) = house();
    let frames = 120;
    let alone = run_world(&asset, &lab, frames);
    let among = run_world_among(&asset, &lab, frames, true, None).unwrap();
    eprintln!(
        "alone {} bonds into {} bodies; among neighbours {} into {}",
        alone.broken, alone.bodies, among.broken, among.bodies
    );
    same_strike("among neighbours", (&asset, &lab), ("the row", &among.timeline), ("the house alone", &alone.timeline));
    let ratio = among.bodies as f64 / alone.bodies as f64;
    assert!((0.75..=1.33).contains(&ratio), "{} bodies against {} alone", among.bodies, alone.bodies);
}

#[test]
fn masonry_arch_breaks_and_splits_as_in_the_lab() {
    check("arch", arch());
}

#[test]
fn cuboid_house_breaks_and_splits_as_in_the_lab() {
    check("house", house());
}

/// `CuboidOptions::seated_roof`: the roof starts on its supports, so neither host breaks a
/// bond before the shot (landing, the default roof breaks the lab's ridge beam).
#[test]
fn a_seated_roof_settles_unbroken_in_both_hosts() {
    let seated = engine_fracture::cuboid::CuboidOptions { seated_roof: true, ..Default::default() };
    assert_eq!(check("seated house", house_with(&seated)), [0, 0], "bonds broken settling (world, lab)");
}

/// The arch's keystone shot splits its anchored body in consecutive frames (the piece
/// one split leaves splits again the next step). Every static piece stays exactly at the
/// instance frame, whether read from the GPU straight after a step (its split not yet
/// polled) or from the frames; a split's pieces are reported in the frame that reports
/// the split, at their parent's origin; and every chunk's world pose is continuous.
#[test]
fn consecutive_splits_keep_pieces_in_place() {
    let (asset, lab) = arch();
    let (mut w, id, instance) = shoot(&asset, &lab);
    let dt = asset.solver_for(StrengthModel::Threshold).unwrap().dt;
    let chunks = w.destructible_stats(id).unwrap().chunks;
    let same = |a: &Transform, b: &Transform, tol: f32| {
        let d = (glam::Vec3::from(a.position) - glam::Vec3::from(b.position)).length();
        // Half the angle between them, near enough (acos loses it in f32).
        let (qa, qb) = (glam::Vec4::from(a.rotation), glam::Vec4::from(b.rotation));
        let r = (qa - qb).length().min((qa + qb).length());
        d <= tol && r <= tol
    };
    // Per chunk: its body's origin when last polled, and the body's centre of mass then
    // (a point fixed to the chunk: chunk-local is the identity).
    let mut last: Vec<Option<(Transform, glam::Vec3)>> = vec![None; chunks as usize];
    // Frames in which an anchored parent split.
    let mut anchored_splits = Vec::new();
    for n in 0..120u32 {
        w.step().unwrap();
        // Straight from the GPU, before this step is polled (it may have split them).
        for c in 0..chunks {
            let b = w.destructible_chunk_body(id, c).unwrap();
            if w.body_type(b).unwrap() == BodyType::Static {
                let pose = w.read_body_state(b).unwrap().transform;
                assert!(
                    same(&pose, &instance, 1e-4),
                    "frame {n}: static {b:?} (chunk {c}) read at {pose:?}, not the instance frame"
                );
            }
        }
        for f in w.poll_blocking().unwrap() {
            for e in &f.destruction_events {
                let DestructionEvent::Split {
                    parent, children, ..
                } = e
                else {
                    continue;
                };
                if parent.anchored {
                    anchored_splits.push(n);
                }
                let at = w
                    .body_transform(parent.bodies[0])
                    .unwrap()
                    .expect("the parent has a pose");
                for c in children {
                    let b = c.bodies[0];
                    let pose = w
                        .body_transform(b)
                        .unwrap()
                        .expect("a split's piece is reported with the split");
                    assert!(
                        same(&pose, &at, 1e-4),
                        "frame {n}: piece {b:?} reported at {pose:?}, its parent at {at:?}"
                    );
                    assert!(
                        b == parent.bodies[0]
                            || f.body_events
                                .moves
                                .iter()
                                .any(|m| m.body == b && m.transform == pose),
                        "frame {n}: piece {b:?} has no move with the split"
                    );
                }
            }
        }
        for c in 0..chunks {
            let b = w.destructible_chunk_body(id, c).unwrap();
            let pose = w
                .body_transform(b)
                .unwrap()
                .expect("every piece has a pose");
            let st = w.read_body_state(b).unwrap();
            assert!(
                same(&st.transform, &pose, 1e-4),
                "frame {n}: {b:?} polled at {pose:?}, read at {:?}",
                st.transform
            );
            if w.body_type(b).unwrap() == BodyType::Static {
                assert!(
                    same(&pose, &instance, 1e-4),
                    "frame {n}: static {b:?} (chunk {c}) at {pose:?}"
                );
            }
            if let Some((before, centre)) = last[c as usize] {
                let at = |t: &Transform| {
                    glam::Quat::from_array(t.rotation) * centre + glam::Vec3::from(t.position)
                };
                let v = glam::Vec3::from(st.linear_velocity).length()
                    + glam::Vec3::from(st.angular_velocity).length()
                        * (at(&pose) - glam::Vec3::from(pose.position)).length();
                let d = (at(&pose) - at(&before)).length();
                assert!(
                    d <= 2.0 * v * dt + 0.02,
                    "frame {n}: chunk {c} jumped {d} m (v {v} m/s)"
                );
            }
            last[c as usize] = Some((pose, glam::Vec3::from(w.body_local_center(b).unwrap())));
        }
    }
    assert!(
        anchored_splits.windows(2).any(|p| p[1] == p[0] + 1),
        "the shot splits an anchored body in consecutive frames: {anchored_splits:?}"
    );
}

#[test]
fn limits_fail_loudly() {
    let (asset, _) = house();
    let place = |w: &mut World| {
        let a = w.create_destructible_asset(&asset).unwrap();
        w.create_destructible(&DestructibleDef {
            model: StrengthModel::Threshold,
            ..DestructibleDef::new(a)
        })
    };
    // The ingest reads canonical or persistent contact rows, not compact ones.
    let mut w = World::new(
        GpuContext::Default,
        &WorldDef {
            capacity: capacity(&asset), contacts: ContactStorage::Compact,
            ..WorldDef::default()
        },
    )
    .unwrap();
    let e = place(&mut w).unwrap_err().to_string();
    assert!(e.contains("ContactStorage::Canonical or ContactStorage::Persistent"), "{e}");
    // Every piece a split can make needs a body slot, reserved up front.
    let small = WorldCapacity {
        max_bodies: 64,
        ..capacity(&asset)
    };
    let mut w = World::new(
        GpuContext::Default,
        &WorldDef {
            capacity: small,
            contacts: ContactStorage::Canonical,
            ..WorldDef::default()
        },
    )
    .unwrap();
    let e = place(&mut w).unwrap_err().to_string();
    assert!(e.contains("max_bodies"), "{e}");
    // Strike prediction's shot table holds `fracture::MAX_SHOTS` projectile colliders.
    let mut w = world_for(&asset, [0.0; 3]);
    let id = place(&mut w).unwrap();
    // Pieces belong to the destructible.
    let piece = w.destructible_chunk_body(id, 0).unwrap();
    assert!(w
        .destroy_body(piece)
        .unwrap_err()
        .to_string()
        .contains("destroy the destructible"));
    // Two bodies of more than half that many spheres each: the second is refused.
    let half = stress_gpu::fracture::MAX_SHOTS / 2 + 1;
    for k in 0..2 {
        let b = w
            .create_body(&BodyDef::dynamic([4.0 * k as f32, 50.0, 0.0]))
            .unwrap();
        for i in 0..half {
            w.create_sphere_shape(b, &ShapeDef::default(), [0.0, 0.01 * i as f32, 0.0], 0.1)
                .unwrap();
        }
        let r = w.body_set_projectile(b, Some(Projectile::default()));
        assert_eq!(r.is_ok(), k == 0, "projectile {k}: {r:?}");
    }
}

/// Probe (ignored): the cuboid-house shot is chaotic (moving the shot 0.1 mm changes the
/// bonds broken from 47 to 20), so a sleep policy is compared with never-asleep over an
/// ensemble of nudged shots, not one shot. Prints each policy's bonds broken and bodies
/// over 21 nudges (-10..10 mm): mean, standard deviation, min, max.
/// cargo test -p engine-world --release --test threshold sleep_policy_ensemble -- --ignored --nocapture
#[test]
#[ignore]
fn sleep_policy_ensemble() {
    let (asset, lab) = house();
    let delay = std::env::var("ENSEMBLE_DELAY").unwrap_or_else(|_| "0".into());
    let only = std::env::var("ENSEMBLE_ONLY").ok();
    let policies: [(&str, &[(&str, &str)]); 10] = [
        ("never asleep", &[]),
        (
            "start asleep, never re-sleep (Unreal's town)",
            &[("THRESHOLD_START_ASLEEP", "1")],
        ),
        (
            "start asleep, sleep, archive, wake on touch",
            &[
                ("THRESHOLD_START_ASLEEP", "1"),
                ("THRESHOLD_SLEEP", "1"),
                ("THRESHOLD_WAKE_ON_TOUCH", "1"),
            ],
        ),
        (
            "sleep, archive, wake on touch",
            &[("THRESHOLD_SLEEP", "1"), ("THRESHOLD_WAKE_ON_TOUCH", "1")],
        ),
        ("sleep, archive", &[("THRESHOLD_SLEEP", "1")]),
        (
            "carry on: sleep, archive, wake on touch",
            &[
                ("THRESHOLD_SLEEP", "1"),
                ("THRESHOLD_WAKE_ON_TOUCH", "1"),
                ("THRESHOLD_CARRY", "on"),
            ],
        ),
        (
            "carry off: sleep, archive, wake on touch",
            &[
                ("THRESHOLD_SLEEP", "1"),
                ("THRESHOLD_WAKE_ON_TOUCH", "1"),
                ("THRESHOLD_CARRY", "off"),
            ],
        ),
        // Why carry-off breaks more: the archive's warm start, and wakes chaining through
        // resting pairs within a step (measurement variants, EngineFeatures).
        (
            "carry off, cold wake: sleep, archive, wake on touch",
            &[
                ("THRESHOLD_SLEEP", "1"),
                ("THRESHOLD_WAKE_ON_TOUCH", "1"),
                ("THRESHOLD_CARRY", "off"),
                ("THRESHOLD_FEATURES_ENV", "1"),
                ("ENGINE_ARCHIVE", "cold"),
            ],
        ),
        (
            "carry off, spread wake: sleep, archive, wake on touch",
            &[
                ("THRESHOLD_SLEEP", "1"),
                ("THRESHOLD_WAKE_ON_TOUCH", "1"),
                ("THRESHOLD_CARRY", "off"),
                ("THRESHOLD_FEATURES_ENV", "1"),
                ("ENGINE_ARCHIVE_SPREAD", "8"),
            ],
        ),
        (
            "carry off, cold and spread wake: sleep, archive, wake on touch",
            &[
                ("THRESHOLD_SLEEP", "1"),
                ("THRESHOLD_WAKE_ON_TOUCH", "1"),
                ("THRESHOLD_CARRY", "off"),
                ("THRESHOLD_FEATURES_ENV", "1"),
                ("ENGINE_ARCHIVE", "cold"),
                ("ENGINE_ARCHIVE_SPREAD", "8"),
            ],
        ),
    ];
    let stats = |v: &[f64]| {
        let n = v.len() as f64;
        let mean = v.iter().sum::<f64>() / n;
        let sd = (v.iter().map(|x| (x - mean).powi(2)).sum::<f64>() / (n - 1.0)).sqrt();
        let (lo, hi) = v
            .iter()
            .fold((f64::MAX, f64::MIN), |a, &x| (a.0.min(x), a.1.max(x)));
        format!("{mean:.1} ± {sd:.1} [{lo}, {hi}]")
    };
    for (name, env) in policies {
        if only.as_deref().is_some_and(|o| !name.starts_with(o)) {
            continue;
        }
        for k in [
            "THRESHOLD_SLEEP",
            "THRESHOLD_WAKE_ON_TOUCH",
            "THRESHOLD_START_ASLEEP",
            "THRESHOLD_CARRY",
            "THRESHOLD_FEATURES_ENV",
            "ENGINE_ARCHIVE",
            "ENGINE_ARCHIVE_SPREAD",
        ] {
            std::env::remove_var(k);
        }
        for (k, v) in env {
            std::env::set_var(k, v);
        }
        std::env::set_var("THRESHOLD_SHOT_DELAY", &delay);
        let (mut broken, mut bodies) = (Vec::new(), Vec::new());
        for i in -10..=10 {
            std::env::set_var("THRESHOLD_NUDGE", format!("{}", i as f64 * 1e-3));
            let o = run_world(&asset, &lab, 120);
            broken.push(o.broken as f64);
            bodies.push(o.bodies as f64);
        }
        eprintln!(
            "{name}: bonds broken {}, bodies {}",
            stats(&broken),
            stats(&bodies)
        );
    }
}

/// Statistical power of the sleep-policy comparison (probe, ignored): one policy
/// (`POWER_POLICY` = never | carry_on | carry_off), one asset (`POWER_ASSET` = house |
/// arch), shots over `POWER_NUDGES` nudges (mm, comma list or `a..b`), `POWER_DY` vertical
/// offsets (m, comma list) and `POWER_SPEEDS` speed scales (comma list). Prints one line
/// per shot: `shot <policy> <asset> <nudge_mm> <dy> <speed> <broken> <bodies>`.
#[test]
#[ignore]
fn sleep_policy_power() {
    let asset_name = std::env::var("POWER_ASSET").unwrap_or_else(|_| "house".into());
    let (asset, lab) = match asset_name.as_str() {
        "arch" => arch(),
        _ => house(),
    };
    let policy = std::env::var("POWER_POLICY").unwrap_or_else(|_| "never".into());
    for k in [
        "THRESHOLD_SLEEP",
        "THRESHOLD_WAKE_ON_TOUCH",
        "THRESHOLD_START_ASLEEP",
        "THRESHOLD_CARRY",
    ] {
        std::env::remove_var(k);
    }
    match policy.as_str() {
        "never" => {}
        "carry_on" | "carry_off" => {
            std::env::set_var("THRESHOLD_SLEEP", "1");
            std::env::set_var("THRESHOLD_WAKE_ON_TOUCH", "1");
            std::env::set_var(
                "THRESHOLD_CARRY",
                if policy == "carry_on" { "on" } else { "off" },
            );
        }
        p => panic!("unknown POWER_POLICY {p}"),
    }
    let list = |key: &str, default: &str| -> Vec<f64> {
        let v = std::env::var(key).unwrap_or_else(|_| default.into());
        if let Some((a, b)) = v.split_once("..") {
            let (a, b): (i64, i64) = (a.parse().unwrap(), b.parse().unwrap());
            (a..=b).map(|x| x as f64).collect()
        } else {
            v.split(',').map(|x| x.parse().unwrap()).collect()
        }
    };
    let nudges = list("POWER_NUDGES", "-10..10");
    let dys = list("POWER_DY", "0");
    let speeds = list("POWER_SPEEDS", "1");
    std::env::set_var("ENSEMBLE_LENIENT", "1");
    for &speed in &speeds {
        for &dy in &dys {
            for &n in &nudges {
                std::env::set_var("THRESHOLD_NUDGE", format!("{}", n * 1e-3));
                std::env::set_var("THRESHOLD_SHOT_DY", format!("{dy}"));
                std::env::set_var("THRESHOLD_SHOT_SPEED", format!("{speed}"));
                let o = run_world(&asset, &lab, 120);
                println!(
                    "shot {policy} {asset_name} {n} {dy} {speed} {} {}",
                    o.broken, o.bodies
                );
                // POWER_TIMELINE=1: the frames that broke bonds (`frame:count`).
                if std::env::var("POWER_TIMELINE").is_ok() {
                    let t: Vec<String> = o
                        .timeline
                        .iter()
                        .enumerate()
                        .filter(|(_, &b)| b > 0)
                        .map(|(f, b)| format!("{f}:{b}"))
                        .collect();
                    println!("timeline {}", t.join(" "));
                }
            }
        }
    }
}
