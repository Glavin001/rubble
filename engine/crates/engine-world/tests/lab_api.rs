//! The fracture lab's Rust API (`rubble::lab`): a scene placed under every bond model with
//! the same settings, actions queued at steps, the stats a host shows; and the combinations
//! that cannot work failing with their reason.
//!
//!   cargo test --release -p engine-world --test lab_api -- --test-threads=1 --nocapture
#![cfg(feature = "stress")]

use rubble::lab::*;
use rubble::*;
use std::sync::Arc;

fn house_1story() -> LabSource {
    LabSource::Pack {
        bytes: Arc::new(include_bytes!("../../../stress-oracle/packs/house-1story.json").to_vec()),
    }
}

/// Build, settle (D6), place: the world and the lab.
fn place(def: &LabDef) -> anyhow::Result<(World, Lab)> {
    let mut plan = LabPlan::new(def)?;
    let mut world = World::new(GpuContext::Default, &plan.world_def()?)?;
    if plan.needs_settle() {
        plan.settle(world.gpu_context())?;
        world = World::new(world.gpu_context(), &plan.world_def()?)?;
    }
    let lab = Lab::place(&mut world, &plan)?;
    Ok((world, lab))
}

fn run(world: &mut World, lab: &mut Lab, steps: u32) -> anyhow::Result<LabStats> {
    for _ in 0..steps {
        lab.step(world)?;
        world.poll_blocking()?;
    }
    lab.stats(world)
}

/// The scene's centre from straight in front (the lab's click at the middle of the view).
fn centre_shot(lab: &Lab) -> LabAction {
    let s = lab.scene();
    let c = s.center;
    LabAction::Shot {
        origin: [c[0], c[1], c[2] + 3.0 * s.extent.max(1.0)],
        direction: [0.0, 0.0, -1.0],
    }
}

/// The lab's settings without GPU step times, which no test here reads and not every device
/// can take (`gpu_timing.rs` tests them).
fn untimed() -> LabSettings {
    LabSettings {
        gpu_timing: GpuTiming::Off,
        ..LabSettings::default()
    }
}

/// Every bond model takes the same scene and the same shot; the breakable ones break it.
#[test]
fn every_bond_model_runs_the_cuboid_house_and_the_breakable_ones_break_it() {
    for bonds in LabBonds::ALL {
        let def = LabDef {
            source: LabSource::Cuboid(Default::default()),
            arrangement: LabArrangement::One,
            settings: LabSettings {
                bonds,
                // The analytic strike holes a wall only above its ballistic limit.
                ball_speed_scale: if bonds == LabBonds::Model(StrengthModel::ImpactLocal) { 6.0 } else { 1.0 },
                ..untimed()
            },
        };
        let (mut world, mut lab) = place(&def).unwrap_or_else(|e| panic!("{}: {e:#}", bonds.name()));
        assert_eq!(lab.settings().physics_hz, DEFAULT_PHYSICS_HZ, "{}", bonds.name());
        let at_rest = run(&mut world, &mut lab, 30).unwrap();
        lab.queue(&world, &centre_shot(&lab), 0).unwrap();
        let st = run(&mut world, &mut lab, 150).unwrap();
        eprintln!(
            "{}: {} shots · {} bodies · {} of {} bonds broken (at rest {}) · {} awake · {} contacts",
            bonds.name(),
            st.shots,
            st.bodies,
            st.bonds - st.bonds_intact,
            st.bonds,
            at_rest.bonds - at_rest.bonds_intact,
            st.awake,
            st.contacts
        );
        assert_eq!(st.shots, 1, "{}: the shot fired", bonds.name());
        assert_eq!(st.steps, 180);
        if bonds != LabBonds::None {
            assert!(st.bonds > 0, "{}: bonds", bonds.name());
            assert!(st.bonds_intact < st.bonds, "{}: the shot breaks bonds", bonds.name());
        }
        assert!(lab.queue(&world, &LabAction::Volley, 0).is_err(), "{}: no volley without the block", bonds.name());
        if bonds.stress().is_some() {
            assert!(lab.draws_poses());
            let poses = lab.poses(&world).unwrap();
            assert_eq!(poses.len(), RECORD_FLOATS * lab.scene().bodies.len());
        }
    }
}

/// The district buildings (engine-fracture `district.rs`) under the threshold model: each
/// stands under its own weight with no bond broken, and a cannonball breaks it.
#[test]
fn the_district_buildings_stand_and_a_shot_breaks_them() {
    use engine_fracture::district::DistrictScene;
    for scene in [DistrictScene::Block, DistrictScene::Frame] {
        let def = LabDef {
            source: LabSource::district(scene).unwrap(),
            arrangement: LabArrangement::One,
            settings: LabSettings {
                bonds: LabBonds::Model(StrengthModel::Threshold),
                ..untimed()
            },
        };
        let (mut world, mut lab) = place(&def).unwrap_or_else(|e| panic!("{}: {e:#}", scene.key()));
        let at_rest = run(&mut world, &mut lab, 120).unwrap();
        assert!(at_rest.bonds > 1000, "{}: {} bonds", scene.key(), at_rest.bonds);
        assert_eq!(at_rest.bonds_intact, at_rest.bonds, "{}: it stands whole", scene.key());
        lab.queue(&world, &centre_shot(&lab), 0).unwrap();
        let st = run(&mut world, &mut lab, 150).unwrap();
        eprintln!(
            "{}: {} chunks · {} of {} bonds broken · {} bodies · {} awake",
            scene.key(),
            st.chunks,
            st.bonds - st.bonds_intact,
            st.bonds,
            st.bodies,
            st.awake
        );
        assert_eq!(st.shots, 1, "{}", scene.key());
        assert!(st.bonds_intact < st.bonds, "{}: the shot breaks bonds", scene.key());
    }
}

/// A rocket's charge goes off where its ray meets the building, with blast loading and
/// support loss on: it breaks bonds, and more TNT breaks more. Without blast loading a blast
/// is refused, with its reason.
#[test]
fn a_rocket_breaks_a_blast_loaded_building() {
    use engine_fracture::district::DistrictScene;
    let def = |blast_loading| LabDef {
        source: LabSource::district(DistrictScene::Block).unwrap(),
        arrangement: LabArrangement::One,
        settings: LabSettings {
            bonds: LabBonds::Model(StrengthModel::Threshold),
            support_loss: true,
            blast_loading,
            ..untimed()
        },
    };
    let rocket = |lab: &Lab, tnt_kg| {
        let LabAction::Shot { origin, direction } = centre_shot(lab) else { unreachable!() };
        LabAction::BlastRay { origin, direction, tnt_kg }
    };
    let mut broken = Vec::new();
    for tnt_kg in [5.0, 50.0] {
        let (mut world, mut lab) = place(&def(true)).unwrap();
        let at_rest = run(&mut world, &mut lab, 60).unwrap();
        assert_eq!(at_rest.bonds_intact, at_rest.bonds, "it stands whole with support loss on");
        lab.queue(&world, &rocket(&lab, tnt_kg), 0).unwrap();
        assert_eq!(lab.queued(), 1);
        let st = run(&mut world, &mut lab, 120).unwrap();
        assert_eq!(lab.queued(), 0, "the charge went off");
        eprintln!("{tnt_kg} kg TNT: {} of {} bonds broken · {} bodies", st.bonds - st.bonds_intact, st.bonds, st.bodies);
        broken.push(st.bonds - st.bonds_intact);
    }
    assert!(broken[0] > 0, "5 kg breaks bonds");
    assert!(broken[1] > broken[0], "50 kg breaks more than 5 kg: {broken:?}");
    let (world, mut lab) = place(&def(false)).unwrap();
    let e = lab.queue(&world, &rocket(&lab, 5.0), 0).unwrap_err();
    assert!(format!("{e:#}").contains("blast loading"), "{e:#}");
}

/// The tower block of house-1story (four copies, the city's cars and pedestrians) under
/// `blast_gpu`: the volley fires every shot at its step and breaks the towers.
#[test]
fn the_tower_block_runs_its_volley_under_blast_gpu() {
    let def = LabDef {
        source: house_1story(),
        arrangement: LabArrangement::TowerBlock { meteor: false },
        settings: LabSettings {
            bonds: LabBonds::Model(StrengthModel::BlastGpu),
            ccd: true,
            ..untimed()
        },
    };
    let (mut world, mut lab) = place(&def).unwrap();
    assert_eq!(lab.destructibles().len(), 4, "four towers");
    assert!(lab.props().is_some(), "the city's props");
    lab.queue(&world, &LabAction::Volley, 0).unwrap();
    let queued = lab.queued();
    assert!(queued > 0);
    let (_, _, every) = engine_fracture::towers::VOLLEY;
    let steps = 60 + every * queued as u32;
    let st = run(&mut world, &mut lab, steps).unwrap();
    eprintln!(
        "tower block (house-1story) blast_gpu volley: {} shots · {} bodies · {} of {} bonds broken · {} awake",
        st.shots,
        st.bodies,
        st.bonds - st.bonds_intact,
        st.bonds,
        st.awake
    );
    assert_eq!(lab.queued(), 0, "every shot fired");
    assert_eq!(st.shots as usize, queued);
    assert!(st.bonds_intact < st.bonds, "the volley breaks the towers");
    // The topple and meteor are the block's too; a cuboid house has neither.
    lab.queue(&world, &LabAction::Topple, 0).unwrap();
    lab.queue(&world, &LabAction::Meteor, 0).unwrap();
}

/// What cannot work fails with its reason; nothing is substituted.
#[test]
fn combinations_that_cannot_work_say_why() {
    let err = |def: LabDef| match LabPlan::new(&def) {
        Ok(_) => panic!("{def:?} should fail"),
        Err(e) => e.to_string(),
    };
    let base = LabDef {
        source: LabSource::Cuboid(Default::default()),
        arrangement: LabArrangement::One,
        settings: untimed(),
    };
    let e = err(LabDef {
        settings: LabSettings {
            crush: LabCrush::Scene,
            ..untimed()
        },
        ..base.clone()
    });
    assert!(e.contains("crushing is a stress model's"), "{e}");
    let e = err(LabDef {
        arrangement: LabArrangement::TowerBlock { meteor: false },
        ..base.clone()
    });
    assert!(e.contains("tower block"), "{e}");
    let e = err(LabDef {
        settings: LabSettings {
            physics_hz: 0.0,
            ..untimed()
        },
        ..base.clone()
    });
    assert!(e.contains("physics rate"), "{e}");
    let e = err(LabDef {
        settings: LabSettings {
            fracture: FractureOptions {
                contact_fracture: Some(true),
                ..FractureOptions::default()
            },
            ..untimed()
        },
        ..base.clone()
    });
    assert!(e.contains("contact fracture"), "{e}");
    // A scene's suggested settings change nothing unless applied.
    let block = LabDef {
        source: house_1story(),
        arrangement: LabArrangement::TowerBlock { meteor: false },
        settings: LabSettings {
            bonds: LabBonds::Model(StrengthModel::Threshold),
            ..untimed()
        },
    };
    let suggested = block.suggested_settings(&block.settings);
    assert_eq!(suggested.bonds, LabBonds::Model(StrengthModel::Bonds));
    assert_eq!(block.settings.bonds, LabBonds::Model(StrengthModel::Threshold));
    assert_eq!(LabPlan::new(&block).unwrap().def().settings.bonds, LabBonds::Model(StrengthModel::Threshold));
}

/// The cross-host scenario (engine/docs/lab-world-plan.md, Checks): a pack's tower block
/// under `blast_gpu`, the volley, 480 steps; one stats line, as the C example (`lab.c`) and
/// the web page print it, for `engine/scripts/lab-cross-host.mjs` to compare. The pack:
/// `LAB_CROSS_HOST_PACK`, else the fractured tower when generated, else house-1story.
#[test]
fn cross_host_tower_block_reference() {
    let generated = concat!(env!("CARGO_MANIFEST_DIR"), "/../engine-webgpu/generated/vibe-city/fracturedTower.json");
    let path = std::env::var("LAB_CROSS_HOST_PACK").unwrap_or_else(|_| {
        if std::path::Path::new(generated).exists() {
            generated.to_string()
        } else {
            concat!(env!("CARGO_MANIFEST_DIR"), "/../../stress-oracle/packs/house-1story.json").to_string()
        }
    });
    let bonds = std::env::var("LAB_CROSS_HOST_BONDS").unwrap_or_else(|_| "blast_gpu".into());
    let steps: u32 = std::env::var("LAB_CROSS_HOST_STEPS").map_or(480, |v| v.parse().unwrap());
    let def = LabDef {
        source: LabSource::Pack {
            bytes: Arc::new(std::fs::read(&path).unwrap()),
        },
        arrangement: LabArrangement::TowerBlock { meteor: false },
        settings: LabSettings {
            bonds: LabBonds::parse(&bonds).expect("a bond model"),
            ccd: true,
            ..untimed()
        },
    };
    let (mut world, mut lab) = place(&def).unwrap();
    lab.queue(&world, &LabAction::Volley, 0).unwrap();
    let s = run(&mut world, &mut lab, steps).unwrap();
    println!(
        "LAB_STATS host=native pack={} model={bonds} steps={} shots={} bodies={} broken={} crushed={} bonds={} chunks={}",
        path.rsplit('/').next().unwrap(),
        s.steps,
        s.shots,
        s.bodies,
        s.bonds - s.bonds_intact,
        s.crushed,
        s.bonds,
        s.chunks
    );
    assert!(s.bonds_intact < s.bonds, "the volley breaks the block");
}


/// Diagnostic (ignored; prints): the lab's ball into a house under World's simple threshold,
/// as the page fires it (the click at the middle of the view), frame by frame: the ball's
/// distance past the near wall's face and its speed, and the momentum the house's pieces
/// carry along the shot (kg m/s) with how many move faster than 1 m/s. A ball that goes
/// through without giving the pieces its momentum shows as a ball that keeps its speed past
/// the wall while the pieces' momentum stays near zero.
/// `BALL_SCENE=house|cuboid` (default house: the veneer house GLB, the lab's default
/// scene), `BALL_CCD=0|1` (default 1, the page's), `BALL_STRIKE=0|1` (default the model's).
///
///   cargo test --release -p engine-world --features stress --test lab_api ball_into_house_trace -- --ignored --nocapture
#[test]
#[ignore]
fn ball_into_house_trace() {
    let var = |k: &str| std::env::var(k).ok().filter(|v| !v.is_empty());
    let source = match var("BALL_SCENE").as_deref().unwrap_or("house") {
        "cuboid" => LabSource::Cuboid(Default::default()),
        _ => LabSource::Glb {
            // Read at run time from the package directory (the test's working directory).
            bytes: Arc::new(std::fs::read("../engine-webgpu/fracture/assets/veneer-house.glb").expect("veneer-house.glb")),
            level: 1,
            max_hull_vertices: None,
        },
    };
    let mut fracture = FractureOptions::default();
    if let Some(s) = var("BALL_STRIKE") {
        fracture.strike_prediction = Some(s == "1");
    }
    let def = LabDef {
        source,
        arrangement: LabArrangement::One,
        settings: LabSettings {
            bonds: LabBonds::Model(StrengthModel::Threshold),
            ccd: var("BALL_CCD").map_or(true, |v| v == "1"),
            fracture,
            ..untimed()
        },
    };
    let (mut world, mut lab) = place(&def).unwrap();
    let scene = lab.scene().clone();
    let shot = centre_shot(&lab);
    let LabAction::Shot { origin, .. } = shot else { unreachable!() };
    // The house's near face along the shot (-z): its highest chunk-centre z less nothing
    // (centres; the face is a wall's half thickness further out).
    let masses: Vec<f64> = scene.bodies.iter().map(|b| if b.inv_mass > 0.0 { 1.0 / b.inv_mass } else { 0.0 }).collect();
    let chunk = |i: usize| i < scene.projectile_start as usize && masses[i] > 0.0;
    let near = (0..scene.bodies.len()).filter(|&i| chunk(i)).map(|i| scene.bodies[i].p[2]).fold(f64::NEG_INFINITY, f64::max);
    println!(
        "settings ccd {} strike {:?}; ball {:.0} kg r {:.2} m at {:.1} m/s; near wall chunk centres at z {near:.2}; shot from z {:.1}",
        def.settings.ccd,
        def.settings.fracture.strike_prediction,
        lab.shot_mass(),
        lab.shot_radius(),
        lab.shot_speed(),
        origin[2]
    );
    lab.queue(&world, &shot, 0).unwrap();
    let dt = 1.0 / def.settings.physics_hz as f64;
    let mut prev: Option<Vec<f32>> = None;
    for f in 0..90 {
        lab.step(&mut world).unwrap();
        world.poll_blocking().unwrap();
        let poses = lab.poses(&world).unwrap();
        let ball = lab.balls().last().map(|&(b, _)| b);
        let bp = ball.and_then(|b| world.body_transform(b).ok().flatten()).map(|t| t.position);
        if let (Some(p), Some(bp)) = (&prev, bp) {
            let (mut pz, mut moving, mut mass) = (0.0, 0, 0.0);
            for i in (0..scene.bodies.len()).filter(|&i| chunk(i)) {
                let o = RECORD_FLOATS * i;
                let v = [0, 1, 2].map(|k| (poses[o + k] - p[o + k]) as f64 / dt);
                if (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt() > 1.0 {
                    moving += 1;
                    mass += masses[i];
                }
                pz += masses[i] * -v[2];
            }
            let st = lab.stats(&world).unwrap();
            let past = near - bp[2] as f64;
            if past > -3.0 && past < 8.0 || f % 10 == 0 {
                println!("f{f:2} ball {past:+.2} m past the near wall's centres; pieces: p {pz:8.0} kg·m/s, {moving} moving ({mass:.0} kg); broken {}", st.bonds - st.bonds_intact);
            }
        }
        prev = Some(poses);
    }
}

/// A pack's launches run on World's stress models too (the lab's **Launch vehicles** under
/// every stress Bonds entry, not only the separate engine's): the airliner leaves its hover
/// at its launch speed and, under the threshold and blast_gpu models, breaks the apartment
/// block. `LAUNCH_STEPS` sets how long it runs after the launch (default 150, 2.5 s),
/// `LAUNCH_HZ` the physics rate (default the lab's 60; 240 passes too).
#[test]
fn the_airliner_launches_under_world_stress_models() {
    let key = "ft_airliner_apartment_bay";
    let pack = stress_ref::vehicles::pack(key).expect("the scene");
    let launch = stress_ref::launch::launches_of(&pack).unwrap().remove(0);
    let bytes = Arc::new(serde_json::to_vec(&pack).unwrap());
    // Its horizontal speed (the stress frame is Z up).
    let speed = launch.velocity[0].hypot(launch.velocity[1]);
    let steps: u32 = std::env::var("LAUNCH_STEPS").ok().and_then(|s| s.parse().ok()).unwrap_or(150);
    for model in [StrengthModel::Threshold, StrengthModel::BlastGpu] {
        let def = LabDef {
            source: LabSource::Pack { bytes: bytes.clone() },
            arrangement: LabArrangement::One,
            settings: LabSettings {
                bonds: LabBonds::Model(model),
                physics_hz: std::env::var("LAUNCH_HZ").ok().and_then(|s| s.parse().ok()).unwrap_or(LabSettings::default().physics_hz),
                ..untimed()
            },
        };
        let (mut world, mut lab) = place(&def).unwrap();
        assert_eq!(lab.launch_names(), vec![launch.name.clone()], "{model:?}");
        let d = lab.destructibles()[0];
        // The tail's chunk (the island's last): far from the nose, it stays on the jet's body
        // while the nose meets the block.
        let tail = *launch.chunks.last().unwrap() as u32;
        let at = |world: &World| {
            let b = world.destructible_chunk_body(d, tail).unwrap();
            world.body_transform(b).unwrap().expect("polled").position
        };
        lab.queue(&world, &LabAction::Launch(String::new()), 0).unwrap();
        assert_eq!(lab.queued(), 1);
        run(&mut world, &mut lab, 1).unwrap();
        assert_eq!(lab.queued(), 0, "released at its step");
        let p0 = at(&world);
        // A third of a second in flight, before the nose reaches the facade (0.6 s).
        let flight = 20;
        run(&mut world, &mut lab, flight).unwrap();
        let p1 = at(&world);
        let hz = def.settings.physics_hz as f64;
        let horizontal = ((p1[0] - p0[0]) as f64).hypot((p1[2] - p0[2]) as f64) * hz / flight as f64;
        let st = run(&mut world, &mut lab, steps).unwrap();
        let broken = st.bonds - st.bonds_intact;
        eprintln!(
            "{key} {model:?}: {horizontal:.1} m/s in flight (launched at {speed:.1} horizontally); {broken} of {} bonds broken, {} bodies after {:.2} s",
            st.bonds,
            st.bodies,
            (1 + flight + steps) as f64 / hz
        );
        assert!((horizontal - speed).abs() < 0.03 * speed, "{model:?}: flies at {horizontal:.1} m/s, launched at {speed:.1}");
        if steps >= 60 {
            assert!(broken > 100, "{model:?}: the jet breaks the block ({broken} bonds)");
        }
    }
}
