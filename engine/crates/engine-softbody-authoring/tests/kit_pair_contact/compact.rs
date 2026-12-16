//! Use the recorded compact launch and verified node order to screen
//! hood hardware and front load paths. Require unchanged physical masses
//! and collision skin. KIT_PAIR_HISTORY=1 logs each 0.5 ms step from first
//! opposed kick for peak timing and early recovery of the same steel corner.
//! KIT_PAIR_EXPORT=/absolute/new.json saves renderer poses on success.
//! For KIT_PAIR_TRIAL, render with that exact rig, retaining KIT_CORNER_RIG
//! as the recorded launch source. Extra cargo has no matching render rig.
//! For local rigid-zone loss bins run compact_hood alone with DAT_ZONE_WHY=1
//! (process-wide counters). Pair contact is reported once, on car A.
//! KIT_PAIR_WITNESS=1 logs crossing geometry on the first and each new peak.
use super::*;
#[path = "cargo_load.rs"]
mod cargo_load;
#[path = "compact_contact.rs"]
mod contact;
#[path = "compact_export.rs"]
mod pose;
#[path = "compact_crossing.rs"]
mod crossing;
#[test]
#[ignore = "requires KIT_CORNER_RIG and KIT_PAIR_TRACE for the fitted compact"]
fn compact_hood() {
    let trace = film(true);
    let baseline = desc(&kit_corner_fixture::files());
    let trial_path = env::var_os("KIT_PAIR_TRIAL").map(std::path::PathBuf::from);
    let mut export = env::var_os("KIT_PAIR_EXPORT")
        .map(|path| pose::Export::new(path.into(), trial_path.as_deref(), &trace));
    let candidate = trial_path.as_deref().map(trial);
    let car = candidate.as_ref().unwrap_or(&baseline);
    assert_eq!(
        car.nodes, baseline.nodes,
        "node order, mass or launch geometry changed"
    );
    assert_eq!(car.triangles, baseline.triangles);
    assert_eq!(car.wheels, baseline.wheels, "drivetrain changed");
    let frames = trace["data"].as_array().unwrap();
    let bar = car
        .nodes
        .iter()
        .enumerate()
        .filter_map(|(j, n)| n.name.starts_with("bpbeam_f").then_some(j))
        .collect::<Vec<_>>();
    let cars = frames[0]["cars"].as_array().unwrap();
    let cargo = cargo_load::control(car, cars, candidate.is_some());
    if export.is_some() {
        pose::check_car(&baseline, car, cargo.is_some());
    }
    let car = cargo.as_ref().unwrap_or(car);
    let mut world = spawn(cars, car);
    if cargo.is_some() {
        cargo_load::verify(&world);
    }
    hinge::rolling_launch(&mut world);
    world.enable_ledger();
    let ids = |name: &str| car.nodes.iter().position(|n| n.name == name).unwrap();
    // Match the eight compact stations in offset_loads.py. Reducing the
    // lamps and fenders independently can renumber unchanged roof points.
    let cabin = resolve_stations(
        car,
        [
            [0.4326, 1.4063, -1.0844],
            [0.5034, 1.4264, -1.4406],
            [0.4979, 1.4262, -1.9494],
            [0.3761, 1.4296, -2.0691],
        ],
    );
    let rest = car
        .nodes
        .iter()
        .map(|n| Vec3::from_array(n.position))
        .collect::<Vec<_>>();
    let dt = STEP * engine_softbody::STEP_DIV as f32;
    assert_eq!(dt, 0.0005, "measurements below require a 2 kHz step");
    assert!((rest[ids("hub_fl_ai")].z - rest[ids("hub_rl_ai")].z - 2.539).abs() < 0.001);
    let momentum = |s: &ExplicitBeams| {
        s.nodes
            .iter()
            .map(|n| f64::from(n.vel.z) * f64::from(n.mass))
            .sum::<f64>()
    };
    let history = env::var("KIT_PAIR_HISTORY").as_deref() == Ok("1");
    // Every component of the node mass stays in this measurement, even
    // after release. A roof marker or a loose hood is not the mass centre.
    let centre = |s: &ExplicitBeams| {
        let mass = s.nodes.iter().map(|n| f64::from(n.mass)).sum::<f64>();
        s.nodes
            .iter()
            .map(|n| f64::from(n.pos.z) * f64::from(n.mass))
            .sum::<f64>()
            / mass
            + f64::from(s.origin.z)
    };
    let initial_ke = world.ledger.as_ref().unwrap().kinetic;
    let mut kick_centre = [0.; 2];
    let mut kick = None;
    let guard = env::var("KIT_PAIR_ROAD").as_deref() == Ok("1");
    world.continuous.as_mut().unwrap().ground_guard = guard;
    let config = contact::config(world.continuous.as_ref().unwrap());
    let mut convergence = contact::Summary::default();
    let mut depth = [0.0_f32; 2];
    let mut steps = 0;
    let mut crossings = 0;
    let witness = env::var("KIT_PAIR_WITNESS").as_deref() == Ok("1");
    let mut peak_gain = 0.0_f64;
    let mut clearance = [[f32::INFINITY; 4]; 2];
    for (i, frame) in frames.iter().enumerate().skip(1) {
        assert!((frame["t"].as_f64().unwrap() - i as f64 / 60.).abs() < 1e-5);
        for (k, v) in world.vehicles.iter_mut().enumerate() {
            let driver = &frame["cars"][k];
            v.set_drive_input(DriveInput {
                forward: driver["forward"].as_f64().unwrap() as f32,
                brake: driver["brake"].as_f64().unwrap() as f32,
                ..Default::default()
            });
        }
        let end = (frame["t"].as_f64().unwrap() / f64::from(dt)).round() as usize;
        while steps < end {
            let before = [0, 1].map(|i| momentum(&world.vehicles[i]));
            let previous = contact::Before::read(world.continuous.as_ref().unwrap());
            let snapshot = witness.then(|| crossing::positions(&world));
            world.step();
            let body = depth_check(&world, &mut depth);
            let rim_min = rim_check(&world, &mut clearance);
            steps += 1;
            let energy = world.ledger.as_ref().unwrap();
            assert!(energy.mechanical().is_finite());
            peak_gain = peak_gain.max(energy.mechanical() - energy.start);
            let count = world.mesh_crossings();
            // Match offset_loads.py's first opposed 5 N s longitudinal kick.
            if kick.is_none()
                && momentum(&world.vehicles[0]) - before[0] < -5.
                && momentum(&world.vehicles[1]) - before[1] > 5.
            {
                kick = Some(steps);
                kick_centre = [0, 1].map(|i| centre(&world.vehicles[i]));
            }
            if count > crossings {
                if let Some(before) = snapshot {
                    crossing::report(&world, car, before, steps, kick, count);
                }
                crossings = count;
            }
            let Some(start) = kick else { continue };
            let elapsed = steps - start;
            let dat = world.continuous.as_ref().unwrap();
            convergence.add(dat);
            if let Some(output) = &mut export {
                output.sample(elapsed, &world);
            }
            let endpoint = i + 1 == frames.len() && steps == end;
            let sample = history || endpoint || matches!(elapsed, 0 | 84 | 128 | 136 | 188 | 300);
            if !sample {
                continue;
            }
            for (i, s) in world.vehicles.iter().enumerate() {
                let xyz = s.nodes.iter().map(|n| n.pos).collect::<Vec<_>>();
                let fit = rigid_fit(&rest, &xyz, &cabin);
                let mut row = release_counts(car, s, &bar);
                row["car"] = json!(i);
                row["body_clearance_mm"] = json!(body[i] * 1000.);
                row["rim_clearance_mm"] = json!(rim_min[i] * 1000.);
                row["front_grip_y_mm"] =
                    json!((s.nodes[ids("bpf3l")].pos.y + s.origin.y - s.ground) * 1000.);
                row["total_mass_travel_mm"] = json!(1000. * (centre(s) - kick_centre[i]));
                row["track_momentum_ns"] = json!(momentum(s));
                record_breaks(&mut row, car, s);
                // Shared signed work appears once per step. Never ascribe
                // both cars' work or the ground response to the target.
                if i == 0 {
                    row["pair_contact"] = previous.step(dat, &config);
                    row["pair_ledger_j"] = json!({
                        "continuous": energy.w_continuous,
                        "road_local_ke_j":world.continuous.as_ref().unwrap().total.road_ke,
                        "ordinary": energy.w_contact_normal + energy.w_contact_friction,
                        "self": energy.w_self_contact,
                        "beam_loss": energy.beam_dissipation(),
                        "mechanical_change": energy.mechanical() - energy.start,
                    });
                }
                row["half_steps"] = json!(elapsed);
                row["ms"] = json!(elapsed as f64 / 2.);
                for name in [
                    "hd0l",
                    "hd1c",
                    "hd2c",
                    "hd3l",
                    "hd4l",
                    "hd5l",
                    "hd6l",
                    "hd7l",
                    "b7l",
                    "b18l",
                    "bpbeam_f0l",
                    "bpbeam_f0r",
                    "b11l",
                    "b17l",
                    "b46l",
                ] {
                    let n = ids(name);
                    let d = (fit.to_rest(xyz[n]) - rest[n]) * 1000.;
                    row["motion_mm"][name] = json!([(-d.z).round(), d.y.round()]);
                }
                println!("{row}");
            }
            if endpoint {
                assert!(elapsed >= 300, "need the loading and peak crush interval");
                report(&world, crossings, &frame["phase"]);
                for (k, vehicle) in world.vehicles.iter().enumerate() {
                    let ledger = vehicle.drive.as_ref().unwrap().rim_ground.as_ref();
                    println!(
                        "rim {k} mm {:?} ground {ledger:?}",
                        clearance[k].map(|g| g * 1000.)
                    );
                }
                if env::var("RUBBLE_RIM_GROUND").as_deref() == Ok("1") {
                    assert!(
                        clearance.into_iter().flatten().all(|g| g >= -1e-5),
                        "rim crossed the ground"
                    );
                }
                print_energy(
                    &world,
                    initial_ke,
                    peak_gain,
                    candidate.is_none() && cargo.is_none(),
                    &convergence,
                );
                let dat = world.continuous.as_ref().unwrap();
                assert!(
                    (energy.w_continuous - dat.total.contact_work).abs() < 0.01,
                    "node impulse work diverges from continuous pass ledger"
                );
                check_road(&world, depth, guard);
                assert_eq!(dat.total.ccd.unresolved, 0);
                assert_eq!(crossings, 0);
                assert!(
                    peak_gain <= 0.001 * energy.start,
                    "whole-car mechanical energy rose by {peak_gain} J"
                );
                if let Some(output) = export {
                    output.finish(&trace, &world);
                }
                return;
            }
        }
    }
    panic!("trace did not reach a paired impact");
}

fn record_breaks(row: &mut Value, car: &SoftVehicleDesc, s: &ExplicitBeams) {
    // Count physical links, including ungrouped ones. One broken
    // link does not prove an opening or an independent fragment.
    for (key, prefix) in [("hood", "hd"), ("cover", "bpf")] {
        let within = |id: u32| car.nodes[id as usize].name.starts_with(prefix);
        let mut hits = Vec::new();
        for b in &s.beams {
            if b.broken && within(b.a) && within(b.b) {
                hits.push([&car.nodes[b.a as usize].name, &car.nodes[b.b as usize].name]);
            }
        }
        row["broken_internal"][key] = json!(hits);
    }
}

fn print_energy(
    world: &ExplicitBeamsWorld,
    initial_ke: f64,
    peak_gain: f64,
    baseline: bool,
    convergence: &contact::Summary,
) {
    let energy = world.ledger.as_ref().unwrap();
    println!(
        "{}",
        json!({
            "contact_config":contact::config(world.continuous.as_ref().unwrap()),
            "contact_since_kick":convergence,
            "peak_mechanical_gain_j":peak_gain,
            "beam_dissipation_j":energy.beam_dissipation(),
            "net_mechanical_change_j": energy.mechanical() - energy.start,
            "continuous_pass_change_j":world.continuous.as_ref().unwrap().total.contact_de,
            "work_j": {
                "continuous":energy.w_continuous,
                "pair_normal":energy.w_contact_normal,
                "pair_friction":energy.w_contact_friction,
                "self":energy.w_self_contact,
                "ground_vertical":energy.w_ground_vertical,
                "ground_horizontal":energy.w_ground_horizontal,
                "air":energy.w_air, "gravity":energy.w_gravity,
                "slides":energy.w_slides, "beams":energy.w_beams,
                "unassigned":energy.kinetic - initial_ke - energy.kinetic_change()
            },
            "recorded_baseline_only": baseline,
            "trial":env::var_os("KIT_PAIR_TRIAL").map(|s|s.to_string_lossy().into_owned()),
        })
    );
    assert!(
        (energy.kinetic - initial_ke - energy.kinetic_change()).abs() < 0.1,
        "work does not account for the change of node kinetic energy"
    );
}

fn check_road(world: &ExplicitBeamsWorld, depth: [f32; 2], guard: bool) {
    let dat = world.continuous.as_ref().unwrap();
    println!(
        "body depth mm {:?} road reaction {:?} Ns work {} J limit {}",
        depth.map(|x| x * 1000.),
        dat.total.road_impulse,
        dat.total.road_ke,
        dat.total.wall_limit
    );
    if guard {
        assert!(depth.iter().all(|&p| p <= 1e-6));
        assert!(dat.total.road_ke <= 0.);
    }
}

fn depth_check(world: &ExplicitBeamsWorld, depth: &mut [f32; 2]) -> [f32; 2] {
    let mut body = [f32::INFINITY; 2];
    for (k, car) in world.vehicles.iter().enumerate() {
        for (index, node) in car.nodes.iter().enumerate() {
            use engine_softbody::explicit_beams::{NODE_IMMOVABLE, NODE_NO_GROUND, NODE_TREAD};
            if !node.has(NODE_NO_GROUND | NODE_TREAD | NODE_IMMOVABLE) && !car.is_retired(index) {
                let y = car.origin.y + node.pos.y - car.ground;
                assert!(y.is_finite());
                body[k] = body[k].min(y);
                depth[k] = depth[k].max(-y);
            }
        }
    }
    body
}

fn rim_check(world: &ExplicitBeamsWorld, clearance: &mut [[f32; 4]; 2]) -> [f32; 2] {
    let mut rim_min = [f32::INFINITY; 2];
    for (car_id, (vehicle, gaps)) in world.vehicles.iter().zip(clearance).enumerate() {
        let drive = vehicle.drive.as_ref().unwrap();
        assert_eq!(drive.config.wheels.len(), 4);
        for (w, gap) in drive.config.wheels.iter().zip(gaps) {
            let rim = w.rim.expect("compact rim geometry");
            let a = vehicle.nodes[w.node1 as usize].pos;
            let b = vehicle.nodes[w.node2 as usize].pos;
            let axis = (a - b).normalize();
            let reach = rim.radius * axis.x.hypot(axis.z) + rim.half * axis.y.abs();
            let bottom = (a.y + b.y) * 0.5 + vehicle.origin.y - vehicle.ground - reach;
            assert!(bottom.is_finite());
            *gap = gap.min(bottom);
            rim_min[car_id] = rim_min[car_id].min(bottom);
        }
    }
    rim_min
}
