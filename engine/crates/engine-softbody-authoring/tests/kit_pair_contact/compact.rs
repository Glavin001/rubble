//! Use the recorded compact launch and verified node order to screen
//! hood hardware and front load paths. Require unchanged physical masses
//! and collision skin. KIT_PAIR_HISTORY=1 logs each 0.5 ms step from first
//! opposed kick for peak timing and early recovery of the same steel corner.
use super::*;
#[test]
#[ignore = "requires KIT_CORNER_RIG and KIT_PAIR_TRACE for the fitted compact"]
fn compact_hood() {
    // Sparse film traces stop after first rebound. They have no withdrawal
    // phases, so use the film verifier rather than the driving harness.
    let path = Path::new(&env::var_os("KIT_PAIR_TRACE").unwrap()).to_path_buf();
    assert_eq!(path.file_name().unwrap(), "offset.nodes.json");
    let status=Command::new(env::var_os("PY").unwrap_or_else(|| "python3".into()))
        .args(["-I","-c", "import runpy,sys,pathlib;runpy.run_path(sys.argv[1])['audit'](pathlib.Path(sys.argv[2]),pathlib.Path(sys.argv[3]),trial=True,compact=True)"])
        .arg(Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tools/vehicle-kit/impact/detail/offset_loads.py"))
        .arg(env::var_os("KIT_CORNER_RIG").unwrap()).arg(path.parent().unwrap()).status().unwrap();
    assert!(status.success());
    let trace: Value = serde_json::from_slice(&fs::read(path).unwrap()).unwrap();
    assert!(trace["query"]
        .as_str()
        .unwrap()
        .split('&')
        .any(|p| p == "pairTest=offset"));
    let baseline = desc(&kit_corner_fixture::files());
    let candidate = env::var_os("KIT_PAIR_TRIAL").map(|p| trial(Path::new(&p)));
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
    let mut world = spawn(frames[0]["cars"].as_array().unwrap(), car);
    // The film records node velocities but no wheel angular speeds.
    // Match vehicle_lab::setup for a straight +Z striker and parked target.
    // Both old and tyre-height offset launches start free rolling.
    assert_eq!(world.vehicles.len(), 2);
    for (i, vehicle) in world.vehicles.iter_mut().enumerate() {
        let speed = vehicle.nodes[0].vel.z;
        assert!(if i == 0 { speed > 0. } else { speed == 0. });
        assert!(vehicle.nodes.iter().all(|n| n.vel == Vec3::Z * speed));
        let drive = vehicle.drive.as_mut().expect("compact drive");
        if speed != 0. {
            drive.roll(speed);
        }
        for (state, w) in drive.wheels.iter().zip(&drive.config.wheels) {
            assert!((state.omega * w.radius - speed).abs() < 1e-5);
        }
    }
    world.enable_ledger();
    let ids = |name: &str| car.nodes.iter().position(|n| n.name == name).unwrap();
    let cabin = ["bs19", "bs16", "bs6", "bs15"]
        .into_iter()
        .flat_map(|id| ["l", "r"].map(|s| ids(&format!("{id}{s}")) as u32))
        .collect::<Vec<_>>();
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
    let mut kick = None;
    let mut steps = 0;
    let mut crossings = 0;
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
            world.step();
            for (vehicle, gaps) in world.vehicles.iter().zip(&mut clearance) {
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
                }
            }
            steps += 1;
            let energy = world.ledger.as_ref().unwrap();
            assert!(energy.mechanical().is_finite());
            peak_gain = peak_gain.max(energy.mechanical() - energy.start);
            crossings = crossings.max(world.mesh_crossings());
            // Match offset_loads.py's first opposed 5 N s longitudinal kick.
            if kick.is_none()
                && momentum(&world.vehicles[0]) - before[0] < -5.
                && momentum(&world.vehicles[1]) - before[1] > 5.
            {
                kick = Some(steps);
            }
            let Some(start) = kick else { continue };
            let elapsed = steps - start;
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
                println!(
                    "{}",
                    json!({"peak_mechanical_gain_j":peak_gain,"beam_dissipation_j":energy.beam_dissipation()})
                );
                assert_eq!(world.continuous.unwrap().total.ccd.unresolved, 0);
                assert_eq!(crossings, 0);
                assert!(
                    peak_gain <= 0.001 * energy.start,
                    "whole-car mechanical energy rose by {peak_gain} J"
                );
                return;
            }
        }
    }
    panic!("trace did not reach a paired impact");
}
