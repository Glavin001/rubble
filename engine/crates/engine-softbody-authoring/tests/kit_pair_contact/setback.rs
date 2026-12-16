//! Screen a strength or mounting change from a verified offset launch.
//! KIT_CORNER_RIG and KIT_PAIR_TRACE always refer to the recorded baseline.
//! KIT_PAIR_TRIAL optionally supplies a second export with identical nodes.
//! The +300 ms reading measures early recovery, not residual damage at rest.
mod cover;
mod hinge;
mod lower;
use super::*;
use engine_softbody::{desc::SoftVehicleDesc, explicit_contact::elastic_terms};
use engine_softbody_authoring::vehicle_compare::rigid_fit;
use std::collections::BTreeSet;

fn trial(path: &Path) -> SoftVehicleDesc {
    let list: Vec<String> =
        serde_json::from_slice(&fs::read(path.join("files.json")).unwrap()).unwrap();
    let files: Vec<_> = list
        .into_iter()
        .filter(|p| p.ends_with(".jbeam") || p.ends_with(".pc"))
        .map(|p| {
            let data = fs::read(path.join(&p)).unwrap();
            (p, data)
        })
        .collect();
    desc(&files)
}

// Positive break groups are active edges/fasteners. The corresponding
// negative group marks a passive tie whose loss cannot initiate the tear.
fn release_counts(car: &SoftVehicleDesc, s: &ExplicitBeams, bar: &[usize]) -> Value {
    let mut bar_j = 0.;
    let mut sheet_edges = 0;
    let mut followers = 0;
    let mut clips = BTreeSet::new();
    let mut bolts = BTreeSet::new();
    let mut engine = BTreeSet::new();
    let mut hood = BTreeSet::new();
    let mut lamp_ties = BTreeSet::new();
    let mut lamp_bolts = BTreeSet::new();
    let mut mount_j = 0.;
    for (b, e) in s.beams.iter().zip(elastic_terms(s)) {
        if b.broken && b.group != 0 {
            let g = &car.break_groups[b.group.unsigned_abs() as usize - 1];
            if g.starts_with("sheet_bumper_F_") {
                if b.group < 0 {
                    followers += 1;
                } else {
                    sheet_edges += 1;
                }
            } else if b.group > 0 && g.starts_with("bumper_F_bolt_") {
                clips.insert(g);
            } else if b.group > 0 && g.starts_with("bumper_beam_F_bolt_") {
                bolts.insert(g);
            } else if b.group > 0 && g.starts_with("engine_mount_") {
                engine.insert(g);
            } else if b.group > 0 && g.starts_with("headlamp_") && g.contains("_bond_") {
                lamp_ties.insert(g);
            } else if b.group > 0 && g.starts_with("headlamp_") && g.contains("_bolt_") {
                lamp_bolts.insert(g);
            } else if b.group > 0 && (g == "hood_latch" || g.starts_with("hood_hinge_")) {
                hood.insert(g);
            }
        }
        match (bar.contains(&(b.a as usize)), bar.contains(&(b.b as usize))) {
            (true, true) => bar_j += e,
            (true, false) | (false, true) => mount_j += e,
            _ => {}
        }
    }

    json!({
        "steel_elastic_j":bar_j, "links_elastic_j":mount_j,
        "released_lamp_ties":lamp_ties, "released_lamp_bolts":lamp_bolts,
        "broken_cover_edges":sheet_edges,"broken_cover_followers":followers,
        "released_engine_mounts":engine,
        "released_clips":clips,"released_bar_bolts":bolts,"released_hood_hardware":hood
    })
}

fn hood_stops(
    car: &SoftVehicleDesc,
    vehicle: &ExplicitBeams,
) -> Vec<(usize, usize, usize, [f32; 2])> {
    // A tangential compression stop can push a curling lip *down* once
    // it slides past its receiver. Record that contribution separately
    // from contact and latch forces. Only unyielding hood stops qualify
    // since Beam.force precedes the plasticity update.
    let mut hood_stops = Vec::new();
    if env::var("KIT_HOOD_LOADS").as_deref() == Ok("1") {
        for (j, b) in vehicle.beams.iter().enumerate() {
            if b.kind != engine_softbody::explicit_beams::ExplicitKind::JbeamSupport {
                continue;
            }
            let (mut a, mut z) = (b.a as usize, b.b as usize);
            if car.nodes[z].name.starts_with("hd") {
                std::mem::swap(&mut a, &mut z);
            }
            if car.nodes[a].name.starts_with("hd") && car.nodes[z].name.starts_with('b') {
                assert!(b.gate > 1e8, "expected a non-yielding hood support");
                hood_stops.push((j, a, z, [0.0_f32; 2]));
            }
        }
        assert!(!hood_stops.is_empty(), "missing hood supports");
    }
    hood_stops
}

fn same_launch(car: &SoftVehicleDesc, baseline: &SoftVehicleDesc, trial: bool) {
    assert_eq!(
        car.nodes, baseline.nodes,
        "node order, mass or launch geometry changed"
    );
    // A tear trial can reindex break groups, never move the launch skin.
    let mut extra = BTreeSet::new();
    if env::var("FE_GRILLE_CONTACT").as_deref() == Ok("1") && trial {
        // Allow only the upper centre grille addition, on the original
        // cover nodes. Keep ordering and all checks on the rest of the skin.
        for mut face in [
            ["bpfs5c", "bpfs1l", "bpf4l"],
            ["bpfs5c", "bpf4l", "bpf4r"],
            ["bpfs5c", "bpf4r", "bpfs1r"],
        ] {
            face.sort_unstable();
            extra.insert(face);
        }
    }
    assert_eq!(car.triangles.len(), baseline.triangles.len() + extra.len());
    let mut original = baseline.triangles.iter();
    for a in &car.triangles {
        if !extra.is_empty() {
            let mut names = a.nodes.map(|i| car.nodes[i as usize].name.as_str());
            names.sort_unstable();
            if extra.remove(&names) {
                assert!(a.collision, "inactive upper grille face {names:?}");
                continue;
            }
        }
        let b = original.next().expect("unexpected extra contact face");
        let mut x = *a;
        x.break_group = b.break_group;
        assert_eq!(x, *b, "contact skin changed");
    }
    assert!(extra.is_empty() && original.next().is_none());
    assert_eq!(car.wheels, baseline.wheels, "drivetrain changed");
}

// Sparse trials have no withdrawal phase. Match the full rig digest,
// launch, camera and 2 kHz telemetry through the film validator.
fn film(compact: bool) -> Value {
    let path = Path::new(&env::var_os("KIT_PAIR_TRACE").unwrap()).to_path_buf();
    assert_eq!(path.file_name().unwrap(), "offset.nodes.json");
    let status = Command::new(env::var_os("PY").unwrap_or_else(|| "python3".into()))
        .args(["-I", "-c", concat!(
            "import runpy,sys,pathlib;runpy.run_path(sys.argv[1])['audit'](",
            "pathlib.Path(sys.argv[2]),pathlib.Path(sys.argv[3]),trial=True,compact=sys.argv[4]=='1')"
        )])
        .arg(Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tools/vehicle-kit/impact/detail/offset_loads.py"))
        .arg(env::var_os("KIT_CORNER_RIG").unwrap())
        .arg(path.parent().unwrap())
        .arg(if compact { "1" } else { "0" })
        .status().unwrap();
    assert!(status.success());
    let trace: Value = serde_json::from_slice(&fs::read(path).unwrap()).unwrap();
    assert!(trace["query"]
        .as_str()
        .unwrap()
        .split('&')
        .any(|p| p == "pairTest=offset"));
    println!("{}  {}", trace["rigDigest"], trace["query"]);
    trace
}

fn roof_stations(car: &SoftVehicleDesc) -> Vec<u32> {
    // Same bilateral roof stations as offset_roof.py. Skin ids can
    // change after a front panel refit even if the roof did not move.
    resolve_stations(
        car,
        [
            [0.6148, 1.3549, -1.2174],
            [0.5242, 1.3925, -1.3051],
            [0.5300, 1.4262, -1.9672],
            [0.4836, 1.4112, -2.2376],
        ],
    )
}

fn resolve_stations(car: &SoftVehicleDesc, stations: [[f32; 3]; 4]) -> Vec<u32> {
    let mut cabin = Vec::new();
    for [x, y, z] in stations {
        for (sign, side) in [(1., 'l'), (-1., 'r')] {
            let wanted = Vec3::new(x * sign, y, z);
            let mut matches = car
                .nodes
                .iter()
                .enumerate()
                .filter(|(_, n)| Vec3::from_array(n.position).distance(wanted) <= 0.0002);
            let (i, n) = matches.next().expect("missing roof station");
            assert!(matches.next().is_none(), "ambiguous roof station");
            assert!(n.name.starts_with('b') && n.name.ends_with(side));
            cabin.push(i as u32);
        }
    }
    cabin
}

#[test]
#[ignore = "requires a matched offset recording, kit export and NumPy"]
fn rail_setback() {
    let trace = if env::var("KIT_PAIR_FILM").as_deref() == Ok("1") {
        film(false)
    } else {
        recording()
    };
    assert!(trace["query"]
        .as_str()
        .unwrap()
        .split('&')
        .any(|p| p == "pairTest=offset"));
    let baseline = desc(&kit_corner_fixture::files());
    let candidate = env::var_os("KIT_PAIR_TRIAL").map(|p| trial(Path::new(&p)));
    let car = candidate.as_ref().unwrap_or(&baseline);
    same_launch(car, &baseline, candidate.is_some());
    let frames = trace["data"].as_array().unwrap();
    let mut world = spawn(frames[0]["cars"].as_array().unwrap(), car);
    let strict = env::var("KIT_HINGE_STRICT").as_deref() == Ok("1");
    let mut hinges = (strict || env::var("KIT_HINGE_AUDIT").as_deref() == Ok("1")).then(|| {
        hinge::rolling_launch(&mut world);
        [0, 1].map(|i| ["l", "r"].map(|side| hinge::Audit::new(car, &world.vehicles[i], side)))
    });
    world.enable_ledger();
    let ids = |name: &str| car.nodes.iter().position(|n| n.name == name).unwrap();
    let cabin = roof_stations(car);
    let bar = car
        .nodes
        .iter()
        .enumerate()
        .filter_map(|(i, n)| n.name.starts_with("bpbeam_f").then_some(i))
        .collect::<Vec<_>>();
    let steel = bar
        .iter()
        .copied()
        .filter(|&i| !car.nodes[i].name.contains("rg"))
        .collect::<Vec<_>>();
    assert_eq!(steel.len(), 11, "expected the stock midsize reinforcement");
    let web = [10, 50, 20, 22]
        .into_iter()
        .flat_map(|id| ["l", "r"].map(|s| ids(&format!("b{id}{s}"))))
        .collect::<Vec<_>>();
    let rest = car
        .nodes
        .iter()
        .map(|n| Vec3::from_array(n.position))
        .collect::<Vec<_>>();
    let dt = STEP * engine_softbody::STEP_DIV as f32;
    assert_eq!(dt, 0.0005, "measurements below require a 2 kHz step");
    let mut hood_stops = hood_stops(car, &world.vehicles[0]);
    let mut clips = [0, 1].map(|i| cover::Clips::new(car, &world.vehicles[i]));
    let mut cabin_z = [None; 2];
    let momentum = |s: &ExplicitBeams| {
        s.nodes
            .iter()
            .map(|n| f64::from(n.vel.z) * f64::from(n.mass))
            .sum::<f64>()
    };
    let mut peak = [0.0_f32; 2];
    let mut kick = None;
    let mut steps = 0;
    let mut crossings = 0;
    let mut peak_gain = 0.0_f64;
    for frame in frames.iter().skip(1) {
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
            let sample = matches!(elapsed, 0 | 84 | 128 | 136 | 188 | 300 | 600);
            for (i, s) in world.vehicles.iter().enumerate() {
                if let Some(audit) = &mut hinges {
                    for h in &mut audit[i] {
                        h.step(s, elapsed);
                    }
                }
                let xyz = s.nodes.iter().map(|n| n.pos).collect::<Vec<_>>();
                for (j, a, z, impulse) in &mut hood_stops {
                    let b = &s.beams[*j];
                    if !b.broken {
                        let axis = (xyz[*a] - xyz[*z]).normalize_or_zero();
                        impulse[i] += dt * b.force * axis.y;
                    }
                }
                let fit = rigid_fit(&rest, &xyz, &cabin);
                if let Some(links) = &mut clips[i] {
                    links.observe(elapsed, s, &rest, fit);
                }
                let setback = |nodes: &[usize]| {
                    nodes
                        .iter()
                        .map(|&j| 1000. * (rest[j].z - fit.to_rest(xyz[j]).z))
                        .reduce(f32::max)
                        .unwrap()
                };
                let mm = setback(&steel);
                assert!(mm.is_finite());
                peak[i] = peak[i].max(mm);
                if sample {
                    let mut row = release_counts(car, s, &bar);
                    if env::var("KIT_RAIL_LOADS").as_deref() == Ok("1") {
                        row["lower"] = lower::sample(car, s, fit, &web, &mut cabin_z[i]);
                    }
                    if let Some(links) = &clips[i] {
                        row["cover_clips"] = links.report(car, s, &rest);
                    }
                    if let Some(audit) = &hinges {
                        row["hinge_lr"] = json!(audit[i].each_ref().map(hinge::Audit::report));
                    }
                    row["car"] = json!(i);
                    row["ms"] = json!(elapsed / 2);
                    row["kick_step"] = json!(start);
                    row["steel_mm"] = json!(mm);
                    row["peak_steel_mm"] = json!(peak[i]);
                    row["web_mm"] = json!(setback(&web));
                    // Fixed witnesses, independent of which links a mounting trial
                    // selected. This is a change in distance, not a contact gap.
                    for side in ["l", "r"] {
                        for (cover, lamp) in [("bpf3", 0), ("bpf1", 7)] {
                            let key = format!("{cover}{side}");
                            let a = ids(&key);
                            let b = ids(&format!("headlamp_{side}_{lamp}"));
                            let delta = xyz[a].distance(xyz[b]) - rest[a].distance(rest[b]);
                            row["lamp_cover_extension_mm"][key] = json!(1000. * delta);
                        }
                    }
                    if !hood_stops.is_empty() {
                        for (_, a, z, impulse) in &hood_stops {
                            let name = format!("{}-{}", car.nodes[*a].name, car.nodes[*z].name);
                            row["hood_stop_world_up_ns"][name] = json!(impulse[i]);
                        }
                        // Follow the same two material points even if the
                        // projected shoulder scan moves to a different edge.
                        let (a, b) = (ids("hd5l"), ids("hds1l"));
                        row["hood_rim_length_mm"] = json!(1000. * xyz[a].distance(xyz[b]));
                        for name in ["hd1c", "hd5l", "hd8c", "hds1l", "hds2l", "b7c", "b11l"] {
                            let n = ids(name);
                            let delta = (fit.to_rest(xyz[n]) - rest[n]) * 1000.;
                            row["hood_cabin_lift_mm"][name] = json!(delta.y);
                            row["hood_cabin_setback_mm"][name] = json!(-delta.z);
                        }
                    }
                    println!("{row}");
                }
            }
            if elapsed == 600 {
                report(&world, crossings, &frame["phase"]);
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
                if strict {
                    for h in hinges.unwrap().iter().flatten() {
                        h.check();
                    }
                }
                return;
            }
        }
    }
    panic!("trace did not reach +300 ms after a paired impact");
}

mod compact;
