//! Identical S11 CPU probe for two source revisions. See production_wall.py.
//! Use the public imported-vehicle route on both revisions, even if only one
//! revision has a kit generator. The legacy control uses each revision's rigger.
use engine_softbody::crash_reference::{self as cr, Contact, CpuRunner, Jitter, Runner};
use engine_softbody_authoring::{crash_templates, flexskin, glb};
use glam::Vec3;
use std::{fs, io::Write, path::PathBuf};

#[path = "production_launch/identity.rs"]
mod identity;

fn kit_files() -> Vec<(String, Vec<u8>)> {
    let dir = PathBuf::from(std::env::var_os("KIT_CORNER_RIG").unwrap());
    let paths: Vec<String> =
        serde_json::from_slice(&fs::read(dir.join("files.json")).unwrap()).unwrap();
    let files: Vec<_> = paths
        .into_iter()
        .map(|p| (p.clone(), fs::read(dir.join(p)).unwrap()))
        .collect();
    identity::verify(&files);
    files
}

#[test]
fn production_wall() {
    let out = PathBuf::from(std::env::var_os("WALL_OUTPUT").unwrap());
    let files = kit_files();
    let file = |ext: &str| {
        files
            .iter()
            .find(|(p, _)| p.ends_with(ext))
            .unwrap()
            .1
            .as_slice()
    };
    let skin = flexskin::SkinBytes::parse(file(".rskin")).unwrap();
    let drawing = glb::read(file(".glb")).unwrap();
    let lens: Vec<_> = skin.mesh("headlamp_l_lens").unwrap().verts().collect();
    let cover = "bumper_cover_front_c";
    let verts: Vec<_> = skin.mesh(cover).unwrap().verts().collect();
    let mesh = flexskin::glb_mesh(
        &drawing,
        drawing.meshes.iter().find(|m| m.name == cover).unwrap(),
    );
    assert_eq!(mesh.pos.len(), verts.len());
    assert!(!lens.is_empty() && !mesh.tris.is_empty());
    for (model, alternate) in [
        ("sedan", false),
        ("kit_midsize", false),
        ("kit_midsize", true),
    ] {
        let kit = model == "kit_midsize";
        let name = if kit {
            "local:kit_midsize_new/kit_midsize/kit_midsize.pc"
        } else {
            model
        };
        let car = if kit {
            crash_templates::template_from_files(model, &files)
        } else {
            crash_templates::template(model)
        }
        .unwrap();
        let ids: Vec<_> = if kit {
            skin.nodes
                .iter()
                .map(|n| car.desc.nodes.iter().position(|v| &v.name == n).unwrap())
                .collect()
        } else {
            vec![]
        };
        let s = cr::get("S11").unwrap();
        let (family, base) = s.family().unwrap();
        let values = family
            .parse_onto(
                base,
                &[
                    ("car".into(), name.into()),
                    ("speed".into(), "108".into()),
                    ("overlap".into(), "0.5".into()),
                ],
            )
            .unwrap();
        let scene = s.with_values(&values).unwrap();
        let templates = cr::Templates::from([(name.to_string(), car)]);
        for run in 0..8 {
            let mut built = scene
                .build(&templates, Jitter::run(run), Contact::Edge)
                .unwrap();
            assert_eq!(built.fleet.len(), 1);
            // Record the real default untouched, plus its opposite for the
            // same rig. Compare like settings even across an import change.
            let car = &mut built.fleet[0];
            car.series_bar = true;
            assert_eq!(car.static_guard, car.weighted_split);
            assert_eq!(car.static_guard, car.budgeted_shift);
            if alternate {
                let enabled = !car.static_guard;
                (car.static_guard, car.weighted_split, car.budgeted_shift) =
                    (enabled, enabled, enabled);
            }
            let model = if kit && !car.static_guard {
                "kit_unguarded"
            } else {
                model
            };
            let (centre, half) = built.layout.boxes[0];
            let depth = |p: Vec3| (half - (p - centre).abs()).min_element();
            let mut runner = CpuRunner::new(&built);
            assert_eq!(cr::SAMPLE_STEPS as f32 * cr::DT, 0.004);
            let mut trace = std::io::BufWriter::new(
                fs::File::create(out.join(format!("{model}-{run}.bin"))).unwrap(),
            );
            let mut worst = f32::NEG_INFINITY;
            let mut glass = f32::NEG_INFINITY;
            let mut stretch = 0.0_f32;
            let mut positions = vec![Vec3::ZERO; verts.len()];
            for ms in (-100..=400).step_by(4) {
                let frame = runner.sample().unwrap();
                let mut scalar = |x: f32| {
                    assert!(x.is_finite());
                    trace.write_all(&x.to_le_bytes()).unwrap();
                };
                for p in frame.pos[0].iter().chain(&frame.vel[0]) {
                    for x in p.to_array() {
                        scalar(x);
                    }
                }
                for b in &frame.beams[0] {
                    scalar(b.rest);
                    scalar(if b.broken { 1. } else { 0. });
                }
                for &x in &frame.wheel_spin[0] {
                    scalar(x);
                }
                for &p in &frame.pos[0] {
                    worst = worst.max(depth(p));
                }
                if kit && run == 0 {
                    let nodes: Vec<_> = ids.iter().map(|&i| frame.pos[0][i]).collect();
                    let point = |v: &flexskin::Vert| {
                        let p = flexskin::eval(&v.w, v.off, v.nrm, &nodes).0;
                        assert!(p.is_finite());
                        p
                    };
                    for v in &lens {
                        glass = glass.max(depth(point(v)));
                    }
                    for (p, v) in positions.iter_mut().zip(&verts) {
                        *p = point(v);
                    }
                    for t in &mesh.tris {
                        for k in 0..3 {
                            let (a, b) = (t[k] as usize, t[(k + 1) % 3] as usize);
                            let rest = mesh.pos[a].distance(mesh.pos[b]);
                            if rest >= 1e-4 {
                                stretch = stretch.max(positions[a].distance(positions[b]) / rest);
                            }
                        }
                    }
                }
                if ms < 400 {
                    runner.frame(cr::SAMPLE_STEPS).unwrap();
                }
            }
            trace.flush().unwrap();
            let body = &built.fleet[0];
            let mut metrics = serde_json::json!({"model":model,"seed":run,"nodes":body.nodes.len(),"beams":body.beams.len(),"triangles":body.triangles.len(),"wall":[centre.to_array(),half.to_array()],"depth_mm":worst*1000.});
            metrics["wall_contact"] = body.static_guard.into();
            metrics["stock_settings"] = (!alternate).into();
            if kit && run == 0 {
                metrics["lens_mm"] = (glass * 1000.).into();
                metrics["stretch"] = stretch.into();
            }
            println!("{metrics}");
            fs::write(out.join(format!("{model}-{run}.json")), metrics.to_string()).unwrap();
        }
    }
}

// Exercise the same legacy generated sedan on each revision. Preserve the
// individual approach, even if another approach has a much worse maximum.
fn pair(label: &str, scene: &str, speed: f32, press: bool, seconds: f32) {
    // The default position response can store energy in beams even while
    // its CCD impulse removes kinetic energy. Measure both on each revision.
    assert_eq!(std::env::var("DAT_ENERGY").as_deref(), Ok("1"));
    assert!(std::env::var_os("DAT_RESPONSE").is_none());
    let out = PathBuf::from(std::env::var_os("WALL_OUTPUT").unwrap());
    let runs = engine_softbody_authoring::paint_overlap::crash_mode(
        scene,
        speed,
        seconds,
        8,
        true,
        press,
        true,
        false,
        false,
        Some(true),
    )
    .unwrap();
    assert_eq!(runs.len(), 8);
    for (seed, (x, crossings, stats)) in runs.iter().enumerate() {
        let d = stats.expect("continuous");
        let c = d.ccd;
        assert!(d.ke_start.is_finite() && d.ke_start > 0. && d.contact_de.is_finite());
        assert!(x.iter().all(|v| v.is_finite()));
        let row = serde_json::json!({
            "model": label, "seed": seed, "depth_mm": x[6]*1000.,
            "late_mm": x[8]*1000., "over_ms": x[9]*1000.,
            "crossings": crossings, "unresolved": c.unresolved,
            "energy_j": c.ke, "dp": c.dp, "dl": c.dl, "jitter": x[12],
            "initial_ke_j": d.ke_start, "contact_de_j": d.contact_de,
        });
        fs::write(out.join(format!("{label}-{seed}.json")), row.to_string()).unwrap();
    }
    assert_eq!(engine_softbody::explicit_contact::fixed_overflows(), 0);
}

macro_rules! legacy {
    ($case:ident, $kind:literal, $speed:literal, $press:literal, $seconds:literal) => {
        #[test]
        fn $case() {
            pair(stringify!($case), $kind, $speed, $press, $seconds);
        }
    };
}
legacy!(head100, "head", 100., false, 1.);
legacy!(head130, "head", 130., false, 1.);
legacy!(side90, "side", 90., false, 1.);
legacy!(offset100, "offset", 100., false, 1.);
legacy!(pressed_head60, "head", 60., true, 2.);
legacy!(pressed_side60, "side", 60., true, 2.);
legacy!(side30, "side", 30., false, 1.);
legacy!(side60, "side", 60., false, 1.);
legacy!(head60, "head", 60., false, 1.);
legacy!(pressed_head30, "head", 30., true, 2.);
legacy!(ball100, "ball", 100., false, 0.5);

// The V8 opening before the first follower. Run the same authored geometry
// on both revisions. Keep the per-step signed work so a net loss cannot
// hide a newly energetic step. This is a velocity-mode check only.
#[path = "production_launch/mod.rs"]
mod launch;
use engine_softbody::explicit_beams::ExplicitBeams;
#[allow(dead_code)]
#[path = "production_launch/poses.rs"]
mod poses;

#[test]
fn production_velocity() {
    use engine_softbody::explicit_contact::{Dat, ExplicitBeamsWorld};
    assert_eq!(std::env::var("DAT_ENERGY").as_deref(), Ok("1"));
    let out = PathBuf::from(std::env::var_os("WALL_OUTPUT").unwrap());
    let files = kit_files();
    for model in ["sedan", "kit_midsize"] {
        let car = if model == "sedan" {
            crash_templates::template(model)
        } else {
            crash_templates::template_from_files(model, &files)
        }
        .unwrap();
        let spawn = launch::launcher(&car, 50., false);
        let mut pair = ExplicitBeamsWorld::new(vec![spawn(1.).0, spawn(-1.).0]);
        let mut d = Dat::new(0.08, 0.85);
        d.velocity = true;
        assert!(d.self_contact);
        pair.continuous = Some(d);
        let initial: f64 = pair
            .vehicles
            .iter()
            .flat_map(|v| &v.nodes)
            .map(|n| 0.5 * f64::from(n.mass) * n.vel.as_dvec3().length_squared())
            .sum();
        let capture = std::env::var_os("CONTACT_REPLAY").is_some();
        let mut poses =
            (capture && model == "kit_midsize").then(|| poses::create(&out, &pair.vehicles));
        let mut frames = Vec::new();
        let mut sample = |pair: &ExplicitBeamsWorld| {
            if let Some(writer) = poses.as_mut() {
                poses::write(writer, frames.len(), &pair.vehicles);
            }
            if capture {
                frames.push(pair.vehicles.iter().map(|v| serde_json::json!({
                    "xyz":v.nodes.iter().map(|n|(n.pos + v.origin).to_array()).collect::<Vec<_>>(),
                    "dead":v.tri_dead.iter().enumerate().filter_map(|(i,&b)|b.then_some(i)).collect::<Vec<_>>(),
                    "failed":v.beams.iter().enumerate().filter_map(|(i,b)|b.broken.then_some(i)).collect::<Vec<_>>(),
                    "broken":v.beams.iter().filter(|b|b.broken).count(),
                })).collect::<Vec<_>>());
            }
        };
        sample(&pair);
        let mut work = Vec::new();
        let mut stages = Vec::new();
        for step in 1..=143 {
            pair.step();
            let d = pair.continuous.as_ref().unwrap();
            assert_eq!(d.last.ccd.unresolved, 0, "{model} step {step}");
            assert_eq!(pair.mesh_crossings(), 0, "{model} step {step}");
            work.push(d.total.contact_work);
            stages.push([d.last.ccd.work_rows, d.last.ccd.work_zones]);
            sample(&pair);
        }
        if capture {
            let cars = pair.vehicles.iter().map(|v| serde_json::json!({
                "edges": v.beams.iter().map(|b|[b.a,b.b]).collect::<Vec<_>>(),
                "faces": v.triangles.iter().map(|t|t.nodes).collect::<Vec<_>>(),
                "mass": v.nodes.iter().map(|n|n.mass).collect::<Vec<_>>(),
                "wheels": v.drive.as_ref().unwrap().config.wheels.iter().map(|w|(w.node1,w.node2,w.radius)).collect::<Vec<_>>(),
            })).collect::<Vec<_>>();
            let replay = serde_json::json!({"cars":cars,"frames":frames,"names":car.desc.nodes.iter().map(|n|&n.name).collect::<Vec<_>>()});
            fs::write(out.join(format!("replay-{model}.json")), replay.to_string()).unwrap();
        }
        let record = serde_json::json!({"model":model, "initial_ke_j":initial,"work_j":work,"rows_zones_j":stages});
        fs::write(
            out.join(format!("velocity-{model}.json")),
            record.to_string(),
        )
        .unwrap();
    }
}

// Same initial states and timing as continuous_backs_apart, also on
// revisions without the stock launch helper. Keep the 143-step V8 check.
#[path = "production_launch/generated.rs"]
mod historical;

#[test]
fn production_reverse() {
    use engine_softbody::explicit_contact::{Dat, ExplicitBeamsWorld};
    use engine_softbody::explicit_drive::DriveInput;
    assert_eq!(std::env::var("DAT_ENERGY").as_deref(), Ok("1"));
    assert_eq!(engine_softbody::STEP_DIV, 1);
    assert_eq!(engine_softbody::explicit_beams::STEP, 0.0005);
    let out = PathBuf::from(std::env::var_os("WALL_OUTPUT").unwrap());
    let car = crash_templates::template_from_files("kit_midsize", &kit_files()).unwrap();
    for (kmh, offset) in [(100., 0.), (60., 0.9)] {
        let spawn = launch::launcher(&car, kmh, false);
        let mut peer = spawn(-1.).0;
        peer.origin.x += offset;
        for (model, (a, b)) in [
            ("kit_midsize", (spawn(1.).0, peer)),
            ("sedan", historical::generated(kmh, offset)),
        ] {
            let mut pair = ExplicitBeamsWorld::new(vec![a, b]);
            let mut contact = Dat::new(0.08, 0.85);
            contact.velocity = true;
            assert!(contact.self_contact);
            pair.continuous = Some(contact);
            pair.enable_ledger();
            let initial = pair.ledger.as_ref().unwrap().kinetic;
            let mut work = Vec::with_capacity(1200);
            // Measure impact before either motor is commanded.
            for _ in 0..1200 {
                pair.step();
                work.push(pair.continuous.as_ref().unwrap().total.contact_work);
            }
            for car in &mut pair.vehicles {
                car.set_drive_input(DriveInput {
                    forward: -1.,
                    ..Default::default()
                });
            }
            for _ in 0..2000 {
                pair.step();
            }
            let centre = |s: &ExplicitBeams| {
                let m: f32 = s.nodes.iter().map(|n| n.mass).sum();
                s.origin + s.nodes.iter().map(|n| n.pos * n.mass).sum::<Vec3>() / m
            };
            let distance = centre(&pair.vehicles[0]).distance(centre(&pair.vehicles[1]));
            let name = format!("{model}-reverse-{kmh}");
            let record = serde_json::json!({
                "model": name, "initial_ke_j": initial, "work_j": work,
                "kmh_each": kmh, "offset_m": offset, "distance_m": distance
            });
            fs::write(
                out.join(format!("velocity-{name}.json")),
                record.to_string(),
            )
            .unwrap();
        }
    }
}
