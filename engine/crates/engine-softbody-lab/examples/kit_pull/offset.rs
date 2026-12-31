//! CPU-only paired experiment. The imported sparse capture supplies launch
//! state and inputs only. Never replace the recorded WebGPU comparison.
use super::{
    experiment, read_export, tabs, template_from_files, ExplicitBeams, ExplicitBeamsWorld, Vec3,
    STEP,
};
use engine_softbody::{explicit_contact::Dat, explicit_drive::DriveInput};
use serde_json::{json, Value};
use std::{env, fs, path::Path, process::Command};

#[test]
#[ignore = "requires KIT_PEEL_RIG with independent arch supports"]
fn transverse_control() {
    let rig = env::var_os("KIT_PEEL_RIG").unwrap();
    for side in ["l", "r"] {
        for distance in [0., 0.1, 0.5] {
            let v = experiment(
                Path::new(&rig),
                &format!("bpfs4{side}"),
                distance,
                0.1,
                Some(side),
                true,
            )
            .unwrap();
            let sites = v["tabs"]["sites"].as_array().unwrap();
            assert_eq!(sites.len(), 6);
            let mut released = 0;
            for s in sites {
                let failed = s["lostStep"].is_number();
                let name = s["name"].as_str().unwrap();
                let count = v["events"]
                    .as_array()
                    .unwrap()
                    .iter()
                    .filter(|e| e["group"] == name)
                    .count();
                assert_eq!(failed, count > 0);
                if failed {
                    released += 1;
                    assert!(
                        s["failedSupport"] == true
                            || s["energyJ"]["plastic"].as_f64().unwrap() > 0.
                    );
                }
                for k in ["stored", "plastic", "fracture"] {
                    let x = s["energyJ"][k].as_f64().unwrap();
                    assert!(x.is_finite() && x >= 0.);
                }
                if distance == 0. {
                    assert!(s["peakGapM"].as_f64().unwrap() < 0.001);
                }
            }
            if distance <= 0.1 {
                assert_eq!(released, 0);
            } else {
                assert!(released > 0);
            }
            println!(
                "{side} {distance} m, {} J self-surface work",
                v["selfSurfaceWorkJ"]
            );
        }
    }
}

fn impulse(car: &ExplicitBeams) -> f64 {
    car.nodes
        .iter()
        .map(|n| f64::from(n.vel.z) * f64::from(n.mass))
        .sum()
}

#[test]
#[ignore = "requires KIT_PEEL_RIG, KIT_PAIR_TRACE and PY with NumPy"]
fn offset_launch() {
    let rig = env::var_os("KIT_PEEL_RIG").unwrap();
    let dir = Path::new(&rig);
    let trace = env::var_os("KIT_PAIR_TRACE").unwrap();
    let path = Path::new(&trace);
    assert_eq!(path.file_name().unwrap(), "offset.nodes.json");
    let ok=Command::new(env::var_os("PY").unwrap()).args(["-I","-c",
        "import pathlib,runpy,sys; a=runpy.run_path(sys.argv[1])['audit'](pathlib.Path(sys.argv[2]),pathlib.Path(sys.argv[3]),trial=True); assert a['launchKmh']==115"])
        .arg(Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tools/vehicle-kit/impact/detail/offset_loads.py"))
        .arg(dir).arg(path.parent().unwrap()).status().unwrap();
    assert!(ok.success());
    let tr: Value = serde_json::from_slice(&fs::read(path).unwrap()).unwrap();
    let frames = tr["data"].as_array().unwrap();
    let t = template_from_files("pull", &read_export(dir).unwrap()).unwrap();
    let names = t.desc.node_index();
    let dt = STEP * engine_softbody::STEP_DIV as f32;
    assert_eq!(dt, 0.0005);
    for enabled in [false, true] {
        let mut fixtures = Vec::new();
        let mut cars = Vec::new();
        for v in frames[0]["cars"].as_array().unwrap() {
            let (mut car, _) =
                ExplicitBeams::from_desc_jbeam_raycast(&t.desc, Vec3::ZERO, Vec3::ZERO, t.settings)
                    .unwrap();
            car.series_bar = true;
            car.surface_contact = true;
            car.edge_contact = true;
            car.finish();
            // Fit in rest space before translating and rotating into the launch.
            if enabled {
                fixtures.push(tabs::Fixture::install(dir, &mut car, &t.desc).unwrap());
            }
            let words: Vec<f32> = serde_json::from_value(v["n"].clone()).unwrap();
            assert_eq!(words.len(), 12 * car.nodes.len() + 4);
            let origin = Vec3::from_slice(&words[words.len() - 4..]);
            for (node, w) in car.nodes.iter_mut().zip(words.chunks_exact(12)) {
                node.pos = origin + Vec3::from_slice(w);
                node.vel = Vec3::from_slice(&w[4..]);
            }
            let speed = car.nodes[0].vel.z;
            assert!(car.nodes.iter().all(|n| n.vel == Vec3::Z * speed));
            if speed != 0. {
                car.drive.as_mut().unwrap().roll(speed);
            }
            cars.push(car);
        }
        assert_eq!(cars.len(), 2);
        let mut w = ExplicitBeamsWorld::new(cars);
        let mut dat = Dat::new(0.08, 0.85);
        dat.measure_energy = true;
        w.continuous = Some(dat);
        w.enable_ledger();
        let mut step = 0;
        let mut kick = None;
        let mut peak = 0;
        let mut rows = Vec::new();
        'frames: for frame in frames.iter().skip(1) {
            for (i, c) in w.vehicles.iter_mut().enumerate() {
                let driver = &frame["cars"][i];
                c.set_drive_input(DriveInput {
                    forward: driver["forward"].as_f64().unwrap() as f32,
                    brake: driver["brake"].as_f64().unwrap() as f32,
                    ..Default::default()
                });
            }
            let end = (frame["t"].as_f64().unwrap() / f64::from(dt)).round() as usize;
            while step < end {
                let before = [0, 1].map(|i| impulse(&w.vehicles[i]));
                for (f, c) in fixtures.iter_mut().zip(&mut w.vehicles) {
                    f.stage(c, step + 1)
                        .unwrap_or_else(|e| panic!("{step} {e}"));
                }
                w.step();
                step += 1;
                for (f, c) in fixtures.iter_mut().zip(&w.vehicles) {
                    f.observe(c).unwrap();
                }
                assert!(w.ledger.as_ref().unwrap().mechanical().is_finite());
                peak = peak.max(w.mesh_crossings());
                if kick.is_none()
                    && impulse(&w.vehicles[0]) - before[0] < -5.
                    && impulse(&w.vehicles[1]) - before[1] > 5.
                {
                    kick = Some(step);
                }
                if let Some(z) = kick {
                    let age = step - z;
                    if matches!(age, 0 | 40 | 84 | 128 | 188 | 268 | 290 | 340 | 600) {
                        let samples: Vec<_> = w
                            .vehicles
                            .iter()
                            .map(|c| {
                                let point = |name: &str| c.nodes[names[name] as usize].pos;
                                let delta = point("bpf3r") - point("headlamp_r_0");
                                let open = point("bpfs4r") - point("headlamp_r_2");
                                json!({"tipMm":delta.length()*1000.,"lowerMm":open.length()*1000.})
                            })
                            .collect();
                        rows.push(json!({"ms":age/2,"cars":samples}));
                    }
                    if age == 600 {
                        break 'frames;
                    }
                }
            }
        }
        let start = kick.unwrap();
        assert_eq!(step, start + 600);
        let continuous = w.continuous.as_ref().unwrap();
        assert!(continuous.self_contact);
        let data = &continuous.total;
        let ledger = w.ledger.as_ref().unwrap();
        let pair = ledger.w_contact_normal + ledger.w_contact_friction;
        assert!(pair.is_finite() && ledger.w_self_contact.is_finite());
        let sites: Vec<_> = fixtures.iter().map(|f| f.report(step)).collect();
        println!(
            "{}",
            json!({"tabs":enabled,"rig":tr["rigDigest"],"kick":start,"throughMs":300,"steps":step,
            "ordinaryPairJ":pair,"ordinarySelfJ":ledger.w_self_contact,"velocityOnly":continuous.velocity,
            "contactShiftJ":ledger.w_contact_shift,"contactWorkJ":data.contact_work,"unresolved":data.ccd.unresolved,"peakCrossings":peak,"attachments":sites,"samples":rows})
        );
        assert_eq!(peak, 0);
        assert_eq!(data.ccd.unresolved, 0);
        assert!(data.contact_work.is_finite());
        for f in fixtures {
            for site in f.report(step)["sites"].as_array().unwrap() {
                assert!(site["energyJ"]["accountingError"].as_f64().unwrap().abs() < 1.0e-7);
            }
        }
    }
}
