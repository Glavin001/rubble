//! B4. Native scene import, section capacity and changing pressure exposure.
use serde_json::{json, Value};
use stress_ref::{
    builders::*,
    material::Material,
    math::Vec3,
    scene::{LoadDesc, Scene, Support, TimeFunction},
    snapshot::BondStatus,
    world::{LearnedFrameBins, World},
};

const DT: f64 = 0.000001;
fn pair(s: &mut Scene, name: &str, m: Material, x: f64, thickness: f64) {
    s.materials.insert(name.into(), m);
    let mut chunks: Vec<_> = [0., 0.2]
        .map(|z| {
            chunk(
                Vec3::new(x, 0., z),
                Vec3::new(0.05, thickness / 2., 0.1),
                name,
            )
        })
        .to_vec();
    chunks[0].support = Support::Fixed;
    for (i, c) in chunks.iter_mut().enumerate() {
        c.groups.push(format!("{name}-{i}"));
    }
    let bonds = auto_bonds(&chunks, |_, _| name.into());
    assert_eq!(bonds.len(), 1);
    s.bodies.push(body(name, chunks, bonds));
}

// Compare the live solver inventory against the authored specification
// reconstructed independently in the Python grader.
fn inventory(w: &World) -> Vec<Value> {
    let mut rows = vec![];
    for st in &w.solver.structures {
        for (id, c) in st.chunks.iter().enumerate() {
            let key = &c.groups[0];
            let anchors: Vec<_> = (c.support == Support::Fixed)
                .then_some(key)
                .into_iter()
                .collect();
            let links: Vec<_> = st
                .bonds
                .iter()
                .filter(|b| b.geometry.a == id || b.geometry.b == id)
                .map(|b| {
                    format!(
                        "{}+{}",
                        st.chunks[b.geometry.a].groups[0], st.chunks[b.geometry.b].groups[0]
                    )
                })
                .collect();
            let faces: Vec<_> = c
                .faces
                .iter()
                .map(|face| {
                    let n = face.normal;
                    // Integer micrometres from centre and square millimetres.
                    let d = (face.offset.dot(n) * 1e6).round() as i64;
                    let area = (face.area * 1e6).round() as i64;
                    format!("{},{},{}/{d}/{area}", n.x as i8, n.y as i8, n.z as i8)
                })
                .collect();
            rows.push(json!([
                key,
                (c.mass * 1e6).round() as u64,
                anchors,
                links,
                faces
            ]));
        }
    }
    rows
}

fn test_scene(s: Scene, nsteps: usize) -> Value {
    let text = s.to_json_pretty();
    let mut w = World::new(&Scene::from_json(&text).unwrap());
    let rows = inventory(&w);
    let steps = (s.sim.frame_dt / w.substep_dt()).round() as usize;
    let mut frames = vec![];
    let dt = s.sim.frame_dt;
    let mut failures = vec![None; s.bodies.len()];
    let mut peak = vec![0f64; failures.len()];
    let mut impulse = vec![0.; failures.len()];
    println!("{} dt {}", s.name, w.substep_dt());
    let tensile = s.loads.len() == 3;
    let mut arrival = vec![None; s.bodies.len()];
    for n in 0..=nsteps {
        let mut force = vec![0.; failures.len()];
        if n > 0 {
            assert!((w.substep_dt() * steps as f64 - dt).abs() < 1e-14);
            // Disconnect the grips as the corresponding coupon separates.
            // No force continues to accelerate a detached half.
            if tensile {
                w.scene.loads.retain(|l| match l {
                    LoadDesc::PointForce { body, .. } => {
                        failures[s.bodies.iter().position(|b| &b.name == body).unwrap()].is_none()
                    }
                    _ => unreachable!(),
                });
            }
            w.learned_bins = Some(LearnedFrameBins::new(&w.solver, 1, w.solver.time, dt));
            w.step_frame();
            let loads = w.learned_bins.take().unwrap();
            for (i, f) in force.iter_mut().enumerate() {
                let j = loads.impulse_force[0][i][1];
                *f = if failures.len() == 3 {
                    j.z / dt
                } else {
                    j.y / dt
                };
                impulse[i] += *f * dt;
                if f.abs() > 1e-9 {
                    arrival[i].get_or_insert(n);
                }
            }
        }
        let snap = w.snapshot();
        let mut changed = false;
        for b in &snap.bonds {
            peak[b.body] = peak[b.body].max(b.axial_stress);
            if b.status == BondStatus::Broken && failures[b.body].is_none() {
                failures[b.body] = Some(n);
                changed = true;
            }
        }
        if changed || n % 10 == 0 {
            let active: Vec<_> = snap
                .chunks
                .iter()
                .filter(|c| c.chunk == 1)
                .map(|c| json!([c.center, c.velocity, c.anchored]))
                .collect();
            let stress: Vec<_> = snap.bonds.iter().map(|b| b.axial_stress).collect();
            frames.push(
                json!({"step":n,"force":force,"active":active,"stress":stress,"impulse":impulse}),
            );
        }
    }
    println!(
        "{} fail {failures:?}, peak {peak:?}, impulse {impulse:?} ",
        s.name
    );
    if tensile {
        let thin = s.bodies[0].chunks[0].half_extents[1] < 0.002;
        assert_eq!(failures[0].is_some(), thin);
        if thin {
            assert!(failures[0].unwrap() < failures[1].unwrap());
        }
        assert!(failures[1].is_some() && failures[2].is_none());
    } else {
        let LoadDesc::Blast { position, .. } = s.loads[0] else {
            unreachable!()
        };
        assert!(arrival.iter().all(Option::is_some));
        for (i, t) in failures.iter().enumerate() {
            assert_eq!(t.is_some(), position[0] == s.bodies[i].chunks[0].center[0]);
            if let Some(step) = t {
                assert!(arrival[i].unwrap() < *step);
            }
        }
    }
    json!({"name":s.name,"frames":frames,"steps":steps,"inventory":rows,"peak":peak,"arrival":arrival,"loads":s.loads})
}
fn tension(t: f64) -> Value {
    let mut s = new_scene("tension", "common axial force ramp");
    s.gravity = [0.; 3];
    s.sim.frame_dt = DT;
    pair(&mut s, "glass", Material::glass(), -0.2, t);
    pair(&mut s, "brick", Material::brick(), 0., 0.16);
    pair(&mut s, "steel", Material::steel(), 0.2, 0.004);
    for name in ["glass", "brick", "steel"] {
        s.loads.push(LoadDesc::PointForce {
            body: name.into(),
            chunk: 1,
            point: None,
            direction: [0., 0., 1.],
            magnitude: TimeFunction::Ramp {
                t0: 0.,
                t1: 0.002,
                value: 24000.,
            },
        });
    }
    test_scene(s, 2000)
}
fn pulse(x: f64, y: f64) -> Value {
    let mut s = new_scene("pulse", "two identical mounted masonry panels");
    s.sim.frame_dt = 0.00001;
    pair(&mut s, "left", Material::brick(), -2., 0.16);
    pair(&mut s, "right", Material::brick(), 2., 0.16);
    s.loads.push(LoadDesc::Blast {
        position: [x, y, 0.2],
        tnt_mass: 1.,
        time: 0.,
    });
    test_scene(s, 3000)
}
#[test]
fn facade_capacity_and_locality() {
    let runs = [
        tension(0.002),
        tension(0.008),
        pulse(-2., -1.),
        pulse(2., -1.),
        pulse(0., -8.),
    ];
    if let Some(dir) = std::env::var_os("RUBBLE_LAB_OUT") {
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(
            std::path::Path::new(&dir).join("facade.json"),
            serde_json::to_vec(&runs).unwrap(),
        )
        .unwrap();
    }
}
