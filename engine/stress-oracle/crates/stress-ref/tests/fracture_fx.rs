//! B6 impact-effect control. Compare two independent CPU worlds on every
//! physical step. Set RUBBLE_LAB_OUT to write portable evidence, both raw
//! timelines and an SVG replay. This does not exercise the GPU renderer.

use serde_json::{json, Value};
use std::collections::BTreeMap;
use stress_ref::{
    fracture_fx::{FractureFx, Particle},
    joint::FailureMode,
    snapshot::{BondStatus, Snapshot},
    solver::SolverEvent,
};

use stress_ref::{
    builders::*,
    math::Vec3,
    scene::Support,
    world::{LearnedFrameBins, World},
};

const DT: f64 = 0.000005;
fn launch(lane: i32, speed: f64) -> World {
    let mut scene = new_scene("fracture fx", "free steel block into concrete pedestals");
    scene.gravity = [0.; 3];
    scene.sim.gravity_prestress = false;
    scene.sim.frame_dt = DT;
    scene.materials.insert("steel".into(), elastic_steel());
    scene
        .materials
        .insert("masonry".into(), oracle_concrete(None));
    let cube = |lane: i32, y: f64, z: f64, mat| {
        chunk(Vec3::new(0.4 * lane as f64, y, z), Vec3::splat(0.1), mat)
    };
    let mut chunks = vec![];
    for i in [-1, 1] {
        let mut foot = cube(i, 0., 0.1, "masonry");
        foot.support = Support::Fixed;
        chunks.extend([foot, cube(i, 0., 0.3, "masonry")]);
    }
    let bonds = auto_bonds(&chunks, |_, _| "masonry".into());
    assert_eq!(bonds.len(), 2);
    scene.bodies.push(body("wall", chunks, bonds));
    // Set the gap to v × 0.5 ms so even the light tap makes contact.
    let mut source = body(
        "steel",
        vec![cube(lane, -0.2 - speed * 0.0005, 0.3, "steel")],
        vec![],
    );
    source.linear_velocity = [0., speed, 0.];
    scene.bodies.push(source);
    World::new(&scene)
}

const STEPS: u64 = 2000;

#[derive(Default)]
struct Trace {
    words: Vec<Vec<u32>>,
    timeline: Vec<Value>,
    seen: usize,
    contacts: BTreeMap<String, u64>,
    chips: Vec<(String, u64)>,
}

fn key(step: u64, body: usize, chunk: usize) -> String {
    format!("{step}/{body}/{chunk}")
}

impl Trace {
    // The portable projection includes positions, velocities, angular
    // velocities, cluster IDs, fracture damage and energy. Below, compare
    // both worlds' full snapshots, event streams and contact impulses too.
    fn record(&mut self, w: &World, s: &Snapshot, particles: &[Particle]) {
        let mut row = vec![];
        for c in &s.chunks {
            let angular = w.solver.chunk_velocity(c.body, c.chunk).1.to_array();
            row.push(c.cluster);
            row.extend(
                c.center
                    .into_iter()
                    .chain(c.velocity)
                    .chain(angular)
                    .map(f64::to_bits),
            );
        }
        for b in &s.bonds {
            row.extend([b.damage.to_bits(), b.dissipated.to_bits()]);
        }
        self.words.push(
            row.into_iter()
                .flat_map(|v| [v as u32, (v >> 32) as u32])
                .collect(),
        );
        let mut touches = vec![];
        if let Some(b) = &w.learned_bins {
            for (i, body) in b.contacted.iter().enumerate() {
                for (j, &hit) in body.iter().enumerate() {
                    if hit {
                        touches.push(json!({"body":i,"chunk":j,"impulse":b.impulse_force[0][i][j].to_array()}));
                        self.contacts.insert(key(w.frame, i, j), w.frame);
                    }
                }
            }
        }
        self.timeline.push(json!({
            "step":w.frame, "time":s.time,
            "contactJ":w.contact.dissipated, "contacts":touches,
            "events":&w.solver.events[self.seen..],
            "clusters":s.chunks.iter().map(|c|c.cluster).collect::<Vec<_>>(),
            "born":particles.iter().filter(|p|p.born==w.frame).collect::<Vec<_>>(),
        }));
        self.seen = w.solver.events.len();
        for p in particles.iter().filter(|p| p.chip && p.born == w.frame) {
            let id = key(p.born, p.structure, p.chunk);
            assert_eq!(self.contacts.get(&id), Some(&w.frame));
            self.chips.push((id, w.frame));
        }
    }
}

fn advance(w: &mut World) {
    w.learned_bins = Some(LearnedFrameBins::new(&w.solver, 1, w.solver.time, DT));
    w.step_frame();
}

fn check_tracers(previous: &[Particle], now: &[Particle]) {
    assert_eq!(now.len(), 2);
    for (i, (p, q)) in previous.iter().zip(now).enumerate() {
        assert_eq!((p.born, p.chip), (q.born, q.chip));
        assert!(q.life_s > 0. && q.life_s < p.life_s);
        let vz = if i == 0 {
            p.velocity[2] - 9.81 * DT
        } else {
            p.velocity[2] * (-1.6 * DT).exp() + 0.25 * DT
        };
        assert!((q.velocity[2] - vz).abs() < 1e-12);
        for j in 0..3 {
            assert!((q.position[j] - p.position[j] - q.velocity[j] * DT).abs() < 1e-12);
        }
    }
}

// At 0.50 ms the free striker reaches the face. Only the high speed
// cases have enough energy for a shear break. A strike through the gap
// and an actual light contact must both stay silent.
fn impact(lane: i32, speed: f64, should_break: bool) -> (Value, Trace, Trace) {
    let mut a = launch(lane, speed);
    let mut b = launch(lane, speed);
    let mut fx = FractureFx::new(&a);
    let mut muted = FractureFx::new(&b);
    let mut on = Trace::default();
    let mut off = Trace::default();
    let mut frames = vec![];
    let mut first_contact = None;
    let mut broken = None;
    let mut previous = Vec::new();
    let mut joint_j = 0.;
    let target = if lane == 1 { 1 } else { 0 };
    let top = 2 * target + 1;
    let k0 = a.solver.kinetic_energy();
    for t in 0..=STEPS {
        let prior = a.solver.events.len();
        if t > 0 {
            advance(&mut a);
            advance(&mut b);
        }
        let p = if t == 0 {
            &[][..]
        } else {
            fx.observe(&a, true).unwrap()
        };
        let q = if t == 0 {
            &[][..]
        } else {
            muted.observe(&b, false).unwrap()
        };
        assert!(q.is_empty());
        let s = a.snapshot();
        let u = b.snapshot();
        on.record(&a, &s, p);
        off.record(&b, &u, q);
        let state = |w: &World, v: &Snapshot| {
            serde_json::to_vec(&(v, &w.solver.events, w.contact, w.solver.energy)).unwrap()
        };
        assert!(
            state(&a, &s) == state(&b, &u),
            "physics changed at step {t}"
        );
        if t > 0 {
            let x = a.learned_bins.as_ref().unwrap();
            let y = b.learned_bins.as_ref().unwrap();
            assert_eq!(x.impulse_force, y.impulse_force);
            assert_eq!(x.impulse_torque, y.impulse_torque);
            if x.contacted[1][0] && first_contact.is_none() {
                assert_ne!(lane, 0);
                assert!(x.contacted[0][top] && x.impulse_force[0][0][top].y > 0.);
                assert!(x.impulse_force[0][1][0].y < 0.);
                first_contact = Some(t);
            }
        }
        for e in &a.solver.events[prior..] {
            if let &SolverEvent::Broken {
                structure,
                bond,
                position,
                dissipated,
                time,
                mode,
                ..
            } = e
            {
                assert!(should_break && broken.is_none());
                assert!(matches!(mode, Some(FailureMode::Shear)));
                assert!(first_contact.is_some_and(|i| i < t));
                assert_eq!(time, a.solver.time);
                assert_eq!((structure, bond), (0, target));
                assert!(dissipated > 0. && dissipated < k0);
                assert_eq!(position, [lane as f64 * 0.4, 0., 0.2]);
                assert_eq!(p.len(), 2);
                for (i, particle) in p.iter().enumerate() {
                    assert_eq!(particle.chip, i == 0);
                    assert_eq!(particle.position, position);
                    assert_eq!(
                        (
                            particle.structure,
                            particle.bond,
                            particle.chunk,
                            particle.born
                        ),
                        (0, target, top, t)
                    );
                }
                broken = Some(t);
                joint_j = dissipated;
            }
        }
        assert!(matches!(s.bonds[1 - target].status, BondStatus::Intact));
        if broken.is_none() {
            assert!(p.is_empty());
        } else {
            assert!(matches!(s.bonds[target].status, BondStatus::Broken));
            assert_ne!(s.chunks[top].cluster, s.chunks[top - 1].cluster);
            assert!(!s.chunks[top].anchored && s.chunks[top - 1].anchored);
            check_tracers(&previous, p);
        }
        previous.clear();
        previous.extend_from_slice(p);
        if t % 10 == 0 || first_contact == Some(t) || broken == Some(t) {
            let cubes = s
                .chunks
                .iter()
                .map(|c| json!([c.center, c.rotation, c.cluster]))
                .collect::<Vec<_>>();
            frames.push(
                json!({"step":t,"cubes":cubes,"particles":p,"contactJ":a.contact.dissipated}),
            );
        }
    }
    println!("lane {lane} speed {speed} contact {first_contact:?} break {broken:?} contact J {} joint J {joint_j}",a.contact.dissipated);
    assert_eq!(first_contact.is_some(), lane != 0);
    if let Some(t) = first_contact {
        assert!(t.abs_diff(100) <= 2);
    }
    assert_eq!(broken.is_some(), should_break);
    assert_eq!(on.chips.len(), usize::from(should_break));
    assert_eq!(on.contacts, off.contacts);
    assert!(lane != 0 || on.contacts.is_empty());
    assert!(on.words == off.words);
    if should_break {
        assert!(a.snapshot().chunks[top].center[1] > 0.);
    }
    let replay = json!({"lane":lane,"speed":speed,"contact":first_contact,"broken":broken,"frames":frames,"dt":DT,"jointJ":joint_j,"kineticJ":k0});
    (replay, on, off)
}

#[test]
fn contact_chips() {
    let cases = [
        (-1, 12., true),
        (1, 12., true),
        (-1, 0.1, false),
        (0, 12., false),
    ];
    let mut runs = Vec::new();
    let mut raw = Vec::new();
    let dir = std::env::var_os("RUBBLE_LAB_OUT").map(std::path::PathBuf::from);
    for (lane, speed, should_break) in cases {
        let (replay, on, off) = impact(lane, speed, should_break);
        if let Some(dir) = &dir {
            if runs.is_empty() {
                std::fs::create_dir_all(dir).unwrap();
                let observations = json!({
                    "primary":{"on":on.words,"off":off.words,"chips":on.chips,"contacts":on.contacts},
                    "companion":{"off_contacts":off.contacts,"off_chips":off.chips}
                });
                std::fs::write(dir.join("observations.json"), observations.to_string()).unwrap();
            }
            runs.push(replay);
            let mut record = json!({"lane":lane,"speed":speed,"dt":DT});
            record["on"] = Value::Array(on.timeline);
            record["off"] = Value::Array(off.timeline);
            raw.push(record);
        }
    }
    if let Some(dir) = dir {
        std::fs::write(dir.join("raw.json"), serde_json::to_vec(&raw).unwrap()).unwrap();
        let runs = Value::Array(runs);
        std::fs::write(
            dir.join("index.html"),
            include_str!("fracture_fx.html").replace("__DATA__", &runs.to_string()),
        )
        .unwrap();
    }
}

#[test]
fn reject_missing_stale_or_skipped_contact_frames() {
    let mut w = launch(-1, 12.);
    let mut fx = FractureFx::new(&w);
    assert!(fx.observe(&w, true).is_err());
    advance(&mut w);
    fx.observe(&w, true).unwrap();
    assert!(fx.observe(&w, true).is_err());
    w.step_frame();
    assert!(fx.observe(&w, true).is_err());
    advance(&mut w);
    assert!(fx.observe(&w, true).is_err());
}

#[test]
fn enabling_after_break_does_not_replay_a_hit() {
    let mut w = launch(1, 12.);
    let mut fx = FractureFx::new(&w);
    let mut released = false;
    for _ in 0..STEPS {
        advance(&mut w);
        assert!(fx.observe(&w, released).unwrap().is_empty());
        released |= w
            .solver
            .events
            .iter()
            .any(|e| matches!(e, SolverEvent::Broken { .. }));
    }
    assert!(released);
}
