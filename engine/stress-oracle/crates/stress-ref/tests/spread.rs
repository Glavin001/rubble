//! B8 cross-building transfer component. A pulse acts only on A. No cuts,
//! kinematic impactors or initial fragment velocities.
use serde_json::{json, Value};
use stress_ref::{
    builders::*,
    material::Material,
    math::Vec3,
    scene::{LoadDesc, Support, TimeFunction},
    snapshot::BondStatus,
    world::{LearnedFrameBins, World},
};
const DT: f64 = 1e-5;
const LAST: usize = 10000;
const MASS: f64 = 0.2 * 0.3 * 0.12 * 2000.;

fn trial(level: usize, offset: f64, speed: f64) -> Value {
    let mut s = new_scene("spread", "Two five-level frames");
    s.sim.frame_dt = DT;
    s.sim.contact_restitution = 1.;
    s.sim.contact_friction = Some(0.);
    let mut m = Material::analytic_test();
    m.tensile_strength = 1e8;
    m.compressive_strength = 1e8;
    m.cohesion = 1e8;
    m.friction = 0.;
    m.fracture_energy.shear = 1e-3;
    s.materials.insert("pier".into(), m.clone());
    m.cohesion = 2e5;
    s.materials.insert("slab".into(), m);
    for (name, x, y) in [("A", 0., 0.), ("B", 0.6, offset)] {
        let mut chunks = vec![];
        // Keep 50 mm lateral clearance at each B post for the narrower flying slab.
        let half = if name == "A" { 0.15 } else { 0.20 };
        for n in 1..=5 {
            let z = 0.32 * n as f64;
            chunks.push(chunk(
                Vec3::new(x, y, z),
                Vec3::new(0.1, half, 0.06),
                "slab",
            ));
            for side in [-1., 1.] {
                let p = Vec3::new(x, y + side * (half + 0.06), z);
                let mut col = chunk(
                    p - Vec3::new(0., 0., 0.16),
                    Vec3::new(0.1, 0.06, 0.1),
                    "pier",
                );
                if n == 1 {
                    col.support = Support::Fixed;
                }
                chunks.push(col);
                chunks.push(chunk(p, Vec3::new(0.1, 0.06, 0.06), "pier"));
            }
        }
        let bonds = auto_bonds(&chunks, |a, b| {
            if a.material == "slab" || b.material == "slab" {
                "slab".into()
            } else {
                "pier".into()
            }
        });
        assert_eq!(bonds.len(), 28);
        s.bodies.push(body(name, chunks, bonds));
    }
    let id = 5 * (level - 1);
    // A half-sine with impulse equal to the momentum of a free slab at the specified speed.
    s.loads.push(LoadDesc::PointForce {
        body: "A".into(),
        chunk: id,
        direction: [1., 0., 0.],
        point: None,
        magnitude: TimeFunction::HalfSine {
            start: 0.001,
            duration: 0.002,
            peak: MASS * speed * std::f64::consts::FRAC_PI_2 / 0.002,
        },
    });
    let mut w = World::new(&s);
    let mut strike = None;
    let mut external = 0.;
    let mut frames = vec![];
    let mut loss = [None; 2];
    let mut hit = None;
    let mut work = 0.;
    let mut impulse = 0.;
    for n in 0..=LAST {
        let mut event = false;
        if n > 0 {
            assert!((w.substep_dt() - DT).abs() < 1e-15);
            let before =
                std::array::from_fn::<_, 50, _>(|u| w.solver.chunk_velocity(u / 25, u % 25));
            let t = w.solver.time;
            let LoadDesc::PointForce { magnitude, .. } = &s.loads[0] else {
                unreachable!()
            };
            let applied = magnitude.eval(t) * DT;
            external += applied;
            // A first-step force is observable without choosing the actuator time
            // as the reported strike. The loading bins include the external force.
            w.learned_bins = Some(LearnedFrameBins::new(&w.solver, 1, w.solver.time, DT));
            w.step_frame();
            let b = w.learned_bins.take().unwrap();
            if strike.is_none() && b.impulse_force[0][0][id].x > 1e-9 {
                strike = Some(n);
                event = true;
            }
            let mut touched = vec![];
            let mut net = [Vec3::ZERO; 2];
            for i in 0..2 {
                for (k, &contact) in b.contacted[i].iter().enumerate() {
                    let mut j = b.impulse_force[0][i][k];
                    if i == 0 && k == id {
                        j.x -= applied;
                    }
                    net[i] += j;
                    if !contact {
                        continue;
                    }
                    touched.push([i, k]);
                    let (v, r) = w.solver.chunk_velocity(i, k);
                    work += 0.5
                        * (j.dot(before[25 * i + k].0 + v)
                            + b.impulse_torque[0][i][k].dot(r + before[25 * i + k].1));
                }
            }
            assert!((net[0] + net[1]).norm() < 1e-8);
            if net[1].x.abs() > 1e-9 && hit.is_none() {
                assert_eq!(touched, [[0, id], [1, id]]);
                assert!(n > 300 && loss[0].is_some());
                let mut velocity = vec![];
                for i in 0..2 {
                    let m = w.solver.structures[i].chunks[id].mass;
                    let start = before[25 * i + id].0;
                    let kick = m * (w.solver.chunk_velocity(i, id).0.x - start.x);
                    assert!((kick - net[i].x).abs() < 1e-8);
                    velocity.push(start.x);
                }
                hit = Some(json!({"step":n,"touch":touched,"v0":velocity,"j":[net[0].x,net[1].x]}));
                event = true;
            }
            impulse += net[1].x;
        }
        let snap = w.snapshot();
        let panel = |i| {
            snap.chunks
                .iter()
                .find(|c| c.body == i && c.chunk == id)
                .unwrap()
        };
        for i in 0..2 {
            if !panel(i).anchored && loss[i].is_none() {
                loss[i] = Some(n);
                event = true;
            }
        }
        for c in &snap.chunks {
            if c.chunk != id {
                assert!(c.anchored);
            }
        }
        for b in &snap.bonds {
            if b.status == BondStatus::Broken {
                assert!(b.a == id || b.b == id);
            }
        }
        if n % 100 == 0 || event {
            let broken: Vec<_> = snap
                .bonds
                .iter()
                .filter(|b| b.status == BondStatus::Broken)
                .map(|b| [b.body, b.a, b.b])
                .collect();
            let boxes:Vec<_>=snap.chunks.iter().filter(|c|n==0||n==LAST||c.chunk==id).map(|c|json!({"id":[c.body,c.chunk],"center":c.center,"half":c.half_extents,"rotation":c.rotation,"anchored":c.anchored})).collect();
            let v = [0, 1].map(|i| panel(i).velocity);
            frames.push(json!({"n":n,"external":external,"v":v,"impulse":impulse,"work":work,"broken":broken,"boxes":boxes}));
        }
    }
    assert!(strike.is_some());
    let through = speed > 1. && offset == 0.;
    assert_eq!(loss[0].is_some(), speed > 1.);
    assert_eq!(hit.is_some(), through);
    assert_eq!(loss[1].is_some(), through);
    if let Some(event) = &hit {
        let t = event["step"].as_u64().unwrap() as usize;
        assert!(loss[0].unwrap() < t && t < loss[1].unwrap());
    }
    println!("level={level} offset={offset} loss {loss:?} hit {hit:?} J {impulse}, work {work} J");
    json!({"level":level,"offset":offset,"speed":speed,"strike":strike,"hit":hit,"frames":frames})
}
#[test]
fn falling_panel_crosses_gap() {
    let runs = [
        trial(3, 0., 12.),
        trial(3, 0.8, 12.),
        trial(4, 0., 12.),
        trial(4, 0.8, 12.),
        trial(3, 0., 0.1),
    ];
    if let Some(dir) = std::env::var_os("RUBBLE_LAB_OUT") {
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(
            std::path::Path::new(&dir).join("spread.json"),
            serde_json::to_vec(&runs).unwrap(),
        )
        .unwrap();
    }
}
