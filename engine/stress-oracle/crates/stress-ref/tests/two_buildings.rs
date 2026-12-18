//! B8, frame-scale transfer. An ejected wall must clear a path across
//! the receiving landing. Only A is loaded, no impactors or timed cuts.
use serde_json::{json, Value};
use stress_ref::{
    builders::*,
    material::Material,
    math::Vec3,
    scene::{LoadDesc, Support, TimeFunction},
    snapshot::BondStatus,
    solver::Activity,
    world::{LearnedFrameBins, World},
};
const DT: f64 = 2e-5;
const LAST: usize = 20000;
const M: f64 = 0.5 * 1.0 * 1.4 * 2000.;
fn trial(level: usize, offset: f64, speed: f64) -> Value {
    let mut s = new_scene(
        "two-buildings",
        "Gravity, floor landings and two separate frames",
    );
    s.sim.frame_dt = DT;
    s.sim.contact_restitution = 1.;
    s.sim.contact_friction = Some(0.);
    // Same illustrative shear joint as spread.rs, with full-height
    // geometry. A 1.4 tonne and B 3.072 tonne wall rest on paired
    // side bonds. Only the bottom landing of each structure is fixed.
    let mut mat = Material::analytic_test();
    mat.tensile_strength = 1e8;
    mat.compressive_strength = 1e8;
    mat.cohesion = 1e8;
    mat.friction = 0.;
    mat.fracture_energy.shear = 1e-3;
    s.materials.insert("pier".into(), mat.clone());
    mat.cohesion = 2e5;
    s.materials.insert("panel".into(), mat);
    for (name, x, y, half) in [
        ("A", 0., 0., Vec3::new(0.25, 0.5, 0.7)),
        ("B", 4.5, offset, Vec3::new(0.2, 0.8, 1.2)),
    ] {
        let mut chunks = vec![];
        for n in 0..5 {
            let z = n as f64 * 3.;
            let mut floor = chunk(
                Vec3::new(x, y, z + 0.12),
                Vec3::new(1.1, half.y + 0.3, 0.12),
                "pier",
            );
            if n == 0 {
                floor.support = Support::Fixed;
            }
            chunks.push(floor);
            for side in [-1., 1.] {
                chunks.push(chunk(
                    Vec3::new(x, y + side * (half.y + 0.15), z + 1.62),
                    Vec3::new(half.x, 0.15, 1.38),
                    "pier",
                ));
            }
            chunks.push(chunk(Vec3::new(x, y, z + 1.62), half, "panel"));
        }
        let bonds = auto_bonds(&chunks, |a, b| {
            if a.material == "panel" || b.material == "panel" {
                "panel".into()
            } else {
                "pier".into()
            }
        });
        assert_eq!(bonds.len(), 28);
        s.bodies.push(body(name, chunks, bonds));
    }
    let id = 4 * level - 1;
    s.loads.push(LoadDesc::PointForce {
        body: "A".into(),
        chunk: id,
        direction: [1., 0., 0.],
        point: None,
        magnitude: TimeFunction::HalfSine {
            start: 0.002,
            duration: 0.008,
            peak: M * speed * std::f64::consts::FRAC_PI_2 / 0.008,
        },
    });
    let mut w = World::new(&s);
    assert!(matches!(
        s.sim.solve_mode,
        stress_ref::scene::SolveMode::Explicit
    ));
    let mut frames = vec![];
    let mut active = vec![];
    let mut loss = [None; 2];
    let mut strike = None;
    let mut hit = None;
    let mut work = 0.;
    let mut impulse = 0.;
    let mut external = 0.;
    for n in 0..=LAST {
        let mut event = false;
        if n > 0 {
            assert_eq!(w.substep_dt(), DT);
            // Count the actual clusters about to advance. A split at the end
            // of this kick introduces its children on the NEXT step.
            let mut moving = [vec![], vec![]];
            for c in &w.solver.clusters {
                if !c.anchored && c.activity == Activity::Active && !c.driven {
                    moving[c.structure].push(c.id);
                }
            }
            let v0 = std::array::from_fn::<_, 40, _>(|j| w.solver.chunk_velocity(j / 20, j % 20));
            let LoadDesc::PointForce { magnitude, .. } = &s.loads[0] else {
                unreachable!()
            };
            let applied = magnitude.eval(w.solver.time) * DT;
            external += applied;
            w.learned_bins = Some(LearnedFrameBins::new(&w.solver, 1, w.solver.time, DT));
            w.step_frame();
            assert_eq!(w.solver.substeps, n as u64);
            let b = w.learned_bins.take().unwrap();
            if strike.is_none() && b.impulse_force[0][0][id].x > 1e-8 {
                strike = Some(n);
                event = true;
            }
            let mut net = [Vec3::ZERO; 2];
            let mut touched = vec![];
            for i in 0..2 {
                for j in 0..20 {
                    let mut dp = b.impulse_force[0][i][j];
                    if i == 0 && j == id {
                        dp.x -= applied;
                    }
                    net[i] += dp;
                    if !b.contacted[i][j] {
                        continue;
                    }
                    let (v, r) = w.solver.chunk_velocity(i, j);
                    let (v0, r0) = v0[20 * i + j];
                    // Trapezoidal contact work, including spin. The solver's
                    // force-law dissipation field uses a different quadrature.
                    work += 0.5 * (dp.dot(v + v0) + b.impulse_torque[0][i][j].dot(r + r0));
                    touched.push([i, j]);
                }
            }
            assert!((net[0] + net[1]).norm() < 1e-7);
            if hit.is_none() && net[1].x.abs() > 1e-8 {
                assert_eq!(touched, [[0, id], [1, id]]);
                hit = Some(
                    json!({"n":n,"touch":touched,"vx":[v0[id].0.x,v0[id+20].0.x],"j":[net[0].x,net[1].x]}),
                );
                event = true;
            }
            impulse += net[1].x;
            active.push((n, moving, touched.len()));
        }
        for i in 0..2 {
            let c = &w.solver.clusters[w.solver.chunks[i][id].cluster];
            if !c.anchored && loss[i].is_none() {
                loss[i] = Some(n);
                event = true;
            }
        }
        if n % 200 == 0 || event {
            let snap = w.snapshot();
            let boxes: Vec<_> = snap
                .chunks
                .iter()
                .map(|c| {
                    assert!(c.anchored || c.chunk == id);
                    json!({
                        "id":[c.body,c.chunk],"center":c.center,"half":c.half_extents,
                        "anchored":c.anchored,"rotation":c.rotation,"cluster":c.cluster
                    })
                })
                .collect();
            let broken: Vec<_> = snap
                .bonds
                .iter()
                .filter(|b| b.status == BondStatus::Broken)
                .map(|b| [b.body, b.a, b.b])
                .collect();
            let v = [0, 1].map(|i| w.solver.chunk_velocity(i, id).0.to_array());
            frames.push(json!({
                "n":n, "external":external, "impulse":impulse, "work":work,
                "solver_contact_dissipation":w.contact.dissipated,
                "boxes":boxes, "broken":broken, "v":v
            }));
        }
    }
    println!("level={level}, offset={offset}, speed={speed}, strike={strike:?}, release={loss:?}, hit={hit:?}, contact work={work} J");
    let near = offset == 0. && speed > 1.;
    assert_eq!(loss[0].is_some(), speed > 1.);
    assert_eq!(loss[1].is_some(), near);
    assert_eq!(hit.is_some(), near);
    json!({"level":level,"offset":offset,"speed":speed,"strike":strike,"hit":hit,"frames":frames,"active":active,"dt":DT})
}
#[test]
fn street_transfer() {
    let runs = [
        trial(3, 0., 28.),
        trial(3, 5., 28.),
        trial(4, 0., 28.),
        trial(4, 5., 28.),
        trial(3, 0., 0.1),
    ];
    if let Some(path) = std::env::var_os("RUBBLE_LAB_OUT") {
        std::fs::create_dir_all(&path).unwrap();
        std::fs::write(
            std::path::Path::new(&path).join("two_buildings.json"),
            serde_json::to_vec(&runs).unwrap(),
        )
        .unwrap();
    }
}
