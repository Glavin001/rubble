//! X1, first contact window only. An axial rail coupon strikes the centre of
//! a three-block support. The joined cluster is fixed up to fracture. Hand
//! the measured per-shape impulse to the CPU stress API once, then stop before
//! a second soft step would require feeding child geometry back to the rail.
//! This checks the two CPU interfaces. It does not exercise the GPU World
//! adapter, determine the physical contact duration or qualify a whole car.
//! The fixed-cluster approximation makes J=m_nose*v exact for this interface.
//! Only the centre block receives J²/(2*m_block) from the nose KE drop.
//! The resulting contact work deficit is a limitation of serial coupling,
//! not an energy target for a future simultaneous contact solver.
//! The stress response clock starts when the solver receives J.
//! The moving-face variant instead resolves a centred elastic impulse
//! with the free middle mass. It checks the same shear equations and
//! the entire first impulse energy balance. Both are single-hit tests.
//! Set RUBBLE_LAB_OUT to export this same run as an interactive replay.
use engine_softbody::{
    explicit_beams::{
        Beam, ExplicitBeams, ExplicitBeamsSettings, ExplicitKind, ExplicitType, Node, STEP,
    },
    explicit_rigid::{ProxyGeom, ProxySet, ProxyShape, RigidProxy},
};
use glam::{Quat, Vec3};
use stress_ref::{
    api::{ContactImpulse, EngineCoupledSolver, FrameInput, ImpactModel, StressSolverApi},
    builders::{auto_bonds, body, chunk, new_scene},
    joint::FailureMode,
    material::Material,
    math::Vec3 as V,
    scene::{SolveMode, Support},
};

const M: f32 = 2.;

const LENGTH: f32 = 0.25;
const K: f32 = 200_000.;
const YIELD: f32 = 300.;
const DT: f64 = 1e-6;

fn support(cohesion: f64) -> EngineCoupledSolver {
    let mut scene = new_scene("rail", "two shear joints, fixed outer blocks");
    scene.gravity = [0.; 3];
    scene.sim.solve_mode = SolveMode::Explicit;
    let mut mat = Material::analytic_test();
    mat.friction = 0.;
    mat.cohesion = cohesion;
    mat.fracture_energy.shear = 1e-3;
    scene.materials.insert("coupon".into(), mat);
    let chunks: Vec<_> = (-1..=1)
        .map(|i| {
            let mut c = chunk(V::new(0.2 * i as f64, 0., 0.1), V::splat(0.1), "coupon");
            if i != 0 {
                c.support = Support::Fixed;
            }
            c
        })
        .collect();
    let bonds = auto_bonds(&chunks, |_, _| "coupon".into());
    scene.bodies.push(body("support", chunks, bonds));
    let mut engine = EngineCoupledSolver::new(&scene);
    engine.filter.impact_model = ImpactModel::VelocityCondition;
    engine
}

fn rail(x: f32, speed: f32) -> ExplicitBeams {
    let mut rail = ExplicitBeams::empty(ExplicitBeamsSettings {
        fast_inv_sqrt: false,
        drag: false,
        turbulence: false,
        ..Default::default()
    });
    rail.ground = -100.;
    rail.dissipative_contact = true;
    for offset in [0., LENGTH] {
        rail.nodes.push(Node {
            pos: Vec3::new(x, 0., -0.5 * STEP * speed - offset),
            vel: Vec3::Z * speed,
            force: Vec3::ZERO,
            mass: M,
            friction: 0.,
            flags: 0,
        });
    }
    rail.beams.push(Beam::new(
        0,
        1,
        ExplicitKind::Plain,
        ExplicitType::Deformable,
        K,
        0.,
        LENGTH,
        YIELD,
        90_000.,
        0.,
    ));
    rail
}

fn strike(engine: &EngineCoupledSolver, x: f32, speed: f32) -> (Option<ContactImpulse>, f32, f32) {
    let mut rail = rail(x, speed);
    rail.finish();
    assert_eq!(engine.clusters().len(), 1);
    assert!(engine.clusters()[0].anchored);
    let mut set = ProxySet::default();
    set.bodies.push(RigidProxy {
        body: 0,
        pos: Vec3::ZERO,
        rot: Quat::IDENTITY,
        vel: Vec3::ZERO,
        ang_vel: Vec3::ZERO,
        inv_mass: 0.,
        inv_inertia: Vec3::ZERO,
        share: 1.,
        count: 0,
    });
    // Permute collider order, so indexing a shape as a chunk is not a valid mapping.
    for c in [2, 0, 1] {
        let p = engine.solver.chunk_position(0, c);
        set.shapes.push(ProxyShape::new(
            0,
            Vec3::from_array(p.to_array().map(|v| v as f32)),
            Quat::IDENTITY,
            ProxyGeom::Box {
                half: Vec3::splat(0.1),
            },
            set.shapes.len() as u32,
            Some(c as u32),
        ));
    }
    set.begin_window();
    rail.rigid = Some(Box::new(set));
    rail.step();
    assert!(rail
        .rigid
        .as_ref()
        .unwrap()
        .shapes
        .iter()
        .all(|s| s.impulse == Vec3::ZERO));
    let hit = rail.nodes[0];
    rail.step();
    let shapes = &rail.rigid.as_ref().unwrap().shapes;
    let contacts: Vec<_> = shapes.iter().filter(|s| s.impulse != Vec3::ZERO).collect();
    let dp: f32 = rail.nodes.iter().map(|n| n.mass * (n.vel.z - speed)).sum();
    if x != 0. {
        assert!(contacts.is_empty() && dp.abs() < 1e-5 && !rail.beams[0].bent());
        return (None, 0., 0.);
    }
    assert_eq!(contacts.len(), 1);
    let s = contacts[0];
    assert_eq!(s.chunk, Some(1));
    // First step in contact arrests just the nose. The follower is still
    // moving, so its one-step advance minus yield travel is plastic.
    assert!((s.impulse - Vec3::Z * (M * speed)).length() < 2e-5);
    assert!((s.impulse.z + dp).abs() < 2e-5);
    assert_eq!(s.moment, Vec3::ZERO);
    let loss: f32 = rail
        .nodes
        .iter()
        .map(|n| 0.5 * n.mass * (speed * speed - n.vel.z * n.vel.z))
        .sum();
    // Verify signed impulse work against the measured kinetic energy change.
    // No axial beam load before the strike. Do not credit lost KE as rail crush.
    let nose_work = -0.5 * s.impulse.z * (hit.vel.z + rail.nodes[0].vel.z);
    assert!((loss + nose_work).abs() < 1e-4);
    let set = LENGTH - rail.beams[0].rest;
    assert!(
        !rail.beams[0].broken && (set - (STEP * speed - YIELD / K).max(0.)).abs() < 1e-6,
        "set {set}"
    );
    eprintln!(
        "rail axial kinetic energy drop {loss} J, {} N s, rail set {} mm",
        s.impulse.z,
        1000. * set
    );
    (
        Some(ContactImpulse {
            structure: 0,
            chunk: s.chunk.unwrap() as usize,
            point: V::from_array(hit.pos.to_array().map(f64::from)),
            impulse: V::from_array(s.impulse.to_array().map(f64::from)),
            other_mass: hit.mass.into(),
            approach_speed: hit.vel.z.into(),
            other_modulus: 2e11,
            other_radius: 0.05,
            crush: None,
            other: Some(1),
        }),
        set,
        loss,
    )
}

#[test]
fn rail_impulse_shears_only_the_weak_support() {
    benchmark(false);
}

#[path = "rail_support/moving.rs"]
mod moving;

#[test]
fn moving_face_exchanges_energy_before_shear() {
    benchmark(true);
}

fn benchmark(mobile: bool) {
    // 200 mm cube, rho=2000, E=1 GPa, nu=0.25. The two opposing
    // moments cancel, leaving a single translation with k = 2 G A/L.
    let m = 16.;
    let omega = f64::sqrt(2. * 400e6 * 0.04 / 0.2 / m);
    let mut runs = vec![];
    for (label, cohesion, offset, speed) in [
        ("Weak", 0.3e6, 0., 8.),
        ("Strong", 1.5e6, 0., 8.),
        ("Slow", 0.3e6, 0., 2.),
        ("Miss", 0.3e6, 0.4, 8.),
    ] {
        let j = if mobile {
            2. * f64::from(speed) / (1. / f64::from(M) + 1. / m)
        } else {
            f64::from(M * speed)
        };
        let peak = j * omega / (2. * 0.04);
        let mut frames = vec![serde_json::json!([0, 0., 0., 0., 0., false])];
        let mut engine = support(cohesion);
        assert!(engine.solver.stable_dt() > DT);
        let (hit, set, loss) = if mobile {
            moving::strike(&engine, offset, speed)
        } else {
            strike(&engine, offset, speed)
        };
        let impulse = hit.as_ref().map_or(0., |h| h.impulse.z);
        let mut input = FrameInput {
            dt: DT,
            contacts: hit.into_iter().collect(),
            ..Default::default()
        };
        let delivered = if offset == 0. { j } else { 0. };
        assert!((impulse - delivered).abs() < 2e-5);
        let should_split = offset == 0. && cohesion < peak;
        let mut received = 0.;
        let mut reaction = 0.;
        let mut max_shear: f64 = 0.;
        let mut split = false;
        // A 500 μs window contains the first peak (pi / 2 omega).
        // DT resolves it with ~497 samples. O((omega*DT)^2) integration
        // error gives ppm scale at the peak and sub-10 nm travel error.
        for n in 1..=500 {
            let out = engine.step(&input);
            input.contacts.clear();
            // Integrate both anchor reactions independently of the impulse.
            assert!(
                (engine.solver.reaction_world(0, 0).0.z - engine.solver.reaction_world(0, 2).0.z)
                    .abs()
                    < 1e-7
            );
            reaction += DT
                * (engine.solver.reaction_world(0, 0).0.z + engine.solver.reaction_world(0, 2).0.z);
            let momentum = m * engine.solver.chunk_velocity(0, 1).0.z;
            assert!(
                (momentum - reaction - impulse).abs() < 1e-8,
                "{n}: p {momentum} R {reaction} J {delivered}"
            );
            let reports = engine.bond_reports(0);
            assert_eq!(reports.len(), 2);
            let measured = engine.solver.chunk_position(0, 1).z - 0.1;
            assert!((reports[0].shear - reports[1].shear).abs() < 1e-5);
            if n == 1 {
                received = momentum * momentum / (2. * m);
                assert!((received - impulse * impulse / (2. * m)).abs() < 1e-7);
                let deficit = f64::from(loss) - received;
                if mobile {
                    assert!(deficit.abs() < 1e-4, "contact imbalance {deficit} J");
                } else {
                    assert!(deficit >= 0.);
                }
                eprintln!("{label}: support received {received} J. Contact work deficit {deficit} J before beam work.");
            }
            frames.push(serde_json::json!([
                n,
                measured * 1000.,
                reports[0].shear / 1e6,
                reaction,
                momentum,
                !out.fractures.is_empty()
            ]));
            if !out.fractures.is_empty() {
                assert!(should_split);
                assert!(
                    reports
                        .iter()
                        .all(|r| r.broken && r.mode == Some(FailureMode::Shear)),
                    "{reports:?}"
                );
                let free: Vec<_> = out
                    .fractures
                    .iter()
                    .flat_map(|f| &f.children)
                    .filter(|c| !c.anchored)
                    .collect();
                assert_eq!(free.len(), 1);
                assert_eq!(free[0].chunks, [1]);
                assert!((free[0].mass * free[0].velocity[2] - momentum).abs() < 1e-8);
                // tau(t) = J omega sin(omega t) / (2 A). One step
                // samples the crossing, the next reports the brittle split.
                let predicted = (cohesion / peak).asin() / omega;
                assert!(
                    (n as f64 * DT - predicted).abs() < 2. * DT,
                    "split {n} us, expected {predicted} s"
                );
                split = true;
                eprintln!("split {n} us, support reaction {reaction} N s");
                break;
            }
            assert!(reports.iter().all(|r| !r.broken));
            let t = n as f64 * DT;
            let displacement = delivered / (m * omega) * (omega * t).sin();
            assert!(
                (measured - displacement).abs() < 1e-8,
                "{n}: {measured} vs {displacement}"
            );
            for r in reports {
                max_shear = max_shear.max(r.shear);
            }
        }
        assert_eq!(split, should_split);
        if !split {
            eprintln!("support peak {max_shear} Pa, support reaction {reaction} N s");
            assert!((max_shear - delivered * omega / (2. * 0.04)).abs() < 10.);
        }
        runs.push(serde_json::json!({
            "mobile":mobile,"name":label, "strength":cohesion/1e6, "speed":speed, "offset":offset,
            "rail_set":set*1000., "impulse":impulse, "rail_ke_drop":loss, "support_ke":received,
            "elastic_peak":delivered*omega/(2.*0.04)/1e6, "frames":frames
        }));
    }
    if let Some(dir) = std::env::var_os("RUBBLE_LAB_OUT") {
        let dir = std::path::PathBuf::from(dir);
        std::fs::create_dir_all(&dir).unwrap();
        let data = serde_json::to_string(&runs).unwrap();
        std::fs::write(dir.join("rail.json"), &data).unwrap();
        std::fs::write(
            dir.join("index.html"),
            include_str!("rail_support.html").replace("__RAIL__", &data),
        )
        .unwrap();
    }
}

#[path = "rail_support/landing.rs"]
mod landing;
