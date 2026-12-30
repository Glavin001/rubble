//! B7. One cut and three real landings. Each bay is wider than the one
//! above so a falling panel can load the receiving panel between its piers.
use serde_json::{json, Value};
use stress_ref::{
    builders::*,
    material::Material,
    math::Vec3,
    scene::{ChunkSelector, EventDesc, Support},
    snapshot::BondStatus,
    world::{LearnedFrameBins, World},
};

const FRAME: usize = 1500;
const DT: f64 = 1. / (60. * FRAME as f64);

fn trial(name: &str, storey: usize, cut: &[usize]) -> Value {
    let mut scene = new_scene("storeys", "Suspended floors");
    scene.sim.frame_dt = DT;
    scene.sim.contact_restitution = 1.;
    scene.sim.contact_friction = Some(0.);
    let mut m = Material::analytic_test();
    m.tensile_strength = 1e8;
    m.compressive_strength = 1e8;
    m.cohesion = 2e5;
    m.friction = 0.;
    m.fracture_energy.shear = 1e-3;
    scene.materials.insert("bay".into(), m);
    let mut base = chunk(Vec3::splat(0.), Vec3::new(0.4, 0.15, 0.08), "bay");
    base.support = Support::Fixed;
    scene.bodies.push(body("base", vec![base], vec![]));
    for i in 1..=3 {
        let w = 0.2 - 0.04 * i as f64;
        let mut bay = vec![];
        for sign in [-1., 0., 1.] {
            let mut c = chunk(
                Vec3::new((w + 0.08) * sign, 0., 0.24 * i as f64),
                Vec3::new(if sign == 0. { w } else { 0.08 }, 0.15, 0.08),
                "bay",
            );
            if sign != 0. {
                c.support = Support::Fixed;
            }
            bay.push(c);
        }
        // A non-load-bearing end block on the right pier.
        let mut c = chunk(
            Vec3::new(w + 0.20, 0., 0.24 * i as f64),
            Vec3::new(0.04, 0.15, 0.08),
            "bay",
        );
        c.support = Support::Fixed;
        bay.push(c);
        let bonds = auto_bonds(&bay, |_, _| "bay".into());
        assert_eq!(bonds.len(), 3);
        let id = format!("floor{i}");
        if i == storey {
            for &k in cut {
                bay[k].groups.push("cut".into());
            }
            scene.events.push(EventDesc::RemoveChunks {
                time: 1. / 60.,
                duration: 0.,
                body: id.clone(),
                chunks: ChunkSelector::Group("cut".into()),
            });
        }
        scene.bodies.push(body(&id, bay, bonds));
    }
    let mut w = World::new(&scene);
    let mut frames = vec![];
    let mut impulse = [0.; 3];
    let mut prior = [true; 3];
    let mut loss = [0; 3];
    let mut hits = [0; 3];
    let mut moving = [0; 3];
    let mut incoming = [0.; 3];
    let mut lean: f64 = 0.;
    let mut work = 0.;
    for n in 0..=FRAME * 32 {
        let mut changed = false;
        if n > 0 {
            assert!((w.substep_dt() - DT).abs() < 1e-15);
            let before = std::array::from_fn::<_, 3, _>(|i| w.solver.chunk_velocity(i + 1, 1));
            w.learned_bins = Some(LearnedFrameBins::new(&w.solver, 1, w.solver.time, DT));
            w.step_frame();
            let b = w.learned_bins.take().unwrap();
            // Vertical impulse across each horizontal interface is the sum
            // on all panels above it. Internal contact cancels.
            let mut sum = 0.;
            for i in (0..3).rev() {
                let j = b.impulse_force[0][i + 1][1];
                let (v, r) = w.solver.chunk_velocity(i + 1, 1);
                work += 0.5
                    * (j.dot(v + before[i].0) + b.impulse_torque[0][i + 1][1].dot(r + before[i].1));
                sum += j.z;
                impulse[i] += sum;
                assert!(sum >= -1e-10);
                // The only contact participants are the three panels and the base.
                for k in [0, 2, 3] {
                    assert!(b.impulse_force[0][i + 1][k].z.abs() < 1e-12);
                }
                if hits[i] == 0 && sum > 1e-10 {
                    hits[i] = n;
                    // At first strike the uncut receiver still balances its own
                    // weight. Its measured velocity kick independently gives J.
                    incoming[i] = if i == 0 {
                        -b.impulse_force[0][0][0].z
                    } else {
                        let mass = w.solver.structures[i].chunks[1].mass;
                        mass * (before[i - 1].0.z - w.solver.chunk_velocity(i, 1).0.z)
                    };
                    assert!((sum - incoming[i]).abs() < 1e-8);
                    changed = true;
                }
            }
            assert!((sum + b.impulse_force[0][0][0].z).abs() < 1e-10);
        }
        let s = w.snapshot();
        let floor = |i| {
            s.chunks
                .iter()
                .find(|c| c.body == i && c.chunk == 1)
                .unwrap()
        };
        let mut drop = [0.; 3];
        let mut vel = [0.; 3];
        let mut held = [false; 3];
        let mut tilt = [0.; 3];
        for i in 0..3 {
            let c = floor(i + 1);
            held[i] = c.anchored;
            drop[i] = 0.24 * (i + 1) as f64 - c.center[2];
            vel[i] = c.velocity[2];
            tilt[i] = c.rotation[2][0];
            if held[i] != prior[i] {
                assert!(!held[i]);
                loss[i] = n;
                changed = true;
            }
            // 1 mm distinguishes bulk fall from the elastic shear displacement.
            if moving[i] == 0 && drop[i] > 0.001 {
                assert!(!held[i]);
                moving[i] = n;
                changed = true;
            }
            assert!(drop[i] - if i == 0 { 0. } else { drop[i - 1] } < 0.081);
        }
        prior = held;
        if tilt[2].abs() > lean.abs() {
            lean = tilt[2];
        }
        if changed
            || n % (FRAME / 10) == 0
            || (n > FRAME && n < FRAME + 300)
            || hits.iter().any(|&j| j > 0 && n - j < 60)
        {
            let removed: Vec<_> = (1..=3)
                .flat_map(|i| (0..4).map(move |k| [i, k]))
                .filter(|&[i, k]| !s.chunks.iter().any(|c| c.body == i && c.chunk == k))
                .collect();
            let edges: Vec<_> = s
                .bonds
                .iter()
                .filter(|b| b.status != BondStatus::Broken)
                .map(|b| [b.body, b.a, b.b])
                .collect();
            frames.push(json!({"n":n,"removed":removed,"edges":edges,"held":held,"drop":drop,"vel":vel,"tilt":tilt,"impulse":impulse,"work":work,"incoming":incoming}));
        }
    }
    let falls = if cut == [0, 2] { storey } else { 0 };
    for i in 0..3 {
        if i < falls {
            assert!(loss[i] > 0 && loss[i] < moving[i] && moving[i] < hits[i]);
            if i + 1 < falls {
                assert!(hits[i + 1] < loss[i]);
            }
        } else {
            assert_eq!((hits[i], loss[i], moving[i]), (0, 0, 0));
        }
    }
    if cut == [0] {
        assert!(lean > 0.);
    }
    if cut == [2] {
        assert!(lean < 0.);
    }
    println!("{name}: loss {loss:?}, hits {hits:?}, impulse {impulse:?}, lean {lean}, work {work}");
    json!({"name":name,"frames":frames})
}
#[test]
fn floors_fail_in_sequence() {
    let runs = [
        trial("critical", 3, &[0, 2]),
        trial("partial", 2, &[0, 2]),
        trial("infill", 3, &[3]),
        trial("left", 3, &[0]),
        trial("right", 3, &[2]),
    ];
    if let Some(dir) = std::env::var_os("RUBBLE_LAB_OUT") {
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(
            std::path::Path::new(&dir).join("storeys.json"),
            serde_json::to_vec(&runs).unwrap(),
        )
        .unwrap();
    }
}
