//! B5. Gravity settles a released block, then a second block strikes it.
//! Motion measured by the explicit solver does not imply backend sleep.
use serde_json::{json, Value};
use stress_ref::{
    builders::*,
    material::Material,
    math::Vec3,
    scene::{ChunkSelector, EventDesc, GroundDesc, LoadDesc, Support, TimeFunction},
    snapshot::BondStatus,
    world::{LearnedFrameBins, World},
};

const DT: f64 = 1. / 60.;
const LAST: usize = 420;
const REST: usize = 60;
const LAUNCH: usize = 372;

fn trial(offset: f64) -> Value {
    let mut s = new_scene("aftermath", "Released block and clear walkway");
    let mut m = Material::analytic_test();
    m.damping_ratio = 0.01;
    m.friction = 0.35;
    s.materials.insert("block".into(), m);
    s.ground = Some(GroundDesc {
        height: 0.,
        friction: 0.35,
        material: "block".into(),
    });
    let mut hanger = [0.6, 1.0].map(|z| chunk(Vec3::new(-0.6, 0., z), Vec3::splat(0.2), "block"));
    hanger[1].support = Support::Fixed;
    hanger[1].groups.push("hanger".into());
    let bonds = auto_bonds(&hanger, |_, _| "block".into());
    assert_eq!(bonds.len(), 1);
    s.bodies.push(body("drop", hanger.to_vec(), bonds));
    s.events.push(EventDesc::RemoveChunks {
        time: DT,
        duration: 0.,
        body: "drop".into(),
        chunks: ChunkSelector::Group("hanger".into()),
    });
    s.bodies.push(body(
        "ram",
        vec![chunk(
            Vec3::new(-1.10, offset, 0.2),
            Vec3::splat(0.2),
            "block",
        )],
        vec![],
    ));
    s.loads.push(LoadDesc::PointForce {
        body: "ram".into(),
        chunk: 0,
        direction: [1., 0., 0.],
        point: None,
        magnitude: TimeFunction::HalfSine {
            start: LAUNCH as f64 * DT,
            duration: 0.01,
            peak: 128. * 1.6 * std::f64::consts::FRAC_PI_2 / 0.01,
        },
    });
    let mut span = [0.35, 0.9, 1.45].map(|x| {
        chunk(
            Vec3::new(x, 0., 0.3),
            Vec3::new(if x == 0.9 { 0.45 } else { 0.1 }, 0.85, 0.1),
            "block",
        )
    });
    span[0].support = Support::Fixed;
    span[2].support = Support::Fixed;
    let bonds = auto_bonds(&span, |_, _| "block".into());
    assert_eq!(bonds.len(), 2);
    s.bodies.push(body("walkway", span.to_vec(), bonds));
    s.loads.push(LoadDesc::PointForce {
        body: "walkway".into(),
        chunk: 1,
        direction: [0., 0., -1.],
        point: None,
        magnitude: TimeFunction::Ramp {
            t0: 1.2,
            t1: 1.4,
            value: 900.,
        },
    });
    let mut w = World::new(&s);
    let mut frames = vec![];
    let mut wake = None;
    let mut quiet = None;
    let mut first = None;
    let mut kicks = vec![];
    assert_eq!(w.scene.sim.frame_dt, DT);
    for n in 0..=LAST {
        let mut impulse = 0.;
        if n > 0 {
            let substeps = (DT / w.substep_dt()).round() as usize;
            let trace = n > LAUNCH && n <= LAUNCH + 12;
            let previous = w.solver.chunk_velocity(0, 0).0;
            w.learned_bins = Some(LearnedFrameBins::new(
                &w.solver,
                if trace { substeps } else { 1 },
                w.solver.time,
                DT,
            ));
            w.step_frame();
            let bins = w.learned_bins.take().unwrap();
            for (i, j) in bins.impulse_force.iter().enumerate() {
                impulse += j[0][0].x;
                if trace && first.is_none() && j[0][0].x.abs() > 1e-8 {
                    first = Some([n, i]);
                }
            }
            if trace {
                // Includes ground friction. Compare with the same ram on
                // the empty lane at the *first* kick only.
                let samples: Vec<_> = bins
                    .impulse_force
                    .iter()
                    .map(|j| [j[0][0].x, j[1][0].x])
                    .collect();
                kicks.push(samples);
            }
            if n > REST {
                assert!(
                    (128. * (w.solver.chunk_velocity(0, 0).0.x - previous.x) - impulse).abs()
                        < 1e-7
                );
            }
        }
        let snap = w.snapshot();
        let block = &snap.chunks[0];
        let reaction = w.solver.reaction_world(2, 0).0.z + w.solver.reaction_world(2, 2).0.z;
        if n == REST {
            quiet = Some(block.center);
        }
        if n >= REST && wake.is_none() {
            let speed = Vec3::from_array(block.velocity).norm();
            if speed > 1e-6 {
                wake = Some(n);
                assert!(n > LAUNCH && impulse > 0. && block.velocity[0] > 0.);
            } else {
                assert!(
                    (Vec3::from_array(block.center) - Vec3::from_array(quiet.unwrap())).norm()
                        < 0.001
                );
            }
        }
        assert!(snap
            .bonds
            .iter()
            .filter(|b| b.body == 2)
            .all(|b| b.status != BondStatus::Broken));
        let boxes: Vec<_> = snap
            .chunks
            .iter()
            .map(|c| {
                json!({
                    "id": [c.body, c.chunk], "center": c.center, "half": c.half_extents,
                    "rotation": c.rotation, "anchored": c.anchored,
                })
            })
            .collect();
        let edges: Vec<_> = snap
            .bonds
            .iter()
            .filter(|b| b.status != BondStatus::Broken)
            .map(|b| [b.body, b.a, b.b])
            .collect();
        let velocities = [0, 1].map(|i| w.solver.chunk_velocity(i, 0).0.to_array());
        frames.push(json!({
            "n":n, "boxes":boxes, "edges":edges, "v":velocities,
            "reaction":reaction, "impulse":impulse,
            "loss":snap.energy.contact_dissipation,
        }));
    }
    assert_eq!(wake.is_some(), offset == 0.);
    assert_eq!(wake, first.map(|[frame, _]| frame));
    println!(
        "offset {offset} m, first kick {first:?}, wake {wake:?}, cumulative contact loss {} J",
        frames[LAST]["loss"]
    );
    json!({"offset":offset,"frames":frames,"kicks":kicks})
}
#[test]
fn rests_until_second_collision() {
    let runs = [trial(0.), trial(1.)];
    if let Some(dir) = std::env::var_os("RUBBLE_LAB_OUT") {
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(
            std::path::Path::new(&dir).join("aftermath.json"),
            serde_json::to_vec(&runs).unwrap(),
        )
        .unwrap();
    }
}
