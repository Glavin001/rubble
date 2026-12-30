//! Two separately measured CPU coupons. Never convert support release into
//! a scripted slab drop. The final crossover needs a coupled vehicle and bay.
use super::*;
use serde_json::{json, Value};

const FRAMES: usize = 161;
fn trace_support(cohesion: f64) -> Value {
    let mut engine = support(cohesion);
    let (hit, set, loss) = moving::strike(&engine, 0., 8.);
    let hit = hit.unwrap();
    let j = hit.impulse.z;
    assert!((j - 16. / (1. / f64::from(M) + 1. / 16.)).abs() < 2e-5);
    let mut input = FrameInput {
        dt: DT,
        contacts: vec![hit],
        ..Default::default()
    };
    let mut release = None;
    let mut free = None;
    let mut reaction = 0.;
    let mut samples = vec![];
    let omega = (2f64 * 400e6 * 0.04 / 0.2 / 16.).sqrt();
    for i in 0..=15 * (FRAMES - 1) {
        if i > 0 && release.is_none() {
            let out = engine.step(&input);
            input.contacts.clear();
            reaction += DT
                * (engine.solver.reaction_world(0, 0).0.z + engine.solver.reaction_world(0, 2).0.z);
            let momentum = 16. * engine.solver.chunk_velocity(0, 1).0.z;
            assert!((momentum - j - reaction).abs() < 1e-7);
            if i == 1 {
                assert!((f64::from(loss) - momentum * momentum / 32.).abs() < 1e-4);
            }
            if !out.fractures.is_empty() {
                assert!(release.is_none());
                assert!(engine
                    .bond_reports(0)
                    .iter()
                    .all(|b| b.mode == Some(FailureMode::Shear) && b.broken));
                let predicted = (cohesion * 0.08 / (j * omega)).asin() / omega;
                assert!((i as f64 * DT - predicted).abs() < 2. * DT);
                let child = out
                    .fractures
                    .iter()
                    .flat_map(|f| &f.children)
                    .find(|c| !c.anchored)
                    .unwrap();
                assert_eq!(child.chunks, [1]);
                assert!((child.velocity[2] * child.mass - momentum).abs() < 1e-8);
                free = Some((
                    engine.solver.chunk_position(0, 1).z - 0.1,
                    child.velocity[2],
                ));
                release = Some(i);
            }
        }
        if i % 15 != 0 {
            continue;
        }
        // A detached chunk is outside the stress solver. Continue its
        // measured velocity under the fixture's exact zero-force solution.
        let z = if let (Some((p, v)), Some(t)) = (free, release) {
            p + (i - t) as f64 * DT * v
        } else {
            engine.solver.chunk_position(0, 1).z - 0.1
        };
        if release.is_none() {
            let theory = j / (16. * omega) * (i as f64 * DT * omega).sin();
            assert!((z - theory).abs() < 1e-8);
        }
        let shear = if free.is_some() {
            0.
        } else {
            engine.bond_reports(0)[0].shear
        };
        samples.push(json!({"us":i,"mm":1000.*z,"shear":shear/1e6,"released":release.is_some()}));
    }

    assert_eq!(release.is_some(), cohesion < j * omega / 0.08);
    json!({"cohesion":cohesion/1e6,"release":release,"set":set*1000.,"impulse":j,"samples":samples})
}

fn trace_impact() -> Value {
    // Arrange 40 free steps before the hit. The original fixture is
    // rotated on screen only. Neither body accelerates along the test axis.
    let speed = 8.;
    let mut world = setup(speed, 0., 16., 40.5 * STEP * speed);
    // The soft panel starts with zero force and receives 39 gravity kicks
    // by step 40, plus half a drift at the 40th kicked speed. Give the
    // rigid shot the transverse speed that centres the hit at 40.5 steps.
    let g = engine_softbody::explicit_beams::GRAVITY;
    world.vehicles[0].rigid.as_mut().unwrap().bodies[0].vel.y =
        g * STEP * (39. * 40. / 2. + 40. * 0.5) / 40.5;
    let mut samples = vec![frame(&world)];
    for tick in 1..FRAMES {
        world.step();
        let panel = &world.vehicles[0];
        let set = panel.rigid.as_ref().unwrap();
        let shape = &set.shapes[1];
        let stats = &world.continuous.as_ref().unwrap().total;
        assert_eq!(stats.ccd.unresolved, 0);
        let j = if tick < 41 { 0. } else { 128. };
        let impulse = panel.nodes.iter().map(|n| n.mass * n.vel.z).sum::<f32>();

        assert!((impulse - j).abs() < 1e-3, "{tick} {impulse}");
        assert!(
            (shape.impulse.z + j).abs() < 1e-4,
            "{j} vs {}",
            shape.impulse.z
        );
        assert!(stats.contact_work.abs() < 1e-4);
        assert!(panel.beams.iter().all(|b| !b.broken));
        if tick < 41 {
            assert!(panel.beams.iter().all(|b| !b.bent()));
        } else if tick == 41 {
            // Equal masses exchange normal speeds. After the swept hit
            // this fixture's return map uses the full kicked drift.
            assert!(set.bodies[0].vel.z.abs() < 1e-5);
            let set_length = speed * STEP - YIELD / K;
            for b in &panel.beams {
                assert!((LENGTH - b.rest - set_length).abs() < 1e-6);
            }
        }
        let nose = set.bodies[0].pos.z + R;
        assert!(panel.nodes[..3]
            .iter()
            .all(|node| node.pos.z + panel.origin.z > nose));
        samples.push(frame(&world));
    }

    json!({"samples":samples,"dt":STEP*1000.,"radius":R})
}

#[test]
fn independent_impact_windows() {
    let data =
        json!({"weak":trace_support(0.3e6),"strong":trace_support(1.5e6),"landing":trace_impact()});
    if let Some(dir) = std::env::var_os("RUBBLE_LAB_OUT") {
        let dir = std::path::PathBuf::from(dir);
        std::fs::create_dir_all(&dir).unwrap();
        let raw = serde_json::to_string(&data).unwrap();
        std::fs::write(dir.join("film.json"), &raw).unwrap();
        std::fs::write(
            dir.join("index.html"),
            include_str!("film.html").replace("__DATA__", &raw),
        )
        .unwrap();
    }
}
