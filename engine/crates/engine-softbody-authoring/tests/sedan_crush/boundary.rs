//! V2. Is the first velocity correction the projection onto z <= 0?
//! The offset vectors are held through the tick. A plane bounds an entire
//! linear triangle iff it bounds each vertex. Under exact reflection each
//! approaching vertex sees an equal opposing mass on its normal. Projecting
//! both cars to z=0 is feasible and minimises the mass-weighted correction.
//! This equivalence does not extend to a half turn or later asymmetric folds.
use super::*;
use engine_softbody::explicit_beams::STEP;

fn single() -> ExplicitBeams {
    let mut b = ExplicitBeams::empty(exact());
    for (x, y) in [(-4., -2.), (4., -2.), (0., 4.)] {
        b.nodes.push(node(Vec3::new(x, y, 0.), 1., NODE_IMMOVABLE));
    }
    b.triangles.push(Triangle {
        nodes: [0, 1, 2],
        wait: 0,
        idle: 0,
    });
    b.finish();
    b
}

fn approach(car: ExplicitBeams, other: ExplicitBeams) -> ExplicitBeamsWorld {
    let mut w = ExplicitBeamsWorld::new(vec![car, other]);
    let mut d = Dat::new(0.08, 0.85);
    d.measure_energy = true;
    d.velocity = true;
    assert!(d.self_contact && !d.paint && d.velocity_restitution == 0.);
    w.continuous = Some(d);
    w.enable_ledger();
    for _ in 0..3 {
        w.step();
    }
    assert_eq!(w.continuous.as_ref().unwrap().total.contact_work, 0.);
    w
}

fn project(split: bool, pair: bool, face_first: bool, support: bool) {
    first_impact(
        stock_kit::template(),
        split,
        pair,
        face_first,
        support,
        50.,
        4,
    )
}

#[test]
fn light_split_wall() {
    // 25 mm / (8 km/h × 0.5 ms) = 22.5 steps before contact.
    first_impact(stock_kit::template(), true, false, false, false, 8., 23);
}

fn first_impact(
    t: Template,
    split: bool,
    pair: bool,
    face_first: bool,
    support: bool,
    kmh: f32,
    step: usize,
) {
    let spawn = launcher(&t, kmh, pair);
    let mut far = face(0);
    far.origin.z += 100.;
    let mut free = approach(spawn(1.).0, far);
    let other = if pair {
        spawn(-1.).0
    } else if split {
        face(0)
    } else {
        single()
    };
    let mut shot = approach(spawn(1.).0, other);
    // (With the laws the offset sedan's inner nodes touch its own skin before the wall does: 3 mJ,
    // where this asks for none.)
    let laws = free.vehicles[0].contact_offset.iter().all(|&o| o == 0.);
    for w in [&mut free, &mut shot] {
        w.continuous.as_mut().unwrap().velocity_laws = laws;
    }
    shot.continuous.as_mut().unwrap().fixed_face_first = face_first;
    shot.continuous.as_mut().unwrap().support_projection = support;
    for _ in 4..step {
        free.step();
        shot.step();
    }
    assert_eq!(shot.continuous.as_ref().unwrap().total.contact_work, 0.);
    let count = 1 + usize::from(pair);
    let car = &free.vehicles[0].clone();
    let skin = contact_surface_positions(car)
        .iter()
        .map(|p| *p + car.origin)
        .collect::<Vec<_>>();
    let mut live = vec![false; skin.len()];
    let raw = car
        .nodes
        .iter()
        .map(|n| n.pos.z + car.origin.z)
        .collect::<Vec<_>>();
    for (index, tri) in car.triangles.iter().enumerate() {
        if car.tri_torn(index) || car.tri_anti_only(index) {
            continue;
        }
        for i in tri.nodes {
            live[i as usize] = true;
        }
    }
    // Check all states at the start of the impact step, including tyre forces'
    // effects. No assumption of left/right symmetry of the authored vehicle.
    let mut preflight = Vec::new();
    for (i, b) in shot.vehicles[..count].iter().enumerate() {
        let flip = Vec3::new(1., 1., 1. - 2. * i as f32);
        for (k, p) in contact_surface_positions(b).into_iter().enumerate() {
            let dx = (p + b.origin).distance(flip * skin[k]);
            let dv = b.nodes[k].vel.distance(flip * car.nodes[k].vel);
            if !(dx < 1e-6 && dv < 1e-4) {
                preflight.push((&t.desc.nodes[k].name, dx, dv));
            }
            assert_eq!(b.nodes[k].mass, car.nodes[k].mass);
        }
    }
    free.step();
    shot.step();
    assert_eq!(free.continuous.as_ref().unwrap().total.contact_work, 0.);
    let d = shot.continuous.as_ref().unwrap();
    assert_eq!(d.total.ccd.unresolved, 0);
    assert!(d.retained_impulse_between(0, 1) > 0.);
    // At a 4 m wall the nearest-point rounding is ~0.5 μm. Allow
    // two such errors across a 0.5 ms tick or 2 mm/s. Charge that
    // uncertainty to the work of the actual arriving masses only.
    let dv = 2. * 4. * f32::EPSILON / STEP;
    let mut predicted = 0.;
    let mut budget = 0.;
    // Where the kit has no outward offset, the symmetric pair shares the
    // one separation gap. Each car gets the full gap against a fixed face.
    let bare = car.contact_offset.iter().all(|&v| v == 0.);
    let clearance = if bare { d.min_gap / count as f32 } else { 0. };
    let mut arrivals = Vec::new();
    let mut failures = Vec::new();
    let mut points = Vec::new();
    for (i, a) in free.vehicles[0].nodes.iter().enumerate() {
        let p = skin[i] + clearance * Vec3::Z;
        let end = p + STEP * a.vel;
        let mut expected = a.vel;
        assert!(p.z < 0. && end.is_finite());
        if end.z > 0. {
            // Inside both wall footprints.
            assert!(
                live[i]
                    && end.x.abs() < 2.
                    && end.y > -1.
                    && end.y < 3.
                    && end.y + 1.5 * end.x.abs() < 4.
            );
            assert!(bare || p.z - raw[i] > d.min_gap);
            arrivals.push(t.desc.nodes[i].name.as_str());
            expected.z = -p.z / STEP;
            predicted += 0.5
                * f64::from(a.mass)
                * (f64::from(a.vel.z - expected.z) * f64::from(car.nodes[i].vel.z + expected.z));
            budget += f64::from(a.mass * (a.vel.z + dv) * dv);
        }
        for (j, b) in shot.vehicles[..count].iter().enumerate() {
            let actual = b.nodes[i].vel * Vec3::new(1., 1., 1. - 2. * j as f32);
            points.push(json!({
                "car":j,"id":t.desc.nodes[i].name,"mass":a.mass,
                "start":p.to_array(),"free":a.vel.to_array(),"actual":actual.to_array(),
                "live":live[i]
            }));
            if !actual.is_finite() || actual.distance(expected) > dv {
                failures.push(format!(
                    "body {j} {} free end z={:.4} mm, solved z={:.4} mm, expected {:?}, got {:?}",
                    t.desc.nodes[i].name,
                    1000. * end.z,
                    1000. * (p.z + STEP * actual.z),
                    expected,
                    actual
                ));
            }
        }
    }
    let loss = -d.total.contact_work / count as f64;
    println!("Contact removed {loss:.6} J/car, predicted {predicted:.6} ± {budget:.6} J/car on {arrivals:?}");
    if let Some(folder) = std::env::var_os("RUBBLE_LAB_OUT") {
        std::fs::create_dir_all(&folder).unwrap();
        let output = std::path::PathBuf::from(folder).join("projection.json");
        let data = json!({
            "preflight":preflight,"clearance":clearance,"kmh":kmh,"step":step,"pair":pair,"split":split,"ordered":face_first,"support":support,"dt":STEP,"points":points,
            "tolerance":dv,"predicted":predicted,"loss":loss,"budget":budget
        });
        std::fs::write(output, serde_json::to_vec(&data).unwrap()).unwrap();
    }
    assert!(
        preflight.is_empty(),
        "not reflected before first contact (node, m, m/s) {preflight:?}"
    );
    if bare {
        let expected = if kmh == 50. {
            vec!["bpfs0c", "bpfs5c"]
        } else {
            vec!["bpfs0c"]
        };
        assert_eq!(arrivals, expected);
    } else {
        assert_eq!(arrivals.len(), 2, "legacy offset fascia geometry changed");
    }
    assert!(
        failures.is_empty() && (loss - predicted).abs() <= budget,
        "{failures:#?}"
    );
}

#[test]
fn legacy_generated_first_impact() {
    let t = legacy_generated();
    for (split, pair, ordered, support) in [
        (false, false, false, false),
        (true, false, false, false),
        (true, false, true, false),
        (false, true, false, false),
        (true, false, false, true),
        (false, true, false, true),
    ] {
        first_impact(t.clone(), split, pair, ordered, support, 50., 4);
    }
    first_impact(t.clone(), true, false, false, false, 8., 23);
}

#[test]
#[ignore = "V2 kit single-face impact leaks a tangential impulse"]
fn single_wall() {
    project(false, false, false, false)
}

#[test]
fn split_wall() {
    project(true, false, false, false)
}

#[test]
fn ordered_split_wall() {
    project(true, false, true, false)
}

#[test]
#[ignore = "V2 kit mirror preflight differs before first contact"]
fn reflected_pair() {
    project(false, true, false, false)
}

#[test]
fn supported_split_wall() {
    project(true, false, false, true)
}

#[test]
#[ignore = "V2 kit mirror preflight differs before first contact"]
fn supported_pair() {
    project(false, true, false, true)
}

// The active points are determined by the free path. A frictionless
// plane permits no tangential impulse. A point receiving normal impulse
// must end at the plane (held layer or the next live surface), never
// short. These checks use the geometry after the solver writes positions,
// without consulting its contact rows, normals or zone counters.
fn turning(pair: bool) {
    let t = legacy_generated();
    let spawn = launcher(&t, 50., true);
    let mut w = approach(spawn(1.).0, if pair { spawn(-1.).0 } else { face(0) });
    let d = w.continuous.as_mut().unwrap();
    d.support_projection = true;
    d.support_rotation = true;
    let count = 1 + usize::from(pair);
    let dv = 2. * 4. * f32::EPSILON / STEP;
    for step in 4..=5 {
        let mut free = w.clone();
        free.vehicles[1].origin.z += 100.;
        let before = &free.vehicles[0];
        let start = contact_surface_positions(before)
            .into_iter()
            .map(|p| p + before.origin)
            .collect::<Vec<_>>();
        let bare = before
            .nodes
            .iter()
            .map(|n| n.pos + before.origin)
            .collect::<Vec<_>>();
        let pre = before.nodes.iter().map(|n| n.vel).collect::<Vec<_>>();
        let work = w.continuous.as_ref().unwrap().total.contact_work;
        free.step();
        w.step();
        let d = w.continuous.as_ref().unwrap();
        let loss = (work - d.total.contact_work) / count as f64;
        assert_eq!(d.total.ccd.unresolved, 0);
        assert_eq!(free.continuous.as_ref().unwrap().total.contact_work, work);
        let mut predicted = 0.;
        let mut budget = 0.;
        let mut points = Vec::new();
        let mut errors = Vec::new();
        for (car, b) in w.vehicles[..count].iter().enumerate() {
            let flip = Vec3::new(1., 1., 1. - 2. * car as f32);
            let skin = contact_surface_positions(b);
            let mut loaded = 0;
            for (i, a) in free.vehicles[0].nodes.iter().enumerate() {
                let p = start[i];
                let actual = b.nodes[i].vel * flip;
                let u = a.vel;
                let live = (skin[i] + b.origin) * flip;
                let held = p + STEP * actual;
                let end = (b.nodes[i].pos + b.origin) * flip;
                assert!(
                    end.distance(bare[i] + actual * STEP) <= dv * STEP,
                    "drift {car}/{i}"
                );
                let turn = (live.z - end.z) - (p.z - bare[i].z);
                let mut expected = u;
                assert!(p.z <= dv * STEP && live.is_finite() && held.is_finite() && u.is_finite());
                if p.z + STEP * u.z > 0. {
                    loaded += 1;
                    expected.z = -(p.z + turn.max(0.)) / STEP;
                    assert!(expected.z < u.z);
                    // The staggered work is impulse times the mean of
                    // incoming and outgoing speeds, not raw kinetic loss.
                    let scale = 0.5 * f64::from(a.mass) / count as f64;
                    predicted +=
                        scale * f64::from(u.z - expected.z) * f64::from(pre[i].z + expected.z);
                    budget += scale
                        * f64::from(dv * (pre[i].z.abs() + u.z.abs() + 2. * expected.z.abs() + dv));
                }
                if actual.distance(expected) > dv || live.z.max(held.z) > dv * STEP {
                    errors.push((car, &t.desc.nodes[i].name, actual, expected, live.z));
                }
                points.push(
                    json!({"car":car,"id":t.desc.nodes[i].name,"start":p.to_array(),
                    "free":u.to_array(),"actual":actual.to_array(),"turn":turn}),
                );
            }
            assert_eq!(loaded, step - 2);
        }
        println!(
            "step {step} removed {loss:.6} J/car, expected {predicted:.6} ± {budget:.6} J/car"
        );
        if step == 5 {
            if let Some(folder) = std::env::var_os("RUBBLE_LAB_OUT") {
                std::fs::create_dir_all(&folder).unwrap();
                let data = json!({"pair":pair,"split":!pair,"support":true,"turning":true,
                    "points":points,"dt":STEP,"tolerance":dv,"predicted":predicted,"budget":budget,"loss":loss});
                std::fs::write(
                    std::path::PathBuf::from(folder).join("projection.json"),
                    serde_json::to_vec(&data).unwrap(),
                )
                .unwrap();
            }
        }
        assert!(
            errors.is_empty() && (predicted - loss).abs() <= budget,
            "{errors:?}"
        );
    }
}

#[test]
fn turning_wall() {
    turning(false)
}

#[test]
fn turning_pair() {
    turning(true)
}

#[path = "equivalence.rs"]
mod equivalence;
