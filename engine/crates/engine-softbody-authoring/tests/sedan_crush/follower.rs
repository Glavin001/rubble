//! Strike the back of an already crumpling car. Compare to two independent
//! worlds up to the first secondary hit and subtract them at that step.
use super::*;
use glam::DVec3;

fn delta(actual: &ExplicitBeams, free: &ExplicitBeams) -> DVec3 {
    actual
        .nodes
        .iter()
        .zip(&free.nodes)
        .map(|(n, f)| n.mass as f64 * (n.vel.as_dvec3() - f.vel.as_dvec3()))
        .sum()
}

fn damage(car: &ExplicitBeams, initial: &ExplicitBeams, sign: f32) -> [f64; 2] {
    // Compare surviving rest lengths with the original, separately by
    // half of the car. A detached link does not count as permanent set.
    let mut sums = [0.; 2];
    for (b, rest) in car.beams.iter().zip(&initial.beams) {
        if b.broken {
            continue;
        }
        let z = |i: u32| sign * (initial.nodes[i as usize].pos.z + initial.origin.z);
        let rear = 0.5 * (z(b.a) + z(b.b)) < -2.4;
        sums[rear as usize] += (b.rest - rest.rest).abs() as f64;
    }
    sums
}

// Project a copy of each free mesh to its contact surface. Detect an
// impossible free trajectory independently of the solver's impulse rows.
pub(super) fn intersections(
    a: &ExplicitBeams,
    b: &ExplicitBeams,
    held: Option<&[Vec<Vec3>; 2]>,
) -> Vec<Value> {
    let mut separate = vec![a.clone(), b.clone()];
    for (i, car) in separate.iter_mut().enumerate() {
        let skin = match held {
            Some(old) => car
                .nodes
                .iter()
                .zip(&old[i])
                .map(|(n, x)| n.pos + *x)
                .collect(),
            None => contact_surface_positions(car),
        };
        for (n, x) in car.nodes.iter_mut().zip(skin) {
            n.pos = x;
        }
    }
    let mut mesh = world(separate);
    // (Skin against skin. With the laws a car's inner beams are swept too, and only its skin is
    // moved out to the contact surface here.)
    mesh.continuous.as_mut().unwrap().velocity_laws = false;
    let mut hits = Vec::new();
    mesh.visit_mesh_crossings(|i, e, j, face| {
        let xyz = |k: usize, n: u32| {
            let v = &mesh.vehicles[k];
            (v.origin + v.nodes[n as usize].pos).as_dvec3()
        };
        let [p, q] = e.map(|n| xyz(i, n));
        let [a, b, c] = face.map(|n| xyz(j, n));
        let normal = (b - a).cross(c - a);
        let t = (a - p).dot(normal) / (q - p).dot(normal);
        assert!(0. < t && t < 1.);
        let offsets = [p, q].map(|x| (x - a).dot(normal.normalize()) * 1000.);
        assert!(offsets[0] * offsets[1] < 0.);
        hits.push(
            json!({"edge_car":i,"edge":e,"face":face,"point":p.lerp(q,t).to_array(),
                        "plane_mm":offsets,"along":t,
                        "xyz_m":([p,q,a,b,c].map(|x| x.to_array()))}),
        );
    });
    hits
}

fn trial(t: &Template, side: usize, gap: f32, moving: bool, pressed: bool) -> Value {
    let spawn = launcher(t, 50., false);
    let leaders = vec![spawn(1.).0, spawn(-1.).0];
    let sign = if side == 0 { 1. } else { -1. };
    let mut third = launcher(t, 100., false)(sign).0;
    let extent = |c: &ExplicitBeams, dir: f32| {
        contact_surface_positions(c)
            .iter()
            .map(|x| dir * (x.z + c.origin.z))
            .fold(f32::MIN, f32::max)
    };
    let clearance = |a: &ExplicitBeams, b: &ExplicitBeams| -extent(a, -sign) - extent(b, sign);
    third.origin.z += sign * (clearance(&leaders[side], &third) - gap);
    assert!((clearance(&leaders[side], &third) - gap).abs() < 1e-5);
    let world = |cars| {
        let mut w = super::world(cars);
        let contact = w.continuous.as_mut().unwrap();
        contact.moving_surface_contact(moving);
        contact.refine_pressed_contacts(pressed);
        w
    };
    let mut pair = world(leaders.clone());
    let mut single = world(vec![third.clone()]);
    let mut actual = world(vec![leaders[0].clone(), leaders[1].clone(), third]);
    actual.enable_ledger();
    actual.continuous.as_mut().unwrap().trace_rigid_zones(true);
    let incident = actual
        .vehicles
        .iter()
        .flat_map(|v| &v.nodes)
        .map(|n| 0.5 * n.mass as f64 * n.vel.as_dvec3().length_squared())
        .sum::<f64>();
    let mut first = None;
    let mut frames = Vec::new();
    let mut crossed = 0;
    let mut first_overlap = None;
    let mut largest = 0.;
    // Diagnostic only. Keep current nodes and live faces, then isolate
    // how changing the displacement from node to contact skin affects
    // the endpoint audit. Never feed these positions back to the world.
    let offsets = |car: &ExplicitBeams| {
        contact_surface_positions(car)
            .into_iter()
            .zip(&car.nodes)
            .map(|(p, n)| p - n.pos)
            .collect::<Vec<_>>()
    };
    for step in 0..=36 {
        let old = [
            offsets(&actual.vehicles[side]),
            offsets(&actual.vehicles[2]),
        ];
        if step > 0 {
            pair.step();
            single.step();
            actual.step();
        }
        let free = &pair.vehicles[side];
        let live = &actual.vehicles[side];
        let other = &actual.vehicles[2];
        let alone = &single.vehicles[0];
        let d = actual.continuous.as_ref().unwrap();
        assert!(
            d.self_contact
                && d.velocity
                && actual
                    .vehicles
                    .iter()
                    .all(|v| v.surface_contact && v.edge_contact)
        );
        assert_eq!(d.retained_impulse_between(1 - side, 2), 0.);
        let j = d.retained_impulse_between(side, 2);
        let diff = [
            changed(live, free),
            changed(other, alone),
            changed(&actual.vehicles[1 - side], &pair.vehicles[1 - side]),
        ];
        let change = delta(live, free);
        let response = delta(other, alone);
        let other_leader = delta(&actual.vehicles[1 - side], &pair.vehicles[1 - side]);
        let residual = (change + response + other_leader).length();
        let predicted = clearance(free, alone);
        if first_overlap.is_none()
            && predicted <= 0.
            && !intersections(free, alone, None).is_empty()
        {
            first_overlap = Some(step);
            println!("independent crossing {step}");
        }
        let hits = intersections(live, other, None);
        let held_hits = intersections(live, other, Some(&old));
        let set = damage(live, &leaders[side], sign);
        let control = damage(free, &leaders[side], sign);
        let crossings = actual.mesh_crossings();
        crossed += crossings;
        if first.is_none() && (j > 0. || diff != [0; 3]) {
            // All three bodies had identical histories until this drift.
            // Their incoming forces cancel against the two free runs now,
            // but no longer cancel on later steps with different poses.
            assert!(j > 0. && diff[0] > 0 && diff[1] > 0);
            assert!(change.z * sign as f64 > 0. && response.z * (sign as f64) < 0.);
            let scale = actual
                .vehicles
                .iter()
                .flat_map(|v| &v.nodes)
                .map(|n| n.mass as f64 * n.vel.as_dvec3().length())
                .sum::<f64>();
            assert!(residual < scale * f32::EPSILON as f64 && residual < 0.001 * response.length());
            first = Some(step);
            println!("side {side} gap {gap} step {step} predicted {predicted} j {j} diff {diff:?} change {change:?} response {response:?} residual {residual} damage {set:?}");
        }
        largest = f64::max(largest, set[1] - control[1]);
        // Draw the actual beam endpoints in the car's longitudinal plane.
        // Keep the display in the same direction for mirrored tests.
        let profile = |c: &ExplicitBeams| {
            let nodes = c
                .nodes
                .iter()
                .map(|n| {
                    let x = n.pos + c.origin;
                    [sign * x.z, x.y]
                })
                .collect::<Vec<_>>();
            let mut plastic = vec![];
            let mut broken = vec![];
            for (i, b) in c.beams.iter().enumerate() {
                if b.broken {
                    broken.push(i);
                } else if b.rest != leaders[side].beams[i].rest {
                    plastic.push(i);
                }
            }
            json!({"nodes":nodes,"plastic":plastic,"broken":broken})
        };
        let groups = d
            .rigid_zone_trace()
            .iter()
            .map(|g| {
                let members = g
                    .members
                    .iter()
                    .map(|m| {
                        json!([
                            m.body,
                            m.node,
                            f64::from(m.mass),
                            m.velocities.map(|v| v.as_dvec3().to_array())
                        ])
                    })
                    .collect::<Vec<_>>();
                json!({"members":members,"work":g.increment(),"round":g.round})
            })
            .collect::<Vec<_>>();
        frames.push(json!({
            "front_hits":intersections(live, &actual.vehicles[1-side], None),
            "groups":groups,"opponent":profile(&actual.vehicles[1-side]),
            "step":step,"load":j,"diff":diff,"free_gap":predicted,"gap":clearance(live,other),
            "set":set,"control":control,"impulse":change.to_array(),"response":response.to_array(),
            "residual":residual,"crossings":crossings,"hits":hits,"held_hits":held_hits,
            "ledger":actual.ledger.as_ref().unwrap().w_continuous,
            "moving_work":d.moving_surface_work(),"zones":d.last.ccd.work_zones,
            "work":d.total.contact_work,"unresolved":d.total.ccd.unresolved,
            "live":profile(live),"free":profile(free),"third":profile(other)
        }));
    }
    let last = frames.last().unwrap();
    println!("side {side} gap {gap} first {first:?} crossings {crossed} rear delta {largest} unresolved {} work {}",last["unresolved"],last["work"]);
    println!(
        "offset crossings on {} steps; incident {incident} J",
        frames
            .iter()
            .filter(|f| !f["hits"].as_array().unwrap().is_empty())
            .count()
    );
    json!({"side":side,"gap":gap,"incident":incident,"first":first,"overlap":first_overlap,"frames":frames})
}

#[test]
fn additional_hit() {
    run(false, false);
}

#[test]
fn moving_hit() {
    run(true, false);
}

#[test]
fn pressed_hit() {
    run(true, true);
}

fn run(moving: bool, pressed: bool) {
    let t = stock_kit::template();
    let mut runs = vec![];
    for (side, gap) in [(0, 0.100), (1, 0.100), (0, 0.150), (1, 0.150)] {
        runs.push(trial(&t, side, gap, moving, pressed));
    }
    if let Some(dir) = std::env::var_os("RUBBLE_LAB_OUT").map(std::path::PathBuf::from) {
        std::fs::create_dir_all(&dir).unwrap();
        let edges = launcher(&t, 50., false)(1.)
            .0
            .beams
            .iter()
            .map(|b| [b.a, b.b])
            .collect::<Vec<_>>();
        let raw = serde_json::to_string(
            &json!({"design":"kit_midsize","moving":moving,"pressed":pressed,"runs":runs,"edges":edges}),
        )
        .unwrap();
        std::fs::write(dir.join("follow.json"), &raw).unwrap();
        std::fs::write(
            dir.join("index.html"),
            include_str!("follower.html").replace("__DATA__", &raw),
        )
        .unwrap();
    }
    for run in &runs {
        let first = run["first"].as_u64().expect("missing second hit") as usize;
        let frames = run["frames"].as_array().unwrap();
        assert_eq!(
            run["overlap"], run["first"],
            "second hit must stop a free surface crossing"
        );
        assert!(frames[first - 1]["set"][0].as_f64().unwrap() > 0.);
        assert!(frames.iter().all(|f| {
            (f["work"].as_f64().unwrap() - f["ledger"].as_f64().unwrap()).abs() < 0.01
        }));
        let last = frames.last().unwrap();
        assert!(frames
            .iter()
            .all(|f| f["crossings"] == 0 && f["unresolved"] == 0));
        if pressed {
            // Keep the first-compression guard through the second hit.
            // Net dissipation can hide a positive step during a relist.
            let mut prior = 0.;
            for (step, frame) in frames.iter().enumerate() {
                let current = frame["work"].as_f64().unwrap();
                let added = current - prior;
                assert!(added <= 0.0001, "frame {step} added {added} J");
                prior = current;
            }
        }
        let work = last["work"].as_f64().unwrap() / run["incident"].as_f64().unwrap();
        assert!(work.is_finite() && work <= 0.001);
        // Resolve at least 1 mm more total rear set than in the identical
        // isolated pair, far above the roundoff of f32 beam lengths.
        assert!(last["set"][1].as_f64().unwrap() > last["control"][1].as_f64().unwrap() + 0.001);
    }
    // Extra 50 mm at 50 km/h closing speed takes 3.6 ms. A pair of
    // sample times each rounded up can differ by at most one extra tick.
    for side in 0..2 {
        let ticks =
            runs[side + 2]["first"].as_f64().unwrap() - runs[side]["first"].as_f64().unwrap();
        assert!((ticks * 0.5 - 3.6).abs() <= 0.5);
    }
}

#[test]
fn first_compression() {
    let t = stock_kit::template();
    let spawn = launcher(&t, 50., false);
    let mut pair = super::world(vec![spawn(1.).0, spawn(-1.).0]);
    pair.continuous
        .as_mut()
        .unwrap()
        .moving_surface_contact(true);
    pair.continuous
        .as_mut()
        .unwrap()
        .refine_pressed_contacts(true);
    pair.enable_ledger();
    let original = pair.vehicles.clone();
    let incident: f64 = pair
        .vehicles
        .iter()
        .flat_map(|c| &c.nodes)
        .map(|n| 0.5 * f64::from(n.mass) * n.vel.as_dvec3().length_squared())
        .sum();
    let mut prev = 0.;
    // Monitor every step until the last sample before a 100 mm follower
    // arrives (8 ms). Yield need not start on the same tick on each side.
    // A pass here covers work and structural contact only. The full
    // pressed_hit recording also grades both offset surfaces in Python.
    for step in 1..=15 {
        pair.step();
        let d = pair.continuous.as_ref().unwrap();
        let work = d.total.contact_work;
        let delta = work - prev;
        println!(
            "step {step} contact {delta} J, rows {} J, zones {} J, moving {} J",
            d.last.ccd.work_rows,
            d.last.ccd.work_zones,
            d.moving_surface_work()
        );
        assert!(
            d.self_contact
                && d.velocity
                && pair
                    .vehicles
                    .iter()
                    .all(|v| v.surface_contact && v.edge_contact)
        );
        assert_eq!((pair.mesh_crossings(), d.last.ccd.unresolved), (0, 0));
        assert!((work - pair.ledger.as_ref().unwrap().w_continuous).abs() < 0.01);
        assert!(delta <= 0.0001, "step {step} added {delta} J");
        prev = work;
    }
    let d = pair.continuous.as_ref().unwrap();
    assert!(d.retained_impulse_between(0, 1) > 0.);
    for (car, fresh) in pair.vehicles.iter().zip(&original) {
        assert!(car
            .beams
            .iter()
            .zip(&fresh.beams)
            .any(|(b, f)| !b.broken && b.rest != f.rest));
    }
    assert!((prev / incident).is_finite() && prev / incident < 0.);
}
