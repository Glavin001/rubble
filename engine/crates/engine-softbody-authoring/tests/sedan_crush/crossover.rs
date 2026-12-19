//! X1 · A stock Vehicle Kit midsize sedan strikes the pier of a
//! hinged canopy over one vehicle bay. Two diagonal brackets attach the
//! loaded edge to a braced pier. All loads and breaks are endogenous.
use super::*;
#[path = "crossover_audit.rs"]
mod audit;
#[path = "crossover_brackets.rs"]
mod brackets;
#[path = "crossover_footing.rs"]
mod footing;
#[path = "crossover_poses.rs"]
mod paint;
use engine_softbody::crash_reference::metrics::beams::can_yield;
use engine_softbody::explicit_beams::NODE_CONTACTER;
use engine_softbody::explicit_beams::STEP;
use invariants_common::plain;
use std::io::Write;

fn beam(b: &mut ExplicitBeams, i: u32, j: u32, k: f32, c: f32, strength: f32) {
    let rest = b.nodes[i as usize].pos.distance(b.nodes[j as usize].pos);
    b.beams.push(plain(i, j, k, c, rest, strength, strength));
}

fn bay(strength: f32) -> ExplicitBeams {
    let mut b = ExplicitBeams::empty(exact());
    for y in [0., 0.5, 1.4] {
        for z in [0., 0.35] {
            for x in [-0.30, 0.30] {
                b.nodes.push(node(
                    Vec3::new(x, y, z),
                    37.5,
                    if y == 0. {
                        NODE_IMMOVABLE
                    } else {
                        NODE_CONTACTER
                    },
                ));
            }
        }
    }
    for base in [0, 4] {
        for i in base..base + 8 {
            for j in i + 1..base + 8 {
                if i >= base + 4 || j >= base + 4 {
                    beam(&mut b, i, j, 12e6, 3000., 2e6);
                }
            }
        }
        for [a, c, d, e] in [[0, 1, 5, 4], [1, 3, 7, 5], [3, 2, 6, 7], [2, 0, 4, 6]] {
            for f in [[a, c, d], [d, e, a]] {
                b.triangles.push(Triangle {
                    nodes: f.map(|j| base + j),
                    idle: 0,
                    wait: 0,
                });
            }
        }
    }
    for z in [-4.8, -0.3] {
        for x in [-1., 1.] {
            b.nodes
                .push(node(Vec3::new(x, 1.78, z), 250., NODE_CONTACTER));
        }
    }
    for [i, j] in [[12, 14], [13, 15], [13, 14], [12, 15], [14, 15]] {
        beam(&mut b, i, j, 20e6, 5000., 2e6);
    }
    for f in [[12, 13, 15], [12, 15, 14]] {
        b.triangles.push(Triangle {
            nodes: f,
            idle: 0,
            wait: 0,
        });
    }
    // A finite bearing on the rear edge must recoil before its foundation.
    // A fixed corner on a colliding face would pin a whole CCD impact zone.
    for i in [12, 13] {
        for axis in [Vec3::X, Vec3::Y, -Vec3::Z] {
            let j = b.nodes.len();
            b.nodes
                .push(node(b.nodes[i].pos + 0.3 * axis, 1., NODE_IMMOVABLE));
            beam(&mut b, i as u32, j as u32, 20e6, 5000., 2e6);
        }
    }
    for [i, j] in [[8, 14], [9, 15]] {
        beam(&mut b, i, j, 8e6, 2000., strength);
    }
    b.surface_contact = true;
    b.edge_contact = true;
    b.finish();
    b
}

fn service_load() -> f32 {
    // Unloaded hinge moment gives exactly one front mass per strut.
    // Three times the static force clears the doubled peak of a suddenly
    // applied linear load. Verify that separately under gravity alone.
    let static_load = 250. * 9.807 * Vec3::new(0.70, 0.38, 0.30).length() / 0.38;
    let mut service = bay(3. * static_load);
    for _ in 0..1200 {
        service.step();
        assert!(service.beams.iter().all(|b| !b.broken));
    }
    static_load
}

fn damage(
    car: &ExplicitBeams,
    sedan: &ExplicitBeams,
    before_second: &Option<Vec<engine_softbody::explicit_beams::Beam>>,
) -> (Vec<usize>, Vec<(usize, f32)>, Vec<usize>) {
    let changed = car
        .beams
        .iter()
        .zip(&sedan.beams)
        .enumerate()
        .filter(|(_, (a, b))| can_yield(a) && (a.broken || a.rest != b.rest))
        .map(|(i, _)| i)
        .collect::<Vec<_>>();
    let late: Vec<_> = before_second
        .as_ref()
        .map(|prior| {
            car.beams
                .iter()
                .zip(prior)
                .enumerate()
                .filter(|(_, (a, b))| can_yield(a) && !b.broken && (a.broken || a.rest != b.rest))
                .map(|(k, (a, b))| (k, (a.rest - b.rest) * 1000.))
                .collect()
        })
        .unwrap_or_default();
    let retired = car
        .tri_dead
        .iter()
        .enumerate()
        .filter_map(|(k, &v)| v.then_some(k))
        .collect::<Vec<_>>();
    (changed, late, retired)
}

fn coupled_world(sedan: ExplicitBeams, structure: ExplicitBeams) -> ExplicitBeamsWorld {
    let mut w = ExplicitBeamsWorld::new(vec![sedan, structure]);
    let mut d = Dat::new(0.08, 0.85);
    d.measure_energy = true;
    d.velocity = true;
    d.precise_velocity(std::env::var("DAT_PRECISE").as_deref() == Ok("1"));
    d.trace_rigid_zones(true);
    w.continuous = Some(d);
    w.enable_ledger();
    w
}

fn replay_meshes(w: &ExplicitBeamsWorld) -> Vec<Value> {
    w.vehicles
        .iter()
        .map(|c| {
            json!({
                "faces": c.triangles.iter().map(|t|t.nodes).collect::<Vec<_>>(),
                "beams": c.beams.iter().map(|b|[b.a,b.b]).collect::<Vec<_>>()
            })
        })
        .collect()
}

#[test]
#[ignore = "X1 coupled CPU crossover"]
fn sedan_under_canopy() {
    let dir = std::path::PathBuf::from(std::env::var_os("RUBBLE_LAB_OUT").unwrap());
    std::fs::create_dir_all(&dir).unwrap();
    let t = stock_kit::template();
    let sedan = launcher(&t, 28.8, false)(1.).0;
    let static_load = service_load();
    let wheels = sedan
        .drive
        .as_ref()
        .unwrap()
        .config
        .wheels
        .iter()
        .map(|w| (w.node1, w.node2, w.radius))
        .collect::<Vec<_>>();
    let mut views = vec![];
    let mut compare_at = None;
    let mut split = None;
    let mut faults = vec![];
    for (name, strength) in [("weak", 3. * static_load), ("strong", 30. * static_load)] {
        let structure = bay(strength);
        let mut file = std::fs::File::create(dir.join(format!("{name}.jsonl"))).unwrap();
        let mut w = coupled_world(sedan.clone(), structure);
        let mut audit = audit::Audit::default();
        let meshes = replay_meshes(&w);
        writeln!(file, "{}", json!({"meshes":meshes,"strength":strength})).unwrap();
        let incident = w.ledger.as_ref().unwrap().kinetic;
        let shot = dir.join(name);
        std::fs::create_dir_all(&shot).unwrap();
        let mut raw = poses::create(&shot, &w.vehicles[..1]);
        let mut chain = paint::header(&shot, &meshes, incident, strength);
        let mut last = 0;
        let mut samples = vec![];
        let mut demand = vec![[None; 2]];
        let mut second = None;
        let mut first = None;
        let mut releases = vec![];
        let mut roof_impulse = 0.;
        let mut post_impulse = 0.;
        let mut crossings = 0;
        let mut roof_work = 0.;
        let mut before_second = None;
        // Residual is diagnostic only. Upper nodes do not include the whole
        // vehicle, bearings and tyre reactions. This is not an impulse ledger.
        let mut residual = 0f32;
        for i in 0..=1200 {
            // Compare each mobile structure node to its force-only velocity.
            // These nodes have no wheel, ground, air or artificial constraints.
            let predict = |b: &ExplicitBeams, k: usize| {
                b.nodes[k].vel + b.force_now(k) / b.nodes[k].mass * STEP
            };
            let before: Vec<_> = (0usize..16).map(|k| predict(&w.vehicles[1], k)).collect();
            let car = &w.vehicles[0];
            let above: Vec<_> = car
                .nodes
                .iter()
                .enumerate()
                .filter(|(_, q)| q.pos.y + car.origin.y > 0.7)
                .map(|(k, _)| (k, predict(car, k)))
                .collect();
            let pre_work = w.continuous.as_ref().unwrap().total.contact_work;
            if i > 0 {
                let free = audit::Free::observe(&w, first.is_none());
                let brackets = brackets::pair(&w.vehicles[1]).to_vec();
                w.step();
                demand.push(brackets::check(name, i, &brackets, &w.vehicles[1]));
                audit.push(free.read(&w, pre_work));
            }
            let d = w.continuous.as_ref().unwrap();
            let b = &w.vehicles[1];
            let car = &w.vehicles[0];
            let j = |range: std::ops::Range<usize>| {
                range
                    .map(|k| (b.nodes[k].vel - before[k]) * b.nodes[k].mass)
                    .sum::<Vec3>()
            };
            let post = j(4..12);
            let roof = j(12..16);
            if post.z > 0.1 && first.is_none() {
                first = Some(i);
            }
            if roof.y > 0.1 && second.is_none() {
                second = Some(i);
                if name == "weak" {
                    compare_at = second;
                }
                roof_work = pre_work;
            }
            // Compare from the end of the first loaded return step in both runs.
            // No simulation state changes here.
            if compare_at == Some(i) {
                before_second = Some(car.beams.clone());
            }
            if second.is_some() {
                let down = above
                    .iter()
                    .map(|&(k, v)| (car.nodes[k].vel.y - v.y) * car.nodes[k].mass)
                    .sum::<f32>();
                residual = residual.max((down + roof.y).abs());
                roof_impulse += roof.y;
            }
            post_impulse += post.z;
            let crossing_now = w.mesh_crossings();
            crossings += crossing_now;
            let bracket_start = b.beams.len() - 2;
            assert!(b.beams[..bracket_start].iter().all(|q| !q.broken));
            let broken = b.beams[bracket_start..].iter().filter(|q| q.broken).count();
            let load = d.retained_impulse_between(0, 1);
            let tip = b.origin + b.nodes[14].pos;
            let pier = b.origin + b.nodes[8].pos;
            if i % 40 == 0 || last != broken {
                println!("{name} {i} broken {broken} pier {pier} canopy {tip} impulse {load} work {} unresolved {}",d.total.contact_work,d.total.ccd.unresolved);
            }
            if last != broken {
                releases.push(i);
            }
            let event = last != broken || first == Some(i) || second == Some(i);
            let delta = d.total.contact_work - pre_work;
            let captured = poses::capture(i, event, delta);
            if captured {
                poses::write(&mut raw, i, &w.vehicles[..1]);
            }
            paint::sample(
                &mut chain,
                i,
                &w,
                &sedan,
                captured,
                delta,
                crossing_now,
                demand[i],
            );
            let capture = i % 6 == 0;
            last = broken;

            if capture {
                let pts: Vec<_> = w
                    .vehicles
                    .iter()
                    .map(|v| {
                        contact_surface_positions(v)
                            .iter()
                            .map(|p| (*p + v.origin).to_array())
                            .collect::<Vec<_>>()
                    })
                    .collect();
                let (changed, late, retired) = damage(car, &sedan, &before_second);
                let sample = json!({"i":i,"late":late,"retired":retired,"roofJ":roof_impulse,"postJ":post_impulse,"crossings":crossings,"p":pts,"changed":changed,"bracketBroken":paint::brackets(b),"broken":broken,"load":load,"roof":roof.to_array(),"post":post.to_array(),"work":d.total.contact_work,"unresolved":d.total.ccd.unresolved});
                writeln!(file, "{sample}").unwrap();
                samples.push(sample);
            }
        }

        if name == "weak" {
            split = releases.first().copied();
        }
        if let Some(msg) = audit.report(name, &dir, first, split, compare_at) {
            faults.push(msg);
        }
        let work = w.continuous.as_ref().unwrap().total.contact_work;
        println!("RESULT {name}: first {first:?} releases {releases:?} second {second:?} roofJ {roof_impulse} up residual {residual} work {work} J incident {incident} J crossings {crossings} late {}",samples.last().unwrap()["late"]);
        let final_sample = samples.last().unwrap();
        // A millimetre of added set distinguishes additional damage
        // from rounding. This is a component check, not X1 acceptance.
        let ordered = first.is_some()
            && match name {
                "weak" => {
                    matches!(releases.as_slice(), [a,b] if *a>first.unwrap() && a<b && Some(*b)<second)
                        && roof_impulse > 0.
                        && final_sample["late"]
                            .as_array()
                            .unwrap()
                            .iter()
                            .any(|v| v[1].as_f64().unwrap().abs() > 1.)
                }
                _ => {
                    releases.is_empty()
                        && second.is_none()
                        && final_sample["late"].as_array().unwrap().is_empty()
                }
            };
        let unresolved = w.continuous.as_ref().unwrap().total.ccd.unresolved;
        if !ordered || crossings > 0 || unresolved > 0 || work > 1e-4 || !work.is_finite() {
            faults.push(format!("{name}: sequence {ordered}, crossings {crossings}, unresolved {unresolved}, contact {work:.2} J of {incident:.2} J (loss unverified)"));
        }
        let view = json!({"bracketLoads":demand,"design":"kit_midsize","name":name,"meshes":meshes,"strength":strength,"wheels":wheels,"incident":incident,"first":first,"second":second,"release":releases,"residual":residual,"secondWork":second.map(|_|work-roof_work),"samples":samples});
        views.push(view);
    }
    replay(&views, &dir);
    for s in &faults {
        println!("FAIL {s}");
    }
    assert!(faults.is_empty(), "{faults:?}");
}

fn replay(views: &[Value], dir: &std::path::Path) {
    let data = serde_json::to_string(&views).unwrap();
    std::fs::write(dir.join("results.json"), &data).unwrap();
    // Bundle per-step evidence beside the coarser mesh samples. The
    // replay also runs from file:// without fetch or a local server.
    let mut exchange = json!({});
    for v in views {
        let name = v["name"].as_str().unwrap();
        let raw = std::fs::read_to_string(dir.join(format!("{name}-exchange.jsonl"))).unwrap();
        let rows: Vec<Value> = raw
            .lines()
            .map(|r| serde_json::from_str(r).unwrap())
            .collect();
        assert_eq!(
            rows.len(),
            v["samples"].as_array().unwrap().last().unwrap()["i"]
                .as_u64()
                .unwrap() as usize
        );
        exchange[name] = Value::Array(rows);
    }
    let html = include_str!("crossover.html")
        .replace("/*__EXCHANGE__*/{}", &exchange.to_string())
        .replace("__DATA__", &data);
    std::fs::write(dir.join("index.html"), html).unwrap();
}
