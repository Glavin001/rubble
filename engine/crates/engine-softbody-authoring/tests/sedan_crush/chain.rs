//! Record the live continuation of V8-0. Keep observations up to any
//! failure so a long run can be inspected while it is still running.
use super::*;
use std::io::Write;

#[test]
#[ignore = "CPU integration recording; needs RUBBLE_LAB_OUT"]
fn eight_sedans() {
    record(stock_kit::template(), true, 8, false);
}

#[test]
#[ignore = "Vehicle Kit midsize pileup with the stock exported rig"]
fn eight_kit_midsize() {
    eight_sedans();
}

#[test]
#[ignore = "historical non-kit eight-car recording"]
fn legacy_generated_chain() {
    record(legacy_generated(), false, 8, false);
}

#[test]
#[ignore = "stock midsize free pair at 50 km/h each, needs RUBBLE_LAB_OUT"]
fn two_sedans() {
    record(stock_kit::template(), true, 2, false);
}

#[test]
#[ignore = "Stock eight-car chain without rigid impact projections"]
fn deformable_chain() {
    record(stock_kit::template(), true, 8, true);
}

fn record(t: Template, kit: bool, count: usize, strict: bool) {
    let dir = std::path::PathBuf::from(std::env::var_os("RUBBLE_LAB_OUT").expect("output path"));
    std::fs::create_dir_all(&dir).unwrap();
    let mut file = std::fs::File::create_new(dir.join("chain.jsonl")).unwrap();

    let spawn = launcher(&t, 50., false);
    let mut cars = vec![spawn(1.).0, spawn(-1.).0];
    let build = |cars| {
        let mut scene = world(cars);
        scene.continuous.as_mut().unwrap().require_deformable = strict;
        if strict { scene.enable_ledger(); }
        scene
    };
    let mut pair = (count == 8).then(|| build(cars.clone()));
    for i in 2..count {
        let mut car = cars[i - 2].clone();
        let [a, b] = span(&car);
        car.origin.z += if i % 2 == 0 { a - b - 0.5 } else { b - a + 0.5 };
        cars.push(car);
    }
    let rest = &cars[0];
    // Render from solver nodes, never the offset collision mesh. Keep
    // this sidecar separate so legacy audits stay byte-comparable.
    let mut poses =
        (kit || std::env::var_os("V8_PAINT").is_some()).then(|| poses::create(&dir, &cars));
    let incident: f64 = cars
        .iter()
        .flat_map(|v| &v.nodes)
        .map(|n| 0.5 * n.mass as f64 * n.vel.as_dvec3().length_squared())
        .sum();
    let faces: Vec<_> = rest.triangles.iter().map(|t| t.nodes).collect();
    let edges: Vec<_> = rest.beams.iter().map(|b| [b.a, b.b]).collect();
    assert!(cars.iter().all(|c| c
        .triangles
        .iter()
        .map(|t| t.nodes)
        .eq(faces.iter().copied())
        && c.beams.iter().map(|b| [b.a, b.b]).eq(edges.iter().copied())));
    let mut scene = build(cars.clone());
    if kit && !strict {
        scene.enable_ledger();
    }
    let mut touched = [[false; 8]; 8];
    let mut prev_work = 0.;
    const END: usize = 600;
    let mut header = json!({"faces":faces,"edges":edges,"incident":incident,"end":END,"hz":2000});
    if strict {
        header["require_deformable"] = json!(true);
    }
    if kit {
        header["design"] = json!("kit_midsize");
    }
    writeln!(file, "{header}").unwrap();
    for step in 0..=END {
        if step > 0 {
            scene.step();
            if let Some(p) = &mut pair {
                p.step();
            }
        }
        let d = scene.continuous.as_ref().unwrap();
        assert!(d.velocity && d.self_contact);
        let mut new = Vec::new();
        let mut impulses = Vec::new();
        for (i, row) in touched[..count].iter_mut().enumerate() {
            for (j, seen) in row.iter_mut().enumerate().take(i) {
                let load = d.retained_impulse_between(i, j);
                if load > 0. {
                    impulses.push((i, j, load));
                    if !*seen {
                        new.push((i, j));
                        *seen = true;
                    }
                    if i >= 2 {
                        pair = None;
                    }
                }
            }
        }
        let matches = pair.as_ref().map(|p| {
            let other = p.continuous.as_ref().unwrap();
            // Followers can have their own self-contact before touching
            // the pair. Compare both cars' work independently, keeping the
            // eight-car work in the whole-scene ledger check below.
            let same_work = if strict && step > 0 {
                scene.ledger.as_ref().unwrap().continuous_by_vehicle[..2]
                    == p.ledger.as_ref().unwrap().continuous_by_vehicle[..]
            } else {
                other.total.contact_work == d.total.contact_work
            };
            (0..2).all(|i| changed(&scene.vehicles[i], &p.vehicles[i]) == 0)
                && same_work
                && other.retained_impulse_between(0, 1) == d.retained_impulse_between(0, 1)
        });
        let capture = poses::capture(
            step,
            !new.is_empty(),
            if kit {
                d.total.contact_work - prev_work
            } else {
                0.
            },
        );
        if let Some(out) = poses.as_mut().filter(|_| capture) {
            poses::write(out, step, &scene.vehicles);
        }
        let mut bodies = vec![];
        for (car, base) in scene.vehicles.iter().zip(&cars) {
            assert!(car.edge_contact && car.surface_contact);
            let mut plastic = vec![];
            let mut broken = vec![];
            for (k, (b, r)) in car.beams.iter().zip(&base.beams).enumerate() {
                if b.broken {
                    broken.push(k);
                } else if b.rest != r.rest {
                    plastic.push(k);
                }
            }
            let mut profile = json!({"set":plastic.len(),"broken":broken.len(),"span":span(car)});
            if capture {
                let xyz: Vec<_> = contact_surface_positions(car)
                    .into_iter()
                    .map(|p| (car.origin + p).to_array())
                    .collect();
                let retired: Vec<_> = car
                    .tri_dead
                    .iter()
                    .enumerate()
                    .filter_map(|(k, &x)| x.then_some(k))
                    .collect();
                profile["mesh"] =
                    json!({"xyz":xyz,"retired":retired,"set":plastic,"broken":broken});
            }
            bodies.push(profile);
        }
        let crossings = scene.mesh_crossings();
        let work = d.total.contact_work;
        assert!(work.is_finite());
        if kit && step > 0 {
            let st = d.last.ccd;
            let check = scene.ledger.as_ref().unwrap().w_continuous;
            println!(
                "phase {}",
                json!({"step":step,"delta":work-prev_work,"work":work,"rows":st.work_rows,"zones":st.work_zones,"count":st.zones,"rigid_count":st.rigid_projections,"nodes":st.zone_nodes,"independent":check})
            );
        }
        writeln!(file,"{}",json!({"step":step,"cars":bodies,"new":new,"impulses":impulses,"matches":matches,"crossings":crossings,"unresolved":d.last.ccd.unresolved,"work":work,"delta":work-prev_work})).unwrap();
        if step % 20 == 0 || !new.is_empty() {
            println!("step {step} new {new:?}, crossings {crossings}, work {work:.1} J, isolated {matches:?}");
        }
        if strict && step > 0 {
            assert_eq!(
                (crossings, d.last.ccd.unresolved, d.total.ccd.rigid_projections),
                (0, 0, 0), "step {step}"
            );
            assert_ne!(matches, Some(false), "step {step}: remote followers changed contact");
            let ledger = scene.ledger.as_ref().unwrap();
            assert_eq!(ledger.continuous_by_vehicle.len(), count);
            assert!((ledger.continuous_by_vehicle.iter().sum::<f64>() - work).abs() < 1e-6);
            assert!((ledger.w_continuous - work).abs() < 1e-6);
            assert!(work - prev_work <= 0.0001, "step {step}: gained {} J", work - prev_work);
        }
        prev_work = work;
    }
    if strict {
        // Do not prescribe a particular neighbour or impact order.
        // The replay audit also verifies causal connectivity.
        let missing: Vec<_> = (0..count)
            .filter(|&i| !(0..count).any(|j| touched[i][j] || touched[j][i]))
            .collect();
        assert!(missing.is_empty(), "no retained impulse for cars {missing:?}");
    }
}

/// Fixed opening window from the historical 500 mm queue. The full
/// chain independently finds the first follower impulse for each solver.
/// Compare each impulse phase to the separately integrated ledger.
#[test]
#[ignore = "V8 work audit until the first follower"]
fn before_followers() {
    pair_work(false, false, false, false)
}

#[test]
#[ignore = "V8 work audit with independent settled rows"]
fn isolated_work() {
    pair_work(true, false, false, false)
}

#[test]
#[ignore = "V8 work audit with zero-thickness surface returns"]
fn surface_return_work() {
    pair_work(false, true, false, false)
}

#[test]
#[ignore = "V8 work audit with sparse impulse exchange"]
fn exchange_work() {
    pair_work(false, false, true, false)
}

#[path = "projection_work.rs"]
mod projection_work;

/// Same fixture and checks, but stop at the first residual that would
/// otherwise force a rigid velocity on a deformable contact group.
#[test]
#[ignore = "V8 qualification without rigid impact zones"]
fn deformable_before_followers() {
    pair_work(false, false, false, true)
}

fn pair_work(isolate: bool, surface: bool, exchange: bool, strict: bool) {
    opening_work(stock_kit::template(), 50., isolate, surface, exchange, strict)
}

#[test]
fn legacy_deformable_opening() {
    opening_work(legacy_generated(), 50., false, false, false, true);
}

/// Same opening as production_reverse before either motor is commanded.
/// Keep the full 143 steps and the independent work and geometry checks.
#[test]
fn deformable_high_speed_opening() {
    opening_work(stock_kit::template(), 100., false, false, false, true);
}

fn opening_work(t: Template, kmh: f32, isolate: bool, surface: bool, exchange: bool, strict: bool) {
    let spawn = launcher(&t, kmh, false);
    let mut pair = world(vec![spawn(1.).0, spawn(-1.).0]);
    pair.enable_ledger();
    let dat = pair.continuous.as_mut().unwrap();
    dat.isolate_settled_contacts(isolate);
    dat.exchange_impulses(exchange);
    dat.trace_rigid_zones(true);
    dat.require_deformable = strict;
    dat.surface_impacts = surface;
    if surface {
        assert!(pair
            .vehicles
            .iter()
            .all(|v| v.contact_offset.iter().all(|&x| x == 0.)));
    }
    let incident: f64 = pair
        .vehicles
        .iter()
        .flat_map(|v| &v.nodes)
        .map(|n| 0.5 * n.mass as f64 * n.vel.as_dvec3().length_squared())
        .sum();
    let mut prev = 0.;
    assert!(incident.is_finite() && incident > 0.);
    let mut first_load = None;
    let mut peak = 0_f64;
    let mut minimum = 0_f64;
    for step in 1..=143 {
        pair.step();
        let d = pair.continuous.as_ref().unwrap();
        let st = d.last.ccd;
        let w = d.total.contact_work;
        let gain = w - prev;
        let load = d.retained_impulse_between(0, 1);
        assert!(load.is_finite() && w.is_finite());
        if load > 0. {
            first_load.get_or_insert(step);
        }
        minimum = minimum.min(w);
        let independent = pair.ledger.as_ref().unwrap().w_continuous;
        let zones = d.rigid_zone_trace();
        assert_eq!(st.rigid_projections, zones.len() as u64);
        if strict {
            assert_eq!(d.total.ccd.rigid_projections, 0);
            assert!(
                pair.vehicles.iter().all(|v| v.ground_lift.iter().all(|&dy| dy == 0.)),
                "step {step} used a ground position correction outside the contact solve"
            );
        }
        let unsettled: Vec<_> = d.unsettled_rows().iter().map(|r| {
            json!({"nodes": r.nodes, "impulse_ns": r.impulse_ns, "residual_mps": r.residual_mps})
        }).collect();
        let rigid: f64 = zones.iter().map(|z| z.increment()).sum();
        let biggest = zones
            .iter()
            .max_by(|a, b| a.increment().total_cmp(&b.increment()))
            .map(|z| (z.round, z.members.len(), z.increment()));

        peak = peak.max(gain);
        let positive = st.largest_row_gain.map(|g| json!({
            "nodes":g.row.nodes, "weights":g.row.weights, "normal":g.row.normal,
            "pre":g.row.pre, "free":g.free_speed, "post":g.row.post, "prior":g.row.prior,
            "start_gap":g.start_gap, "clearance":g.clearance,
            "impulse_ns":g.row.impulse, "work_j":g.row.work,
        }));
        let loss = st
            .largest_loss
            .map(|l| json!([l.nodes, l.weights, l.pre, l.post, l.work, l.impulse]));
        println!(
            "phase {}",
            json!({"step":step,"delta":gain,"work":w,"rows":st.work_rows,"zones":st.work_zones,"count":st.zones,"rigid_count":st.rigid_projections,"nodes":st.zone_nodes,"worst":loss,"positive_row":positive,"load":load,"independent":independent,"rigid":rigid,"unsettled":unsettled,"projection":projection_work::audit(zones),"biggest":biggest,"exact":st.exact,"big":st.exact_big})
        );
        assert!(d.velocity && d.self_contact);
        assert_eq!((pair.mesh_crossings(), st.unresolved), (0, 0));
        assert!((w - independent).abs() < 0.01);
        assert!((gain - st.work_rows - st.work_zones).abs() < 0.01);
        prev = w;
    }
    assert!(first_load.is_some(), "no impulse exchanged between cars");
    assert!(
        peak <= 0.0001 && minimum.is_finite(),
        "peak {peak} J; minimum {minimum} J; total {prev} J of {incident} J"
    );
    assert_eq!(
        pair.continuous.as_ref().unwrap().total.ccd.rigid_projections, 0,
        "rigid projections disqualify the opening pair"
    );
}

#[test]
fn first_skin_contact() {
    skin_contact(4, false, false, false);
}

#[test]
#[ignore = "V8 offset checks beyond first contact"]
fn skin_compression() {
    skin_contact(36, false, false, false);
}

#[test]
#[ignore = "V8 stock kit has no retired contact triangles by 9 ms"]
fn torn_skin_first_release() {
    skin_contact(18, true, true, false);
}

#[test]
#[ignore = "V8 beyond first release, check edge reactions alone"]
fn edge_normal_compression() {
    skin_contact(36, true, false, false);
}

#[test]
#[ignore = "V8 beyond first release, check the complete offset surface"]
fn torn_skin_compression() {
    skin_contact(36, true, true, false);
}

#[test]
#[ignore = "V8 stalled contact refinement with high precision accumulation"]
fn refined_skin_compression() {
    skin_contact(36, true, true, true);
}

fn skin_contact(last: usize, normal: bool, bind: bool, refine: bool) {
    skin_trial(stock_kit::template(), last, normal, bind, refine, false);
}

#[test]
fn legacy_generated_skin_contact() {
    skin_trial(legacy_generated(), 4, false, false, false, true);
    skin_trial(legacy_generated(), 18, true, true, false, true);
}

fn skin_trial(t: Template, last: usize, normal: bool, bind: bool, refine: bool, offset: bool) {
    let spawn = launcher(&t, 50., false);
    let mut pair = world(vec![spawn(1.).0, spawn(-1.).0]);
    pair.continuous
        .as_mut()
        .unwrap()
        .moving_surface_contact(true);
    pair.continuous.as_mut().unwrap().velocity_laws = !offset; // Offset skins cut with the laws: a known limit, v1-evidence V8.
    pair.continuous.as_mut().unwrap().track_feature_entry(true);
    pair.continuous.as_mut().unwrap().search_moving_skin(bind);
    if refine {
        let dat = pair.continuous.as_mut().unwrap();
        dat.refine_stalled_contacts(true);
        dat.precise_velocity(true);
    }
    pair.continuous
        .as_mut()
        .unwrap()
        .normal_edge_impulse(normal);
    if bind {
        for car in &mut pair.vehicles {
            car.follow_torn_skin();
        }
    }
    let incident: f64 = pair
        .vehicles
        .iter()
        .flat_map(|v| &v.nodes)
        .map(|n| 0.5 * n.mass as f64 * n.vel.as_dvec3().length_squared())
        .sum();
    let mut capture = std::env::var_os("V8_SKIN_OUT")
        .filter(|_| last == 36)
        .map(|path| {
            let dir = std::path::PathBuf::from(path);
            std::fs::create_dir_all(&dir).unwrap();
            let name = if bind {
                "bound"
            } else if normal {
                "normal"
            } else {
                "entry"
            };
            std::fs::File::create_new(dir.join(format!("{name}.jsonl"))).unwrap()
        });
    if capture.is_some() && bind {
        pair.continuous.as_mut().unwrap().trace_rigid_zones(true);
    }
    let mut retirements = 0;
    let mut jump = 0_f32;
    pair.enable_ledger();
    let mut cuts = 0;
    let mut prev = 0.;
    let mut gain = 0_f64;
    for step in 1..=last {
        let old = (bind || capture.is_some()).then(|| pair.vehicles.clone());
        pair.step();
        // Change topology only. Evaluate both skins on the same nodal pose
        // after this drift, when the beam pass processes the break.
        let mut retired = 0;
        let mut jumps = Vec::new();
        let mut delta = 0_f32;
        if let Some(mut old) = old {
            for (i, (before, after)) in old.iter_mut().zip(&pair.vehicles).enumerate() {
                if before.tri_dead == after.tri_dead {
                    continue;
                }
                retired += before
                    .tri_dead
                    .iter()
                    .zip(&after.tri_dead)
                    .filter(|(a, b)| a != b)
                    .count();
                before.nodes.clone_from(&after.nodes);
                before.origin = after.origin;
                let a = contact_surface_positions(before);
                let b = contact_surface_positions(after);
                let mut sampled = std::collections::BTreeSet::new();
                for (t, face) in after.triangles.iter().enumerate() {
                    if after.tri_dead[t]
                        || after.tri_anti_only(t)
                        || !after.tri_outer.get(t).copied().unwrap_or(true)
                    {
                        continue;
                    }
                    for k in face.nodes {
                        let (from, to) = (a[k as usize], b[k as usize]);
                        delta = delta.max(from.distance(to));
                        if capture.is_some() && from != to && sampled.insert(k) {
                            jumps.push((i, k, (from + after.origin).to_array()));
                        }
                    }
                }
            }
            if retired > 0 {
                retirements += retired;
                jump = jump.max(delta);
                println!("retirement {step}, {retired} faces, jump {delta} m");
            }
        }
        let d = pair.continuous.as_ref().unwrap();
        let hits = super::follower::intersections(&pair.vehicles[0], &pair.vehicles[1], None);
        cuts += hits.len();
        if let Some(file) = &mut capture {
            let poses: Vec<_> = pair
                .vehicles
                .iter()
                .map(|car| {
                    contact_surface_positions(car)
                        .into_iter()
                        .map(|p| (p + car.origin).to_array())
                        .collect::<Vec<_>>()
                })
                .collect();
            let faces: Vec<_> = pair
                .vehicles
                .iter()
                .map(|car| {
                    car.triangles
                        .iter()
                        .enumerate()
                        .filter_map(|(t, tri)| {
                            (!car.tri_torn(t)
                                && !car.tri_anti_only(t)
                                && tri.nodes.iter().all(|&k| !car.is_retired(k as usize)))
                            .then_some(tri.nodes)
                        })
                        .collect::<Vec<_>>()
                })
                .collect();
            let mut record = json!({"design":"kit_midsize","step":step,"faces":faces,"before":jumps,"xyz":poses,"hits":hits,"retired":retired,
                "jump_mm":1000.*delta,"work":d.total.contact_work,"incident":incident});
            if bind {
                // Position is the structural node at the end of the step.
                // Record every projection, including repeats on the same node.
                let groups: Vec<_> = d
                    .rigid_zone_trace()
                    .iter()
                    .map(|z| {
                        let members: Vec<_> = z.members.iter().map(|m| {
                            (m.body, m.node, m.mass, m.velocities.map(|v| v.to_array()))
                        }).collect();
                        let points: Vec<_> = z.members.iter().map(|m| {
                            let car = &pair.vehicles[m.body];
                            (car.origin + car.nodes[m.node as usize].pos).to_array()
                        }).collect();
                        json!({"round":z.round, "members":members, "points":points, "work":z.increment()})
                    })
                    .collect();
                record["refined"] = json!(refine);
                record["contact"] = json!({"groups":groups, "rows":d.last.ccd.work_rows,
                    "zones":d.last.ccd.work_zones});
            }
            writeln!(file, "{record}").unwrap();
        }
        println!(
            "step {step} · {} cuts · {} J including {} J moving · largest {:?}",
            hits.len(),
            d.total.contact_work,
            d.moving_surface_work(),
            d.last.ccd.largest_loss
        );
        for hit in hits.iter().take(4) {
            println!(
                "edge {} {} face {} mm {}",
                hit["edge_car"], hit["edge"], hit["face"], hit["plane_mm"]
            );
        }
        if step <= 4 {
            assert_eq!(d.retained_impulse_between(0, 1) > 0., step == 4);
        }
        if step == 4 {
            // The kit uses bare vertices. Its contact must be charged to
            // ordinary CCD. The offset sedan separately exercises skin work.
            assert!(d.total.contact_work < 0.);
            if offset {
                assert!(d.moving_surface_work() < 0.);
            } else {
                assert!(pair
                    .vehicles
                    .iter()
                    .all(|v| v.contact_offset.iter().all(|&x| x == 0.)));
                assert_eq!(d.moving_surface_work(), 0.);
            }
        }
        gain = gain.max(d.total.contact_work - prev);
        prev = d.total.contact_work;
        assert_eq!((pair.mesh_crossings(), d.last.ccd.unresolved), (0, 0));
        assert!((d.total.contact_work - pair.ledger.as_ref().unwrap().w_continuous).abs() < 0.01);
    }
    if bind {
        assert!(
            retirements > 0 && jump < 1e-6,
            "{retirements} releases, max jump {jump} m"
        );
    }
    assert!(
        cuts == 0 && gain <= 0.0001 && prev.is_finite(),
        "{cuts} cuts, peak gain {gain} J, work {prev} J of {incident} J"
    );
}
