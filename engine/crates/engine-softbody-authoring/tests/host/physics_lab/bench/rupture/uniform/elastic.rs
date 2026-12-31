//! Frictionless elastic surface limit, independent of the tensile law.
//! This trial does not select a new default for steel.
use super::*;
use engine_softbody::torn_patch::TornProbe;

fn launch(stock: &ExplicitBeams, x: f32, speed: f32, gap: Option<f32>) -> ExplicitBeamsWorld {
    let mut tool = puncture::punch(x, 0.026, speed);
    if let Some(gap) = gap {
        let shift = gap - tool.nodes[0].pos.z;
        for n in &mut tool.nodes {
            n.pos.z += shift;
        }
    }
    let mut w = world(vec![stock.clone(), tool], Quat::IDENTITY);
    elastic_surface(&mut w);
    w
}

#[test]
fn isolated_tip_impulse() {
    // At the left lane x = -135 mm, y = 26 mm on the triangle
    // (-200,0), (-100,0), (-100,100). Gravity translates all four
    // participants in-plane equally. No initial spring strain or slip.
    let stock = sheet();
    for (x, ids) in [(-0.135, [22, 23, 30]), (0.135, [26, 25, 32])] {
        let mut w = launch(&stock, x, 15., Some(0.002));
        let mut probe = TornProbe::new(&w).unwrap();
        probe.step_truss(&mut w).unwrap();
        let weights = [0.35_f64, 0.39, 0.26];
        let inverse = 1. / 0.005 + weights.iter().map(|b| b * b / 0.1).sum::<f64>();
        let expected = 2. * 15. / inverse;
        let j = 0.005 * (f64::from(w.vehicles[1].nodes[0].vel.z) + 15.);
        eprintln!(
            "V7 x={x} tip J={j} expected {expected}, work {} J, impulses {:?}",
            total_contact_work(&w),
            ids.map(|i| 0.1 * w.vehicles[0].nodes[i].vel.z)
        );
        // Also integrate normal KE over the entire tool and panel,
        // independently of contact bookkeeping and the receiving row.
        let normal_energy = w
            .vehicles
            .iter()
            .flat_map(|s| &s.nodes)
            .map(|n| 0.5 * f64::from(n.mass) * f64::from(n.vel.z).powi(2))
            .sum::<f64>();
        assert!((normal_energy - 0.5 * 15. * 15.).abs() < 0.0001);
        assert!((j - expected).abs() < 1e-6);
        for (i, b) in ids.into_iter().zip(weights) {
            assert!((0.1 * f64::from(w.vehicles[0].nodes[i].vel.z) + expected * b).abs() < 1e-6);
        }
        assert!(total_contact_work(&w).abs() < 0.0001);
    }
}

#[test]
fn reject_an_unhandled_response_before_stepping() {
    let stock = sheet();
    for (truss, surface, e) in [(false, true, 1.), (true, false, 1.), (true, true, 1.01)] {
        let mut w = launch(&stock, -0.135, 15., None);
        let dat = w.continuous.as_mut().unwrap();
        dat.surface_impacts = surface;
        dat.velocity_restitution = e;
        let mut f = TornProbe::new(&w).unwrap();
        let step = w.steps;
        let response = if truss {
            f.step_truss(&mut w)
        } else {
            f.step(&mut w)
        };
        assert_eq!(
            response.unwrap_err(),
            "expected uninterrupted DAT velocity trial"
        );
        assert_eq!(step, w.steps);
        assert_eq!(total_contact_work(&w), 0.);
    }
}

#[test]
fn local_tensile_onset() {
    // Run through the first loss of tensile support only. The work
    // budget and the following coupled strike are separate gates below.
    let stock = sheet();
    for x in [-0.135, 0.135] {
        let mut w = launch(&stock, x, 15., None);
        let mut probe = TornProbe::new(&w).unwrap();
        let mut audit = skin::Audit::with_area(&stock, 360_000.);
        let mut hit = None;
        let mut yielded = None;
        let mut torn = false;
        let mut worst = (0, 0.);
        let mass = totals(&w).0;
        for tick in 1..=180 {
            // Prior yield matters here. Compression followed by
            // re-extension can harden beyond the monotone 66 N bound.
            let yield_n: Vec<_> = w.vehicles[0].beams.iter().map(|b| b.tt).collect();
            let work = total_contact_work(&w);
            assert!(probe.step_truss(&mut w).unwrap().is_none());
            let dw = total_contact_work(&w) - work;
            if dw < worst.1 {
                worst = (tick, dw);
            }
            assert!(dw <= 0.0001, "contact supplied {dw} J");
            let stats = &w.continuous.as_ref().unwrap().total.ccd;
            assert_eq!(stats.unresolved, 0);
            if stats.hits > 0 {
                hit.get_or_insert(tick);
            }
            let s = &w.vehicles[0];
            assert_eq!(totals(&w).0, mass);
            let skin = audit.with_patches(s, probe.patches());
            assert_eq!(puncture::tool_crossings(&w, &skin), 0);
            if s.beams.iter().any(|b| b.rest > b.rest0 + 1e-6) {
                yielded.get_or_insert(tick);
            }
            for (b, threshold) in s.beams.iter().zip(yield_n) {
                let (a, c) = (b.a as usize, b.b as usize);
                let (u, v) = (stock.nodes[a].pos, stock.nodes[c].pos);
                let length = s.nodes[a].pos.distance(s.nodes[c].pos);
                // Only the permanent part counts. Subtract the elastic
                // extension F_y/K before testing 32% plastic expansion.
                let ceiling = u.distance(v) * 1.32;
                assert!(threshold >= 50. && b.k == 100_000.);
                let free_length = length - threshold / 100_000.;
                if !b.broken {
                    assert!(free_length <= ceiling + 1e-7, "missed release {a}-{c}");
                    continue;
                }
                assert!((b.rest - ceiling).abs() < 1e-6);
                assert!(free_length > ceiling + 1e-7);
                eprintln!(
                    "yield {threshold} N, permanent length {free_length} m, limit {ceiling} m"
                );
                let mid = (u + v) * 0.5;
                let distance = mid.distance(Vec3::new(x, 0.026, 0.));
                assert!(distance <= 0.1);
                assert!(matches!((hit,yielded),(Some(h @ 17..=22),Some(y)) if h<=y && y<tick));
                eprintln!("V7 lane {x} m, tear {a}-{c} at step {tick}, {distance} m off aim, work {} J, largest loss {worst:?}",total_contact_work(&w));
                torn = true;
            }
            if torn {
                break;
            }
        }
        assert!(torn);
    }
}

fn paired(speed: f32) {
    let stock = sheet();
    let folder = std::env::var_os("RUBBLE_LAB_OUT")
        .filter(|_| speed > 1.)
        .map(std::path::PathBuf::from);
    let mut lanes = vec![];
    let mut failures = vec![];
    for x in [-0.135, 0.135] {
        let start = failures.len();
        let mut trace = folder.as_ref().map(|_| replay::Trace::default());
        let result = trial(
            stock.clone(),
            false,
            "Elastic surface trial",
            x,
            speed,
            false,
            true,
            trace.as_mut(),
        );
        match &result {
            Ok(r) => {
                for c in &r.checks {
                    if c.label == "Total contact work" {
                        eprintln!("V7 lane {x}, {speed} m/s, work {} J", c.value);
                    }
                    if !c.pass {
                        failures.push(format!("{x} m, {} {} {}", c.label, c.value, c.unit));
                    }
                }
            }
            Err(err) => failures.push(format!("{x} m, {err}")),
        }
        if let Some(trace) = trace {
            lanes.push(trace.finish(x, result.as_ref().err(), &failures[start..]));
        }
    }
    if let Some(folder) = folder {
        replay::save(&folder, lanes, speed);
    }
    for failure in &failures {
        println!("FAIL V7 {failure}");
    }
    assert!(failures.is_empty());
}

#[test]
fn light_control() {
    paired(0.6);
}

#[test]
#[ignore = "Full elastic trial needs coupled punch / retained-sector impact and work closure"]
fn hard_trial() {
    paired(15.);
}

#[test]
fn released_material_receives_two_impulses() {
    let stock = sheet();
    for x in [-0.135, 0.135] {
        let mut w = launch(&stock, x, 15., None);
        // The contact that velocity contact replaced (`Dat::velocity_laws`).
        w.continuous.as_mut().unwrap().velocity_laws = false;
        let mut probe = TornProbe::new(&w).unwrap();
        let mut audit = skin::Audit::with_area(&stock, 360_000.);
        let mut contacts = 0;
        for tick in 1..=180 {
            let prior = total_contact_work(&w);
            assert!(probe.step_truss(&mut w).unwrap().is_none());
            let s = &w.vehicles[0];
            let skin = audit.with_patches(s, probe.patches());
            assert_eq!(puncture::tool_crossings(&w, &skin), 0);
            assert_eq!(sector_crossings(&w, &probe), 0);
            for hit in probe.truss_strikes() {
                eprintln!(
                    "V7 x={x} tick {tick} face {} sector {:?} J={} N s, ΔK={} J, midpoint={} J",
                    hit.face, hit.sector, hit.impulse_ns, hit.work_j, hit.midpoint_j
                );
                assert!(hit.work_j <= 1e-9 && hit.midpoint_j <= 1e-9);
                assert!(hit.impulse_ns > 0. && (0.0..=1.0).contains(&hit.fraction));
                if hit.sector.is_some() {
                    assert!(s.tri_breaks[hit.face][..3]
                        .iter()
                        .any(|&j| s.beams[j as usize].broken));
                    contacts += 1;
                }
            }
            if !probe.truss_strikes().is_empty() {
                let predicted = probe
                    .truss_strikes()
                    .iter()
                    .map(|h| h.midpoint_j)
                    .sum::<f64>();
                assert!((total_contact_work(&w) - prior - predicted).abs() <= 0.0001);
            }
            if contacts >= 2 {
                break;
            }
        }
        assert!(contacts >= 2);
    }
}
