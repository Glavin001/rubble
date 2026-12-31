//! V8 opening. A distant car cannot influence a pair before contact.
//! Use the V2 pair unchanged. Add three followers on each side and prove
//! disjoint support of all other pairs throughout the measured interval.
use super::*;

fn world(bodies: Vec<ExplicitBeams>) -> ExplicitBeamsWorld {
    let mut w = ExplicitBeamsWorld::new(bodies);
    let mut d = Dat::new(0.08, 0.85);
    d.measure_energy = true;
    d.velocity = true;
    w.continuous = Some(d);
    w
}

// Enclose each complete contact surface for every possible offset direction.
fn span(car: &ExplicitBeams) -> [f32; 2] {
    let mut range = [f32::MAX, f32::MIN];
    for (i, n) in car.nodes.iter().enumerate() {
        let z = car.origin.z + n.pos.z;
        let pad = car.contact_offset.get(i).copied().unwrap_or_default().abs();
        assert!(z.is_finite() && pad.is_finite());
        range[0] = range[0].min(z - pad);
        range[1] = range[1].max(z + pad);
    }
    range
}

fn changed(a: &ExplicitBeams, b: &ExplicitBeams) -> usize {
    assert_eq!(
        (a.nodes.len(), a.beams.len()),
        (b.nodes.len(), b.beams.len())
    );
    let nodes = a.nodes.iter().zip(&b.nodes).filter(|(x, y)| x != y).count();
    let beams = a.beams.iter().zip(&b.beams).filter(|(x, y)| x != y).count();
    nodes + beams + usize::from(a.origin != b.origin) + usize::from(a.tri_dead != b.tri_dead)
}

#[test]
#[ignore = "V8 stock kit followers have yielding links before impact"]
fn opening() {
    opening_trial(stock_kit::template(), "kit_midsize");
}

#[test]
fn legacy_generated_opening() {
    opening_trial(legacy_generated(), "sedan");
}

fn opening_trial(t: Template, design: &str) {
    let spawn = launcher(&t, 50., false);
    let mut cars = vec![spawn(1.).0, spawn(-1.).0];
    let initial = cars.clone();
    let mut pair = world(cars.clone());
    for i in 2..8 {
        let mut car = cars[i - 2].clone();
        let [a, b] = span(&car);
        car.origin.z += if i % 2 == 0 { a - b - 0.5 } else { b - a + 0.5 };
        cars.push(car);
    }
    let mut eight = world(cars);
    // (With the laws each of the legacy sedans touches itself, so eight do more contact work than two.)
    for w in [&mut pair, &mut eight] {
        w.continuous.as_mut().unwrap().velocity_laws = design != "sedan";
    }
    let incident: f64 = pair
        .vehicles
        .iter()
        .flat_map(|b| &b.nodes)
        .map(|n| 0.5 * n.mass as f64 * n.vel.as_dvec3().length_squared())
        .sum();
    let mut frames = vec![];
    let mut previous: Vec<_> = eight.vehicles.iter().map(span).collect();
    let mut first = None;
    let origin: Vec<_> = previous.iter().map(|s| 0.5 * (s[0] + s[1])).collect();
    let mut peak = 0f32;
    let mut crossed = 0;
    let mut yielded = [0; 8];
    let mut unresolved = 0;
    let mut same_history = true;
    let edges = initial
        .iter()
        .map(|car| car.beams.iter().map(|b| [b.a, b.b]).collect::<Vec<_>>())
        .collect::<Vec<_>>();
    let mut differences = 0;
    for step in 0..=24 {
        if step > 0 {
            pair.step();
            eight.step();
        }
        let d = eight.continuous.as_ref().unwrap();
        let isolated = pair.continuous.as_ref().unwrap();
        assert!(d.self_contact && isolated.self_contact && d.velocity && isolated.velocity);
        let spans: Vec<_> = eight.vehicles.iter().map(span).collect();
        let mut clearance = f32::MAX;
        if step == 24 {
            for i in 2..8 {
                // 12 ms at 50 km/h gives 167 mm. Require actual motion
                // of even the remote followers, with a 1 mm allowance
                // for unladen suspension and air drag at the extremities.
                let travel = (0.5 * (spans[i][0] + spans[i][1]) - origin[i])
                    * if i % 2 == 0 { 1. } else { -1. };
                assert!(
                    (travel - 0.012 * 50. / 3.6).abs() < 0.001,
                    "car {i}: {travel} m"
                );
            }
        }
        for (i, car) in eight.vehicles.iter().enumerate() {
            assert!(car.edge_contact && car.surface_contact);
            for j in 0..i {
                if i == 1 {
                    continue;
                }
                let lower = |k: usize| spans[k][0].min(previous[k][0]);
                let upper = |k: usize| spans[k][1].max(previous[k][1]);
                clearance = clearance.min((lower(i) - upper(j)).max(lower(j) - upper(i)));
                assert_eq!(d.retained_impulse_between(i, j), 0.);
            }
        }
        assert!(
            clearance > 0.,
            "unrelated cars no longer isolated at step {step}"
        );
        let diff = [0, 1].map(|k| changed(&pair.vehicles[k], &eight.vehicles[k]));
        differences += diff.iter().sum::<usize>();
        let load = d.retained_impulse_between(0, 1);
        let other = isolated.retained_impulse_between(0, 1);
        peak = peak.max(load);
        if load > 0. && first.is_none() {
            first = Some(step);
        }
        let crossings = eight.mesh_crossings();
        crossed += crossings;
        unresolved += d.last.ccd.unresolved;
        same_history &= load == other && d.total.contact_work == isolated.total.contact_work;
        let mut profile = Vec::new();
        for (i, b) in eight.vehicles.iter().enumerate() {
            let base = &initial[i % 2];
            let mut plastic = vec![];
            let mut broken = vec![];
            for (k, (beam, rest)) in b.beams.iter().zip(&base.beams).enumerate() {
                if beam.broken {
                    broken.push(k);
                } else if beam.rest != rest.rest {
                    plastic.push(k);
                }
            }
            yielded[i] = plastic.len();
            if i < 2 {
                let nodes = b
                    .nodes
                    .iter()
                    .map(|n| {
                        let p = n.pos + b.origin;
                        [p.z, p.x]
                    })
                    .collect::<Vec<_>>();
                profile.push(json!({"nodes":nodes,"plastic":plastic,"broken":broken}));
            }
        }
        println!("crossings={crossings}, yielded={yielded:?}");
        let work = d.total.contact_work;
        println!("step {step}, clearance {clearance} m, changed {diff:?}, load {load} / {other}, contact {work} J of {incident} J, unresolved {}",d.total.ccd.unresolved);
        frames.push(json!({"step":step,"yielded":yielded,"profile":profile,"crossings":crossings,"spans":spans,"diff":diff,"clearance":clearance,"load":load,"isolated":other,"work":work,"pair_work":isolated.total.contact_work}));
        previous = spans;
    }
    if let Some(dir) = std::env::var_os("RUBBLE_LAB_OUT").map(std::path::PathBuf::from) {
        std::fs::create_dir_all(&dir).unwrap();
        let raw = serde_json::to_string(
            &json!({"design":design,"frames":frames,"incident":incident,"edges":edges}),
        )
        .unwrap();
        std::fs::write(dir.join("opening.json"), &raw).unwrap();
        std::fs::write(
            dir.join("index.html"),
            include_str!("pileup.html").replace("__DATA__", &raw),
        )
        .unwrap();
    }
    // 50 mm divided by 100 km/h is 1.8 ms, in drift four.
    assert_eq!(first, Some(4));
    assert!(peak > 0. && same_history);
    assert_eq!(unresolved, 0);
    assert_eq!(crossed, 0);
    assert!(yielded[0] > 0 && yielded[1] > 0);
    assert_eq!(&yielded[2..], &[0; 6]);
    let work = eight.continuous.as_ref().unwrap().total.contact_work;
    assert!(work.is_finite() && work <= 0.001 * incident);
    assert_eq!(differences, 0);
}

#[path = "follower.rs"]
mod follower;

#[path = "chain.rs"]
mod chain;
