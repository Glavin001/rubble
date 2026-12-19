//! Record the live continuation of V8-0. Keep observations up to any
//! failure so a long run can be inspected while it is still running.
use super::*;
use std::io::Write;

#[test]
#[ignore = "CPU integration recording; needs RUBBLE_LAB_OUT"]
fn eight_sedans() {
    let dir = std::path::PathBuf::from(std::env::var_os("RUBBLE_LAB_OUT").expect("output path"));
    std::fs::create_dir_all(&dir).unwrap();
    let mut file = std::fs::File::create_new(dir.join("chain.jsonl")).unwrap();
    let t = template("sedan").unwrap();
    let spawn = launcher(&t, 50., false);
    let mut cars = vec![spawn(1.).0, spawn(-1.).0];
    let mut pair = Some(world(cars.clone()));
    for i in 2..8 {
        let mut car = cars[i - 2].clone();
        let [a, b] = span(&car);
        car.origin.z += if i % 2 == 0 { a - b - 0.5 } else { b - a + 0.5 };
        cars.push(car);
    }
    let rest = &cars[0];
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
    let mut scene = world(cars.clone());
    let mut touched = [[false; 8]; 8];
    let mut prev_work = 0.;
    const END: usize = 600;
    writeln!(
        file,
        "{}",
        json!({"faces":faces,"edges":edges,"incident":incident,"end":END,"hz":2000})
    )
    .unwrap();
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
        for (i, row) in touched.iter_mut().enumerate() {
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
            (0..2).all(|i| changed(&scene.vehicles[i], &p.vehicles[i]) == 0)
                && other.total.contact_work == d.total.contact_work
                && other.retained_impulse_between(0, 1) == d.retained_impulse_between(0, 1)
        });
        let capture = step % 4 == 0 || !new.is_empty();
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
        writeln!(file,"{}",json!({"step":step,"cars":bodies,"new":new,"impulses":impulses,"matches":matches,"crossings":crossings,"unresolved":d.last.ccd.unresolved,"work":work,"delta":work-prev_work})).unwrap();
        if step % 20 == 0 || !new.is_empty() {
            println!("step {step} new {new:?}, crossings {crossings}, work {work:.1} J, isolated {matches:?}");
        }
        prev_work = work;
    }
}

/// The last isolated sample in the 500 mm queue is step 132.
/// Compare each impulse phase to the separately integrated ledger.
#[test]
#[ignore = "V8 work audit until the first follower"]
fn before_followers() {
    pair_work(false)
}

#[test]
#[ignore = "V8 work audit with independent settled rows"]
fn isolated_work() {
    pair_work(true)
}

fn pair_work(isolate: bool) {
    let t = template("sedan").unwrap();
    let spawn = launcher(&t, 50., false);
    let mut pair = world(vec![spawn(1.).0, spawn(-1.).0]);
    pair.enable_ledger();
    pair.continuous.as_mut().unwrap().isolate_settled_contacts(isolate);
    let incident: f64 = pair
        .vehicles
        .iter()
        .flat_map(|v| &v.nodes)
        .map(|n| 0.5 * n.mass as f64 * n.vel.as_dvec3().length_squared())
        .sum();
    let mut prev = 0.;
    let mut peak = 0_f64;
    for step in 1..=132 {
        pair.step();
        let d = pair.continuous.as_ref().unwrap();
        let st = d.last.ccd;
        let w = d.total.contact_work;
        let gain = w - prev;
        peak = peak.max(gain);
        let loss = st
            .largest_loss
            .map(|l| json!([l.nodes, l.weights, l.pre, l.post, l.work, l.impulse]));
        println!(
            "phase {}",
            json!({"step":step,"delta":gain,"work":w,"rows":st.work_rows,"zones":st.work_zones,"count":st.zones,"nodes":st.zone_nodes,"worst":loss})
        );
        assert!(d.velocity && d.self_contact);
        assert_eq!((pair.mesh_crossings(), st.unresolved), (0, 0));
        assert!((w - pair.ledger.as_ref().unwrap().w_continuous).abs() < 0.01);
        prev = w;
    }
    assert!(
        peak <= 0.0001 && prev >= -0.05 * incident,
        "peak {peak} J; total {prev} J of {incident} J"
    );
}

#[test]
fn first_skin_contact() {
    skin_contact(4);
}

#[test]
#[ignore = "V8 offset checks beyond first contact"]
fn skin_compression() {
    skin_contact(36);
}

fn skin_contact(last: usize) {
    let t = template("sedan").unwrap();
    let spawn = launcher(&t, 50., false);
    let mut pair = world(vec![spawn(1.).0, spawn(-1.).0]);
    pair.continuous
        .as_mut()
        .unwrap()
        .moving_surface_contact(true);
    pair.continuous.as_mut().unwrap().track_feature_entry(true);
    pair.enable_ledger();
    let mut cuts = 0;
    let mut prev = 0.;
    let mut gain = 0_f64;
    for step in 1..=last {
        pair.step();
        let d = pair.continuous.as_ref().unwrap();
        let hits = super::follower::intersections(&pair.vehicles[0], &pair.vehicles[1], None);
        cuts += hits.len();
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
            assert!(d.moving_surface_work() < 0.);
        }
        gain = gain.max(d.total.contact_work - prev);
        prev = d.total.contact_work;
        assert_eq!((pair.mesh_crossings(), d.last.ccd.unresolved), (0, 0));
        assert!((d.total.contact_work - pair.ledger.as_ref().unwrap().w_continuous).abs() < 0.01);
    }
    assert!(
        cuts == 0 && gain <= 0.0001,
        "{cuts} cuts, peak gain {gain} J"
    );
}
