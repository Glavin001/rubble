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
