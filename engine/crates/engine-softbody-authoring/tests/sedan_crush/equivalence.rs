//! Which part of the mirror/plane equivalence stops working at the
//! first reload of a bumper point with a turning surface offset?
use super::*;

// Same position roundoff allowance as the independent projection checks.
const DV: f32 = 2. * 4. * f32::EPSILON / STEP;

fn setup(t: &Template) -> (ExplicitBeamsWorld, ExplicitBeamsWorld) {
    let spawn = launcher(t, 50., true);
    let mut wall = approach(spawn(1.).0, face(0));
    let mut pair = approach(spawn(1.).0, spawn(-1.).0);
    for w in [&mut wall, &mut pair] {
        let d = w.continuous.as_mut().unwrap();
        // (The turning-support response gives up a step in which a car also touches itself, which
        // the laws find.)
        d.velocity_laws = false;
        d.support_projection = true;
        d.support_rotation = true;
        d.measure_energy = true;
    }
    (wall, pair)
}

fn unopposed(w: &ExplicitBeamsWorld) -> ExplicitBeamsWorld {
    let mut free = w.clone();
    free.vehicles[1].origin.z += 100.;
    free.step();
    assert_eq!(
        free.continuous.as_ref().unwrap().total.contact_work,
        w.continuous.as_ref().unwrap().total.contact_work
    );
    free
}

fn compare(
    t: &Template,
    phase: &str,
    step: usize,
    wall: &ExplicitBeamsWorld,
    pair: &ExplicitBeamsWorld,
) {
    let a = &wall.vehicles[0];
    for (side, b) in pair.vehicles.iter().enumerate() {
        let sign = Vec3::new(1., 1., 1. - 2. * side as f32);
        assert_eq!(a.nodes.len(), b.nodes.len());
        let (i, dv) = a
            .nodes
            .iter()
            .zip(&b.nodes)
            .enumerate()
            .map(|(i, (x, y))| {
                let delta = x.vel.distance(y.vel * sign);
                assert!(delta.is_finite());
                (i, delta)
            })
            .max_by(|a, b| a.1.total_cmp(&b.1))
            .unwrap();
        println!(
            "step {step} {phase} car {side} maximum velocity difference {} {dv:.7} m/s",
            t.desc.nodes[i].name
        );
        if dv > DV {
            println!("FAIL {phase} at {:.1} ms, {} differs by {dv:.6} m/s for car {side} (limit {DV:.6})", step as f32 * STEP * 1000., t.desc.nodes[i].name);
        }
        assert!(
            dv <= DV,
            "step {step} {phase}, {} wall {:?}, reflected pair {:?}",
            t.desc.nodes[i].name,
            a.nodes[i].vel,
            b.nodes[i].vel * sign
        );
    }
}

// An isolated scalar contact must both stop the held surface crossing
// and do nonpositive centred work. With z toward the plane, u the free
// velocity, p the prior velocity and v the result, these constraints are
//    v <= -z/h = c,   W = m (v - u) (v + p) / 2 <= 0.
// When u > c and p < -c, W is strictly positive even at the least
// restrictive v=c. Accounting for outward rotation only lowers c.
// This test identifies that conflict *before* running the sixth response.
// It does not require any particular fallback or license energy creation.
#[test]
fn turning_reload_work_bound() {
    let t = legacy_generated();
    let (mut wall, mut pair) = setup(&t);
    for step in 4..=6 {
        let b = &wall.vehicles[0];
        let free_wall = unopposed(&wall);
        let free_pair = unopposed(&pair);
        compare(&t, "unopposed", step, &free_wall, &free_pair);
        let free = &free_wall.vehicles[0];
        let mut conflicts = 0;
        let mut bound = 0.;
        for (i, x) in contact_surface_positions(b).into_iter().enumerate() {
            let z = x.z + b.origin.z;
            assert!(z <= STEP * DV);
            let c = -z / STEP + DV;
            let p = b.nodes[i].vel.z;
            let u = free.nodes[i].vel.z;
            if u > c && p < -c {
                let m = b.nodes[i].mass;
                let lower = 0.5 * m * (u - c) * (-p - c);
                assert!(lower > 0. && lower.is_finite());
                println!(
                    "step {step} {} prior {p:.6}, free {u:.6}, limit {c:.6} m/s, isolated work >= {lower:.6} J",
                    t.desc.nodes[i].name
                );
                conflicts += 1;
                bound += lower;
            }
        }
        if step == 6 {
            assert_eq!(conflicts, 2);
            println!("combined isolated lower bound {bound:.6} J/car");
        } else {
            assert_eq!(conflicts, 0);
            wall.step();
            pair.step();
            compare(&t, "loaded", step, &wall, &pair);
        }
    }
}

// A mirror of every point, face and reference shares the wall's symmetry
// plane. The two cases should agree even on reload. Report the row and
// rigid-zone contributions separately, but grade observed motion only.
#[test]
fn turning_reload_equivalence() {
    check_reload(8);
}

#[test]
fn continued_reload_equivalence() {
    check_reload(9);
}

fn check_reload(last: usize) {
    let output = std::env::var_os("RUBBLE_LAB_OUT").map(std::path::PathBuf::from);
    let mut frames = Vec::new();
    let t = legacy_generated();
    let (mut wall, mut pair) = setup(&t);
    let mut measured_loss = false;
    for step in 4..=last {
        let free_wall = unopposed(&wall);
        let free_pair = unopposed(&pair);
        compare(&t, "unopposed", step, &free_wall, &free_pair);
        let free = &free_wall.vehicles[0];
        wall.step();
        pair.step();
        for (label, w, count) in [("wall", &wall, 1.), ("pair", &pair, 2.)] {
            let d = w.continuous.as_ref().unwrap();
            let s = d.last.ccd;
            assert_eq!(d.total.ccd.unresolved, 0);
            if let Some(hit) = s.largest_loss {
                // Use only the exported witness. Narrowing either speed or
                // the impulse to f32 can lose several microjoules here.
                let reconstructed = 0.5 * hit.impulse * (hit.pre + hit.post + hit.prior);
                assert_eq!(hit.work, reconstructed, "step {step} {label}");
                measured_loss = true;
            }
            println!(
                "step {step} {label} rows {:.6}, zones {:.6} J/car, {} zone nodes total",
                s.work_rows / count,
                s.work_zones / count,
                s.zone_nodes
            );
        }
        let skin = contact_surface_positions(free);
        let wall_nodes = &wall.vehicles[0].nodes;
        for (i, n) in pair.vehicles[0].nodes.iter().enumerate() {
            let z = skin[i].z + free.origin.z;
            if z < -STEP * DV && n.vel.distance(wall_nodes[i].vel) > DV {
                println!(
                    "{} free skin clearance {:.3} mm, normal velocity free {:.4} wall {:.4} pair {:.4} m/s",
                    t.desc.nodes[i].name, -1000.*z, free.nodes[i].vel.z, wall_nodes[i].vel.z, n.vel.z
                );
            }
        }
        if let Some(dir) = &output {
            let ledger = |w: &ExplicitBeamsWorld, count: f64| {
                let s = w.continuous.as_ref().unwrap().last.ccd;
                [s.work_rows / count, s.work_zones / count]
            };
            let points = skin
                .iter()
                .enumerate()
                .filter_map(|(i, p)| {
                    let a = wall_nodes[i].vel;
                    let b = pair.vehicles[0].nodes[i].vel;
                    let c = pair.vehicles[1].nodes[i].vel * Vec3::new(1., 1., -1.);
                    let gap = -(p.z + free.origin.z);
                    let delta = a.distance(b).max(a.distance(c));
                    (gap < 0.06 || delta > DV).then(|| {
                        json!({
                            "name":t.desc.nodes[i].name,"x":p.x,"y":p.y,"gap":gap,
                            "free":free.nodes[i].vel.z,"wall":a.z,"pair":[b.z,c.z],"delta":delta
                        })
                    })
                })
                .collect::<Vec<_>>();
            frames.push(json!({"ms":step as f32*STEP*1000.,"wall":ledger(&wall,1.),"pair":ledger(&pair,2.),"points":points}));
            std::fs::create_dir_all(dir).unwrap();
            std::fs::write(
                dir.join("reload.json"),
                serde_json::to_vec(&json!({"limit":DV,"frames":frames})).unwrap(),
            )
            .unwrap();
        }
        compare(&t, "loaded", step, &wall, &pair);
        for (w, count) in [(&wall, 1), (&pair, 2)] {
            let s = w.continuous.as_ref().unwrap().last.ccd;
            assert_eq!(s.zone_nodes, 0, "step {step} used group fallback");
            assert!(s.work_rows + s.work_zones <= 0., "step {step} added work");
            for (index, car) in w.vehicles.iter().take(count).enumerate() {
                let sign = if index == 0 { 1. } else { -1. };
                for p in contact_surface_positions(car) {
                    assert!(
                        (p.z + car.origin.z) * sign <= STEP * DV,
                        "skin through plane at step {step}"
                    );
                }
            }
        }
    }
    assert!(measured_loss, "missing compression witness");
}

#[test]
fn fan_reaction_equivalence() {
    // Step ten withdraws at the end but can cross during the turn.
    check_reload(11);
}

#[test]
fn folding_reload_equivalence() {
    // Check the next redirected hit with the exact same bounds.
    check_reload(13);
}

#[test]
#[ignore = "trace the next loss of mirror symmetry"]
fn progressive_reload_equivalence() {
    check_reload(14);
}

#[path = "fascia.rs"]
mod fascia;

// On the generated sedan the outer fascia grid is physical skin. Each
// vertex must receive a returning point as well as strike a plane. Test
// the exported topology, after hole capping and collision filtering.
#[test]
#[ignore = "lower fascia has a point with no receiving surface"]
fn fascia_receives_contact() {
    let t = legacy_generated();
    let car = launcher(&t, 50., true)(1.).0;
    let mut counts = vec![0; car.nodes.len()];
    for (j, tri) in car.triangles.iter().enumerate() {
        if car.tri_torn(j) || car.tri_anti_only(j) {
            continue;
        }
        let [a, b, c] = tri.nodes.map(|i| car.nodes[i as usize].pos);
        if (b - a).cross(c - a).length_squared() > 0. {
            for i in tri.nodes {
                counts[i as usize] += 1;
            }
        }
    }
    let outer: Vec<_> = t
        .desc
        .nodes
        .iter()
        .zip(counts)
        .filter(|(n, _)| n.name.starts_with("bf_o"))
        .collect();
    assert_eq!(outer.len(), 19, "review the generated fascia grid");
    let missing: Vec<_> = outer
        .iter()
        .filter(|(_, n)| *n == 0)
        .map(|(node, _)| &node.name)
        .collect();
    assert!(
        missing.is_empty(),
        "FAIL fascia points without a live receiving face: {missing:?}"
    );
    fascia::lower_lip(&t, &launcher(&t, 0., true)(1.).0);
}

// The kit's front skin is the physical triangle mesh. Both sides of its
// central fold must carry a normal impulse with the predicted weights.
#[test]
fn kit_fascia_receives_contact() {
    let t = stock_kit::template();
    let car = launcher(&t, 0., false)(1.).0;
    let id = |name| t.desc.nodes.iter().position(|n| n.name == name).unwrap() as u32;
    let tip = id("bpfs0c");
    let spine = id("bpfs5c");
    for side in ["bpfs1l", "bpfs1r"] {
        let shoulder = id(side);
        let mut found = car.triangles.iter().enumerate().filter(|(k, face)| {
            !car.tri_torn(*k)
                && !car.tri_anti_only(*k)
                && [tip, spine, shoulder]
                    .iter()
                    .all(|i| face.nodes.contains(i))
        });
        let n = found.next().expect("missing front triangle").1.nodes;
        assert!(found.next().is_none());
        let [a, b, c] = n.map(|i| car.nodes[i as usize].pos);
        let normal = (b - a).cross(c - a).normalize();
        assert!(normal.z > 0.5);
        assert!(car.contact_offset.iter().all(|&o| o == 0.));
        let weights = n.map(|i| if i == tip { 0.5 } else { 0.25 });
        let mut at = car.origin + normal * 0.0005;
        for (i, w) in n.into_iter().zip(weights) {
            at += w * car.nodes[i as usize].pos;
        }
        for speed in [4., 16.] {
            fascia::fire(&car, n, weights, at, normal, speed);
        }
    }
}
