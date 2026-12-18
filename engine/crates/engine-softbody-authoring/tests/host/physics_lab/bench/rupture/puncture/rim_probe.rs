//! V7. Isolate the fast witness load when it slides over the diagonal
//! between two intact faces. The first punch has already released the plug.
//! From engine/ run cargo test --locked --offline
//! --profile fast -p engine-softbody-authoring --test host rim_probe::live_diagonal
//! -- --ignored --nocapture
use super::*;

#[test]
#[ignore = "V7 fast rim loses energy on an anchored face"]
fn live_diagonal() {
    check(5., false);
}

#[test]
fn gentle_control() {
    check(0.6, false);
}

// Separate CPU mechanism proof. Keep the normal impact path and its
// full-sequence clearance checks on the board even if this one passes.
#[test]
fn pressure_on_live_diagonal() {
    for speed in [0.6, 5.] {
        check(speed, true);
    }
}

fn check(speed: f32, pressure: bool) {
    let mut issues = vec![];
    for x in [-0.11, 0.11] {
        let mut w = rig(panel(), punch(0., 0., 5.), x, speed);
        if pressure {
            w.continuous.as_mut().unwrap().pressure = true;
        }
        assert_eq!(w.vehicles[2].nodes[0].mass, 0.005);
        for _ in 0..80 {
            w.step();
        }
        // A release is required even in this narrower experiment. A
        // witness bouncing off the original intact sheet proves nothing.
        let sheet = &w.vehicles[0];
        for k in 0..18 {
            assert_eq!(sheet.tri_torn(k), (8..16).contains(&k));
        }
        let before = total_contact_work(&w);
        let mut transfer = 0.;
        let mut first = None;
        for step in 81..=180 {
            // Predict the free kick including gravity and stored spring forces.
            // No rewind or guessed impact times. Only DAT changes this velocity
            // before the next force accumulation in this free-flight fixture.
            let mut free = w.vehicles.clone();
            for s in &mut free {
                s.step_nodes();
            }
            w.step();
            let sheet = &w.vehicles[0];
            let stats = w.continuous.as_ref().unwrap().last.ccd;
            assert_eq!(stats.unresolved, 0);
            // Reject a competing contact. The punch, detached plug and
            // the witness base must receive no impulse in this window.
            for (i, start) in [8, 0, 1].into_iter().enumerate() {
                for (a, b) in free[i].nodes[start..]
                    .iter()
                    .zip(&w.vehicles[i].nodes[start..])
                {
                    assert_eq!(a.vel, b.vel);
                }
            }
            let tip = &w.vehicles[2].nodes[0];
            let j = tip.mass * (tip.vel.z - free[2].nodes[0].vel.z);
            let wall = (4..8)
                .map(|i| {
                    let node = &sheet.nodes[i];
                    node.mass * (node.vel.z - free[0].nodes[i].vel.z)
                })
                .sum::<f32>();
            if j == 0. && wall == 0. {
                continue;
            }
            transfer += j;
            // The incident side is +Z. On a face with nonnegative
            // barycentric weights, each vertex gets -weight * J. Fixed
            // supports take their share. The moving vertices together must
            // get between -J and zero, including at a shared diagonal.
            assert!(sheet.nodes[4..8]
                .iter()
                .all(|n| n.pos.x.abs() < tip.pos.x.abs()));
            for (k, tri) in sheet.triangles[..8].iter().enumerate() {
                let [a, b, c] = tri.nodes.map(|i| sheet.nodes[i as usize].pos);
                assert!(!sheet.tri_torn(k) && (b - a).cross(c - a).z > 0.);
            }
            // 32 f32 spacings at the launcher momentum cover the four
            // vertex differences, mass products and sum.
            let tol = 32. * f32::EPSILON * 0.5 * speed;
            if (j < -tol || wall > tol || wall < -j - tol) && first.is_none() {
                first = Some(format!(
                    "x={x} m step {step}: tip {j:.6} N s, moving wall {wall:.6} N s, {} zone(s), zone work {:.6} J, row work {:.6} J",
                    stats.zones, stats.work_zones, stats.work_rows));
            }
        }
        let work = total_contact_work(&w) - before;
        eprintln!("x={x} m: tip transfer {transfer:.6} N s, later contact work {work:.6} J");
        if let Some(issue) = first {
            issues.push(issue);
        }
        let budget = 0.05 * 0.25 * f64::from(speed).powi(2);
        if !(0.5 * speed..=speed).contains(&transfer) || !(-budget..=0.0001).contains(&work) {
            issues.push(format!("x={x} m: failed witness reaction or work budget"));
        }
    }
    for issue in &issues {
        eprintln!("FAIL {issue}");
    }
    assert!(issues.is_empty(), "{}", issues.join("\n"));
}
