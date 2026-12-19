//! Two independent free launches. The point reaches the original pane
//! after 80 ms. By then the centre has either escaped or been retained
//! by the backing. A matched run without that point isolates the second
//! impulse, including the ongoing acceleration from the film.
use super::*;

fn rig(film: bool, lane: Option<f32>) -> ExplicitBeamsWorld {
    let (pane, roles) = glazing_pane(film);
    let tool = probe(0.05 * Vec3::Z);
    let mass = tool.nodes[0].mass;
    let mut bodies = vec![pane, tool];
    if let Some(x) = lane {
        let mut point = node(Vec3::new(x, 0., 0.4), mass, NODE_CONTACTER);
        point.vel = -5. * Vec3::Z;
        bodies.push(system(vec![point], vec![]));
    }
    let mut w = world(bodies, Quat::IDENTITY);
    assert!(glazing_impact::configure(&mut w, &roles));
    w
}

// Positive Bernstein coefficients of the oriented volume suffice
// for no crossing over the WHOLE linear drift. Expand the three
// affine factors of det(b-a,c-a,p-a) by trilinearity.
fn arms(w: &ExplicitBeamsWorld) -> [DVec3; 3] {
    let p = |i: usize| w.vehicles[0].nodes[i].pos.as_dvec3();
    [
        p(1) - p(0),
        p(2) - p(0),
        w.vehicles[2].nodes[0].pos.as_dvec3() - p(0),
    ]
}

fn in_front(start: [DVec3; 3], end: [DVec3; 3]) -> bool {
    let f = |i: usize, j: usize, k: usize| {
        [start, end][i][0]
            .cross([start, end][j][1])
            .dot([start, end][k][2])
    };
    f(0, 0, 0) > 0.
        && f(1, 1, 1) > 0.
        && f(1, 0, 0) + f(0, 1, 0) + f(0, 0, 1) > 0.
        && f(0, 1, 1) + f(1, 0, 1) + f(1, 1, 0) > 0.
}

// Recover the 3-D impulses independently. During the second strike the
// first tool has already withdrawn. Accumulated forces from the previous
// sample include gravity, film tension and internal shard deformation.
// Subtract these before taking the work on the staggered velocities.
fn contact_nodes(w: &ExplicitBeamsWorld) -> [engine_softbody::explicit_beams::Node; 4] {
    let pane = &w.vehicles[0].nodes;
    [pane[0], pane[1], pane[2], w.vehicles[2].nodes[0]]
}

fn strike(film: bool, x: f32, record: bool, failures: &mut Vec<String>) -> serde_json::Value {
    let mut w = rig(film, Some(x));
    let mut alone = rig(film, None);
    let blocked = film && x.abs() < 0.06;
    let mut first = None;
    let mut frames = vec![];
    let mut release = None;
    let mut max_gain = 0.0_f64;
    let mut gap = arms(&w);
    let mut recovered = 0.;
    let mut before_second = 0.;
    for tick in 0..=180 {
        if tick > 0 {
            let before = total_contact_work(&w);
            let previous = contact_nodes(&w);
            w.step();
            alone.step();
            max_gain = max_gain.max(total_contact_work(&w) - before);
            if tick == 160 {
                before_second = total_contact_work(&w);
            } else if tick > 160 {
                let mut total = DVec3::ZERO;
                let mut work = 0.;
                for (a, b) in previous.into_iter().zip(contact_nodes(&w)) {
                    let free =
                        a.vel.as_dvec3() + a.force.as_dvec3() * f64::from(STEP) / f64::from(a.mass);
                    let impulse = (b.vel.as_dvec3() - free) * f64::from(a.mass);
                    total += impulse;
                    work += 0.5 * impulse.dot(a.vel.as_dvec3() + b.vel.as_dvec3());
                }
                assert!(total.length() < 1e-5, "unbalanced second strike {total:?}");
                let measured = total_contact_work(&w) - before;
                assert!(
                    (work - measured).abs() < 1e-5,
                    "step {tick} motion {work} J ledger {measured} J"
                );
                recovered += work;
                if work.abs() > 1e-5 {
                    eprintln!("secondary step {tick} work {work} J ledger {measured} J");
                }
            }
            let next = arms(&w);
            if blocked {
                assert!(in_front(gap, next), "crossed at {tick}");
            }
            gap = next;
        }
        let glass = &w.vehicles[0];
        let point = &w.vehicles[2].nodes[0];
        let live = glazing_impact::live_mask(glass);
        if glass.beams[3..9].iter().all(|b| b.broken) {
            release.get_or_insert(tick);
        }
        if tick >= 160 {
            assert_eq!(w.vehicles[1].nodes, alone.vehicles[1].nodes);
            assert!(release.is_some_and(|j| j < 160));
            assert_eq!(live, 1);
            assert!(glass.beams[9..].iter().all(|b| !b.broken));
        }
        // Gravity has no Z component. No spring acts on the point.
        let j = point.mass * (point.vel.z + 5.);
        if first.is_none() {
            if j == 0. {
                for (a, b) in w.vehicles.iter().zip(&alone.vehicles) {
                    assert_eq!(a.nodes, b.nodes, "premature disturbance at {tick}");
                    assert_eq!(a.beams, b.beams);
                }
            } else {
                assert!(
                    blocked && tick > 160 && j > 0.,
                    "unexpected impact tick {tick}, J={j}"
                );
                let pane_j: f32 = glass.nodes[..3]
                    .iter()
                    .zip(&alone.vehicles[0].nodes)
                    .map(|(a, b)| a.mass * (a.vel.z - b.vel.z))
                    .sum();
                assert!((pane_j + j).abs() < 1e-5, "pane J={pane_j}, point J={j}");
                first = Some(tick);
            }
        }
        if record {
            let xyz =
                |s: &ExplicitBeams| s.nodes.iter().map(|n| n.pos.to_array()).collect::<Vec<_>>();
            frames.push(
                json!({"pane":xyz(glass),"tool":xyz(&w.vehicles[1]),"point":point.pos.to_array(),
              "live":live,"impulse":j,"work":total_contact_work(&w),"second_work_from_motion":recovered}),
            );
        }
    }
    let point = &w.vehicles[2].nodes[0];
    let work = total_contact_work(&w);
    eprintln!("film={film} x={x} mass={} hit={first:?} release={release:?} exit z={} vz={} work={work} gain={max_gain}",point.mass,point.pos.z,point.vel.z);
    assert_eq!(blocked, first.is_some());
    if blocked {
        assert!(point.vel.z > 0. && point.pos.z > 0.);
    } else {
        assert!((point.pos.z + 0.05).abs() < 1e-5 && point.vel.z == -5.);
    }
    assert_eq!(w.continuous.as_ref().unwrap().total.ccd.unresolved, 0);
    let incident = 12.5 * f64::from(point.mass);
    let loss = before_second - work;
    assert!(max_gain <= 0.0001 && before_second >= -0.05 * 6.25);
    assert!((loss + recovered).abs() < 0.0001);
    if loss > 0.05 * incident {
        failures.push(format!(
            "film={film}, x={x} m second strike lost {loss:.6} J of {incident:.6} J ({:.2}% > 5%)",
            100. * loss / incident
        ));
    }
    let faces = w.vehicles[0]
        .triangles
        .iter()
        .map(|t| t.nodes)
        .collect::<Vec<_>>();
    json!({"loss":loss,"incident":incident,"film":film,"x":x,"mass":point.mass,"release":release,"hit":first,"frames":frames,"faces":faces})
}

#[test]
fn bare_passes_and_film_blocks() {
    let output = std::env::var_os("RUBBLE_LAB_OUT").map(std::path::PathBuf::from);
    let mut runs = vec![];
    let mut failures = vec![];
    for x in [-0.025, 0.025, -0.18] {
        for film in [false, true] {
            runs.push(strike(film, x, output.is_some(), &mut failures));
        }
    }
    if let Some(dir) = output {
        std::fs::create_dir_all(&dir).unwrap();
        let raw = serde_json::to_string(&runs).unwrap();
        std::fs::write(dir.join("strikes.json"), &raw).unwrap();
        let html = include_str!("glazing_second.html").replace("__TRIALS__", &raw);
        std::fs::write(dir.join("index.html"), html).unwrap();
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}
