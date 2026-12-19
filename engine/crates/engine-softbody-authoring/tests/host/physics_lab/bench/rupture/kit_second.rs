//! Stock vehicle check. The first tool is the mounted-glass spring
//! (0.5 kg, 5 m/s). Contrast an equal-mass point with no internal
//! compliance. Never substitute one result for the other. An independent
//! 5 g point reaches the nominal pane after 80 ms. A high lane misses.
//! The mounted specimen's 300 N links are absent here. No assumption
//! that 6.25 J must shatter stock glass. V6_ENFORCE_STOCK=1 additionally
//! rejects penetration and work failures. Even a green run only tests
//! intact panes until a separate load causes a measured release.
use super::*;

#[test]
#[ignore = "builds the stock midsize and runs 12 full-length CPU strikes"]
fn exported() {
    let (car, vis) = load();
    let mut runs = vec![];
    let mut failures = vec![];
    for (i, u) in vis.units.iter().enumerate() {
        let screen = u.name.contains("windshield");
        if !screen && !u.name.contains("glass_door_front") {
            continue;
        }
        assert_eq!(
            u.kind,
            if screen {
                unit_kind::LAMINATED
            } else {
                unit_kind::TEMPERED
            }
        );
        record_pane(&car, &vis, i, &mut runs, &mut failures);
    }
    if let Some(dir) = std::env::var_os("RUBBLE_LAB_OUT").map(std::path::PathBuf::from) {
        std::fs::create_dir_all(&dir).unwrap();
        let raw = serde_json::to_string(&runs).unwrap();
        std::fs::write(dir.join("stock.json"), &raw).unwrap();
        std::fs::write(
            dir.join("index.html"),
            include_str!("kit_second.html").replace("__DATA__", &raw),
        )
        .unwrap();
    }
    assert_eq!(runs.len(), 12);
    for pair in runs.chunks_exact(2) {
        let [miss, hit] = pair else { unreachable!() };
        let a = miss["frames"].as_array().unwrap();
        let b = hit["frames"].as_array().unwrap();
        // Along X or Z, free flight is exactly -5 m/s. Accumulated
        // position error is bounded by a float ulp per 0.5 ms step.
        for (t, f) in a.iter().enumerate() {
            let q = &f["particles"][1];
            assert_eq!(q["speed"], -5.);
            assert!((q["distance"].as_f64().unwrap() - (0.4 - 0.0025 * t as f64)).abs() < 5e-5);
        }
        assert!(miss["hit"][1].is_null());
        let t = hit["hit"][1].as_u64().unwrap() as usize;
        assert!(t > hit["hit"][0].as_u64().unwrap() as usize);
        // An impulse must actually turn the incoming point, even though
        // the Z component need not reverse on the sloped windscreen.
        assert!(b[t]["particles"][1]["impulse"].as_f64().unwrap() > 0.);
        assert!(
            hit["broken"].is_null() && miss["broken"].is_null(),
            "a fracture requires an opening/retention oracle, not the intact control"
        );
        if hit["screen"] == true {
            assert_eq!(hit["laminate"][0], hit["hit"][0]);
            assert!(hit["first_tip"].as_u64().is_some_and(|t| t <= 32));
            assert!(
                hit["issues"].as_array().unwrap().is_empty(),
                "{:?}",
                hit["issues"]
            );
            assert_eq!(hit["laminate"][1], t);
        }
        for k in 0..t {
            assert_eq!(a[k]["particles"][0], b[k]["particles"][0]);
            assert_eq!(a[k]["work"], b[k]["work"]);
            assert_eq!(b[k]["particles"][1]["speed"], -5.);
        }
        let work = hit["work"].as_f64().unwrap() - miss["work"].as_f64().unwrap();
        assert!((-0.05 * 0.0625..=0.0001).contains(&work));
        assert!(b[180]["particles"][1]["outer_gap"].as_f64().unwrap() > 0.);
    }
    if std::env::var("V6_ENFORCE_STOCK").as_deref() == Ok("1") {
        for failure in &failures {
            println!("FAIL {failure}");
        }
        assert!(failures.is_empty(), "{failures:?}");
    }
}

// Geometric section through a probe site. Preserve both glass
// surfaces and any intervening edges. Do not flatten the pane
// to a plane, or infer its tilt or thickness from the probe path.
fn section(p: Vec3, pose: &[Vec3], lane: Vec3, faces: &[[usize; 3]]) -> Vec<[[f32; 3]; 2]> {
    let mut segments = Vec::new();
    for &triangle in faces {
        let v = triangle.map(|k| pose[k]);
        let mut ends = vec![];
        for j in 0..3 {
            let (a, b) = (v[j], v[(j + 1) % 3]);
            let (u, v) = ((a - p).dot(lane), (b - p).dot(lane));
            if (u < 0.) != (v < 0.) {
                ends.push(a.lerp(b, u / (u - v)).to_array());
            }
        }
        if let [a, b] = ends.as_slice() {
            segments.push([*a, *b]);
        }
    }
    assert!(!segments.is_empty());
    segments
}

fn launch_pair(
    car: &ExplicitBeams,
    origin: Vec3,
    target: Vec3,
    dir: Vec3,
    spring: bool,
) -> ExplicitBeamsWorld {
    let turn = Quat::from_rotation_arc(Vec3::Z, dir);
    let free = |p, m| {
        let mut n = node(p, m, NODE_CONTACTER);
        n.vel = -dir * 5.;
        system(vec![n], vec![])
    };
    let mut tool = if spring {
        probe(Vec3::Z * 0.05)
    } else {
        free(origin + 0.05 * dir, 0.5)
    };
    if spring {
        for n in &mut tool.nodes {
            n.pos = origin + turn * n.pos;
            n.vel = turn * n.vel;
        }
    }
    let mut w = world(
        vec![car.clone(), tool, free(target + 0.4 * dir, 0.005)],
        Quat::IDENTITY,
    );
    let dat = w.continuous.as_mut().unwrap();
    dat.surface_impacts = true;
    dat.paint = true;
    dat.velocity_restitution = 1.;
    w
}

fn record_pane(
    car: &ExplicitBeams,
    vis: &ShowcaseVisual,
    i: usize,
    runs: &mut Vec<serde_json::Value>,
    failures: &mut Vec<String>,
) {
    let u = &vis.units[i];
    let screen = u.kind == unit_kind::LAMINATED;
    let glass: Vec<_> = vis
        .positions
        .iter()
        .zip(&vis.unit)
        .filter(|(_, id)| **id == i as u32)
        .map(|(p, _)| Vec3::from(*p))
        .collect();
    let center = glass.iter().copied().sum::<Vec3>() / glass.len() as f32;
    let (dir, lane) = if screen {
        (Vec3::Z, Vec3::X)
    } else {
        (Vec3::X * center.x.signum(), Vec3::Z)
    };
    let faces: Vec<_> = vis
        .indices
        .chunks_exact(3)
        .filter(|f| f.iter().all(|&k| vis.unit[k as usize] == i as u32))
        .map(|f| [f[0] as usize, f[1] as usize, f[2] as usize])
        .collect();
    let surface = |p: Vec3, pose: &[Vec3]| {
        faces
            .iter()
            .filter_map(|f| ray(p, dir, f.map(|id| pose[id])))
            .max_by(|a, b| a.t.total_cmp(&b.t))
    };
    let rest: Vec<_> = vis.positions.iter().map(|&p| Vec3::from(p)).collect();
    let start = |x: f32| {
        let p = center + x * lane;
        p + surface(p, &rest).unwrap().t * dir
    };
    let origin = start(0.075);
    let original = section(origin, &rest, lane, &faces);
    for spring in [true, false] {
        for miss in [true, false] {
            let target = start(0.1) + if miss { Vec3::Y } else { Vec3::ZERO };
            let mut w = launch_pair(car, origin, target, dir, spring);
            let mut frames = vec![];
            let mut broke = None;
            let mut hit = [None; 2];
            let mut laminate = [None; 2];
            let mut first_tip = None;
            let mut crossed = false;
            for tick in 0..=180 {
                if tick > 0 {
                    w.step();
                }
                let body = &w.vehicles[0];
                let states = body
                    .beams
                    .iter()
                    .map(|b| skin::BeamState {
                        broken: b.broken,
                        rest: b.rest,
                    })
                    .collect::<Vec<_>>();
                let unit = skin::unit_states(vis, &states)[i];
                if unit.broken {
                    broke.get_or_insert(tick);
                }
                for &(b, tap) in &w.continuous.as_ref().unwrap().laminate_hits {
                    if b == 1 && tap.node == 0 {
                        first_tip.get_or_insert(tick);
                    }
                    laminate[b - 1].get_or_insert(tick);
                }
                // The windscreen is oblique. Recast from the moving point against
                // deformed visual vertices, not the original launch Z coordinate.
                let inset = tick == 32 || tick == 180 && !miss;
                let pose = if inset || screen && spring {
                    let nodes = body
                        .nodes
                        .iter()
                        .map(|n| n.pos + body.origin)
                        .collect::<Vec<_>>();
                    Some(skin::deform(vis, &nodes).0)
                } else {
                    None
                };
                let sample = pose.as_ref().filter(|_| inset).map(|vertices| {
                    let v = &w.vehicles[if tick == 32 { 1 } else { 2 }];
                    let p = v.nodes[0].pos + v.origin;
                    let outer = surface(p, vertices).unwrap();
                    json!({
                        "segments": section(p, vertices, lane,&faces),
                        "outer": (p + dir * outer.t).to_array(),
                        "normal": outer.n.to_array(),
                    })
                });
                let tool = &w.vehicles[1];
                // A rear corner can touch the sloped glass before the tip.
                // Measure every point over the whole strike. A ray beyond
                // the finite pane has no measured clearance.
                let gaps = pose.as_ref().map(|vertices| {
                    tool.nodes
                        .iter()
                        .map(|n| {
                            let p = tool.origin + n.pos;
                            surface(p, vertices).map(|face| -face.t * face.n.dot(dir))
                        })
                        .collect::<Vec<_>>()
                });
                if screen && spring {
                    let observed = gaps.as_ref().unwrap();
                    if tick <= 32 {
                        assert!(
                            observed.iter().all(Option::is_some),
                            "missing strike lane at {tick}"
                        );
                    }
                    crossed |= observed.iter().flatten().any(|&d| d < -1e-5);
                }
                let rear: Vec<_> = tool
                    .nodes
                    .iter()
                    .skip(1)
                    .map(|n| (tool.origin + n.pos).to_array())
                    .collect();
                let particles = [1, 2].map(|b| {
                    let v = &w.vehicles[b];
                    let j = v
                        .nodes
                        .iter()
                        .map(|n| n.mass * (n.vel.dot(dir) + 5.))
                        .sum::<f32>();
                    if j.abs() > 1e-5 {
                        hit[b - 1].get_or_insert(tick);
                    }
                    let at = if b == 1 { origin } else { target };
                    let p = v.nodes[0].pos + v.origin;
                    let measure = b == 1 && tick == 32 || b == 2 && tick == 180 && !miss;
                    let gap = if measure && (screen || broke.is_none()) {
                        let face = surface(p, pose.as_ref().unwrap()).unwrap();
                        Some(-face.t * face.n.dot(dir))
                    } else {
                        None
                    };
                    json!({
                        "xyz": p.to_array(), "distance": (p - at).dot(dir),
                        "speed": v.nodes[0].vel.dot(dir), "impulse": j, "outer_gap": gap
                    })
                });
                frames.push(json!({
                    "rear": rear, "sample": sample, "tool_gaps": gaps,
                    "particles": particles, "work": total_contact_work(&w), "strain": unit.strain
                }));
            }
            let work = total_contact_work(&w);
            let gap = |t: usize, b: usize| frames[t]["particles"][b]["outer_gap"].as_f64();
            let first_gap = gap(32, 0);
            let last_gap = gap(180, 1);
            let peak = frames
                .windows(2)
                .map(|ab| ab[1]["work"].as_f64().unwrap() - ab[0]["work"].as_f64().unwrap())
                .fold(0., f64::max);
            println!("{} spring={spring} miss={miss} hits={hit:?} laminate={laminate:?} broken={broke:?} first={first_gap:?} final={last_gap:?} work={work}",u.name);
            let mut issues = vec![];
            if w.continuous.as_ref().unwrap().total.ccd.unresolved > 0 {
                issues.push("Unresolved contact");
            }
            if first_gap.is_some_and(|g| g < -1e-5) {
                issues.push("First tip inside visible pane at 16 ms");
            }
            if crossed {
                issues.push("Spring point inside windscreen during the run");
            }
            if peak > 0.0001 {
                issues.push("Contact gained over 0.1 mJ in one step");
            }
            if work < -0.05 * 6.25 {
                issues.push("Contact loss over 5%");
            }
            if !miss && last_gap.is_some_and(|g| g <= 0.) {
                issues.push("Second point ends behind visible pane");
            }
            if !issues.is_empty() {
                failures.push(format!("{} spring={spring} miss={miss} {issues:?}", u.name));
            }
            runs.push(json!({
                "original": original,
                "pane": u.name, "screen": screen, "spring": spring, "miss": miss,
                "hit": hit, "first_tip": first_tip, "laminate": laminate, "broken": broke, "threshold": u.strain,
                "origin": origin.to_array(), "target": target.to_array(), "axis": dir.to_array(),
                "work": work, "frames": frames, "issues": issues, "peak_gain": peak
            }));
        }
    }
}
