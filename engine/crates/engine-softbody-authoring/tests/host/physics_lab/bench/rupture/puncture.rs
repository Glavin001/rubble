//! Free spring punch and a single skin with a resolved square shear band.
use super::*;

fn panel() -> ExplicitBeams {
    let mut nodes = vec![json!(["id", "posX", "posY", "posZ"])];
    let mut beams = vec![
        json!(["id1:", "id2:"]),
        json!({"beamSpring":100000,"beamDamp":1,"beamDeform":50,"beamStrength":"FLT_MAX","deformLimitExpansion":0.32,"rubbleBreakAtExpansion":true}),
    ];
    let mut tris = vec![json!(["id1:", "id2:", "id3:"])];
    for (r, width) in [0.30, 0.073, 0.070].into_iter().enumerate() {
        for (i, (x, y)) in [(-1., -1.), (1., -1.), (1., 1.), (-1., 1.)]
            .into_iter()
            .enumerate()
        {
            let a = format!("{r}-{i}");
            let b = format!("{r}-{}", (i + 1) % 4);
            nodes.push(json!([a,x*width,0,y*width,{"fixed":r==0,"selfCollision":true,"nodeWeight":if r==2 {0.1}else{1.}}]));
            beams.push(json!([a, b]));
            if r > 0 {
                let c = format!("{}-{i}", r - 1);
                let d = format!("{}-{}", r - 1, (i + 1) % 4);
                beams.push(json!([a, c]));
                if r == 1 {
                    beams.push(json!([c, b]));
                }
                tris.extend([json!([c, d, b]), json!([c, b, a])]);
            }
        }
    }
    beams.extend([json!(["2-0", "2-2"]), json!(["2-1", "2-3"])]);
    tris.extend([json!(["2-0", "2-1", "2-2"]), json!(["2-0", "2-2", "2-3"])]);
    spawn(&json!({"sheet":{"slotType":"main","nodes":nodes,"beams":beams,"triangles":tris}}))
}

pub(super) fn run(record: bool, hard: bool, rim: f32) -> Report {
    strike(record, hard, rim, false)
}

pub(super) fn diagnostics(record: bool) -> Vec<Report> {
    if std::env::var("RUBBLE_LAB_FAST_RIM").as_deref() != Ok("1") {
        return vec![];
    }
    [-0.11, 0.11, 0.]
        .map(|rim| strike(record, true, rim, true))
        .into()
}

fn strike(record: bool, hard: bool, rim: f32, show_work: bool) -> Report {
    let s = panel();
    let mut audit = skin::Audit::with_area(&s, 360_000.);
    let speed = if hard { 5. } else { 0.6 };
    let mut tool = probe(Vec3::new(0., 0., speed * 0.01));
    let base = (1. - tool.nodes[0].mass) / 4.;
    for n in tool.nodes.iter_mut().skip(1) {
        n.mass = base;
    }
    for n in &mut tool.nodes {
        n.vel.z = -speed;
    }
    // Optional second tool reaches the surviving rim after separation.
    // The diagnostic keeps the same incident-work fraction for a faster hit.
    let witness_speed = if rim != 0. && std::env::var("RUBBLE_LAB_FAST_RIM").as_deref() == Ok("1") {
        5.
    } else {
        0.6
    };
    let witness_energy = 0.25 * witness_speed * witness_speed;
    let mut before_rim = 0.;
    let mut bodies = vec![s, tool];
    if rim != 0. {
        let mut witness = probe(Vec3::new(rim, 0., 0.045 * witness_speed));
        for n in &mut witness.nodes {
            n.vel.z = -witness_speed;
        }
        bodies.push(witness);
    }
    let mut w = world(bodies, Quat::IDENTITY);
    let mut scene = Scene {
        protocol: Protocol::Launch,
        group: "Interactions",
        name: if hard { "Wall punch · opening" } else { "Wall punch · dent" },
        method: "Free impact · panel rupture",
        description: "A spring punch hits a clamped 600 mm square single skin. A narrow square band defines the possible release path. All links share the same tensile law. Steel behaviour is illustrative and has no grade calibration.",
        signal: "Punch tip Z",
        unit: "mm",
    };
    if show_work {
        scene.name = if rim < 0. {
            "Wall punch · left rim"
        } else if rim > 0. {
            "Wall punch · right rim"
        } else {
            "Wall punch · punch alone"
        };
        scene.signal = "World contact work since 40 ms";
        scene.unit = "J";
    }
    let mut r = recorder(&w, scene, vec!["Sheet"; w.vehicles[0].beams.len()], record);
    let mass = totals(&w).0;
    let mut first = None;
    let mut last = 0;
    let mut stages = 0;
    let mut release = None;
    let mut gap = INF;
    let mut cleared = None;
    let mut crossings = 0;
    let mut second = None;
    let mut peak = 0_f32;
    let mut yielded = false;
    let mut rim_impulse = 0_f32;
    for tick in 0..=180 {
        if tick > 0 {
            w.step();
        }
        let s = &w.vehicles[0];
        let skin = audit.observe(s);
        assert_eq!(mass, totals(&w).0);
        if (w.vehicles[1].nodes[0].vel.z + speed).abs() > 0.01 {
            first.get_or_insert(tick);
        }
        let breaks = s.beams.iter().filter(|b| b.broken).count();
        if breaks > last {
            assert!(first.is_some() && yielded);
            stages += 1;
            last = breaks;
        }
        if breaks == 0 && s.beams.iter().any(|b| b.rest > b.rest0 + 1e-6) {
            yielded = true;
        }
        if skin.owners[8] != 0 {
            assert!(skin.owners[..8].iter().all(|&id| id == 0));
            assert!(skin.owners[8..].iter().all(|&id| id == 8));
            release.get_or_insert(tick);
        }
        peak = peak.max(-w.vehicles[1].nodes[0].pos.z);
        for (k, t) in s.triangles.iter().enumerate() {
            if !skin.contact.contains(&k) {
                continue;
            }
            let [a, b, c] = t.nodes.map(|i| s.nodes[i as usize].pos);
            // Test the complete punch truss against each live face, including
            // the edges of the base. The tool has no triangles of its own.
            for tool in &w.vehicles[1..] {
                for e in &tool.beams {
                    let p = tool.nodes[e.a as usize].pos;
                    let q = tool.nodes[e.b as usize].pos;
                    let n = (b - a).cross(c - a);
                    let u = (a - p).dot(n) / (q - p).dot(n);
                    if u > 0. && u < 1. {
                        let h = p + u * (q - p);
                        if [(a, b), (b, c), (c, a)]
                            .iter()
                            .all(|&(x, y)| (y - x).cross(h - x).dot(n) >= 0.)
                        {
                            crossings += 1;
                        }
                    }
                }
            }
        }
        if tick == 80 {
            before_rim = w.ledger.as_ref().unwrap().w_continuous;
        }
        if rim == 0. {
            // After clearing the aperture, a falling tool may project back
            // over the rim from behind. Its side has legitimately changed.
            let back = w.vehicles[1]
                .nodes
                .iter()
                .map(|n| n.pos.z)
                .fold(-INF, f32::max);
            let wall = s.nodes[..8].iter().map(|n| n.pos.z).fold(INF, f32::min);
            if !hard || back >= wall {
                gap = gap.min(z_gap(&w));
            } else {
                assert!(release.is_some());
                cleared.get_or_insert(tick);
            }
        } else {
            let p = &w.vehicles[2];
            if (p.nodes[0].vel.z + witness_speed).abs() > 0.01 {
                second.get_or_insert(tick);
            }
            rim_impulse = rim_impulse.max(
                p.nodes
                    .iter()
                    .map(|n| n.mass * (n.vel.z + witness_speed))
                    .sum(),
            );
        }
        r.sheet = Some(skin);
        if show_work {
            let work = if tick <= 80 {
                0.
            } else {
                (w.ledger.as_ref().unwrap().w_continuous - before_rim) as f32
            };
            capture(
                &mut r,
                &w,
                if rim == 0. { 1 } else { 2 },
                tick,
                tick == 180,
                work,
            );
        } else {
            sample(&mut r, &w, tick, tick == 180);
        }
    }
    let s = &w.vehicles[0];
    let tool = &w.vehicles[1];
    audit.check_retention(&mut r, hard, if hard { 8 } else { 0 });
    r.count("Released links", last, if hard { 4 } else { 0 });
    r.count("Punch crossings", crossings, 0);
    r.band("Impact", first.unwrap_or(0) as f32, 17., 21., "steps");
    r.count("Plastic response", yielded as usize, 1);
    r.count(
        "Incorrect live faces",
        (0..18)
            .filter(|&k| s.tri_torn(k) != (hard && (8..16).contains(&k)))
            .count(),
        0,
    );
    if rim == 0. {
        r.band("Live face clearance", gap * 1000., 0., 1., "mm");
    }
    if hard {
        r.band("Release stages", stages as f32, 2., 4., "");
        r.band(
            "Plug separation",
            release.unwrap_or(0) as f32,
            21.,
            90.,
            "steps",
        );
        let rear = tool.nodes.iter().map(|n| n.pos.z).fold(-INF, f32::max);
        let front = tool.nodes.iter().map(|n| n.pos.z).fold(INF, f32::min);
        let plug = s.nodes[8..].iter().map(|n| n.pos.z).fold(-INF, f32::max);
        let wall = s.nodes[..8].iter().map(|n| n.pos.z).fold(INF, f32::min);
        if rim == 0. {
            r.band(
                "Cleared wall",
                cleared.unwrap_or(0) as f32,
                38.,
                180.,
                "steps",
            );
        }
        r.band(
            "Full punch clearance",
            (wall - rear) * 1000.,
            10.,
            450.,
            "mm",
        );
        r.band(
            "Plug ahead of punch",
            (front - plug) * 1000.,
            10.,
            750.,
            "mm",
        );
    } else {
        r.band("Deflection", peak * 1000., 1., 20., "mm");
        r.band("Rebound", tool.nodes[0].pos.z * 1000., 1., 60., "mm");
    }
    if rim != 0. {
        r.band("Rim hit", second.unwrap_or(0) as f32, 88., 120., "steps");
        r.band(
            "Rim reaction",
            rim_impulse,
            0.5 * witness_speed,
            witness_speed,
            "N s",
        );
    }
    let ledger = w.ledger.as_ref().unwrap();
    if show_work {
        eprintln!(
            "{} · later world contact work {:.6} J",
            r.report.scene.name,
            ledger.w_continuous - before_rim
        );
    }
    if rim != 0. {
        r.band(
            "Later contact work",
            (ledger.w_continuous - before_rim) as f32,
            -0.05 * witness_energy,
            0.0001,
            "J",
        );
    }
    r.band(
        "Energy change",
        (ledger.mechanical() - ledger.start) as f32,
        -ledger.start as f32,
        0.001,
        "J",
    );
    check_contact(
        &mut r,
        &w,
        false,
        0.5 * speed * speed + if rim != 0. { witness_energy } else { 0. },
    );
    r.report
}

#[test]
fn both_sides_stop_a_later_probe() {
    let mut failures = vec![];
    for rim in [-0.11, 0.11] {
        let r = run(false, true, rim);
        for c in r.checks {
            if !c.pass || c.label.contains("work") {
                eprintln!("rim {rim} {} {}", c.label, c.value);
            }
            if !c.pass {
                failures.push(format!("rim {rim} {} {}", c.label, c.value));
            }
        }
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}
