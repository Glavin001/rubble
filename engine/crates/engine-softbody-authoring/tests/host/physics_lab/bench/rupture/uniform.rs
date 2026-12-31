//! V7 diagnostic. Build the whole sheet before choosing where to launch.
//! The alternating diagonals reflect across the middle of this even cell grid.
use super::*;

fn sheet() -> ExplicitBeams {
    let mut nodes = vec![json!(["id", "posX", "posY", "posZ"])];
    let mut beams = vec![
        json!(["id1:", "id2:"]),
        json!({"beamSpring":100000,"beamDamp":1,"beamDeform":50,"beamStrength":"FLT_MAX",
               "deformLimitExpansion":0.32,"rubbleBreakAtExpansion":true}),
    ];
    let mut faces = vec![json!(["id1:", "id2:", "id3:"])];
    let id = |i: usize| format!("s{i}");
    for y in 0..7 {
        for x in 0..7 {
            let i = 7 * y + x;
            let edge = x == 0 || x == 6 || y == 0 || y == 6;
            nodes.push(json!([id(i), (x as f32-3.)*0.1, 0, (y as f32-3.)*0.1,
                {"fixed":edge,"selfCollision":true,"nodeWeight":0.1}]));
            if x < 6 {
                beams.push(json!([id(i), id(i + 1)]));
            }
            if y < 6 {
                beams.push(json!([id(i), id(i + 7)]));
            }
            if x < 6 && y < 6 {
                let mut cell = [i, i + 1, i + 8, i + 7];
                cell.rotate_left((x + y) % 2);
                let [a, b, c, d] = cell.map(id);
                beams.push(json!([a, c]));
                faces.extend([json!([a, b, c]), json!([a, c, d])]);
            }
        }
    }
    let s =
        spawn(&json!({"sheet":{"slotType":"main","nodes":nodes,"beams":beams,"triangles":faces}}));
    assert_eq!(
        (s.nodes.len(), s.beams.len(), s.triangles.len()),
        (49, 120, 72)
    );
    s
}

pub(super) fn cases(record: bool) -> Vec<Report> {
    let compare = std::env::var("RUBBLE_LAB_LONG_PUNCH").as_deref() == Ok("1");
    if !compare && std::env::var("RUBBLE_LAB_PLAIN_SHEET").as_deref() != Ok("1") {
        return vec![];
    }
    let stock = sheet();
    let mut cases: Vec<_> = [
        ("Uniform sheet · light left", -0.135, 0.6),
        ("Uniform sheet · light right", 0.135, 0.6),
        ("Uniform sheet · hard left", -0.135, 15.),
        ("Uniform sheet · hard right", 0.135, 15.),
    ]
    .map(|(name, x, speed)| shot(stock.clone(), record, name, x, speed, false))
    .into();
    if compare {
        cases.extend(
            [
                ("Uniform sheet · light long left", -0.135, 0.6),
                ("Uniform sheet · light long right", 0.135, 0.6),
                ("Uniform sheet · hard long left", -0.135, 15.),
                ("Uniform sheet · hard long right", 0.135, 15.),
            ]
            .map(|(name, x, speed)| shot(stock.clone(), record, name, x, speed, true)),
        );
    }
    cases
}

fn shot(
    s: ExplicitBeams,
    record: bool,
    name: &'static str,
    x: f32,
    speed: f32,
    long: bool,
) -> Report {
    trial(s, record, name, x, speed, long, false, None).unwrap()
}

fn trial(
    s: ExplicitBeams,
    record: bool,
    name: &'static str,
    x: f32,
    speed: f32,
    long: bool,
    elastic: bool,
    mut trace: Option<&mut replay::Trace>,
) -> Result<Report, String> {
    let mut audit = skin::Audit::with_area(&s, 360_000.);
    let rest: Vec<_> = s.nodes.iter().map(|n| n.pos).collect();
    let tool = if long {
        stand_off::extended(x, speed)
    } else {
        puncture::punch(x, 0.026, speed)
    };
    let mut monitor = stand_off::Monitor::default();
    let mut w = world(vec![s, tool], Quat::IDENTITY);
    if elastic {
        elastic_surface(&mut w);
    }
    let mut flight = engine_softbody::torn_patch::TornProbe::new(&w)?;
    let mut r = recorder(
        &w,
        Scene {
            protocol: Protocol::Launch,
            name,
            group: "Interactions",
            method: if long {
                "300 mm punch · isolated tip"
            } else {
                "Free impact · uniform grid"
            },
            description: if long {
                "The same 1 kg punch has a 300 mm stand-off instead of 100 mm. Watch the 5 g tip load the sheet while the four heavy rear nodes stay clear. Initial axial stiffness stays at 10 kN/m. Lateral stiffness changes."
            } else {
                "Same clamped sheet for every launch. The triangular grid limits where links can fail. No square plug or weakened links. Synthetic tensile law, without a calibrated steel perforation speed."
            },
            signal: "Punch tip Z",
            unit: "mm",
        },
        vec!["Sheet"; 120],
        record,
    );
    let mass = totals(&w).0;
    let mut crossings = 0;
    let mut first_crossing = None;
    let mut hit = None;
    let mut first = None;
    let mut onset_error = 0_f32;
    let mut yielded = None;
    for tick in 0..=180 {
        if tick > 0 {
            let free = long.then(|| stand_off::free_motion(&w));
            let prior = total_contact_work(&w);
            let strike = flight.step_truss(&mut w).map_err(|err| {
                format!("{err} at step {tick}, contact work before step {prior} J")
            })?;
            assert!(strike.is_none());
            if let Some(free) = free {
                monitor.observe(&w, &free);
            }
        }
        let s = &w.vehicles[0];
        assert_eq!(mass, totals(&w).0);
        if w.continuous.as_ref().unwrap().total.ccd.hits > 0 {
            hit.get_or_insert(tick);
        }
        if s.beams.iter().any(|b| b.rest > b.rest0 + 1e-6) {
            yielded.get_or_insert(tick);
        }
        if first.is_none() {
            for b in s.beams.iter().filter(|b| b.broken) {
                first = Some(tick);
                let mid = (rest[b.a as usize] + rest[b.b as usize]) * 0.5;
                onset_error = onset_error.max((mid.x - x).abs());
            }
        }
        let skin = audit.with_patches(s, flight.patches());
        let count = puncture::tool_crossings(&w, &skin) + sector_crossings(&w, &flight);
        if count != 0 {
            first_crossing.get_or_insert(tick);
        }
        if let Some(capture) = trace.as_mut() {
            capture.sample(&w, &skin, count, flight.truss_strikes());
        }
        crossings += count;
        r.sheet = Some(skin);
        sample(&mut r, &w, tick, tick == 180);
    }
    let hard = speed > 1.;
    audit.check_retention(&mut r, hard, 72);
    if long {
        monitor.check(&mut r);
    }
    // Exercise a rupture on both sides before granting any location credit.
    // These are fixture coverage requirements, not steel material predictions.
    r.count(
        "Tool segment / face intersections across samples",
        crossings,
        0,
    );
    r.count(
        "First intersection step (0 if none)",
        first_crossing.unwrap_or(0),
        0,
    );
    r.band("Impact", hit.unwrap_or(0) as f32, 17., 22., "steps");
    r.count("Rupture exercised", first.is_some() as usize, hard as usize);
    if hard {
        r.count(
            "Impact then yield then break",
            matches!((hit,yielded,first),
            (Some(h),Some(y),Some(b)) if h<=y && y<b) as usize,
            1,
        );
        // The benchmark asks for a local tear within one grid pitch.
        // A failure near a clamp can be physically legitimate. Diagnose
        // the stress there before assigning a solver defect.
        r.band(
            "Local tear exercise · distance from lane",
            onset_error * 1000.,
            0.,
            100.,
            "mm",
        );
    }
    let ledger = w.ledger.as_ref().unwrap();
    r.band(
        "Energy change",
        (ledger.mechanical() - ledger.start) as f32,
        -ledger.start as f32,
        0.001,
        "J",
    );
    check_contact(&mut r, &w, false, 0.5 * speed * speed);
    Ok(r.report)
}

// Opt-in frictionless elastic law on the actual intact surface. The
// original stock launch, material law and all grading rules stay fixed.
fn elastic_surface(w: &mut ExplicitBeamsWorld) {
    let dat = w.continuous.as_mut().unwrap();
    dat.surface_impacts = true;
    dat.velocity_restitution = 1.;
}

// Keep this independent of the limits run. Its open material-loss failures
// must not conceal a regression in wire coverage in the standard suite.
#[test]
fn intact_stock_stops_the_whole_truss_through_first_yield() {
    let stock = sheet();
    for x in [-0.135, 0.135] {
        for (angle, phase) in [(0., 0.), (0.73, 0.25), (-1.3, 0.75)] {
            let mut tool = puncture::punch(x, 0.026, 15.);
            for node in &mut tool.nodes {
                node.pos.z += phase * 15. * STEP;
            }
            let mut w = world(vec![stock.clone(), tool], Quat::from_rotation_z(angle));
            let mut audit = skin::Audit::with_area(&stock, 360_000.);
            let mut first_yield = None;
            let mut first_break = None;
            for tick in 1..=180 {
                w.step();
                let s = &w.vehicles[0];
                let live = audit.observe(s);
                if s.beams.iter().any(|b| b.broken) {
                    first_break = Some(tick);
                    break;
                }
                assert_eq!(live.contact.len(), 72);
                assert_eq!(
                    puncture::tool_crossings(&w, &live),
                    0,
                    "{x} at {angle} rad +{phase} step, tick {tick}"
                );
                if s.beams.iter().any(|b| b.rest > b.rest0 + 1e-6) {
                    first_yield.get_or_insert(tick);
                }
            }
            // A miss, a deleted panel or an early break before the old
            // witness at step 50 cannot earn a pass.
            assert!(matches!((first_yield,first_break), (Some(y),Some(b)) if y < b && b > 50));
            assert_eq!(w.continuous.as_ref().unwrap().total.ccd.unresolved, 0);
            eprintln!("Lane {x} m, angle {angle}, phase {phase}, first break {first_break:?}, signed contact work {} J of 112.5 J", total_contact_work(&w));
        }
    }
}

#[cfg(test)]
mod retained;

#[cfg(test)]
mod base;
#[cfg(test)]
mod elastic;
#[cfg(test)]
mod launches;
mod replay;
mod stand_off;

// Independent of root finding. The ordinary face check sees only DAT
// triangles, so also intersect the final links with every split sector.
fn sector_crossings(
    w: &ExplicitBeamsWorld,
    flight: &engine_softbody::torn_patch::TornProbe,
) -> usize {
    let (s, t) = (&w.vehicles[0], &w.vehicles[1]);
    let mut count = 0;
    for (i, p) in flight.patches().iter().enumerate() {
        if !s.tri_breaks[i][..3]
            .iter()
            .any(|&k| s.beams[k as usize].broken)
        {
            continue;
        }
        for [a, b, c] in p.triangles(s).unwrap() {
            let n = (b - a).cross(c - a);
            let point = |k: u32| {
                t.nodes[k as usize].pos.as_dvec3() + t.origin.as_dvec3() - s.origin.as_dvec3()
            };
            for e in t.beams.iter().filter(|e| !e.broken) {
                let (u, v) = (point(e.a), point(e.b));
                let (x, y) = (n.dot(u - a), n.dot(v - a));
                if x * y >= 0. {
                    continue;
                }
                let at = u.lerp(v, x / (x - y));
                if [(a, b), (b, c), (c, a)]
                    .iter()
                    .all(|&(l, r)| (r - l).cross(at - l).dot(n) >= 0.)
                {
                    count += 1;
                }
            }
        }
    }
    count
}
