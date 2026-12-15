//! Original, free-flying tensile coupon. No break flags or topology edits at runtime.
use engine_softbody::{
    explicit_beams::{ExplicitBeams, ExplicitBeamsSettings},
    jbeam::load_jbeam,
};
use glam::Vec3;
use serde_json::{json, Value};

fn coupon() -> Value {
    let mut nodes = vec![json!(["id", "posX", "posY", "posZ"])];
    let mut beams = vec![
        json!(["id1:", "id2:"]),
        json!({"beamSpring":10000,"beamDamp":3,"beamDeform":100,"beamStrength":"FLT_MAX","deformLimitExpansion":0.32,"rubbleBreakAtExpansion":true}),
    ];
    let mut faces = vec![json!(["id1:", "id2:", "id3:"])];
    for i in 0..4 {
        let a = format!("a{i}");
        let b = format!("b{i}");
        let x = i as f32 * 0.2 - 0.3;
        nodes.push(json!([a,x,0,0,{"nodeWeight":1}]));
        nodes.push(json!([b,x,0,0.2,{"nodeWeight":1}]));
        beams.push(json!([a, b]));
        if i > 0 {
            let c = format!("a{}", i - 1);
            let d = format!("b{}", i - 1);
            beams.extend([json!([c, a]), json!([d, b]), json!([c, b])]);
            faces.extend([json!([c, a, b]), json!([c, b, d])]);
        }
    }
    json!({"coupon":{"slotType":"main","nodes":nodes,"beams":beams,"triangles":faces}})
}

fn spawn(car: &Value) -> (ExplicitBeams, Vec<String>) {
    let desc = load_jbeam(&[("sheet.jbeam", &car.to_string())], None).unwrap();
    let sim = ExplicitBeams::from_desc_jbeam(
        &desc,
        Default::default(),
        Vec3::Y * 3.,
        Vec3::ZERO,
        ExplicitBeamsSettings {
            drag: false,
            turbulence: false,
            ..Default::default()
        },
    )
    .unwrap()
    .0;
    (sim, desc.nodes.into_iter().map(|n| n.name).collect())
}

#[test]
fn physical_pull_breaks_progressively_and_opens_only_crossing_faces() {
    let (mut s, _) = spawn(&coupon());
    let positive: Vec<_> = s.nodes.iter().map(|n| n.pos.x > 0.).collect();
    let mass: f32 = s.nodes.iter().map(|n| n.mass).sum();
    for (n, right) in s.nodes.iter_mut().zip(&positive) {
        n.vel.x = if *right { 5. } else { -5. };
    }
    let mut broken = 0;
    let mut times = 0;
    for _ in 0..80 {
        s.step();
        let now = s.beams.iter().filter(|b| b.broken).count();
        let px = s.nodes.iter().map(|n| n.mass * n.vel.x).sum::<f32>();
        assert!(px.abs() < 1e-4, "lateral impulse during rupture {px}");
        if now > broken {
            times += 1;
            broken = now;
        }
    }
    assert!(times >= 2, "separate failure instants");
    assert_eq!(broken, 3);
    for b in &s.beams {
        assert_eq!(b.broken, positive[b.a as usize] != positive[b.b as usize]);
    }
    assert_eq!(s.tri_dead, [false, false, true, true, false, false]);
    assert_eq!(s.nodes.iter().map(|n| n.mass).sum::<f32>(), mass);
    assert!(s.nodes.iter().map(|n| n.mass * n.vel.x).sum::<f32>().abs() < 1e-4);
    assert!(
        s.nodes
            .iter()
            .map(|n| n.mass * n.vel.x.powi(2))
            .sum::<f32>()
            <= mass * 25.
    );
}

#[test]
fn compression_subcritical_stretch_and_plain_limit_do_not_tear() {
    for (delta, enabled) in [(-0.09, true), (0.04, true), (0.09, false)] {
        let mut car = coupon();
        if !enabled {
            car["coupon"]["beams"][1]
                .as_object_mut()
                .unwrap()
                .remove("rubbleBreakAtExpansion");
        }
        let (mut s, _) = spawn(&car);
        for n in &mut s.nodes {
            if n.pos.x > 0. {
                n.pos.x += delta;
            }
        }
        s.step();
        assert!(s.beams.iter().all(|b| !b.broken));
    }
}

#[test]
fn rupture_requires_explicit_positive_extension_and_yield() {
    for (key, value) in [
        ("beamDeform", json!("FLT_MAX")),
        ("beamType", json!("|SUPPORT")),
        ("deformLimitExpansion", json!(0)),
        ("deformLimitExpansion", json!("invalid")),
        ("rubbleCrushPlateau", json!(100)),
        ("rubbleBreakAtExpansion", json!("yes")),
    ] {
        let mut car = coupon();
        car["coupon"]["beams"][1]["deformLimit"] = json!(0.6);
        car["coupon"]["beams"][1][key] = value;
        assert!(load_jbeam(&[("sheet.jbeam", &car.to_string())], None)
            .unwrap_err()
            .contains("rubbleBreakAtExpansion"));
    }
}

/// Extra integration check against an explicitly supplied, generated part.
/// Isolate the hood from its hardware, leaving every internal beam and face.
#[test]
#[ignore = "set HOOD_JBEAM to the stock kit hood exported with FE_HOOD_FRACTURE=1"]
fn generated_hood_pull() {
    pull(1., "HOOD_PULL_JSON");
}

#[test]
#[ignore = "set HOOD_JBEAM to the same generated hood for the opposite shoulder"]
fn generated_hood_pull_mirrored() {
    pull(-1., "HOOD_MIRROR_PULL_JSON");
}

fn pull(sign: f32, output_var: &str) {
    use engine_softbody::explicit_beams::STEP;
    let file = std::env::var("HOOD_JBEAM").unwrap();
    let mut car: Value = serde_json::from_str(&std::fs::read_to_string(file).unwrap()).unwrap();
    let part = &mut car["kit_midsize_hood"];
    part["slotType"] = json!("main");
    let ids: Vec<_> = part["nodes"]
        .as_array()
        .unwrap()
        .iter()
        .skip(1)
        .map(|r| r[0].clone())
        .collect();
    part["beams"]
        .as_array_mut()
        .unwrap()
        .retain(|r| r[0] == "id1:" || (ids.contains(&r[0]) && ids.contains(&r[1])));
    let (mut s, names) = spawn(&car);
    assert!(s.beams.iter().all(|b| b.long_bound < 0.0));
    // Distributed tensile load, balanced for asymmetry in the node masses.
    // This is a destructive coupon test, not the accelerations in a crash.
    let side: Vec<_> = s.nodes.iter().map(|n| sign * n.pos.x > 0.08).collect();
    let crossing = |a: u32, b: u32| side[a as usize] != side[b as usize];
    let mass: f32 = s.nodes.iter().map(|n| n.mass).sum();
    let right_mass: f32 = s
        .nodes
        .iter()
        .zip(&side)
        .filter(|(_, right)| **right)
        .map(|(n, _)| n.mass)
        .sum();
    assert!(right_mass > 0. && right_mass < mass);
    let coords = |s: &ExplicitBeams| {
        s.nodes
            .iter()
            .map(|n| [n.pos.x, n.pos.y, n.pos.z])
            .collect::<Vec<_>>()
    };
    let edges = |s: &ExplicitBeams, broken| {
        s.beams
            .iter()
            .filter(|b| b.broken == broken)
            .map(|b| [&names[b.a as usize], &names[b.b as usize]])
            .collect::<Vec<_>>()
    };
    let before = coords(&s);
    let mut first = vec![];
    let mut release = vec![];
    let mut states = vec![];
    let mut failures = vec![];
    let require_patches = std::env::var("HOOD_REQUIRE_PATCHES").as_deref() == Ok("1");
    let mut unsupported_steps = 0;
    let mut broken = 0;
    for step in 1..=500 {
        for (n, right) in s.nodes.iter_mut().zip(&side) {
            n.vel.x += sign * STEP * 8000. * (f32::from(*right) - right_mass / mass);
        }
        s.step();
        let now = s.beams.iter().filter(|b| b.broken).count();
        let cross = s
            .beams
            .iter()
            .filter(|b| !b.broken && crossing(b.a, b.b))
            .count();
        // Once all actual crossing surface edges have gone, long virtual
        // braces should not keep carrying load across this tear. A passive
        // group can consume a break in the following beam phase.
        let surface = s.tri_breaks.iter().flat_map(|t| &t[..3]).any(|&j| {
            s.beams
                .get(j as usize)
                .is_some_and(|b| !b.broken && crossing(b.a, b.b))
        });
        if !surface && cross > 0 {
            unsupported_steps += 1;
        }
        if first.is_empty() && now > 0 {
            first = coords(&s);
        }
        states.push(json!({
            "step":step, "broken":now, "crossing":cross,
            "dead":s.tri_dead.iter().filter(|b|**b).count()
        }));
        if now > broken {
            failures.push(json!({
                "step":step, "positions":coords(&s),
                "broken":edges(&s,true), "dead":s.tri_dead
            }));
            broken = now;
        }
        if cross == 0 {
            release = coords(&s);
            break;
        }
    }
    s.step(); // Consume the last break on the collision path.
              // The free coupon has only a balanced lateral load. Check the sum
              // over both fragments, including the final collision update.
    assert_eq!(mass, s.nodes.iter().map(|n| n.mass).sum::<f32>());
    let px = s
        .nodes
        .iter()
        .map(|n| f64::from(n.mass) * f64::from(n.vel.x))
        .sum::<f64>();
    let absolute = s
        .nodes
        .iter()
        .map(|n| f64::from(n.mass) * f64::from(n.vel.x.abs()))
        .sum::<f64>();
    assert!(
        px.abs() <= 1e-5 * absolute,
        "unbalanced x momentum {px} of {absolute} kg m/s"
    );
    let instants = failures.len();
    assert!(instants > 1 && broken < s.beams.len());
    assert!(s.beams.iter().all(|b| b.broken || !crossing(b.a, b.b)));
    assert!(s
        .nodes
        .iter()
        .all(|n| n.pos.is_finite() && n.vel.is_finite()));
    let alive = s.tri_dead.iter().filter(|dead| !**dead).count();
    assert!(alive > 0 && alive < s.triangles.len());
    for ((face, dead), sides) in s.triangles.iter().zip(&s.tri_dead).zip(&s.tri_breaks) {
        if !dead {
            let live = sides[..3]
                .iter()
                .filter(|&&j| s.beams.get(j as usize).is_some_and(|b| !b.broken))
                .count();
            assert!(
                live >= 2,
                "live collision triangle has fewer than two supported edges"
            );
        }
        let [a, b, c] = face.nodes;
        assert!(*dead || (!crossing(a, b) && !crossing(b, c)));
    }
    // Evaluate each loaded side independently. Count surviving area in
    // the rest pose so an overstretched triangle cannot inflate coverage.
    if require_patches {
        assert!(
            unsupported_steps <= 1,
            "ties spanned torn sheet for {unsupported_steps} steps"
        );
        assert!(s.beams.iter().any(|b| b.group < 0));
    }
    let mut coverage = Vec::new();
    for right in [false, true] {
        let mut total = 0;
        let mut live = 0;
        let mut area = 0.;
        let mut covered = 0.;
        for (f, dead) in s.triangles.iter().zip(&s.tri_dead) {
            if f.nodes.iter().any(|&j| side[j as usize] != right) {
                continue;
            }
            let [a, b, c] = f.nodes.map(|i| Vec3::from_array(before[i as usize]));
            let m2 = (b - a).cross(c - a).length() / 2.;
            total += 1;
            area += m2;
            if !dead {
                live += 1;
                covered += m2;
            }
        }
        println!("right={right} retained {live}/{total} faces, {covered:.4}/{area:.4} m²");
        if require_patches {
            assert!(covered > 0.5 * area, "lost most sheet coverage on one side");
        }
        coverage.push(json!({"right":right, "live":live, "total":total,
            "retained_m2":covered, "original_m2":area}));
    }
    if let Some(output) = std::env::var_os(output_var) {
        let faces: Vec<_> = s.triangles.iter().map(|t| t.nodes).collect();
        let report = json!({
            "sign":sign, "px":px, "nodes":names,"broken":edges(&s,true),"live":edges(&s,false),
            "before":before,"first":first,"release":release,"after":coords(&s),
            "side":side,"faces":faces,"dead":s.tri_dead,"history":states,
            "unsupported_steps":unsupported_steps,"coverage":coverage,"dt":STEP,"mass":mass,"right":right_mass,"instants":instants, "failures":failures
        });
        std::fs::write(output, report.to_string()).unwrap();
    }
    println!(
        "{broken}/{} internal links failed in {instants} steps, {alive}/{} faces survived",
        s.beams.len(),
        s.triangles.len()
    );
}

/// Each supported patch may release the tie. A broken tie never tears
/// its own supports, or the other edges in a surviving patch.
#[test]
fn independent_anchor_and_span_releases() {
    for failed in 0..4 {
        let mut car = coupon();
        let beams = &mut car["coupon"]["beams"];
        for i in 2..=5 {
            beams[i].as_array_mut().unwrap().push(json!({}));
        }
        for (i, name) in ["near", "span", "far"].iter().enumerate() {
            beams[i + 2][2] = json!({"breakGroup":name});
        }
        beams[5][2] = json!({"breakGroup":["near","span","far"], "breakGroupType":1});
        let (mut s, _) = spawn(&car);
        // Trigger a force break on only the selected beam. Test group
        // propagation separately from the extension failure test above.
        let k = s.beams[failed].a as usize;
        let n = s.beams[failed].b as usize;
        let dir = (s.nodes[k].pos - s.nodes[n].pos).normalize();
        s.beams[failed].strength = 1.;
        s.beams[failed].gate = 1.;
        s.nodes[k].pos += 0.001 * dir;
        for _ in 0..4 {
            s.step();
        }
        for (i, b) in s.beams.iter().enumerate() {
            assert_eq!(
                b.broken,
                i == failed || i == 3,
                "trigger {failed}, beam {i}"
            );
        }
    }
}

/// Adding passive supports must not change the independent material test.
/// In particular FLT_MAX disables the force limit, not plastic rupture.
#[test]
fn passive_multi_site_ties_tear_at_the_same_step_as_plain_links() {
    let car = coupon();
    let (mut plain, _) = spawn(&car);
    let mut multi = car;
    multi["coupon"]["beams"][1]["breakGroup"] = json!(["near", "span", "far"]);
    multi["coupon"]["beams"][1]["breakGroupType"] = json!(1);
    let (mut tied, _) = spawn(&multi);
    assert!(tied
        .beams
        .iter()
        .all(|b| b.group < 0 && b.strength.is_infinite()));
    for s in [&mut plain, &mut tied] {
        for n in &mut s.nodes {
            n.vel.x = if n.pos.x > 0. { 5. } else { -5. };
        }
    }
    for step in 1..=80 {
        plain.step();
        tied.step();
        for (i, (a, b)) in plain.beams.iter().zip(&tied.beams).enumerate() {
            assert_eq!(a.broken, b.broken, "step {step}, link {i}");
        }
        assert_eq!(plain.tri_dead, tied.tri_dead);
    }
    assert_eq!(tied.beams.iter().filter(|b| b.broken).count(), 3);
}

#[test]
fn a_virtual_tie_follows_every_support_and_never_breaks_its_neighbours() {
    let mut car = coupon();
    let mut beams = vec![
        json!(["id1:", "id2:"]),
        json!({"beamSpring":10000,"beamDamp":3,"beamDeform":10000,"beamStrength":20000}),
    ];
    let names: Vec<_> = (0..8).map(|i| format!("support{i}")).collect();
    for (i, name) in names.iter().enumerate() {
        let row = &car["coupon"]["beams"][i + 2];
        beams.push(json!([row[0], row[1], {"breakGroup":name}]));
    }
    beams.push(json!(["a0","b3",{"breakGroupType":1,"breakGroup":names}]));
    car["coupon"]["beams"] = json!(beams);
    let desc = load_jbeam(&[("sheet.jbeam", &car.to_string())], None).unwrap();
    assert_eq!(desc.beam_group_names(8).1, names);
    for master in 0..=8 {
        let (mut s, _) = spawn(&car);
        assert_eq!(s.passive_groups[&8], [4, 5, 6, 7, 8]);
        let j = s.beams[master].a as usize;
        s.nodes[j].pos.y += 0.025;
        s.beams[master].strength = 0.01;
        s.beams[master].gate = 0.01;
        for _ in 0..4 {
            s.step();
        }
        for (index, beam) in s.beams.iter().enumerate() {
            assert_eq!(beam.broken, index == master || index == 8, "master={master} beam={index}");
        }
    }
}

#[test]
fn hood_bearing_pushes_along_its_axis_and_releases_on_opening() {
    // Same compression and mass in every orientation. An inverted stop can
    // accelerate the hood downwards even with a perfectly unilateral spring.
    let response = |height: f32, squeeze: f32| {
        let (mut s, names) = spawn(&json!({"seal": {
            "slotType": "main",
            "nodes": [["id","posX","posY","posZ"],
                      ["seat",0,0,0,{"nodeWeight":1}],
                      ["lip",0.15,0,height,{"nodeWeight":1}]],
            "beams": [["id1:","id2:"],
                      ["lip","seat",{"beamSpring":100000,"beamDamp":0,"beamType":"|SUPPORT",
                        "beamDeform":"FLT_MAX","beamStrength":"FLT_MAX"}]]
        }}));
        let lip = names.iter().position(|n| n == "lip").unwrap();
        let seat = 1 - lip;
        let axis = (s.nodes[lip].pos - s.nodes[seat].pos).normalize();
        s.nodes[lip].pos -= squeeze * axis;
        s.step();
        s.step();
        let relative = s.nodes[lip].vel - s.nodes[seat].vel;
        assert!((s.nodes[lip].vel.x + s.nodes[seat].vel.x).abs() < 1e-6);
        assert!(axis.cross(relative).length() < 1e-5);
        relative.y
    };
    assert!(response(0.2, 0.01) > 0.);
    assert!(response(-0.2, 0.01) < 0.);
    assert_eq!(response(0.2, -0.01), 0.);
}
