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
    let side: Vec<_> = s.nodes.iter().map(|n| n.pos.x > 0.08).collect();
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
    let mut broken = 0;
    for step in 1..=500 {
        for (n, right) in s.nodes.iter_mut().zip(&side) {
            n.vel.x += STEP * 8000. * (f32::from(*right) - right_mass / mass);
        }
        s.step();
        let now = s.beams.iter().filter(|b| b.broken).count();
        let cross = s
            .beams
            .iter()
            .filter(|b| !b.broken && crossing(b.a, b.b))
            .count();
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
    if let Some(output) = std::env::var_os("HOOD_PULL_JSON") {
        let faces: Vec<_> = s.triangles.iter().map(|t| t.nodes).collect();
        let report = json!({
            "nodes":names,"broken":edges(&s,true),"live":edges(&s,false),
            "before":before,"first":first,"release":release,"after":coords(&s),
            "side":side,"faces":faces,"dead":s.tri_dead,"history":states,
            "dt":STEP,"mass":mass,"right":right_mass,"instants":instants, "failures":failures
        });
        std::fs::write(output, report.to_string()).unwrap();
    }
    println!(
        "{broken}/{} internal links failed in {instants} steps, {alive}/{} faces survived",
        s.beams.len(),
        s.triangles.len()
    );
}
