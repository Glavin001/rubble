//! The exported site must retain its assembly rating after symmetry, fitting,
//! rounding and import. Test the actual normal links, excluding compression stops.
//! KIT_CORNER_RIG=... cargo test --profile fast -p engine-softbody-authoring
//! --test kit_bumper_sites -- --ignored --nocapture
mod kit_corner_fixture;

use engine_softbody::desc::BeamKind;
use engine_softbody_authoring::authoring::fe_import::{bumper, draft};
use engine_softbody_authoring::crash_templates;
use glam::{DVec3, Vec3};
use std::collections::BTreeMap;

#[test]
#[ignore = "requires the stock generated midsize export"]
fn exposed_members_keep_their_local_faces_after_import() {
    let template =
        crash_templates::template_from_files("kit_midsize", &kit_corner_fixture::files()).unwrap();
    let car = &template.desc;
    let steel = car.part("kit_midsize_bumper_beam_F").unwrap();
    let mut surface = std::collections::BTreeSet::new();
    let mut edges = std::collections::BTreeSet::new();
    for tri in car.triangles.iter().filter(|t| t.collision) {
        if tri.nodes.iter().all(|i| steel.nodes.contains(i)) {
            surface.extend(tri.nodes);
        }
        for i in 0..3 {
            let name = |j: usize| car.nodes[tri.nodes[j % 3] as usize].name.as_str();
            edges.insert((name(i), name(i + 1)));
            edges.insert((name(i + 1), name(i)));
        }
    }
    // A single face on the bar or floor would satisfy the group check.
    // Guard the outer ends and both previously open paths individually.
    for &i in &steel.nodes {
        let node = &car.nodes[i as usize];
        if node.contacter {
            assert!(surface.contains(&i), "uncovered steel point {}", node.name);
        }
    }
    for side in ["l", "r"] {
        for (a, b) in [("b11", "b7c"), ("b50", "b7c"), ("b4", "b36"), ("b4", "b66")] {
            let a = format!("{a}{side}");
            let b = if b == "b7c" {
                b.to_owned()
            } else {
                format!("{b}{side}")
            };
            assert!(edges.contains(&(a.as_str(), b.as_str())), "missing {a}-{b}");
        }
    }
}

// The file rounds node positions to 0.1 mm and spring/force ratings to four
// significant figures. 0.12 m minimum link length gives a direction error
// under 0.002 rad. Allow these round trips, never a second copy of a joint.
fn rating(name: &str, value: f64, target: f64) {
    assert!(
        (value / target - 1.).abs() < 0.005,
        "{name}: {value} vs {target} N"
    );
}

#[test]
#[ignore = "requires a midsize export generated with FE_COVER_SITE=front or 1"]
fn released_sites_are_local_and_link_count_does_not_multiply_capacity() {
    let template =
        crash_templates::template_from_files("kit_midsize", &kit_corner_fixture::files()).unwrap();
    let car = &template.desc;
    let body = car.part("kit_midsize_body").unwrap();
    let point = |i: u32| Vec3::from_array(car.nodes[i as usize].position).as_dvec3();
    // The all-cover trial must also share a single rating across each rear
    // fan. FE_COVER_TAB and its local pull-through limit apply only in front.
    let mut mounts = vec![("bumper_F", false), ("bumper_beam_F", true)];
    if std::env::var("FE_COVER_SITE").as_deref() == Ok("1") {
        mounts.push(("bumper_R", false));
    }
    for (part, steel) in mounts {
        let mounted = car.part(&format!("kit_midsize_{part}")).unwrap();
        let mut sites = BTreeMap::<&str, Vec<(DVec3, f64, f64, f64)>>::new();
        for b in &car.beams {
            if b.kind == BeamKind::Support {
                continue;
            }
            let (p, q) = if mounted.nodes.contains(&b.a) && body.nodes.contains(&b.b) {
                (b.a, b.b)
            } else if mounted.nodes.contains(&b.b) && body.nodes.contains(&b.a) {
                (b.b, b.a)
            } else {
                continue;
            };
            assert_eq!(b.kind, BeamKind::Normal);
            assert!(
                b.break_group != 0 && !b.break_group_passive,
                "{part}: unnamed or passive link"
            );
            let name = &car.break_groups[b.break_group as usize - 1];
            assert!(name.starts_with(&format!("{part}_bolt_")), "{part}: {name}");
            if steel && std::env::var("FE_RAIL_CRUSH").as_deref() == Ok("1") {
                // An anchor on the radiator centre post bypasses both
                // crash cans even with the intended group proof load.
                assert!(
                    point(p).x * point(q).x > 0.,
                    "{name}: front reinforcement crosses the centreline"
                );
                let rail = if point(p).x > 0. { "b10l" } else { "b10r" };
                let tip = point(car.node_index()[rail]);
                assert!(tip.distance(point(q)) <= 0.4, "{name}: remote rail anchor");
            }
            let unit = (point(p) - point(q)).normalize();
            sites.entry(name).or_default().push((
                unit,
                b.deform as f64,
                b.strength as f64,
                point(p).x,
            ));
        }
        assert!(sites.len() >= 2, "{part}: no independent release sites");
        let mut sides = [false; 2];
        for (name, fan) in sites {
            let left = fan.iter().any(|r| r.3 > 0.1);
            let right = fan.iter().any(|r| r.3 < -0.1);
            assert!(
                !(left && right),
                "{name}: shared release across opposite corners"
            );
            sides[0] |= left;
            sides[1] |= right;
            let (y, br) = if steel {
                if std::env::var("FE_RAIL_CRUSH").as_deref() == Ok("1") {
                    assert_eq!(fan.len(), 9, "{name}: expected the complete 3 by 3 fan");
                }
                // The bolt group is rated in the car's longitudinal direction.
                let y: f64 = fan.iter().map(|r| r.1 * r.0.z.abs()).sum();
                let br: f64 = fan.iter().map(|r| r.2 * r.0.z.abs()).sum();
                rating(name, y, bumper::BOLT_PROOF_N);
                rating(name, br, bumper::BOLT_PROOF_N * bumper::BOLT_ULTIMATE);
                (y, br)
            } else {
                // Cauchy–Schwarz bounds the fan's resultant on any axis by
                // sqrt(lambda_max(sum u u^T)) * ||link ratings||_2.
                let lambda = draft::eig3(draft::dir_tensor(fan.iter().map(|r| r.0))).0[2];
                let y = (lambda * fan.iter().map(|r| r.1 * r.1).sum::<f64>()).sqrt();
                let br = (lambda * fan.iter().map(|r| r.2 * r.2).sum::<f64>()).sqrt();
                let proof = match std::env::var("FE_COVER_TAB").as_deref() {
                    Ok(mode @ ("1" | "patch" | "grip")) if part == "bumper_F" => {
                        let path =
                            std::path::PathBuf::from(std::env::var_os("KIT_CORNER_RIG").unwrap());
                        let audit: serde_json::Value = serde_json::from_slice(
                            &std::fs::read(path.join("audit/reduce_report.json")).unwrap(),
                        )
                        .unwrap();
                        let cover = audit["front"]["bumpers"]
                            .as_array()
                            .unwrap()
                            .iter()
                            .find(|r| r["group"] == "bumper_F")
                            .unwrap();
                        let strip = cover["strip_m"].as_f64().unwrap();
                        let ends: Vec<_> = car
                            .beams
                            .iter()
                            .filter(|b| {
                                b.break_group != 0
                                    && car.break_groups[b.break_group as usize - 1] == name
                                    && b.kind == BeamKind::Normal
                            })
                            .map(|b| {
                                point(if mounted.nodes.contains(&b.a) {
                                    b.a
                                } else {
                                    b.b
                                })
                            })
                            .collect();
                        let span = ends
                            .iter()
                            .flat_map(|a| ends.iter().map(move |b| a.distance(*b)))
                            .fold(0., f64::max);
                        let width = if mode == "grip" {
                            strip.min(0.032)
                        } else if mode == "1" {
                            strip
                        } else {
                            strip + span.min(strip)
                        };
                        (width
                            * cover["t_m"].as_f64().unwrap()
                            * cover["yield_pa"].as_f64().unwrap())
                        .min(bumper::COVER_CLIP[0])
                    }
                    _ => bumper::COVER_CLIP[0],
                };
                rating(name, y, proof);
                rating(
                    name,
                    br,
                    proof * bumper::COVER_CLIP[1] / bumper::COVER_CLIP[0],
                );
                (y, br)
            };
            println!(
                "{name}: {} links, yield {y:.1} N, ultimate {br:.1} N",
                fan.len()
            );
        }
        assert_eq!(sides, [true, true], "{part}: missing one mounted side");
    }
}
