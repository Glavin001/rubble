//! Import checks on the actual stock trial export. See kit_bumper_sites.rs
//! for the independent resultant checks on the same clip groups.
mod kit_corner_fixture;
use engine_softbody_authoring::crash_templates;
use std::collections::BTreeSet;

#[test]
#[ignore = "requires FE_COVER_TEAR=1 export in KIT_CORNER_RIG"]
fn cover_tear_paths_survive_roundtrip() {
    let t =
        crash_templates::template_from_files("kit_midsize", &kit_corner_fixture::files()).unwrap();
    let d = &t.desc;
    let cover = d.part("kit_midsize_bumper_F").unwrap();
    let edge = |i: u32, j: u32| (i.min(j), i.max(j));
    let mut surface = BTreeSet::new();
    for face in &d.triangles {
        if face.collision && face.nodes.iter().all(|i| cover.nodes.contains(i)) {
            for i in 0..3 {
                surface.insert(edge(face.nodes[i], face.nodes[(i + 1) % 3]));
            }
        }
    }
    assert!(!surface.is_empty());
    let mut primary = BTreeSet::new();
    let mut follows = BTreeSet::new();
    let mut count = 0;
    for b in &d.beams {
        if !(cover.nodes.contains(&b.a) && cover.nodes.contains(&b.b)) {
            continue;
        }
        count += 1;
        let j = b.jbeam.as_ref().unwrap();
        assert!(j.break_at_expansion && j.deform.is_finite());
        assert_eq!(j.deform_limit_expansion, 0.25);
        if surface.remove(&edge(b.a, b.b)) {
            assert!(!b.break_group_passive && b.break_group != 0);
            assert!(primary.insert(b.break_group));
            assert!(d.break_groups[b.break_group as usize - 1].starts_with("sheet_bumper_F_"));
        } else if b.break_group != 0 {
            assert!(b.break_group_passive);
            follows.insert(b.break_group);
            follows.extend(j.extra_break_groups.into_iter().filter(|&id| id != 0));
        }
    }
    assert!(surface.is_empty(), "unsupported cover edges {surface:?}");
    assert!(!follows.is_empty() && follows.is_subset(&primary));
    if std::env::var("FE_COVER_PATCH_RELEASE").as_deref() == Ok("1") {
        // The depth brace behind the lamp depends on a perimeter strip.
        // Either adjacent transverse rupture leaves that strip with no
        // live face. Keep the original trigger and both additional sites.
        let index = d.node_index();
        for side in ["l", "r"] {
            let link = |a: &str, b: &str| {
                let key = edge(index[&format!("{a}{side}")], index[&format!("{b}{side}")]);
                d.beams.iter().find(|b| edge(b.a, b.b) == key).unwrap()
            };
            let brace = link("bpfs1", "bpf1");
            let [second, third] = brace.jbeam.as_ref().unwrap().extra_break_groups;
            let triggers = BTreeSet::from([brace.break_group, second, third]);
            let expected = [("bpfs1", "bpfs3"), ("bpfs2", "bpfs1"), ("bpfs3", "bpfs2")]
                .map(|(a, b)| link(a, b).break_group);
            assert!(brace.break_group_passive);
            assert_eq!(triggers.len(), 3);
            assert_eq!(
                triggers,
                BTreeSet::from(expected),
                "missing local {side} rim release"
            );
        }
    }
    println!(
        "{count} yielding cover links, {} independent surface edges, {} sites with followers",
        primary.len(),
        follows.len()
    );
}

#[test]
#[ignore = "requires FE_COVER_RELEASE=1 export in KIT_CORNER_RIG"]
fn one_stroke_per_tab_without_a_cross_car_brace() {
    use engine_softbody::desc::BeamKind;
    use engine_softbody_authoring::authoring::lint::HARDWARE_REACH;
    use glam::Vec3;
    let t =
        crash_templates::template_from_files("kit_midsize", &kit_corner_fixture::files()).unwrap();
    let d = &t.desc;
    let cover = d.part("kit_midsize_bumper_F").unwrap();
    let body = d.part("kit_midsize_body").unwrap();
    let mut sites = BTreeSet::new();
    let mut min = f32::INFINITY;
    let mut max = 0f32;
    let mut longest = 0f32;
    let pos = |i: u32| Vec3::from_array(d.nodes[i as usize].position);
    let mut links = 0;
    for b in &d.beams {
        if !((cover.nodes.contains(&b.a) && body.nodes.contains(&b.b))
            || (cover.nodes.contains(&b.b) && body.nodes.contains(&b.a)))
        {
            continue;
        }
        let j = b.jbeam.as_ref().unwrap();
        if b.kind == BeamKind::Support {
            assert!(!j.break_at_expansion);
            continue;
        }
        assert!(j.break_at_expansion && b.strength.is_finite() && b.break_group != 0);
        let len = pos(b.a).distance(pos(b.b));
        assert!(len <= 3. * HARDWARE_REACH);
        longest = longest.max(len);
        let stroke = len * j.deform_limit_expansion;
        min = min.min(stroke);
        max = max.max(stroke);
        sites.insert(b.break_group);
        links += 1;
    }
    assert!(sites.len() >= 4, "a factory mounting site was lost");
    if std::env::var("FE_COVER_BACKING").as_deref() == Ok("1") {
        // The inner clip's seat lies inside B10's minimum link length.
        // Its lower support alone moves toward the grip on a pull. The
        // second support must provide axial tension on the very same tab.
        let index = d.node_index();
        let mut groups = BTreeSet::new();
        for side in ["l", "r"] {
            let [grip, seat, lower, back] =
                ["bpf1", "b11", "b10", "b22"].map(|n| index[&format!("{n}{side}")]);
            let beam = |a, b| {
                d.beams
                    .iter()
                    .find(|j| {
                        j.kind == BeamKind::Normal
                            && ((j.a == a && j.b == b) || (j.a == b && j.b == a))
                    })
                    .unwrap_or_else(|| panic!("missing {side} support {a}–{b}"))
            };
            let [lo, hi] = [lower, back].map(|j| beam(grip, j));
            assert_eq!(lo.break_group, hi.break_group);
            assert!(groups.insert(lo.break_group));
            assert!(sites.contains(&lo.break_group));
            assert_eq!(
                d.beams
                    .iter()
                    .filter(|b| b.break_group == lo.break_group)
                    .count(),
                2
            );
            for (a, b) in [(lower, seat), (seat, back), (back, lower)] {
                beam(a, b);
            }
            let axis = |j| (pos(grip) - pos(j)).normalize();
            assert!(axis(lower).dot(axis(seat)) <= 0.);
            assert!(axis(back).dot(axis(seat)) > std::f32::consts::FRAC_1_SQRT_2);
            // Check the largest principal stiffness of the two-link fan,
            // allowing for rounding on export. Stock ceiling is 100 kN/m.
            let cross = 2. * (lo.spring * hi.spring).sqrt() * axis(lower).dot(axis(back));
            let k = 0.5 * (lo.spring + hi.spring + (lo.spring - hi.spring).hypot(cross));
            assert!(k > 0. && k <= 100_500., "{side} site spring {k} N/m");
        }
    }
    assert!(
        min > 0. && max - min < 0.0001,
        "different tab strokes {min}–{max} m"
    );
    if std::env::var("FE_COVER_SEAMS").as_deref() == Ok("1") {
        let tabs = std::env::var("FE_LAMP_TAB").as_deref() == Ok("1");
        let audit = tabs.then(|| {
            let root = std::path::PathBuf::from(std::env::var_os("KIT_CORNER_RIG").unwrap());
            serde_json::from_slice::<serde_json::Value>(
                &std::fs::read(root.join("audit/reduce_report.json")).unwrap(),
            )
            .unwrap()
        });
        for side in ["l", "r"] {
            let lamp = d.part(&format!("kit_midsize_headlamp_{side}")).unwrap();
            let mut ties = BTreeSet::new();
            let mut bolts = BTreeSet::new();
            for b in &d.beams {
                let other = if lamp.nodes.contains(&b.a) {
                    b.b
                } else if lamp.nodes.contains(&b.b) {
                    b.a
                } else {
                    continue;
                };
                if b.kind != BeamKind::Normal {
                    continue;
                }
                if body.nodes.contains(&other) {
                    assert!(!b.jbeam.as_ref().unwrap().break_at_expansion);
                    bolts.insert(b.break_group);
                } else if cover.nodes.contains(&other) {
                    let j = b.jbeam.as_ref().unwrap();
                    assert!(j.break_at_expansion && b.break_group != 0 && b.strength.is_finite());
                    let stroke = pos(b.a).distance(pos(b.b)) * j.deform_limit_expansion;
                    assert!(
                        (stroke - min).abs() < 0.0001,
                        "{side} lamp seam {stroke} vs {min}"
                    );
                    if let Some(report) = &audit {
                        let name = &d.break_groups[b.break_group as usize - 1];
                        assert!(!ties.contains(&b.break_group), "{name}: duplicate tab");
                        assert!(!b.break_group_passive);
                        let site = report["sites"]
                            .as_array()
                            .unwrap()
                            .iter()
                            .find(|s| s["name"].as_str() == Some(name))
                            .unwrap();
                        assert!(site["kind"] == "bond" && site["from_fe"] == true);
                        let at =
                            Vec3::from_array(serde_json::from_value(site["at"].clone()).unwrap());
                        let diameter = 2. * HARDWARE_REACH + 0.0002; // JBeam position rounding
                        for p in [pos(b.a), pos(b.b)] {
                            assert!(
                                p.distance(at) <= diameter,
                                "{name}: remote anchor {p:?} at {at:?}"
                            );
                        }
                        assert!(pos(b.a).distance(pos(b.b)) <= diameter);
                        let sheet = report["front"]["bumpers"]
                            .as_array()
                            .unwrap()
                            .iter()
                            .find(|v| v["group"] == "bumper_F")
                            .unwrap();
                        let strip = sheet["strip_m"].as_f64().unwrap();
                        let width = if std::env::var("FE_COVER_TAB").as_deref() == Ok("grip") {
                            assert!((stroke - 0.039 * 0.25).abs() < 0.0001);
                            strip.min(0.032)
                        } else {
                            strip
                        };
                        let limit = (width
                            * sheet["t_m"].as_f64().unwrap()
                            * sheet["yield_pa"].as_f64().unwrap())
                        .min(4800.);
                        assert!(
                            (b.deform as f64 / limit - 1.).abs() < 0.005,
                            "{name}: yield {} vs {limit} N",
                            b.deform
                        );
                        assert!(
                            (b.strength as f64 * 0.8 / limit - 1.).abs() < 0.005,
                            "{name}: ultimate {} vs {} N",
                            b.strength,
                            limit / 0.8
                        );
                    }
                    ties.insert(b.break_group);
                }
            }
            assert_eq!((ties.len(), bolts.len()), (4, 2));
            assert!(ties.is_disjoint(&bolts));
        }
    }
    println!(
        "{} clips / {links} links, max span {longest} m, stroke {min}–{max} m",
        sites.len()
    );
}

#[test]
#[ignore = "requires FE_GRILLE_CONTACT=1 stock export in KIT_CORNER_RIG"]
fn grille_meets_the_hood_lip_on_live_cover_faces() {
    use glam::Vec3;
    let t =
        crash_templates::template_from_files("kit_midsize", &kit_corner_fixture::files()).unwrap();
    let d = &t.desc;
    let cover = d.part("kit_midsize_bumper_F").unwrap();
    let at =
        |name: &str| Vec3::from_array(d.nodes.iter().find(|n| n.name == name).unwrap().position);
    let low = at("bpfs5c");
    let top = (at("bpf4l") + at("bpf4r")) * 0.5;
    assert!(top.y - low.y > 0.12);
    // Slice below the hood. The two shoulders and centre must all stop
    // a probe without depending on a steel web, lamp or hood triangle.
    for x in [-0.095, 0.0, 0.095] {
        let p = Vec3::new(x, (low.y + top.y) * 0.5, low.z);
        let hit = d.triangles.iter().any(|f| {
            if !f.collision || !f.nodes.iter().all(|i| cover.nodes.contains(i)) {
                return false;
            }
            let [a, b, c] = f
                .nodes
                .map(|i| Vec3::from_array(d.nodes[i as usize].position));
            let side = |a: Vec3, b: Vec3| (b - a).cross(p - a).z;
            let signs = [side(a, b), side(b, c), side(c, a)];
            signs.iter().all(|&s| s > 0.) || signs.iter().all(|&s| s < 0.)
        });
        assert!(hit, "uncovered upper grille at {p:?}");
    }
}
