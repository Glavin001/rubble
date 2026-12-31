//! Physical contact for members hidden at rest. The exterior sampler sees the
//! cover, never the beam underneath. Mass frames describe inertia, not free
//! space: their boxes can overlap the floor and one another at rest. Construct
//! only complete exposed panels on those frames. No change in mass or springs.
use super::super::{
    coarse::{CoarseCar, CoarseTri, PartClass},
    skin_hull,
};
use crate::authoring::lint::{skin_rules::seg_through, tri_dist_pub, SKIN_CLEARANCE};
use glam::{DVec3, Vec3};
use std::collections::HashMap;

pub(crate) mod fit;
pub(super) mod returns;
pub(super) mod solid;
type Face = [Vec3; 3];

/// The upper grille follows the plastic cover to the two points just
/// below the hood lip. The sampler stops at the lower row, 134 mm lower.
/// Complete only the centre on its existing loaded edges, before assigning
/// fracture patches. Continuing across the lamps violates skin clearance.
pub(super) fn grille(c: &mut CoarseCar) -> Result<(), String> {
    let part = "bumper_F";
    for names in [
        ["bpfs5c", "bpfs1l", "bpf4l"],
        ["bpfs5c", "bpf4l", "bpf4r"],
        ["bpfs5c", "bpf4r", "bpfs1r"],
    ] {
        for i in 0..3 {
            let (a, b) = (names[i], names[(i + 1) % 3]);
            if !c
                .nodes
                .iter()
                .any(|n| n.name == a && n.part == part && n.contact)
                || !c
                    .beams
                    .iter()
                    .any(|x| x.part == part && ((x.a == a && x.b == b) || (x.a == b && x.b == a)))
            {
                return Err(format!("missing loaded upper grille edge {a}–{b}"));
            }
        }
        let nodes = names.map(str::to_owned);
        if c.triangles
            .iter()
            .any(|f| nodes.iter().all(|i| f.nodes.contains(i)))
        {
            return Err(format!("duplicate upper grille triangle {names:?}"));
        }
        c.triangles.push(CoarseTri {
            nodes,
            part: part.into(),
            inner: false,
            break_group: None,
        });
    }
    Ok(())
}

pub(crate) fn clears(a: Face, b: Face) -> bool {
    apart(a, b, SKIN_CLEARANCE)
}

/// Whether two faces stand at least `r` (m) apart.
fn apart(a: Face, b: Face, r: f32) -> bool {
    use engine_softbody::explicit_contact::closest_segments;
    for (s, t) in [(a, b), (b, a)] {
        for i in 0..3 {
            let (p, q) = (s[i], s[(i + 1) % 3]);
            if seg_through(p, q, t[0], t[1], t[2]) || tri_dist_pub(p, t[0], t[1], t[2]) < r {
                return false;
            }
        }
    }
    (0..3).all(|i| {
        (0..3).all(|j| {
            let (p, q) = closest_segments(a[i], a[(i + 1) % 3], b[j], b[(j + 1) % 3]);
            p.distance(q) >= r
        })
    })
}

/// Whether a face comes within `r` of `p`.
pub(super) fn reaches(t: Face, p: Vec3, r: f32) -> bool {
    tri_dist_pub(p, t[0], t[1], t[2]) < r
}

// Eight corners in mass::lump_frame order. An axis moment node on the face
// splits it into four triangles, so the contact also loads that node. Every
// position is on the 0.1 mm grid (`draft::round`): a face's middle can be half
// a step off it on each axis.
const ON_GRID: f64 = 1e-4;
fn panels(pos: &[DVec3]) -> Result<Vec<Vec<[usize; 3]>>, String> {
    if pos.len() < 8 {
        return Err("incomplete mass frame".into());
    }
    let mut result = Vec::new();
    for corners in [
        [0, 1, 3, 2],
        [4, 6, 7, 5],
        [0, 4, 5, 1],
        [2, 3, 7, 6],
        [0, 2, 6, 4],
        [1, 5, 7, 3],
    ] {
        let [a, b, c, d] = corners;
        let mid = (pos[a] + pos[c]) * 0.5;
        if (pos[b] + pos[d] - 2. * mid).length() > 1e-5 {
            return Err("expected rectangular mass panels".into());
        }
        let panel = if let Some(k) = (8..pos.len()).find(|&k| pos[k].distance(mid) < ON_GRID) {
            vec![[a, b, k], [b, c, k], [c, d, k], [d, a, k]]
        } else {
            vec![[a, b, c], [c, d, a]]
        };
        result.push(panel);
    }
    Ok(result)
}

// Stock reduction landmarks. Do not convexify the bowed reinforcement:
// that puts a metre-long chord through the void behind the steel. These
// two-sided webs follow the crown, ends and rail tips on the original nodes.
pub(crate) fn nose_patches() -> Vec<(&'static str, Vec<[String; 3]>)> {
    let mut bar = Vec::new();
    let mut patches = Vec::new();
    for side in ["l", "r"] {
        let oriented = |mut a: [u32; 3]| {
            if side == "r" {
                a.reverse();
            }
            a
        };
        for ids in [[0, 2, 3], [3, 2, 4], [4, 2, 5], [4, 5, 1]] {
            bar.push(
                oriented(ids).map(|i| format!("bpbeam_f{i}{}", if i == 1 { "c" } else { side })),
            );
        }
        // The crash can and the forward rail are welded into the body.
        // Do not bridge their bolted interface to the reinforcement.
        let mut web = [[10, 50, 22], [50, 20, 22]]
            .map(|ids| oriented(ids).map(|i| format!("b{i}{side}")))
            .to_vec();
        // The radiator support reaches the centre post. Do not span the
        // bottom opening, or tie these faces to the adjacent battery.
        for ids in [[10, 11, 7], [50, 10, 7]] {
            web.push(oriented(ids).map(|i| format!("b{i}{}", if i == 7 { "c" } else { side })));
        }
        patches.push(("body", web));
    }
    bar.push(["bpbeam_f5l", "bpbeam_f5r", "bpbeam_f1c"].map(String::from));
    patches.push(("bumper_beam_F", bar));
    patches
}

pub(super) fn generate(c: &mut CoarseCar, stock: bool) -> Result<(), String> {
    if stock {
        let mut patches = nose_patches();
        // Inner sill and lower pillar flanges behind the doors. Use the
        // existing floor edge and lower pillars. The doors stay independent.
        for side in ["l", "r"] {
            let mut faces = Vec::new();
            for mut ids in [[48, 66, 4], [4, 66, 36], [4, 36, 28]] {
                if side == "r" {
                    ids.reverse();
                }
                faces.push(ids.map(|i| format!("b{i}{side}")));
            }
            patches.push(("body", faces));
        }
        for (owner, faces) in patches {
            for nodes in faces {
                for name in &nodes {
                    if !c
                        .nodes
                        .iter()
                        .any(|n| n.name == *name && n.part == owner && n.contact)
                    {
                        return Err(format!(
                            "missing {owner} contact landmark {name}; refit the contact web"
                        ));
                    }
                }
                c.triangles.push(CoarseTri {
                    nodes,
                    part: owner.into(),
                    inner: true,
                    break_group: None,
                });
            }
        }
    }
    let positions: HashMap<_, _> = c
        .nodes
        .iter()
        .map(|n| (n.name.as_str(), Vec3::from_array(n.pos.map(|p| p as f32))))
        .collect();
    let mut occupied: Vec<Face> = c
        .triangles
        .iter()
        .map(|t| t.nodes.each_ref().map(|n| positions[n.as_str()]))
        .collect();
    // Steel members take precedence over the inertia envelopes of carried masses.
    for class in [PartClass::Bumper, PartClass::Lump] {
        for p in c.parts.iter().filter(|p| p.class == class) {
            if c.triangles.iter().any(|t| t.part == p.name) {
                continue;
            }
            let points: Vec<_> = c
                .nodes
                .iter()
                .filter(|n| n.part == p.name && n.contact)
                .collect();
            let pos: Vec<_> = points.iter().map(|n| DVec3::from_array(n.pos)).collect();
            let patches = if class == PartClass::Lump {
                panels(&pos).map_err(|e| format!("{}: {e}", p.name))?
            } else {
                vec![skin_hull::hull(&pos)]
            };
            let before = occupied.len();
            for (plane, patch) in patches.into_iter().enumerate() {
                // The subframe inertia box spans the wheel wells and engine.
                // Only the transverse end members are continuous plates.
                if class == PartClass::Lump && p.name.starts_with("lump_subframe") && plane < 4 {
                    continue;
                }
                let faces: Vec<_> = patch
                    .iter()
                    .map(|ids| ids.map(|i| pos[i].as_vec3()))
                    .collect();
                if class == PartClass::Lump
                    && faces
                        .iter()
                        .any(|&f| occupied[..before].iter().any(|&o| !clears(f, o)))
                {
                    continue;
                }
                // A convex reinforcement may pierce an exterior panel even
                // when both parts passed their individual skin fits. Never
                // discard a steel face to hide such an intersection.
                if class == PartClass::Bumper {
                    for (ids, face) in patch.iter().zip(&faces) {
                        if let Some(i) = occupied[..before].iter().position(|&o| !clears(*face, o))
                        {
                            let other = &c.triangles[i];
                            return Err(format!(
                                "{} {:?} conflicts with {} {:?} at rest, check the two contact surfaces",
                                p.name, ids.map(|n| &points[n].name), other.part, other.nodes
                            ));
                        }
                    }
                }
                occupied.extend(faces);
                for ids in patch {
                    c.triangles.push(CoarseTri {
                        nodes: ids.map(|i| points[i].name.clone()),
                        part: p.name.clone(),
                        inner: true,
                        break_group: None,
                    });
                }
            }
            if occupied.len() == before {
                return Err(format!(
                    "{}: no clear internal contact surface; fit the physical frame to the assembly",
                    p.name
                ));
            }
            eprintln!(
                "coverage {} {} nodes {} triangles",
                p.name,
                points.len(),
                occupied.len() - before
            );
        }
    }
    Ok(())
}
// Check the geometry actually consumed by the solver. Even a part with no recognized
// mounts needs its own contact after release. A triangle bridging hosts cannot qualify.
pub(super) fn verify(
    car: &CoarseCar,
    loaded: &engine_softbody::desc::SoftVehicleDesc,
    // (parts the design says are met by their points and beams: `kit::loose::Loose::faces`)
    points: &[String],
) -> Result<(), String> {
    let owners: std::collections::HashMap<_, _> = car
        .nodes
        .iter()
        .map(|n| (n.name.as_str(), n.part.as_str()))
        .collect();
    let groups: Vec<_> = loaded
        .nodes
        .iter()
        .map(|n| owners.get(n.name.as_str()).copied())
        .collect();
    let mut missing = Vec::new();
    let surface = surface_nodes(loaded, &groups);
    for p in &car.parts {
        let owns = |i: u32| groups[i as usize] == Some(p.name.as_str());
        let n = (0..groups.len() as u32).filter(|&i| owns(i)).count();
        if p.class == PartClass::Tyre {
            continue;
        }
        if p.class == PartClass::Wheel
            && loaded.wheels.iter().any(|w| {
                w.node1 != w.node2
                    && owns(w.node1)
                    && owns(w.node2)
                    && w.radius > 0.
                    && w.width > 0.
            })
        {
            continue;
        }
        if !surface.iter().any(|&i| owns(i)) && !points.contains(&p.name) {
            missing.push(format!(
                "{} ({n} nodes, no usable part-local collision faces)",
                p.name
            ));
        }
    }
    if missing.is_empty() {
        return Ok(());
    }
    Err(format!("{}: missing collision coverage: {}. Author a surface on the part's own nodes or connect a dedicated wheel axle.", car.name, missing.join(", ")))
}

// Count only installed, live, nondegenerate triangles wholly on one part.
fn surface_nodes(
    loaded: &engine_softbody::desc::SoftVehicleDesc,
    groups: &[Option<&str>],
) -> std::collections::BTreeSet<u32> {
    surface_faces(loaded, groups)
        .into_iter()
        .flatten()
        .collect()
}

fn surface_faces(
    loaded: &engine_softbody::desc::SoftVehicleDesc,
    groups: &[Option<&str>],
) -> Vec<[u32; 3]> {
    let mut faces = Vec::new();
    for t in &loaded.triangles {
        if !t.collision {
            continue;
        }
        let Some(Some(group)) = groups.get(t.nodes[0] as usize) else {
            continue;
        };
        if !t
            .nodes
            .iter()
            .all(|&i| groups.get(i as usize) == Some(&Some(*group)))
        {
            continue;
        }
        let [a, b, c] = t
            .nodes
            .map(|i| glam::Vec3::from_array(loaded.nodes[i as usize].position));
        if (b - a).cross(c - a).length_squared() > 0. {
            faces.push(t.nodes);
        }
    }
    faces
}

// A cover can have many front-facing triangles and still leave a whole
// outboard grip as a lone contact point. Verify each grip after import.
pub(super) fn verify_grips(
    car: &CoarseCar,
    loaded: &engine_softbody::desc::SoftVehicleDesc,
) -> Result<(), String> {
    use super::super::coarse::{BeamKind, BeamRole};
    let owners: HashMap<_, _> = car
        .nodes
        .iter()
        .map(|n| (n.name.as_str(), n.part.as_str()))
        .collect();
    let groups: Vec<_> = loaded
        .nodes
        .iter()
        .map(|n| owners.get(n.name.as_str()).copied())
        .collect();
    // Use the same usable faces for both incidence and connectivity.
    // A disabled or collapsed triangle cannot bridge two spans.
    let faces: Vec<_> = surface_faces(loaded, &groups)
        .into_iter()
        .filter(|t| {
            groups[t[0] as usize] == Some("bumper_F")
                && t.iter().all(|&i| loaded.nodes[i as usize].contacter)
        })
        .collect();
    for side in ["fender_L", "fender_R"] {
        let mut found = false;
        for b in car
            .beams
            .iter()
            .filter(|b| b.kind == BeamKind::Normal && b.role == BeamRole::Mount)
        {
            for (grip, host) in [(&b.a, &b.b), (&b.b, &b.a)] {
                if owners.get(host.as_str()) != Some(&side)
                    || owners.get(grip.as_str()) != Some(&"bumper_F")
                {
                    continue;
                }
                found = true;
                if !faces
                    .iter()
                    .flatten()
                    .any(|&i| loaded.nodes[i as usize].name == *grip)
                {
                    return Err(format!("{side} grip {grip} needs a live bumper cover face"));
                }
            }
        }
        if !found {
            return Err(format!("missing cover grip on {side}"));
        }
    }
    if !returns::connected(&faces) {
        return Err("bumper cover needs a continuous sheet across both grips".into());
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::super::super::coarse::{CoarseNode, CoarsePart, Expect, Refs};
    use super::*;
    use engine_softbody::desc::{SoftNode, SoftTriangle, SoftVehicleDesc, SoftWheel};
    use engine_vehiclegen::crash::Zone;

    fn sample() -> (CoarseCar, SoftVehicleDesc) {
        let mut d = SoftVehicleDesc::default();
        let mut c = CoarseCar {
            format: 1,
            name: "web".into(),
            source: String::new(),
            parts: vec![CoarsePart {
                name: "bar".into(),
                class: PartClass::Bumper,
                zone: Zone::FrontLower,
                self_group: None,
            }],
            nodes: vec![],
            beams: vec![],
            triangles: vec![],
            wheels: vec![],
            refs: Refs {
                origin: "a".into(),
                back: "b".into(),
                left: "c".into(),
                up: "d".into(),
            },
            gauges: vec![],
            expect: Expect { total_mass: 4. },
            tri_aero: None,
            friction: None,
            visual: None,
        };
        for (name, pos) in [
            ("a", Vec3::ZERO),
            ("b", Vec3::X),
            ("c", Vec3::Y),
            ("d", Vec3::Z),
        ] {
            c.nodes.push(CoarseNode {
                name: name.into(),
                part: "bar".into(),
                pos: pos.as_dvec3().to_array(),
                mass: 1.,
                contact: true,
                zone: None,
            });
            d.nodes.push(SoftNode {
                name: name.into(),
                position: pos.to_array(),
                contacter: true,
                ..Default::default()
            });
        }
        (c, d)
    }

    #[test]
    fn exported_surface_must_be_local_live_and_have_area() {
        let (mut c, mut d) = sample();
        generate(&mut c, false).unwrap();
        assert_eq!(c.triangles.len(), 4);
        assert!(verify(&c, &d, &[]).unwrap_err().contains("bar (4 nodes"));
        d.triangles.push(SoftTriangle {
            nodes: [0, 1, 2],
            collision: false,
            ..Default::default()
        });
        assert!(verify(&c, &d, &[]).is_err());
        d.triangles[0].collision = true;
        verify(&c, &d, &[]).unwrap();
        c.nodes[2].part = "door".into();
        assert!(verify(&c, &d, &[]).is_err());
        d.triangles[0].nodes = [0, 1, 1];
        assert!(verify(&c, &d, &[]).is_err());
    }

    #[test]
    fn a_point_can_collide_without_carrying_a_sheet() {
        let (_, mut d) = sample();
        d.triangles.push(SoftTriangle {
            nodes: [0, 1, 2],
            collision: true,
            ..Default::default()
        });
        let mut owners = [Some("cover"); 4];
        let on = surface_nodes(&d, &owners);
        assert!(d.nodes[3].contacter && !on.contains(&3));
        assert_eq!(on.len(), 3);
        owners[1] = Some("lamp");
        assert!(surface_nodes(&d, &owners).is_empty());
    }

    #[test]
    fn both_grips_must_keep_a_face_after_import() {
        let (mut c, mut d) = sample();
        for n in &mut c.nodes {
            n.part = "bumper_F".into();
        }
        for (side, grip) in [("fender_L", "a"), ("fender_R", "d")] {
            let mut node = c.nodes[0].clone();
            node.name = side.into();
            node.part = side.into();
            c.nodes.push(node);
            c.beams.push(
                serde_json::from_value(serde_json::json!({
                    "a":side,"b":grip,"kind":"normal","part":side,"role":"mount"
                }))
                .unwrap(),
            );
        }
        d.triangles.push(SoftTriangle {
            nodes: [0, 1, 2],
            collision: true,
            ..Default::default()
        });
        assert!(verify_grips(&c, &d)
            .unwrap_err()
            .contains("fender_R grip d"));
        d.triangles.push(SoftTriangle {
            nodes: [1, 2, 3],
            collision: true,
            ..Default::default()
        });
        verify_grips(&c, &d).unwrap();
        d.nodes[1].contacter = false;
        assert!(verify_grips(&c, &d).is_err());
        d.nodes[1].contacter = true;
        d.nodes[3].contacter = false;
        assert!(verify_grips(&c, &d).is_err());
    }

    #[test]
    fn a_hub_needs_a_working_axle() {
        let (mut c, mut d) = sample();
        c.parts[0].class = PartClass::Wheel;
        assert!(verify(&c, &d, &[]).is_err());
        d.wheels.push(SoftWheel {
            node1: 0,
            node2: 1,
            radius: 0.3,
            width: 0.2,
            ..Default::default()
        });
        verify(&c, &d, &[]).unwrap();
        d.wheels[0].node2 = 0;
        assert!(verify(&c, &d, &[]).is_err());
        d.wheels[0].node2 = 1;
        c.nodes[1].part = "door".into();
        assert!(verify(&c, &d, &[]).is_err());
    }

    #[test]
    fn rejects_a_cover_cutting_the_new_steel_surface() {
        let (mut c, _) = sample();
        c.triangles.push(CoarseTri {
            part: "cover".into(),
            nodes: ["e", "f", "g"].map(str::to_owned),
            inner: false,
            break_group: None,
        });
        for (name, pos) in [
            ("e", [0.2, 0.2, -0.3]),
            ("f", [0.2, 0.2, 0.3]),
            ("g", [1.2, 0.2, 0.3]),
        ] {
            c.nodes.push(CoarseNode {
                name: name.into(),
                part: "cover".into(),
                pos,
                mass: 1.,
                contact: true,
                zone: None,
            });
        }
        let err = generate(&mut c, false).unwrap_err();
        assert!(err.contains("bar") && err.contains("cover"));
        assert_eq!(c.triangles.len(), 1);
        for n in &mut c.nodes[4..] {
            n.pos[1] += 1.;
        }
        generate(&mut c, false).unwrap();
        assert_eq!(c.triangles.len(), 5);
    }

    #[test]
    #[ignore = "KIT_CONTACT_DRAFT is fitted reduce_once JSON before internal surfaces"]
    fn fitted_contact_draft() {
        let path = std::env::var("KIT_CONTACT_DRAFT").unwrap();
        let mut c = CoarseCar::from_json(&std::fs::read_to_string(path).unwrap()).unwrap();
        generate(&mut c, false).unwrap();
        let checked = super::super::super::convert(&c.to_json()).unwrap();
        assert_eq!(checked.gate.hard, 0, "{}", checked.gate.failure_detail());
        verify(&c, &checked.gate.desc, &[]).unwrap();
    }

    #[test]
    fn rejects_panels_cutting_into_other_frames() {
        let base = [Vec3::ZERO, Vec3::X, Vec3::Y];
        let mid = (Vec3::X + Vec3::Y) * 0.25;
        let cross = [mid - Vec3::Z, mid + Vec3::Z, Vec3::X * 2.];
        assert!(!clears(base, cross));
        assert!(!clears(cross, base));
        assert!(clears(base, base.map(|p| p + Vec3::Z)));
    }
}
