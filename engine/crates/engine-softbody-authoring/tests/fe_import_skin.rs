//! The collision skin (`fe_import::skin`) on the committed box car summary
//! (`tests/data/fe_import/box_car/`): every skin hard rule of the lint passes on the surface
//! skin (no fallback to the hull); the skin follows the car, not its convex hull (the hood's
//! triangles lie on the hood, 0.47 m under the roof, and the roof's inside the cabin's width,
//! narrower than the doors); the FE outer surface lies near the skin; each door has its own
//! patch and is an opening of the body's; the same skin twice; the ground is solid (no outer
//! air under the floor); every surface node is held in three directions. On synthetic
//! planes: a piece meeting the patch at one node stays, and the front closes a strip below
//! its lowest row of nodes. Parking 1 s within 5 mm and a
//! 30 km/h wall creating no energy are `fe_import_reduce`'s tests, on this same skin.
//!
//! `cargo test --release -p engine-softbody-authoring --test fe_import_skin -- --nocapture`

use engine_softbody_authoring::authoring::fe_import::skin_surface::{self, Sample};
use engine_softbody_authoring::authoring::fe_import::{self, reduce, skin_mesh, skin_voxels, summary::Summary};
use engine_softbody_authoring::authoring::lint::Level;
use glam::DVec3;
use std::collections::HashMap;
use std::path::PathBuf;
use std::sync::OnceLock;

fn summary() -> &'static Summary {
    static S: OnceLock<Summary> = OnceLock::new();
    S.get_or_init(|| Summary::load(&PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/data/fe_import/box_car")).unwrap())
}

fn reduced() -> &'static reduce::Reduced {
    static R: OnceLock<reduce::Reduced> = OnceLock::new();
    R.get_or_init(|| reduce::reduce(summary(), &reduce::Options::default()).unwrap())
}

/// The skin's triangles as (part, three corners).
fn skin() -> Vec<(String, [DVec3; 3])> {
    let c = &reduced().car;
    let at: HashMap<&str, DVec3> = c.nodes.iter().map(|n| (n.name.as_str(), DVec3::from_array(n.pos))).collect();
    c.triangles.iter().map(|t| (t.part.clone(), [0, 1, 2].map(|k| at[t.nodes[k].as_str()]))).collect()
}

/// The highest skin point straight under (x, z), if any (a vertical line down).
fn top(tris: &[(String, [DVec3; 3])], x: f64, z: f64) -> Option<f64> {
    let mut best: Option<f64> = None;
    for (_, [a, b, c]) in tris {
        let (u, v, w) = (DVec3::new(a.x, 0.0, a.z), DVec3::new(b.x, 0.0, b.z), DVec3::new(c.x, 0.0, c.z));
        let p = DVec3::new(x, 0.0, z);
        let area = (v - u).cross(w - u).y;
        if area.abs() < 1e-12 {
            continue;
        }
        let l1 = (w - v).cross(p - v).y / area;
        let l2 = (u - w).cross(p - w).y / area;
        let l3 = 1.0 - l1 - l2;
        if l1 >= 0.0 && l2 >= 0.0 && l3 >= 0.0 {
            let y = l1 * a.y + l2 * b.y + l3 * c.y;
            best = Some(best.map_or(y, |q: f64| q.max(y)));
        }
    }
    best
}

#[test]
fn every_skin_hard_rule_passes_on_the_surface_skin() {
    let r = reduced();
    let k = &r.report.skin;
    println!("skin: {}; {} triangles (v1 hull {}); left out {:?}", k.method, k.triangles, k.hull_triangles, k.left_out);
    assert_eq!(k.method, "surface", "fell back: {:?}", k.failing);
    assert!(k.failing.is_empty(), "{:?}", k.failing);
    let conv = fe_import::convert(&r.car.to_json()).unwrap();
    for rule in ["skin_winding", "skin_facing", "skin_self_crossing", "skin_clearance", "skin_holes", "rest_penetration"] {
        let f = conv.gate.findings.iter().find(|f| f.rule == rule).unwrap_or_else(|| panic!("no finding {rule}"));
        println!("{rule}: {:?} {}", f.level, f.value);
        assert_ne!(f.level, Level::Fail, "{rule}: {} {:?}", f.value, f.offenders);
    }
    // a patch per part: every triangle's corners are its own part's nodes
    let part: HashMap<&str, &str> = r.car.nodes.iter().map(|n| (n.name.as_str(), n.part.as_str())).collect();
    for t in &r.car.triangles {
        assert!(t.nodes.iter().all(|n| part[n.as_str()] == t.part), "{:?} of {}", t.nodes, t.part);
    }
}

#[test]
fn the_skin_follows_the_hood_and_the_roof_not_a_hull() {
    // the deck: hood flat at y 0.9 (z 0.55 to 0.9, |x| < 0.7), roof at 1.37 (z -0.65 to
    // -2.4, |x| < 0.7), doors at |x| 0.85; the hull spans from the roof's front edge to the
    // hood's nose, 0.1-0.4 m above the hood
    let tris = skin();
    let hood: Vec<_> = tris.iter().filter(|t| t.0 == "hood").cloned().collect();
    assert!(!hood.is_empty());
    for (_, c) in &hood {
        for p in c {
            assert!((p.y - 0.9).abs() <= 0.03, "hood skin corner at {p:?}");
        }
    }
    let mut n = 0;
    for x in [-0.4, 0.0, 0.4] {
        for z in [0.2, 0.45, 0.7] {
            if let Some(y) = top(&tris, x, z) {
                println!("over the hood ({x}, {z}): skin at {y:.3}");
                assert!((y - 0.9).abs() <= 0.03, "over the hood at ({x}, {z}) the skin is at {y:.3}, not the hood's 0.9");
                n += 1;
            }
        }
    }
    assert!(n >= 6, "the hood's skin covers {n} of 9 probes");
    let mut m = 0;
    for x in [-0.4, 0.0, 0.4] {
        for z in [-1.0, -1.5, -2.0] {
            if let Some(y) = top(&tris, x, z) {
                assert!((y - 1.37).abs() <= 0.03, "over the roof at ({x}, {z}) the skin is at {y:.3}");
                m += 1;
            }
        }
    }
    assert!(m >= 6, "the roof's skin covers {m} of 9 probes");
    // the roof's skin keeps to the cabin's width (pillars at |x| 0.79), inside the doors'
    for (part, c) in &tris {
        if part == "body" && c.iter().all(|p| p.y > 1.25) {
            assert!(c.iter().all(|p| p.x.abs() <= 0.79 + 0.03), "roof skin wider than the cabin: {c:?}");
        }
    }
}

#[test]
fn the_fe_outer_surface_lies_near_the_skin() {
    let k = &reduced().report.skin;
    for p in &k.parts {
        println!(
            "{}: {} skin nodes, {} triangles, edge p50 {:.3} m, FE to skin mean {:.3} p99 {:.3} max {:.3} m, lost {:.2} m2",
            p.part, p.skin_nodes, p.triangles, p.edge_p50_m, p.fe_to_skin_mean_m, p.fe_to_skin_p99_m, p.fe_to_skin_max_m, p.lost_m2
        );
    }
    println!("whole car: mean {:.3} p99 {:.3} max {:.3} m (v1 hull {:?})", k.fe_to_skin[0], k.fe_to_skin[1], k.fe_to_skin[2], k.hull_fe_to_skin);
    // the closures (doors, hood): p99 within 0.25 m of their own skin (measured 0.10 and
    // 0.12); the whole car's mean within 0.17 m (measured 0.153). The box car's cabin is open
    // behind its C pillars: the floor's top inside it is outer surface (a strip |x| < 0.27,
    // where the envelope's ball reaches between the rails), with one row of floor nodes on it
    // (x = 0) and the body at its node cap: no triangles. Before the ground was solid that
    // floor was outer from below too and its down-facing normal won, which hid it (0.073).
    // The pillars and sills, 6 cm wide members, carry no triangles at this node spacing.
    for p in k.parts.iter().filter(|p| p.part != "body") {
        assert!(p.fe_to_skin_p99_m <= 0.25, "{}: p99 {:.3} m", p.part, p.fe_to_skin_p99_m);
    }
    assert!(k.fe_to_skin[0] <= 0.17, "mean {:.3} m", k.fe_to_skin[0]);
}

#[test]
fn the_ground_is_solid_so_no_air_under_the_car_is_outer() {
    // the box car's floor is at y 0.25 over the ground (y 0): the slot under it, a quarter
    // of the envelope ball's width, is closed. With no ground the ball rolled under the car
    // and the air there was outer air seen sideways (every wall under a real car's floor
    // took surface nodes and counted in coverage)
    let s = summary();
    let parts: Vec<usize> = (0..s.model.parts.len()).filter(|&p| s.model.parts[p].excluded.is_none()).collect();
    let v = skin_voxels::grid(s, &parts);
    for x in [0.0, 0.3, 0.6] {
        for z in [-0.9, -1.5, -2.1] {
            for y in [0.05, 0.12, 0.2] {
                assert!(!v.has(v.cell(DVec3::new(x, y, z)), skin_voxels::OUTER), "outer air under the floor at ({x}, {y}, {z})");
            }
        }
    }
    // beside the car it is outer
    assert!(v.has(v.cell(DVec3::new(1.3, 0.12, -1.5)), skin_voxels::OUTER));
    // and no part's outer surface lies under the floor inside the sills
    let skin_surface::Outer(samples, ..) = skin_surface::outer_samples(s, &fe_import::classify::classify(s, &Default::default()).unwrap());
    for p in samples.iter().flatten() {
        assert!(!(p.p.y < 0.24 && p.p.x.abs() < 0.68 && (-2.4..=-0.5).contains(&p.p.z)), "outer surface under the floor at {:?}", p.p);
    }
}

#[test]
fn the_underside_is_closed_on_the_floor_and_faces_down() {
    // rulebook C11: the shell closed underneath on the nodes it has. The box car's floor is
    // at y 0.25 between sills at |x| 0.79: its underside is seen from below only (no ground
    // under the car for the underside's ball), so it is the underside's (`Outer`'s `.2`),
    // facing down, and none of it is in the side's samples (the test above)
    let s = summary();
    let skin_surface::Outer(side, _, under, _) = skin_surface::outer_samples(s, &fe_import::classify::classify(s, &Default::default()).unwrap());
    let floor: Vec<&Sample> = under.iter().flatten().filter(|p| p.p.y < 0.3 && p.p.x.abs() < 0.68 && (-2.4..=-0.5).contains(&p.p.z)).collect();
    let area: f64 = floor.iter().map(|p| p.area).sum();
    println!("underside under the floor: {} samples, {area:.2} m2; whole underside {:.2} m2", floor.len(), under.iter().flatten().map(|p| p.area).sum::<f64>());
    assert!(area > 0.5, "the floor's underside: {area:.2} m2");
    // (the rest: the sides of the rails and cross members under it)
    let facing: f64 = floor.iter().filter(|p| p.n.y < -0.3).map(|p| p.area).sum();
    println!("of it facing down {facing:.2} m2");
    assert!(facing >= 0.7 * area, "the floor's underside faces down on {facing:.2} of {area:.2} m2");
    // and the side's samples never take what the underside has (a cell is one or the other)
    let side_cells: std::collections::HashSet<[i64; 3]> = side.iter().flatten().map(|p| (p.p / 0.015).floor().as_i64vec3().to_array()).collect();
    let both = floor.iter().filter(|p| side_cells.contains(&(p.p / 0.015).floor().as_i64vec3().to_array())).count();
    assert!(both * 20 <= floor.len(), "{both} of {} floor samples in the side's cells too", floor.len());
    // the skin: triangles under the floor face down (out of the car; the lint's facing,
    // winding, holes and crossing rules pass on the whole skin: the first test), joined to
    // the rest of the body's patch along an edge (no island)
    let r = reduced();
    let c = &r.car;
    let at: HashMap<&str, DVec3> = c.nodes.iter().map(|n| (n.name.as_str(), DVec3::from_array(n.pos))).collect();
    let body: Vec<[&str; 3]> = c.triangles.iter().filter(|t| t.part == "body").map(|t| [0, 1, 2].map(|k| t.nodes[k].as_str())).collect();
    let nrm = |t: &[&str; 3]| (at[t[1]] - at[t[0]]).cross(at[t[2]] - at[t[0]]).normalize();
    let down: Vec<&[&str; 3]> = body.iter().filter(|t| nrm(t).y < -0.3).collect();
    // (under the floor: behind the firewall, deck x 1500 = z -0.6 m; ahead of it the front
    // rails' bottom walls lie as low, a face of their own: with the engine on four mounts a
    // rail's bottom is one triangle meeting the floor's patch at a node, as skin_mesh keeps)
    let low: Vec<&&[&str; 3]> = down.iter().filter(|t| t.iter().all(|n| at[n].y < 0.35 && at[n].z < -0.6)).collect();
    println!("body: {} triangles, {} facing down, {} of them on the floor", body.len(), down.len(), low.len());
    // (the box car has one row of floor nodes, at x = 0, and its sills' nodes: two triangles)
    assert!(!low.is_empty(), "no triangle under the floor");
    for t in &low {
        let joined = body.iter().any(|u| !std::ptr::eq(u, **t) && t.iter().filter(|n| u.contains(n)).count() == 2);
        assert!(joined, "an island triangle under the floor {t:?}");
    }
    let r2 = &r.report.skin;
    println!("underside {:.2} m2, its distance to the skin p99 {:.3} m", r2.under_m2, r2.under_to_skin[1]);
}

#[test]
fn the_body_bottom_is_its_lowest_steel_facing_down_with_the_wells_open() {
    // rulebook C11, §12: the body's bottom (`Outer`'s `.3`) is its own steel seen from straight
    // below with the other parts taken away: under the floor between the sills, facing down,
    // nothing over a wheel's well, nothing up in the cabin
    let s = summary();
    let cls = fe_import::classify::classify(s, &Default::default()).unwrap();
    let skin_surface::Outer(_, _, _, bottom) = skin_surface::outer_samples(s, &cls);
    let body = cls.groups.iter().position(|g| g.name == "body").unwrap();
    assert!(bottom.iter().enumerate().all(|(g, v)| g == body || v.is_empty()), "only the body has a bottom");
    let b = &bottom[body];
    let floor: Vec<&Sample> = b.iter().filter(|p| p.p.x.abs() < 0.68 && (-2.4..=-0.7).contains(&p.p.z)).collect();
    let area: f64 = floor.iter().map(|p| p.area).sum();
    let down: f64 = floor.iter().filter(|p| p.n.y < -0.3).map(|p| p.area).sum();
    let high = b.iter().filter(|p| p.p.y > 0.7).count();
    println!("bottom: {} samples; between the sills {area:.2} m2, {down:.2} facing down; over 0.7 m: {high}", b.len());
    // 1.36 m by 1.7 m of floor, all of it the lowest steel in its column
    assert!(area > 0.9 * 1.36 * 1.7, "the floor's bottom: {area:.2} m2");
    assert!(down >= 0.9 * area, "facing down on {down:.2} of {area:.2} m2");
    assert_eq!(high, 0, "nothing up in the cabin");
    for w in &cls.wheels {
        let n = b.iter().filter(|p| (p.p.z - w.centre.z).abs() < w.radius && (p.p.x - w.centre.x).abs() < 0.5 * w.width).count();
        assert_eq!(n, 0, "{} samples over the well of {}", n, w.name);
    }
    // the skin closes the floor: down-facing body triangles under most of it, at the floor's
    // height (not spanning up into the car)
    let tris = skin();
    let under = |x: f64, z: f64| {
        tris.iter().filter(|(p, _)| p == "body").any(|(_, [a, b2, c])| {
            let n = (*b2 - *a).cross(*c - *a);
            if n.y >= 0.0 || n.normalize().y > -0.3 {
                return false;
            }
            let (u, v, w2, q) = (DVec3::new(a.x, 0.0, a.z), DVec3::new(b2.x, 0.0, b2.z), DVec3::new(c.x, 0.0, c.z), DVec3::new(x, 0.0, z));
            let ar = (v - u).cross(w2 - u).y;
            let (l1, l2) = ((w2 - v).cross(q - v).y / ar, (u - w2).cross(q - w2).y / ar);
            l1 >= 0.0 && l2 >= 0.0 && l1 + l2 <= 1.0 && a.y.max(b2.y).max(c.y) < 0.45
        })
    };
    let pts: Vec<(f64, f64)> = (0..=12).flat_map(|i| (0..=16).map(move |j| (-0.6 + 0.1 * i as f64, -2.3 + 0.1 * j as f64))).collect();
    let covered = pts.iter().filter(|&&(x, z)| under(x, z)).count();
    println!("floor points under a down-facing body triangle: {covered} of {}", pts.len());
    assert!(covered * 10 >= pts.len() * 8, "the floor is closed underneath at {covered} of {} points", pts.len());
}

#[test]
fn every_sheet_node_is_in_a_beamed_tetrahedron_with_the_skin_in() {
    // rulebook B2 by construction once the skin's nodes took their share of each part's count
    // (`skin_nodes::close_tetra`)
    let r = reduced();
    let b2: Vec<_> = r.report.rules.iter().filter(|x| x.id == "B2").collect();
    println!("{:?}", b2.iter().map(|x| (&x.value, x.pass)).collect::<Vec<_>>());
    assert!(!b2.is_empty() && b2.iter().all(|x| x.pass == Some(true)), "B2 {:?}", b2.iter().map(|x| &x.value).collect::<Vec<_>>());
}

#[test]
fn a_bumper_strip_outline_is_both_its_edges() {
    // a cover's face is a strip 15-25 cm tall: its triangles need nodes on both edges, so the
    // surface nodes' gap is the outline's there (`skin_surface::outline`). A strip 1.6 m by
    // 0.2 m: the samples on its edges (within 8 mm, a sample apart) are outline, its middle not
    let s = plane(&[(-0.8, -0.1, 0.8, 0.1)]);
    let cand: Vec<(DVec3, DVec3)> = s.iter().map(|x| (x.p, x.n)).collect();
    let line = skin_surface::outline(&s, &cand);
    let edge = |p: DVec3| (p.z.abs() - 0.1).abs() < 0.008 || (p.x.abs() - 0.8).abs() < 0.008;
    let mid = |p: DVec3| p.z.abs() < 0.03 && p.x.abs() < 0.7;
    let (e, m): (Vec<_>, Vec<_>) = (s.iter().zip(&line).filter(|(x, _)| edge(x.p)).collect(), s.iter().zip(&line).filter(|(x, _)| mid(x.p)).collect());
    println!("edge samples on the outline {} of {}; middle {} of {}", e.iter().filter(|x| *x.1).count(), e.len(), m.iter().filter(|x| *x.1).count(), m.len());
    assert!(e.iter().all(|x| *x.1), "every edge sample is outline");
    assert!(m.iter().all(|x| !*x.1), "no middle sample is outline");
}

/// Points over the plane y = 0 (outward +y) inside `rects` (x0, z0, x1, z1), 1.5 cm apart.
fn plane(rects: &[(f64, f64, f64, f64)]) -> Vec<Sample> {
    let mut v = Vec::new();
    for &(x0, z0, x1, z1) in rects {
        let (nx, nz) = (((x1 - x0) / 0.015).round() as usize, ((z1 - z0) / 0.015).round() as usize);
        for i in 0..=nx {
            for j in 0..=nz {
                v.push(Sample { p: DVec3::new(x0 + (x1 - x0) * i as f64 / nx as f64, 0.0, z0 + (z1 - z0) * j as f64 / nz as f64), n: DVec3::Y, area: 2.25e-4, kind: skin_surface::OWN });
            }
        }
    }
    v
}

#[test]
fn a_piece_meeting_the_patch_at_one_node_stays() {
    // a 2 x 1 m panel and a 0.5 m square meeting it at one corner (a fender meeting the
    // body's skin only at the A-pillar's foot): the square's two triangles have a 2 m
    // outline, but the lint joins open edges at shared nodes, so it is part of the panel's
    // outline, not a hole. The patch dropped such pieces (the Camry's fenders)
    let pos: Vec<DVec3> = [(0.0, 0.0), (1.0, 0.0), (2.0, 0.0), (0.0, 1.0), (1.0, 1.0), (2.0, 1.0), (2.5, 1.0), (2.0, 1.5), (2.5, 1.5)].iter().map(|&(x, z)| DVec3::new(x, 0.0, z)).collect();
    let p = skin_mesh::patch(&pos, &plane(&[(0.0, 0.0, 2.0, 1.0), (2.0, 1.0, 2.5, 1.5)]));
    let square = p.tris.iter().filter(|t| t.iter().all(|&i| pos[i].x >= 2.0 && pos[i].z >= 1.0)).count();
    assert_eq!(square, 2, "{:?}", p.tris);
    assert!(p.tris.len() >= 6, "{:?}", p.tris);
}

#[test]
fn the_front_closes_a_strip_below_the_lowest_row() {
    // a door's bottom: a 1 m x 0.3 m strip with three nodes along its top and one at each
    // bottom corner. The middle node's cell reaches the bottom edge, so the bottom corners'
    // cells never meet and the Delaunay pass leaves the triangle along the bottom out (the
    // Camry's doors below their lowest row); the front closes it with the nodes there
    let pos: Vec<DVec3> = [(0.0, 0.3), (0.5, 0.3), (1.0, 0.3), (0.0, 0.0), (1.0, 0.0)].iter().map(|&(x, z)| DVec3::new(x, 0.0, z)).collect();
    let p = skin_mesh::patch(&pos, &plane(&[(0.0, 0.0, 1.0, 0.3)]));
    let area: f64 = p.tris.iter().map(|t| 0.5 * (pos[t[1]] - pos[t[0]]).cross(pos[t[2]] - pos[t[0]]).length()).sum();
    assert!((area - 0.3).abs() < 1e-9, "covered {area:.3} of 0.3 m2: {:?}", p.tris);
    assert!(p.tris.iter().all(|t| (pos[t[1]] - pos[t[0]]).cross(pos[t[2]] - pos[t[0]]).y > 0.0), "wound outward: {:?}", p.tris);
}

#[test]
fn every_surface_node_is_held_in_three_directions() {
    // a surface node held only by nodes in one plane (a flat roof's) sags: the Yaris parked
    // 6.8 mm off at a roof surface node; skin_nodes::hold adds one out of the plane
    let c = &reduced().car;
    let at: HashMap<&str, DVec3> = c.nodes.iter().map(|n| (n.name.as_str(), DVec3::from_array(n.pos))).collect();
    let surface = |n: &str| {
        let b = n.trim_end_matches(['l', 'r', 'c']);
        let digits = b.len() - b.trim_end_matches(|ch: char| ch.is_ascii_digit()).len();
        digits > 0 && b[..b.len() - digits].ends_with('s') && b.len() - digits >= 2
    };
    let mut seen = 0;
    for n in c.nodes.iter().filter(|n| surface(&n.name)) {
        let p = at[n.name.as_str()];
        let dirs: Vec<DVec3> = c.beams.iter().filter_map(|b| if b.a == n.name { Some(at[b.b.as_str()]) } else if b.b == n.name { Some(at[b.a.as_str()]) } else { None }).map(|q| (q - p).normalize()).collect();
        let mut best = 0.0f64;
        for i in 0..dirs.len() {
            for j in i + 1..dirs.len() {
                for k in j + 1..dirs.len() {
                    best = best.max(dirs[i].cross(dirs[j]).dot(dirs[k]).abs());
                }
            }
        }
        assert!(best >= 0.1, "{}: its beams lie in one plane (best triple {best:.3})", n.name);
        seen += 1;
    }
    // the node budget counts the skin's nodes inside each part's count and places the
    // structure on the outer surface first, so the box car may need none of its own
    let rep = &reduced().report;
    let skin: usize = rep.budget.as_ref().unwrap().parts.iter().flatten().map(|p| p.skin).sum();
    assert!(seen > 0 || skin == 0, "{seen} surface nodes, the budget reserved {skin}");
}

#[test]
fn each_door_has_its_own_patch_and_is_an_opening_of_the_body() {
    let tris = skin();
    for (door, s) in [("door_FL", 1.0), ("door_FR", -1.0)] {
        let own: Vec<_> = tris.iter().filter(|t| t.0 == door).collect();
        assert!(own.len() >= 4, "{door}: {} triangles", own.len());
        // its skin on the door's plane (|x| 0.85)
        for (_, c) in &own {
            assert!(c.iter().all(|p| (p.x * s - 0.85).abs() <= 0.03), "{door}: {c:?}");
        }
        // no body triangle over the door's aperture (z -0.7 to -1.65, y 0.41 to 1.26, at
        // the door's side)
        for (part, c) in tris.iter().filter(|t| t.0 == "body") {
            let m = (c[0] + c[1] + c[2]) / 3.0;
            let over = m.x * s > 0.75 && (-1.63..=-0.72).contains(&m.z) && (0.43..=1.24).contains(&m.y);
            assert!(!over, "{part} triangle over {door}'s aperture: {c:?}");
        }
    }
    let k = &reduced().report.skin;
    let body = k.parts.iter().find(|p| p.part == "body").unwrap();
    assert!(body.openings >= 1 && body.holes == 0, "body: {} openings, {} holes", body.openings, body.holes);
}

#[test]
fn the_ends_pass_puts_nodes_on_the_farthest_ahead_paint_first() {
    // a bumper's face ahead of the front axle (z 0): 1.6 m wide, 0.4 m tall, bowed forward
    // (z = 1 - 0.3 x^2), facing +z; the part's only nodes on its beam 8 cm behind the face.
    // The paint leads them: the first node goes to the face's most forward point, and when the
    // pass is done no paint leads the nodes by more than 3 cm where a node may go
    use engine_softbody_authoring::authoring::fe_import::skin_ends::{self, LEAD_TOL};
    let mut cand = Vec::new();
    for i in 0..=32 {
        for j in 0..=8 {
            let (x, y) = (-0.8 + 0.05 * i as f64, 0.3 + 0.05 * j as f64);
            cand.push((DVec3::new(x, y, 1.0 - 0.3 * x * x), DVec3::new(0.6 * x, 0.0, 1.0).normalize()));
        }
    }
    let have = vec![DVec3::new(-0.3, 0.5, 0.893), DVec3::new(0.3, 0.5, 0.893)];
    let ok = |q: DVec3, nodes: &[DVec3]| nodes.iter().all(|h| h.distance(q) >= 0.12);
    let both = |q: DVec3| vec![q];
    let own = vec![true; cand.len()];
    let placed = skin_ends::place(&cand, &own, &have, 0.0, -3.0, &ok, &both, usize::MAX);
    assert!(!placed.is_empty());
    let first = cand[placed[0]].0;
    assert!(first.x.abs() < 1e-9, "the first node at the face's most forward point, not {first:?}");
    let mut nodes = have.clone();
    nodes.extend(placed.iter().map(|&i| cand[i].0));
    for (p, n) in &cand {
        let e = skin_ends::end_of(*p, *n, 0.0, -3.0);
        let l = skin_ends::lead(*p, e, &nodes);
        let blocked = nodes.iter().any(|h| h.distance(*p) < 0.12);
        assert!(l <= LEAD_TOL || blocked, "paint at {p:?} leads its nodes by {l:.3} m");
    }
    // the rear's paint (behind zr, facing back) is an end too; a side face is not
    assert_eq!(skin_ends::end_of(DVec3::new(0.0, 0.5, -3.5), DVec3::NEG_Z, 0.0, -3.0), -1.0);
    assert_eq!(skin_ends::end_of(DVec3::new(0.9, 0.5, 1.0), DVec3::X, 0.0, -3.0), 0.0);
}

#[test]
fn no_skin_triangle_is_a_sliver() {
    // rulebook C8 by construction: a hole filling's sliver is flipped, split at its apex, or
    // its apex left out of the skin
    let c = &reduced().car;
    let at: HashMap<&str, DVec3> = c.nodes.iter().map(|n| (n.name.as_str(), DVec3::from_array(n.pos))).collect();
    for t in &c.triangles {
        let [a, b, d] = [0, 1, 2].map(|k| at[t.nodes[k].as_str()]);
        assert!(!skin_mesh::sliver(a, b, d), "sliver {:?} on {}", t.nodes, t.part);
    }
}

#[test]
fn the_same_skin_twice() {
    let a = reduce::reduce(summary(), &reduce::Options::default()).unwrap();
    let b = reduce::reduce(summary(), &reduce::Options::default()).unwrap();
    assert_eq!(serde_json::to_string(&a.car.triangles).unwrap(), serde_json::to_string(&b.car.triangles).unwrap());
    assert_eq!(serde_json::to_string(&a.report.skin).unwrap(), serde_json::to_string(&b.report.skin).unwrap());
}

/// Rulebook N13 on the patch builder (`skin_mesh::patch_mirrored`): a square lattice of nodes
/// on a plane symmetric about x = 0 (every square's two diagonals tie, the choice the greedy
/// order makes by index) gives a skin whose every triangle off the centre plane has its mirror
/// image.
#[test]
fn the_patch_is_mirror_symmetric() {
    let mut pos = Vec::new();
    for i in -3i32..=3 {
        for k in 0..4 {
            pos.push(DVec3::new(0.3 * i as f64, 0.0, 0.3 * k as f64));
        }
    }
    let key = |p: DVec3| ((p.x * 1e6).round() as i64, (p.z * 1e6).round() as i64);
    let at: HashMap<(i64, i64), usize> = pos.iter().enumerate().map(|(k, &p)| (key(p), k)).collect();
    let mirror: Vec<Option<usize>> = pos.iter().map(|p| at.get(&key(DVec3::new(-p.x, p.y, p.z))).copied()).collect();
    let samples = plane(&[(-0.9, 0.0, 0.9, 0.9)]);
    let p = skin_mesh::patch_mirrored(&pos, &samples, Some(&mirror));
    let sorted = |t: [usize; 3]| {
        let mut s = t;
        s.sort_unstable();
        s
    };
    let set: std::collections::BTreeSet<[usize; 3]> = p.tris.iter().map(|&t| sorted(t)).collect();
    let spans = |t: &[usize; 3]| t.iter().any(|&i| pos[i].x > 0.0) && t.iter().any(|&i| pos[i].x < 0.0);
    let lone: Vec<&[usize; 3]> = p.tris.iter().filter(|t| !spans(t) && !set.contains(&sorted(t.map(|i| mirror[i].unwrap())))).collect();
    let plain = skin_mesh::patch(&pos, &samples);
    let plain_set: std::collections::BTreeSet<[usize; 3]> = plain.tris.iter().map(|&t| sorted(t)).collect();
    let plain_lone = plain.tris.iter().filter(|t| !spans(t) && !plain_set.contains(&sorted(t.map(|i| mirror[i].unwrap())))).count();
    println!("{} triangles, {} without their image (unpaired builder: {} of {})", p.tris.len(), lone.len(), plain_lone, plain.tris.len());
    assert!(p.tris.len() >= 30, "{:?}", p.tris);
    assert!(lone.is_empty(), "{lone:?}");
    // the box car's whole pipeline (the manifold paired, then the front's closing, the hole
    // fill and the islands, which are not paired yet): reported, not yet zero
    println!("box car parts with triangles missing their image: {:?}", reduced().report.skin.unmirrored);
}

/// Rulebook §12.af: a structure node of the body that lies on its outer surface (within 2 cm
/// of its side, top, underside or bottom) is a skin node: every one is in the body patch's node
/// set, and at least two thirds of them carry triangles (the box car's body has no separate
/// surface nodes: its structure is its whole skin).
#[test]
fn a_structure_node_on_the_outer_surface_is_a_skin_node() {
    let shell = &reduced().report.skin.shell;
    let body = shell.iter().find(|r| r.group == "body").expect("the body's shell-skin row");
    println!("{body:?}");
    assert!(body.structure_on > 0, "{body:?}");
    assert_eq!(body.structure_in_set, body.structure_on, "a structure node on the surface left out of the patch's set");
    // measured 47 of 68 (2026-11-30): the rest at the patch's seams and repairs
    assert!(body.structure_on_tri > 0 && 3 * body.structure_on_tri >= 2 * body.structure_on, "structure nodes on the surface without a triangle: {body:?}");
}

/// The separate surface nodes only fill what the structure leaves uncovered (rulebook §12.af,
/// `skin_surface::surface_nodes`): with the body's own outer samples as its nodes nothing is
/// added; with none, the surface gets nodes; with half its nodes kept (every second of the
/// first pass), fewer than with none.
#[test]
fn surface_nodes_only_fill_what_the_structure_leaves() {
    let s = summary();
    let cls = fe_import::classify::classify(s, &Default::default()).unwrap();
    let skin_surface::Outer(side, ..) = skin_surface::outer_samples(s, &cls);
    let g = 0;
    let own: Vec<DVec3> = side[g].iter().filter(|x| x.kind != skin_surface::GLASS).map(|x| x.p).collect();
    let none = skin_surface::surface_nodes(&side[g], &[], &cls, g, true, 0.12, 0.05, 0.06);
    let half: Vec<DVec3> = none.iter().step_by(2).copied().collect();
    let some = skin_surface::surface_nodes(&side[g], &half, &cls, g, true, 0.12, 0.05, 0.06);
    let all = skin_surface::surface_nodes(&side[g], &own, &cls, g, true, 0.12, 0.05, 0.06);
    println!("surface nodes: {} with no structure, {} with every second of those as structure, {} with the whole surface as structure", none.len(), some.len(), all.len());
    assert!(!none.is_empty());
    assert!(all.is_empty(), "{all:?}");
    assert!(some.len() < none.len());
    // none of the added nodes stands where a structure node already covers the surface
    for p in &some {
        assert!(half.iter().all(|h| h.distance(*p) >= 0.12 && DVec3::new(-h.x, h.y, h.z).distance(*p) >= 0.12), "{p}");
    }
}

/// Rulebook §12.af, N12: a bumper bolt's body seed within `reduce::BOLT_SHARE` (the hardware's
/// 0.15 m reach) of a member's seed stands at that member's node, on its own side; one farther
/// keeps its FE join; with the switch off nothing moves.
#[test]
fn a_bolt_site_shares_a_members_end_node_within_the_reach() {
    let member = DVec3::new(0.45, 0.40, 1.80);
    let tags: Vec<String> = ["member rail z", "bumper bolts", "bumper bolts", "bumper bolts"].iter().map(|s| s.to_string()).collect();
    let start = vec![member, DVec3::new(-0.50, 0.45, 1.85), DVec3::new(0.45, 0.40, 2.10), DVec3::new(0.40, 0.42, 1.83)];
    let mut off = start.clone();
    let (dist, n) = reduce::share_bolts_in(&mut off, &tags, false);
    assert_eq!((n, &off), (0, &start));
    assert!((dist[0] - DVec3::new(0.50, 0.45, 1.85).distance(member)).abs() < 1e-12);
    let mut on = start.clone();
    let (_, n) = reduce::share_bolts_in(&mut on, &tags, true);
    assert_eq!(n, 2);
    assert_eq!(on[1], DVec3::new(-member.x, member.y, member.z), "a right-side bolt takes the member's image");
    assert_eq!(on[2], start[2], "0.30 m away: past the reach, the join stays");
    assert_eq!(on[3], member);
    assert!(start[1].distance(on[1]) <= reduce::BOLT_SHARE && start[3].distance(on[3]) <= reduce::BOLT_SHARE);
}

/// With the shell skin and the bolts' sharing on (§12.af, off by default), the box car's body
/// keeps its count (inside N2's band or its recorded yield) and its separate surface nodes take
/// at most what the seeds leave and the skin's share allows.
#[test]
fn the_shell_skin_keeps_the_body_count() {
    let o = reduce::Options { shell_skin: true, bolt_share: true, ..Default::default() };
    let r = reduce::reduce(summary(), &o).unwrap();
    let b = r.report.budget.as_ref().unwrap();
    let pb = b.parts[0].as_ref().unwrap();
    let base = reduced().report.budget.as_ref().unwrap().parts[0].clone().unwrap();
    let body = r.car.nodes.iter().filter(|n| n.part == "body" && !n.name.contains("rg")).count();
    println!("body: count {} (base {}), structure {} skin {} (base {} + {}), nodes {body}", pb.count, base.count, pb.structure, pb.skin, base.structure, base.skin);
    assert_eq!(pb.count, base.count);
    assert!(pb.skin <= base.skin && pb.structure >= base.structure);
    assert!(body <= pb.count + 1, "{body} nodes on a count of {}", pb.count);
    let n2 = r.report.rules.iter().find(|x| x.id == "N2").unwrap();
    assert!(n2.pass != Some(false) || pb.yields.iter().any(|y| y.starts_with("N2")), "{n2:?}");
}

/// Rulebook §12.ah (`FE_OUTER_WALL=1`, `reduce::Options::outer_wall`, off by default): a body
/// member's station node whose cell has an outer wall stands on the outer surface (within
/// 2 cm of the nearest outer sample); the mounts' nodes do not move; with the switch off the
/// car is unchanged.
#[test]
fn a_member_node_with_an_outer_wall_stands_on_it() {
    use fe_import::{budget::Budget, cut::CutIndex, members, summary::Grid};
    let s = summary();
    let cls = fe_import::classify::classify(s, &Default::default()).unwrap();
    let surface = skin_surface::outer_samples(s, &cls);
    let outer: Vec<Vec<DVec3>> = surface.0.iter().map(|v| v.iter().filter(|x| x.kind != skin_surface::GLASS).map(|x| x.p).collect()).collect();
    let budget = Budget::plan(&cls, &surface.0);
    let counts: Vec<Option<usize>> = (0..cls.groups.len()).map(|g| budget.count(g)).collect();
    let index = CutIndex::new(s.cut_mesh());
    let (off, on) = (members::seeds(&cls, &index, &outer, &counts, false), members::seeds(&cls, &index, &outer, &counts, true));
    let g = cls.groups.iter().position(|x| x.name == "body").unwrap();
    let og = Grid::new(outer[g].clone(), 0.05);
    assert_eq!(off[g].len(), on[g].len());
    let moved: Vec<(DVec3, DVec3)> = off[g].iter().zip(&on[g]).filter(|(a, b)| a.0 != b.0).map(|(a, b)| (a.0, b.0)).collect();
    println!("body member seeds: {} of {} on their cell's outer wall; off the surface before {:?}", moved.len(), on[g].len(), moved.iter().map(|m| (og.dist(m.0, 0.3) * 100.0).round() / 100.0).collect::<Vec<_>>());
    assert!(!moved.is_empty(), "no box-car member has an outer wall");
    for (a, b) in &moved {
        assert!(og.dist(*b, 0.3) <= 0.02, "{a} -> {b}: {:.3} m off the outer surface", og.dist(*b, 0.3));
        assert!(og.dist(*b, 0.3) <= og.dist(*a, 0.3) + 1e-9, "{a} -> {b} farther from the surface");
    }
    let r = reduce::reduce(s, &reduce::Options { outer_wall: true, ..Default::default() }).unwrap();
    let base = &reduced().car;
    // every hardware site's node (mounts, hinges, latches, bolts: the base car's node nearest
    // its FE join, within 3 cm) stands at the same place with the switch on
    let has = |c: &fe_import::coarse::CoarseCar, p: DVec3| c.nodes.iter().any(|n| DVec3::from_array(n.pos).distance(p) < 1e-9);
    let nearest = |p: DVec3| base.nodes.iter().map(|n| DVec3::from_array(n.pos)).min_by(|a, b| a.distance(p).total_cmp(&b.distance(p))).filter(|q| q.distance(p) < 0.03);
    let mounts: Vec<DVec3> = fe_import::hardware::sites(s, &cls).iter().flat_map(|st| [DVec3::from_array(st.at), DVec3::from_array(st.to_at)]).filter_map(nearest).collect();
    println!("hardware sites at their FE joins: {}", mounts.len());
    assert!(!mounts.is_empty());
    for p in &mounts {
        assert!(has(&r.car, *p), "a site's node at {p} moved");
    }
    assert_ne!(serde_json::to_string(&r.car).unwrap(), serde_json::to_string(base).unwrap());
    let o = reduce::reduce(s, &reduce::Options { outer_wall: false, ..Default::default() }).unwrap();
    assert_eq!(serde_json::to_string(&o.car).unwrap(), serde_json::to_string(base).unwrap(), "the switch off changed the car");
}
