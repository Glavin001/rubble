//! A generated design written as the finite-element import's summary (`gen2::fe_summary`):
//! the files load and validate as a real model's do, the design's members are there as sheet
//! at their gauge and grade, and the reduction makes a car of them with the crumple zone's
//! step by construction (`docs/generated-vehicles-lessons.md` §30).

use engine_softbody_authoring::authoring::fe_import::{reduce, summary::Summary};
use engine_softbody_authoring::authoring::gen2::fe_summary;

fn sedan() -> Summary {
    let dir = std::env::temp_dir().join(format!("rubble_fe_summary_{}", std::process::id()));
    let notes = fe_summary::write("sedan", "{}", &dir).expect("write the sedan's summary");
    assert!(!notes.is_empty());
    let s = Summary::load(&dir).expect("the summary loads and validates");
    let _ = std::fs::remove_dir_all(&dir);
    s
}

#[test]
fn a_generated_sedan_is_a_valid_model_and_reduces_to_a_car() {
    let s = sedan();
    let part = |n: &str| s.model.parts.iter().find(|p| p.name == n).unwrap_or_else(|| panic!("no part {n}"));
    // the design's own sections, as sheet
    for (name, gauge, yield_mpa) in [("front_rail_l", 1.8e-3, 340.0), ("sill_l", 1.4e-3, 340.0), ("b_pillar_l", 1.6e-3, 1000.0), ("crash_box_l", 1.5e-3, 340.0)] {
        let p = part(name);
        assert!(p.kind == "shell" && (p.thickness_m.unwrap() - gauge).abs() < 1e-9, "{name}: {:?} {:?}", p.kind, p.thickness_m);
        assert!((p.material.as_ref().unwrap().yield_pa.unwrap() / 1e6 - yield_mpa).abs() < 1e-6, "{name}'s grade");
        assert!(p.is_metal_shell(), "{name} is steel sheet to the reduction");
    }
    // a side door's intrusion beam (rule 4), welded to its door
    let (beam, door) = (part("door_FL_beam"), part("door_FL"));
    assert!(beam.material.as_ref().unwrap().yield_pa.unwrap() >= 1.0e9);
    assert!(s.model.joins.iter().any(|j| j.kind == "spotweld" && [j.a, j.b].contains(&beam.id) && [j.a, j.b].contains(&door.id)));
    // glass is glass, a block is a block
    assert!(!part("glass_windshield").is_metal_shell() && part("engine").kind == "solid");
    assert!((s.model.mass.total_kg - 1450.0).abs() < 75.0, "{} kg", s.model.mass.total_kg);
    // the longest edge written (the reduction's lattice is 2 to 3 cm)
    let long = s.tris.iter().map(|t| (0..3).map(|k| { let (a, b) = (s.nodes[t[k] as usize], s.nodes[t[(k + 1) % 3] as usize]); ((a[0] - b[0]).powi(2) + (a[1] - b[1]).powi(2) + (a[2] - b[2]).powi(2)).sqrt() }).fold(0.0f32, f32::max)).fold(0.0f32, f32::max);
    assert!(f64::from(long) <= fe_summary::EDGE * 1.001, "an edge of {long} m");

    let r = reduce::reduce(&s, &reduce::Options::default()).expect("the reduction makes a car");
    let groups: Vec<&str> = r.report.groups.iter().map(|g| g.name.as_str()).collect();
    for g in ["body", "door_FL", "door_RR", "hood", "trunk", "engine"] {
        assert!(groups.contains(&g), "no group {g} in {groups:?}");
    }
    assert_eq!(r.car.wheels.len(), 4);
    // the engine group is the block and the light parts the reduction rides on it (170 kg of
    // block; the gearbox behind it is a lump of its own: one rigid box with the engine, the
    // pair would stand through the firewall)
    let engine: f64 = r.car.nodes.iter().filter(|n| n.part == "engine").map(|n| n.mass).sum();
    assert!((165.0..230.0).contains(&engine), "the engine group is {engine} kg");
    assert!(groups.contains(&"lump_transmission"), "no gearbox lump in {groups:?}");
    let nose = r.car.nodes.iter().filter(|n| n.part == "body" || n.part.starts_with("bumper")).map(|n| n.pos[2]).fold(f64::MIN, f64::max);
    let block = r.car.nodes.iter().filter(|n| n.part == "engine").map(|n| n.pos[2]).fold(f64::MIN, f64::max);
    assert!(block < nose - 0.3, "the engine's front at {block} m, the nose at {nose} m");
    // the engine sits on its subframe by rubber mounts, so the subframe is a lump of its own
    // (joined directly they are one rigid block the length of the nose)
    assert!(groups.iter().any(|g| g.starts_with("lump_subframe")), "no subframe lump in {groups:?}");
    // a lamp is fastened to what holds it (the converted cars': the front cover, the body)
    let name = |id: i64| s.model.parts.iter().find(|p| p.id == id).map_or("", |p| p.name.as_str());
    for (lamp, host) in [("headlight_L_lens", "bumper_front"), ("grille", "bumper_front"), ("taillight_L_lens", name(1)), ("glass_windshield", name(1)), ("glass_rear", name(1))] {
        assert!(s.model.joins.iter().any(|j| j.kind == "tied_contact" && name(j.b) == lamp && name(j.a) == host), "{lamp} is not joined to {host}");
    }
    // a bonded pane's lower edge sits on steel of the body (the frame under its dark band)
    for pane in ["glass_windshield", "glass_rear"] {
        let (g, fr) = (part(pane), part(&format!("{pane}_frame")));
        assert!(fr.is_metal_shell() && fr.id < g.id, "{pane}'s frame is body steel");
        let (gl, fl, fh) = (g.box_lo_m.unwrap(), fr.box_lo_m.unwrap(), fr.box_hi_m.unwrap());
        assert!((fl[1] - gl[1]).abs() < 0.03 && fh[1] - fl[1] < 0.12, "{pane}'s frame from {} to {} m, the pane from {}", fl[1], fh[1], gl[1]);
    }
    // the exhaust hangs on the body; a flex joint, not a weld, meets the engine's manifold
    let (ex, en) = (part("exhaust").id, part("engine").id);
    assert!(!s.model.joins.iter().any(|j| [j.a, j.b].contains(&ex) && [j.a, j.b].contains(&en)), "the exhaust is joined to the engine");
    // a seat is a frame on the floor and foam that rides, not one block its own height
    // (§30.10); the tunnel and the sills end on the heel kick
    let (seat, back) = (part("seat_FL"), part("seat_FL_back"));
    assert!(seat.kind == "solid" && seat.box_hi_m.unwrap()[1] - seat.box_lo_m.unwrap()[1] < 0.40 && !back.is_metal_shell() && back.kind == "shell");
    let seat_top = r.car.nodes.iter().filter(|n| n.part == "lump_seat").map(|n| n.pos[1]).fold(f64::MIN, f64::max);
    assert!(seat_top < 0.6, "the seat's block reaches {seat_top} m");
    let (heel, tunnel) = (part("heel_kick"), part("tunnel"));
    assert!(heel.is_metal_shell() && (heel.box_lo_m.unwrap()[2] - tunnel.box_lo_m.unwrap()[2]).abs() < 0.02 && heel.box_hi_m.unwrap()[0] - heel.box_lo_m.unwrap()[0] > 1.2);
    // the door ring (§30.12): the rocker runs out under the pillars' outer faces, the pillars
    // stand on its bottom, both pillars carry a reinforcement, and the floor members reach the
    // heel kick; the steel these add comes out of what rides (the mass above)
    for side in ["l", "r"] {
        let (sill, hinge, floor) = (part(&format!("sill_{side}")), part(&format!("hinge_pillar_{side}")), part(&format!("floor_longitudinal_{side}")));
        let (sl, sh, hl, hh) = (sill.box_lo_m.unwrap(), sill.box_hi_m.unwrap(), hinge.box_lo_m.unwrap(), hinge.box_hi_m.unwrap());
        assert!(sh[0] - sl[0] > 0.15 && (sl[0].abs().max(sh[0].abs()) - hl[0].abs().max(hh[0].abs())).abs() < 0.01, "{side}: the rocker from {} to {} m, the pillar to {}", sl[0], sh[0], hh[0]);
        assert!((hl[1] - sl[1]).abs() < 0.01, "{side}: the hinge pillar's foot at {} m, the rocker's bottom at {}", hl[1], sl[1]);
        assert!(floor.box_lo_m.unwrap()[2] < heel.box_hi_m.unwrap()[2] + 0.02, "{side}: the floor member ends at {} m", floor.box_lo_m.unwrap()[2]);
        for n in ["a_pillar_reinforcement_0", "a_pillar_reinforcement_1", "b_pillar_reinforcement_0", "b_pillar_reinforcement_1"] {
            assert!(part(&format!("{n}_{side}")).is_metal_shell(), "{n}_{side}");
        }
    }
    // the hood: held by each hinge at its rear corner and a point ahead on its side edge
    // (not along its rear edge), on a reinforcement at the hood's own height; ribbed inside
    let hood = part("hood");
    let (hl, hh) = (hood.box_lo_m.unwrap(), hood.box_hi_m.unwrap());
    let hinge = s.model.joins.iter().find(|j| j.kind == "joint" && j.b == hood.id).expect("the hood's hinges");
    assert_eq!(hinge.points_m.len(), 4, "two bolts a hinge");
    for q in &hinge.points_m {
        assert!(q[0].abs() > hh[0] - 0.05 && q[2] < hl[2] + 0.30, "a hood hinge bolt at {q:?}, the hood's side edge at {} m and rear edge at {}", hh[0], hl[2]);
    }
    assert!(hinge.points_m.iter().any(|q| q[2] < hl[2] + 0.02), "no hinge bolt at the hood's rear corner");
    for side in ["l", "r"] {
        let r = part(&format!("cowl_side_{side}"));
        assert!(r.is_metal_shell() && r.box_lo_m.unwrap()[1] > hl[1] - 0.25, "the hinge reinforcement {side} reaches down to {} m", r.box_lo_m.unwrap()[1]);
    }
    assert!(hood.mass_kg > 25.0, "the hood's ribs: {} kg", hood.mass_kg);
    // a bumper cover: its four bolts and four clips where it wraps
    let cover = part("bumper_front").id;
    let held: usize = s.model.joins.iter().filter(|j| j.kind == "rigid_body" && j.b == cover).map(|j| j.count as usize).sum();
    assert_eq!(held, 8, "the front cover's fastenings");
    // a front rail runs on under the toe board into the floor member and out to the sill: its
    // root (from the strut tower back, at a heavier gauge than its tip) reaches behind the
    // floor member's front end and out past the sill's inner wall
    for side in ["l", "r"] {
        let (rail, root, floor, sill) = (part(&format!("front_rail_{side}")), part(&format!("rail_root_{side}")), part(&format!("floor_longitudinal_{side}")), part(&format!("sill_{side}")));
        let (rl, rh, fh, sl, sh) = (root.box_lo_m.unwrap(), root.box_hi_m.unwrap(), floor.box_hi_m.unwrap(), sill.box_lo_m.unwrap(), sill.box_hi_m.unwrap());
        assert!(rl[2] < fh[2] - 0.1, "{side}: the rail ends at {} m, its floor member begins at {}", rl[2], fh[2]);
        let reach = rl[0].abs().max(rh[0].abs());
        assert!(reach > sl[0].abs().min(sh[0].abs()) - 0.06, "{side}: the rail's torque box reaches {reach} m across");
        assert!((rail.box_lo_m.unwrap()[2] - rh[2]).abs() < 0.06, "{side}: the tip meets its root");
        let ratio = root.thickness_m.unwrap() / rail.thickness_m.unwrap();
        assert!((1.35..=1.5).contains(&ratio), "{side}: the root's gauge is {ratio} of the tip's");
    }
}
