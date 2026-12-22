//! A car into the lab page's half wall: 108 km/h, half its width, `wallContact` and
//! continuous contact on (`/vehicle-lab.html?mode=crash&car=gen&wallContact=1&continuous=1`).
//! No colliding node ends any step inside the wall, whether the wall is the car's own static
//! box or, as on the page, one of the World's fixed bodies. Before the guard took the face a
//! node enters by, the bumper's node 364 went 5 mm through the front beside the wall's edge
//! at step 107, and 21 mm by step 118. With velocity contact, which the acceptance runs use,
//! it was 95 mm in by step 110. The control: the guard off, nodes are deep inside.

use engine_softbody::explicit_beams::{ExplicitBeams, StaticBox, NODE_NO_GROUND};
use engine_softbody::explicit_contact::{Dat, ExplicitBeamsWorld};
use engine_softbody::explicit_rigid::{ProxyGeom, ProxySet, ProxyShape, RigidProxy};
use engine_softbody::jbeam::load_jbeam;
use engine_softbody_authoring::authoring::rig;
use engine_softbody_authoring::vehicle_compare::settings;
use glam::{Quat, Vec3};

/// The deepest any colliding node was behind the wall's face at a step's end (m), and the
/// momentum the wall was given along the car's way (N s; the World's body only).
fn crash(world_body: bool, guard: bool, velocity: bool) -> (f32, f32) {
    let built = rig::rig_vehicle("sedan", None, None).expect("rig the generated sedan");
    let files = rig::mod_files(&built);
    let txt: Vec<(String, String)> = files.iter().filter(|(p, _)| p.ends_with(".jbeam")).map(|(p, b)| (p.clone(), String::from_utf8_lossy(b).into_owned())).collect();
    let pc = files.iter().find(|(p, _)| p.ends_with(".pc")).map(|(_, b)| String::from_utf8_lossy(b).into_owned());
    let refs: Vec<(&str, &str)> = txt.iter().map(|(a, b)| (a.as_str(), b.as_str())).collect();
    let d = load_jbeam(&refs, pc.as_deref()).expect("load");
    let low = d.nodes.iter().map(|n| n.position[1]).fold(f32::MAX, f32::min);
    let (mut s, _) = ExplicitBeams::from_desc_jbeam_raycast(&d, Vec3::Y * (0.02 - low), Vec3::Z * 30.0, settings()).expect("spawn");
    s.surface_contact = true;
    s.edge_contact = true;
    (s.weighted_split, s.static_guard, s.budgeted_shift) = (true, guard, true);
    s.finish();
    let (lo, hi) = s.nodes.iter().fold((Vec3::MAX, Vec3::MIN), |(a, b), n| (a.min(n.pos + s.origin), b.max(n.pos + s.origin)));
    // (1 m ahead: the first touch is at step 67.)
    let (x0, x1, face) = (0.5 * (lo.x + hi.x), hi.x + 4.0, hi.z + 1.0);
    let half = Vec3::new(0.5 * (x1 - x0), 1.25, 0.5);
    let centre = Vec3::new(0.5 * (x0 + x1), half.y, face + half.z);
    if world_body {
        let body = RigidProxy { body: 0, pos: centre, rot: Quat::IDENTITY, vel: Vec3::ZERO, ang_vel: Vec3::ZERO, inv_mass: 0.0, inv_inertia: Vec3::ZERO, share: 1.0, count: 0 };
        let shape = ProxyShape::new(0, Vec3::ZERO, Quat::IDENTITY, ProxyGeom::Box { half }, 0, None);
        let mut set = ProxySet { bodies: vec![body], shapes: vec![shape], frozen: false };
        set.begin_window();
        s.rigid = Some(Box::new(set));
    } else {
        s.boxes.push(StaticBox::centered(centre, half));
    }
    let mut w = ExplicitBeamsWorld::new(vec![s]);
    let mut dat = Dat::new(0.08, 0.85);
    dat.velocity = velocity;
    w.continuous = Some(dat);
    let mut deep = 0.0f32;
    for _ in 0..150 {
        w.frame(1);
        let s = &w.vehicles[0];
        for n in s.nodes.iter().filter(|n| !n.has(NODE_NO_GROUND)) {
            let p = n.pos + s.origin;
            if p.x > x0 && p.x < x1 && p.y < 2.0 * half.y && p.z < face + 2.0 * half.z {
                deep = deep.max(p.z - face);
            }
        }
    }
    (deep, w.vehicles[0].rigid.as_ref().map_or(0.0, |r| r.shapes[0].impulse.z))
}

#[test]
fn no_node_enters_the_half_wall() {
    let runs = [(false, true, false), (true, true, false), (true, true, true), (true, false, false)];
    let r: Vec<(f32, f32)> = std::thread::scope(|t| {
        let h: Vec<_> = runs.iter().map(|&(body, guard, velocity)| t.spawn(move || crash(body, guard, velocity))).collect();
        h.into_iter().map(|h| h.join().unwrap()).collect()
    });
    eprintln!("deepest (m), wall impulse (N s): own box {:?}, World's body {:?}, with velocity contact {:?}, no guard {:?}", r[0], r[1], r[2], r[3]);
    // (Under a hundredth of a millimetre: the rounding of the face's own position.)
    assert!(r[0].0 < 1e-5, "own box: {} mm inside", r[0].0 * 1e3);
    for (r, how) in [(r[1], "position"), (r[2], "velocity")] {
        assert!(r.0 < 1e-5, "the World's body, {how} contact: {} mm inside", r.0 * 1e3);
        assert!(r.1 > 1000.0, "the World's body takes the crash's momentum: {} N s", r.1);
    }
    assert!(r[3].0 > 1e-3, "the control reaches the wall: {} mm", r[3].0 * 1e3);
}
