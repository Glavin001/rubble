//! A car into the lab page's half wall: 108 km/h, half its width, `wallContact` and
//! continuous contact on (`/vehicle-lab.html?mode=crash&car=gen&wallContact=1&continuous=1`).
//! No colliding node ends any step inside the wall, whether the wall is the car's own static
//! box or, as on the page, one of the World's fixed bodies. Before the guard took the face a
//! node enters by, the bumper's node 364 went 5 mm through the front beside the wall's edge
//! at step 107, and 21 mm by step 118. With velocity contact, which the acceptance runs use,
//! it was 95 mm in by step 110. The control: the guard off, nodes are deep inside.
//!
//! With strict contact the wall's edge does not cut a panel either: no point of the car's
//! collision skin is inside. The control: velocity contact without its laws, which does not sweep the edge.

use engine_softbody::explicit_beams::{ExplicitBeams, StaticBox, NODE_NO_GROUND};
use engine_softbody::explicit_contact::{Dat, ExplicitBeamsWorld};
use engine_softbody::explicit_rigid::{ProxyGeom, ProxySet, ProxyShape, RigidProxy};
use engine_softbody::jbeam::load_jbeam;
use engine_softbody_authoring::authoring::rig;
use engine_softbody_authoring::vehicle_compare::settings;
use glam::{Quat, Vec3};

#[derive(Clone, Copy, Debug, PartialEq)]
enum How {
    Position,
    Velocity,
    Strict,
}

/// The deepest any colliding node, and any point of a colliding panel, was in the wall at a
/// step's end (m), and the momentum the wall was given along the car's way (N s; the World's
/// body only).
#[derive(Debug)]
struct Depths {
    node: f32,
    panel: f32,
    impulse: f32,
}

fn crash(world_body: bool, guard: bool, how: How) -> Depths {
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
    (dat.velocity, dat.require_deformable, dat.velocity_laws) = (how != How::Position, how == How::Strict, how == How::Strict);
    w.continuous = Some(dat);
    // How far in a point is, by the nearest way out past the face, the side or the top.
    let inside = |p: Vec3| (p.z - face).min(p.x - x0).min(2.0 * half.y - p.y);
    let (mut node, mut panel) = (0.0f32, 0.0f32);
    for _ in 0..150 {
        w.frame(1);
        let s = &w.vehicles[0];
        let at = |i: u32| s.nodes[i as usize].pos + s.origin;
        let meets = |i: u32| !s.nodes[i as usize].has(NODE_NO_GROUND);
        node = (0..s.nodes.len() as u32).filter(|&i| meets(i)).fold(node, |d, i| d.max(inside(at(i))));
        for (t, tri) in s.triangles.iter().enumerate() {
            if s.tri_dead.get(t) == Some(&true) || s.tri_anti_only(t) || !tri.nodes.iter().all(|&i| meets(i)) {
                continue;
            }
            let [a, b, c] = tri.nodes.map(at);
            if a.z.max(b.z).max(c.z) > face && a.x.max(b.x).max(c.x) > x0 {
                for (i, j) in (0..=16).flat_map(|i| (0..=16 - i).map(move |j| (i as f32 / 16.0, j as f32 / 16.0))) {
                    panel = panel.max(inside(a + (b - a) * i + (c - a) * j));
                }
            }
        }
    }
    let impulse = w.vehicles[0].rigid.as_ref().map_or(0.0, |r| r.shapes[0].impulse.z);
    Depths { node, panel, impulse }
}

#[test]
fn nothing_enters_the_half_wall() {
    let runs = [(true, true, How::Position), (true, true, How::Velocity), (true, true, How::Strict), (true, false, How::Position)];
    let r: Vec<Depths> = std::thread::scope(|t| {
        let h: Vec<_> = runs.iter().map(|&(body, guard, how)| t.spawn(move || crash(body, guard, how))).collect();
        h.into_iter().map(|h| h.join().unwrap()).collect()
    });
    for (run, r) in runs.iter().zip(&r) {
        eprintln!("World's body, guard, contact {run:?}: {r:?}");
    }
    // (Under a hundredth of a millimetre: the rounding of the face's own position.)
    for (run, r) in runs.iter().zip(&r).take(3) {
        assert!(r.node < 1e-5, "{run:?}: a node {} mm inside", r.node * 1e3);
        assert!(!run.0 || r.impulse > 1000.0, "{run:?}: the World's body takes the crash's momentum: {} N s", r.impulse);
    }
    assert!(r[2].panel < 1e-5, "strict: a panel {} mm inside", r[2].panel * 1e3);
    assert!(r[1].panel > 5e-3, "the edge's control: {} mm", r[1].panel * 1e3);
    assert!(r[3].node > 1e-3, "the guard's control reaches the wall: {} mm", r[3].node * 1e3);
}
