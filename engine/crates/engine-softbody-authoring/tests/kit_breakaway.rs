//! What a kit design says comes off (`engine_vehiclegen::kit::loose::Breakaway`) is a body of its
//! own on fastenings that let go, and its wheels are solid to a wall.
//!
//! * Every such part hangs on nothing but its fastenings.
//! * At 100 km/h into a wall some of them come off, no colliding node is in the wall at any step's
//!   end, and the front wheels' centres stay the best part of a rim's radius off it.
//! * The control: at walking pace nothing comes off.
use engine_softbody::crash_reference::Template;
use engine_softbody::desc::BeamKind;
use engine_softbody::explicit_beams::{ExplicitBeams, StaticBox, NODE_NO_GROUND};
use engine_softbody::explicit_contact::{Dat, ExplicitBeamsWorld};
use engine_softbody_authoring::crash_templates::template;
use glam::Vec3;
use std::collections::BTreeSet;

struct Hit {
    /// The deepest any colliding node was in the wall, and the nearest a front axle end came (m).
    node: f32,
    axle: f32,
    /// Which parts are held by nothing at the end.
    off: BTreeSet<String>,
}

fn wall(t: &Template, parts: &[(String, Vec<u32>)], speed: f32, steps: usize) -> Hit {
    let d = &t.desc;
    let low = d.nodes.iter().map(|n| n.position[1]).fold(f32::MAX, f32::min);
    let (mut s, _) = ExplicitBeams::from_desc_jbeam_raycast(d, Vec3::Y * (0.02 - low), Vec3::Z * speed, t.settings).expect("spawn");
    (s.surface_contact, s.edge_contact) = (true, true);
    (s.weighted_split, s.static_guard, s.budgeted_shift) = (true, true, true);
    s.finish();
    let face = s.nodes.iter().map(|n| (n.pos + s.origin).z).fold(f32::MIN, f32::max) + 0.05;
    let half = Vec3::new(4.0, 1.5, 0.5);
    s.boxes.push(StaticBox::centered(Vec3::new(0.0, half.y, face + half.z), half));
    let mut w = ExplicitBeamsWorld::new(vec![s]);
    let mut dat = Dat::new(0.08, 0.85);
    (dat.velocity, dat.require_deformable) = (true, true);
    w.continuous = Some(dat);
    let fronts: Vec<u32> = d.wheels.iter().filter(|x| d.nodes[x.node1 as usize].position[2] > 0.0).flat_map(|x| [x.node1, x.node2]).collect();
    let (mut node, mut axle) = (f32::MIN, f32::MAX);
    for _ in 0..steps {
        w.frame(1);
        let s = &w.vehicles[0];
        let z = |i: u32| (s.nodes[i as usize].pos + s.origin).z - face;
        node = (0..s.nodes.len() as u32).filter(|&i| !s.nodes[i as usize].has(NODE_NO_GROUND)).fold(node, |m, i| m.max(z(i)));
        axle = fronts.iter().fold(axle, |m, &i| m.min(-z(i)));
    }
    let s = &w.vehicles[0];
    assert!(s.nodes.iter().all(|n| n.pos.is_finite()));
    let held = |own: &[u32]| d.beams.iter().zip(&s.beams).any(|(b, x)| !x.broken && b.kind != BeamKind::Support && own.contains(&b.a) != own.contains(&b.b));
    Hit { node, axle, off: parts.iter().filter(|(_, own)| !held(own)).map(|(n, _)| n.clone()).collect() }
}

#[test]
fn what_a_design_says_comes_off_does() {
    let designs = engine_vehiclegen::kit::wholes::SHIPPED.iter().filter_map(|&n| Some((n, engine_vehiclegen::kit::wholes::whole(n)?.breakaway?)));
    for (name, b) in designs {
        let t = template(name).unwrap_or_else(|e| panic!("{name}: {e}"));
        let d = &t.desc;
        let mut parts: Vec<(String, Vec<u32>)> = Vec::new();
        for p in b.parts {
            for n in [Some(p.name.to_string()), p.paired().then(|| engine_vehiclegen::kit::loose::right(p.name))].into_iter().flatten() {
                let own: Vec<u32> = (0..d.nodes.len() as u32).filter(|&i| d.nodes[i as usize].name.starts_with(&format!("{n}_n"))).collect();
                assert!(own.len() >= 4, "{name}: {n} has {} nodes of its own", own.len());
                for x in d.beams.iter().filter(|x| own.contains(&x.a) != own.contains(&x.b) && x.kind != BeamKind::Support) {
                    assert!(x.break_group != 0 && x.strength < 1e6 && x.jbeam.as_ref().is_some_and(|j| j.break_at_expansion), "{name}: {n} hangs on {} to {}, which does not let go", d.nodes[x.a as usize].name, d.nodes[x.b as usize].name);
                }
                parts.push((n, own));
            }
        }
        let slow = wall(&t, &parts, 1.4, 1200);
        println!("{name}: 5 km/h, off {:?}, {:.1} mm in, axle {:.3} m off", slow.off, slow.node * 1e3, slow.axle);
        let fast = wall(&t, &parts, 100.0 / 3.6, 600);
        println!("{name}: 100 km/h, off {:?}, {:.1} mm in, axle {:.3} m off", fast.off, fast.node * 1e3, fast.axle);
        assert!(slow.off.is_empty(), "{name}: {:?} came off at walking pace", slow.off);
        assert!(fast.off.len() >= 4, "{name}: only {:?} came off", fast.off);
        assert!(fast.node <= 1e-3, "{name}: a colliding node {:.1} mm in the wall", fast.node * 1e3);
        assert!(!b.tyres || fast.axle >= 0.1, "{name}: an axle {:.3} m off the wall", fast.axle);
    }
}
