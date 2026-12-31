//! What a kit design says comes off (`engine_vehiclegen::kit::loose::Breakaway`) is a body of its
//! own on fastenings that let go, and its wheels are solid to a wall.
//!
//! * Every such part hangs on nothing but its fastenings.
//! * At 100 km/h into a wall some of them come off, no colliding node is in the wall at any step's
//!   end, and the front wheels' middles stay the best part of a rim off it: half its radius for a wheel that still points
//!   ahead, half its width for one that has turned flat to the wall.
//! * The tail does not fold against the cabin there: nothing touches it, and the floor and the roof
//!   have to stop it. With a floor that gave way under a roof that held, it had turned 41 to 47° down.
//! * At 112 km/h the floor from the cabin to the rear axle goes less than 15 % shorter (11.5 over four starts; 18.6 with the fault). The converter had taken the
//!   roll hoop for the rear bulkhead and given all behind it a crumple zone's strength. The tail sprang back by the end, so
//!   the check above did not see it.
//! * The front bumper's cover comes off the body there too. The converter had it on 1,032 kN of clips, and it held the
//!   struck side of the nose to the other.
//! * A pole into the nose at 84 km/h, in line with a front wheel, tears joints of that wheel and leaves the rear ones
//!   whole. The converter had 3,600 kN of links to a wheel, and nothing took one off.
//! * The control: at walking pace nothing comes off, no cover and no wheel loses a fastening, and nothing folds.
use engine_softbody::crash_reference::{Extent, Template};
use engine_softbody::desc::BeamKind;
use engine_softbody::explicit_beams::{ExplicitBeams, StaticBox, NODE_NO_GROUND};
use engine_softbody::explicit_contact::{Dat, ExplicitBeamsWorld};
use engine_softbody_authoring::crash_templates::template;
use glam::Vec3;
use std::collections::BTreeSet;

struct Hit {
    /// The deepest any colliding node was in the wall (m), and the nearest a front wheel's middle came to it, as a share
    /// of how far its rim reaches that way as the wheel stands (1: the rim is whole and touches).
    node: f32,
    rim: f32,
    /// Which parts are held by nothing at the end.
    off: BTreeSet<String>,
    /// How many links hold the front and the rear bumper's cover on the body at the end.
    covers: [usize; 2],
    /// How many links hold each wheel's knuckle on the body at the end.
    wheels: Vec<usize>,
    /// How far the tail has turned against the cabin at the end, seen from the side (degrees).
    fold: f32,
    /// How much shorter the floor from the cabin to the rear axle was at the worst moment (a share of its length).
    floor: f32,
}

/// Whether a node called so is the body's.
fn body(n: &str) -> bool {
    n.strip_prefix('b').is_some_and(|x| x.starts_with(|c: char| c.is_ascii_digit()))
}

/// How far the body's nodes between `z0` and `z1` at rest have turned, seen from the side: the best rigid fit (degrees).
fn turned(d: &engine_softbody::desc::SoftVehicleDesc, now: &[Vec3], z0: f32, z1: f32) -> f32 {
    let ids: Vec<usize> = (0..d.nodes.len()).filter(|&i| body(&d.nodes[i].name) && (z0..z1).contains(&d.nodes[i].position[2])).collect();
    assert!(ids.len() >= 8, "{} nodes from {z0} to {z1}", ids.len());
    let rest: Vec<Vec3> = ids.iter().map(|&i| Vec3::from(d.nodes[i].position)).collect();
    let mean = |p: &mut dyn Iterator<Item = Vec3>| p.sum::<Vec3>() / ids.len() as f32;
    let (a, b) = (mean(&mut rest.iter().copied()), mean(&mut ids.iter().map(|&i| now[i])));
    let (mut sin, mut cos) = (0.0, 0.0);
    for (&i, &p) in ids.iter().zip(&rest) {
        let (p, q) = (p - a, now[i] - b);
        sin += p.y * q.z - p.z * q.y;
        cos += p.y * q.y + p.z * q.z;
    }
    sin.atan2(cos).to_degrees()
}

const WALL: (f32, f32) = (0.0, 4.0);
/// A rim's radius (m).
const RIM: f32 = 0.2;
/// The pole's middle and half its width across (m). At 0.25 m, where it once stood, it meets the engine, which now has all
/// its sides and takes the blow.
const POLE: (f32, f32) = (0.7, 0.15);

/// What the nodes of the front and of the rear bumper's cover are called.
const COVERS: [&str; 2] = ["bpf", "bpr"];

/// The links from a bumper's cover to the car's body.
fn cover_links(d: &engine_softbody::desc::SoftVehicleDesc, cover: &str) -> Vec<usize> {
    let name = |i: u32| d.nodes[i as usize].name.as_str();
    let ties = |a: u32, b: u32| name(a).starts_with(cover) && body(name(b));
    (0..d.beams.len()).filter(|&i| d.beams[i].kind != BeamKind::Support && (ties(d.beams[i].a, d.beams[i].b) || ties(d.beams[i].b, d.beams[i].a))).collect()
}

/// The links from a wheel's knuckle to the car's body.
fn wheel_links(d: &engine_softbody::desc::SoftVehicleDesc, wheel: usize) -> Vec<usize> {
    let name = |i: u32| d.nodes[i as usize].name.as_str();
    let end = name(d.wheels[wheel].node1);
    let hub = &end[..end.rfind('_').expect("a hub's node is called after its corner")];
    let ties = |a: u32, b: u32| name(a).starts_with(hub) && body(name(b));
    (0..d.beams.len()).filter(|&i| d.beams[i].kind != BeamKind::Support && (ties(d.beams[i].a, d.beams[i].b) || ties(d.beams[i].b, d.beams[i].a))).collect()
}

/// Half way between the axles (m, along the car).
fn middle(d: &engine_softbody::desc::SoftVehicleDesc) -> f32 {
    d.wheels.iter().map(|x| d.nodes[x.node1 as usize].position[2]).sum::<f32>() / d.wheels.len() as f32
}

/// Into a block 3 m high whose middle is `x` m beside the car's and that is `half` m wide to either side.
fn wall(t: &Template, parts: &[(String, Vec<u32>)], (x, half): (f32, f32), speed: f32, steps: usize) -> Hit {
    let d = &t.desc;
    // on its tyres, as the crash scenarios stand it: on its lowest node its springs would start pressed right in
    let e = Extent::of(d);
    let low = e.wheel_low.map_or(e.lo.y, |w| w.min(e.lo.y));
    let (mut s, _) = ExplicitBeams::from_desc_jbeam_raycast(d, Vec3::Y * (0.02 - low), Vec3::Z * speed, t.settings).expect("spawn");
    (s.surface_contact, s.edge_contact) = (true, true);
    (s.weighted_split, s.static_guard, s.budgeted_shift) = (true, true, true);
    s.finish();
    let face = s.nodes.iter().map(|n| (n.pos + s.origin).z).fold(f32::MIN, f32::max) + 0.05;
    let half = Vec3::new(half, 1.5, half.min(0.5));
    s.boxes.push(StaticBox::centered(Vec3::new(x, half.y, face + half.z), half));
    let mut w = ExplicitBeamsWorld::new(vec![s]);
    let mut dat = Dat::new(0.08, 0.85);
    (dat.velocity, dat.require_deformable) = (true, true);
    w.continuous = Some(dat);
    let fronts: Vec<[u32; 2]> = d.wheels.iter().filter(|x| d.nodes[x.node1 as usize].position[2] > middle(d)).map(|x| [x.node1, x.node2]).collect();
    let axles = d.wheels.iter().map(|x| d.nodes[x.node1 as usize].position[2]);
    let (rear, front) = (axles.clone().fold(f32::MAX, f32::min) + 0.6, axles.fold(f32::MIN, f32::max) - 0.6);
    // from the floor's nodes about the rear axle to those 1.3 m before them: over a shorter stretch it hangs on which nodes are in it
    let floor = |s: &ExplicitBeams| {
        let row = |z0: f32, z1: f32| {
            let low = |n: &&engine_softbody::desc::SoftNode| body(&n.name) && n.position[1] < 0.55;
            let (sum, k) = d.nodes.iter().zip(&s.nodes).filter(|(n, _)| low(n) && (z0..z1).contains(&n.position[2])).fold((Vec3::ZERO, 0), |(p, k), (_, x)| (p + x.pos, k + 1));
            assert!(k >= 4, "{k} nodes of the floor from {z0} to {z1}");
            sum / k as f32
        };
        row(rear - 0.95, rear - 0.45).distance(row(rear + 0.35, rear + 0.85))
    };
    let long = floor(&w.vehicles[0]);
    let (mut node, mut rim, mut short) = (f32::MIN, f32::MAX, 0.0f32);
    for step in 0..steps {
        w.frame(1);
        let s = &w.vehicles[0];
        let z = |i: u32| (s.nodes[i as usize].pos + s.origin).z - face;
        node = (0..s.nodes.len() as u32).filter(|&i| !s.nodes[i as usize].has(NODE_NO_GROUND)).fold(node, |m, i| m.max(z(i)));
        for [a, b] in &fronts {
            let along = (s.nodes[*b as usize].pos - s.nodes[*a as usize].pos).z;
            let long = s.nodes[*b as usize].pos.distance(s.nodes[*a as usize].pos);
            let reach = RIM * (1.0 - (along / long).powi(2)).max(0.0).sqrt() + 0.5 * along.abs();
            rim = rim.min(-0.5 * (z(*a) + z(*b)) / reach);
        }
        if step % 20 == 0 {
            short = short.max(1.0 - floor(s) / long);
        }
    }
    let s = &w.vehicles[0];
    assert!(s.nodes.iter().all(|n| n.pos.is_finite()));
    let held = |own: &[u32]| d.beams.iter().zip(&s.beams).any(|(b, x)| !x.broken && b.kind != BeamKind::Support && own.contains(&b.a) != own.contains(&b.b));
    let covers = COVERS.map(|c| cover_links(d, c).into_iter().filter(|&i| !s.beams[i].broken).count());
    let wheels = (0..d.wheels.len()).map(|w| wheel_links(d, w).into_iter().filter(|&i| !s.beams[i].broken).count()).collect();
    let now: Vec<Vec3> = s.nodes.iter().map(|n| n.pos + s.origin).collect();
    let fold = turned(d, &now, f32::MIN, rear) - turned(d, &now, rear, front);
    Hit { node, rim, fold, floor: short, covers, wheels, off: parts.iter().filter(|(_, own)| !held(own)).map(|(n, _)| n.clone()).collect() }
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
        let slow = wall(&t, &parts, WALL, 1.4, 1200);
        println!("{name}: 5 km/h, off {:?}, {:.1} mm in, rim {:.2} of its reach off, tail {:.0}°", slow.off, slow.node * 1e3, slow.rim, slow.fold);
        let fast = wall(&t, &parts, WALL, 100.0 / 3.6, 600);
        println!("{name}: 100 km/h, off {:?}, {:.1} mm in, rim {:.2} of its reach off, tail {:.0}°", fast.off, fast.node * 1e3, fast.rim, fast.fold);
        assert!(slow.off.is_empty(), "{name}: {:?} came off at walking pace", slow.off);
        let whole = COVERS.map(|c| cover_links(d, c).len());
        println!("{name}: covers on {whole:?} links, {:?} left at 5 km/h, {:?} at 100", slow.covers, fast.covers);
        assert_eq!(slow.covers, whole, "{name}: a bumper's cover lost a fastening at walking pace");
        assert!(b.covers.is_empty() || (whole[0] > 0 && fast.covers[0] == 0), "{name}: the front bumper's cover stayed on by {} links", fast.covers[0]);
        let all: Vec<usize> = (0..d.wheels.len()).map(|w| wheel_links(d, w).len()).collect();
        assert_eq!(slow.wheels, all, "{name}: a wheel lost a joint at walking pace");
        let pole = wall(&t, &parts, POLE, 84.0 / 3.6, 600);
        println!("{name}: wheels on {all:?} links, {:?} left at 100 km/h, {:?} on the pole at 84", fast.wheels, pole.wheels);
        for (w, x) in d.wheels.iter().enumerate() {
            let at = d.nodes[x.node1 as usize].position;
            if at[2] < middle(d) {
                assert_eq!(pole.wheels[w], all[w], "{name}: a rear wheel lost a joint on a pole that the nose met");
            } else if at[0] > 0.0 {
                assert!(pole.wheels[w] < all[w], "{name}: the wheel that the pole met keeps all of its {} links", all[w]);
            }
        }
        let hard = wall(&t, &parts, WALL, 112.0 / 3.6, 240);
        println!("{name}: 112 km/h, the floor from the cabin to the rear axle {:.1} % shorter", hard.floor * 100.0);
        assert!(hard.floor < 0.15, "{name}: the floor from the cabin to the rear axle folded by {:.0} %", hard.floor * 100.0);
        assert!(b.parts.is_empty() || fast.off.len() >= 4, "{name}: only {:?} came off", fast.off);
        assert!(fast.node <= 1e-3, "{name}: a colliding node {:.1} mm in the wall", fast.node * 1e3);
        assert!(slow.fold.abs() < 1.0 && fast.fold.abs() < 20.0, "{name}: the tail turned {:.0}° and {:.0}° against the cabin", slow.fold, fast.fold);
        assert!(!b.tyres || fast.rim >= 0.5, "{name}: a front rim crushed to {:.2} of its reach", fast.rim);
    }
}
