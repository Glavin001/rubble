//! A steel pole across the road at the height of the windscreen, under which the bonnet passes.
//!
//! What the steel says, worked out from the sections of both cars where the pole cuts them and not from
//! any run: to bend every post flat and draw it apart takes 174 kJ on the sedan and 159 on the rally car.
//! * At 56 km/h they have 176 and 149 kJ. Nothing is left over once the pole drags, so the car stays
//!   under it. A crash test of a sedan into the side of a trailer at that speed ended so too, with part
//!   of the roof torn off and the car wedged.
//! * At 160 km/h they have 1,439 and 1,215 kJ, eight times what it takes: the car goes on at more than half
//!   its speed with its sheet torn. That the energy is there does not say where it goes. The rally car's
//!   posts part and its roof peels back. The sedan's lie flat under the pole within a hair of parting, so
//!   for the sedan the count of its posts is printed and not judged.
//! * The control: with links that stretch for ever, as the converter leaves them, nothing tears at any speed.
use engine_softbody::crash_reference::{Extent, Template};
use engine_softbody::explicit_beams::{ExplicitBeams, StaticBox, NODE_NO_GROUND};
use engine_softbody::explicit_contact::{Dat, ExplicitBeamsWorld};
use engine_softbody_authoring::crash_templates::template;
use glam::Vec3;

const UNDERSIDE: f32 = 1.10;

struct Under {
    /// The floor's speed at the end, as a share of the first (negative: thrown back).
    speed: f32,
    /// How many of the links through the plane of the pole's underside, ahead of the seats, have parted, and how many there are.
    parted: [usize; 2],
    /// How many links of sheet, anywhere on the car, have torn.
    torn: usize,
    /// The deepest a colliding node was in the pole (m).
    node: f32,
}

fn under(t: &Template, kmh: f32, tears: bool) -> Under {
    let mut d = t.desc.clone();
    // a bolt or a clip lets go by its own strength and group: those are not sheet
    let sheet: Vec<usize> = (0..d.beams.len()).filter(|&i| d.beams[i].break_group == 0 && d.beams[i].strength > 1e30 && d.beams[i].jbeam.as_ref().is_some_and(|j| j.break_at_expansion)).collect();
    if !tears {
        for j in d.beams.iter_mut().filter(|b| b.strength > 1e30).filter_map(|b| b.jbeam.as_mut()) {
            (j.break_at_expansion, j.deform_limit_expansion) = (false, f32::INFINITY);
        }
    }
    let e = Extent::of(&d);
    let lift = 0.02 - e.wheel_low.map_or(e.lo.y, |w| w.min(e.lo.y));
    let v = kmh / 3.6;
    let (mut s, _) = ExplicitBeams::from_desc_jbeam_raycast(&d, Vec3::Y * lift, Vec3::Z * v, t.settings).expect("spawn");
    (s.surface_contact, s.edge_contact) = (true, true);
    (s.weighted_split, s.static_guard, s.budgeted_shift) = (true, true, true);
    s.finish();
    let half = Vec3::new(2.0, 0.05, 0.05);
    let centre = Vec3::new(0.0, UNDERSIDE + half.y, e.hi.z + 0.1);
    s.boxes.push(StaticBox::centered(centre, half));
    let mut w = ExplicitBeamsWorld::new(vec![s]);
    let mut dat = Dat::new(0.08, 0.85);
    (dat.velocity, dat.require_deformable) = (true, true);
    w.continuous = Some(dat);
    let at = |i: u32| Vec3::from(d.nodes[i as usize].position) + Vec3::Y * lift;
    let axle = |f: fn(f32, f32) -> f32, z: f32| d.wheels.iter().map(|x| at(x.node1).z).fold(z, f);
    let seats = 0.5 * (axle(f32::min, f32::MAX) + axle(f32::max, f32::MIN));
    let body = |i: u32| d.nodes[i as usize].name.strip_prefix('b').is_some_and(|x| x.starts_with(|c: char| c.is_ascii_digit() || c == 's'));
    let posts: Vec<usize> = (0..d.beams.len())
        .filter(|&i| {
            let (a, b) = (d.beams[i].a, d.beams[i].b);
            let (p, q) = (at(a), at(b));
            body(a) && body(b) && (p.y < UNDERSIDE) != (q.y < UNDERSIDE) && 0.5 * (p.z + q.z) > seats
        })
        .collect();
    let floor: Vec<usize> = (0..d.nodes.len()).filter(|&i| body(i as u32) && at(i as u32).y < 0.55).collect();
    let mut node = 0.0f32;
    // the whole car past the pole twice over, or 0.45 s
    let steps = (900.0f32).min((e.hi.z - e.lo.z) * 2.0 / v * 2000.0) as usize;
    for step in 0..steps {
        w.frame(1);
        if step % 4 == 0 {
            let s = &w.vehicles[0];
            for n in s.nodes.iter().filter(|n| !n.has(NODE_NO_GROUND)) {
                let r = (n.pos + s.origin - centre).abs();
                node = node.max((half - r).min_element());
            }
        }
    }
    let s = &w.vehicles[0];
    assert!(s.nodes.iter().all(|n| n.pos.is_finite()));
    let speed = floor.iter().map(|&i| s.nodes[i].vel.z).sum::<f32>() / floor.len() as f32 / v;
    Under { speed, parted: [posts.iter().filter(|&&i| s.beams[i].broken).count(), posts.len()], torn: sheet.iter().filter(|&&i| s.beams[i].broken).count(), node }
}

fn judge(name: &str) -> [Under; 3] {
    let t = template(name).unwrap_or_else(|e| panic!("{name}: {e}"));
    let runs = std::thread::scope(|s| {
        [(56.0, true), (160.0, true), (160.0, false)].map(|(v, tears)| (v, tears, s.spawn({ let t = &t; move || under(t, v, tears) }))).map(|(v, tears, h)| {
            let u = h.join().unwrap();
            println!("{name}: {v} km/h, tears {tears}: {:.2} of its speed left, {} of {} front post links parted, {} links of sheet torn, {:.1} mm in", u.speed, u.parted[0], u.parted[1], u.torn, u.node * 1e3);
            u
        })
    });
    let [slow, fast, control] = &runs;
    assert!(slow.speed.abs() < 0.2, "{name}: {:.2} of 56 km/h left", slow.speed);
    assert!(fast.speed > 0.5, "{name}: {:.2} of 160 km/h left", fast.speed);
    assert!(fast.torn > 0, "{name}: nothing tore at 160 km/h");
    assert_eq!(control.torn, 0, "{name}: a link tore that cannot");
    assert!(runs.iter().all(|u| u.node <= 1e-3), "{name}: a node in the pole");
    runs
}

#[test]
fn a_pole_at_the_windscreen_takes_the_rally_cars_roof_off_its_posts() {
    let [_, fast, _] = judge("kit_rally");
    assert!(fast.parted[0] > 0, "no front post parted at 160 km/h");
}

#[test]
fn a_pole_at_the_windscreen_tears_the_sedan() {
    judge("kit_midsize");
}

#[test]
fn a_pole_at_the_windscreen_tears_the_written_sedan() {
    judge("kit_sedan");
}
