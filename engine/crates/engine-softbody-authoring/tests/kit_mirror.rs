//! Pull the actual kit side mirror with a compliant tool. A free car, no
//! manually broken links and no forced hinge motion. KIT_CORNER_RIG selects
//! a stock midsize export. Directions use the solver's +Z forward.
mod kit_corner_fixture;
use engine_softbody::{
    crash_reference::Extent,
    explicit_beams::{ExplicitBeams, ExplicitKind, Grab, STEP},
    explicit_contact::ExplicitBeamsWorld,
};
use engine_softbody_authoring::crash_templates;
use glam::Vec3;

/// Sweep the exported lever geometrically. A stop anchored too far below
/// the tip misses the forward fold. A stop on the wrong side resists a
/// light rearward clip. This checks both sides without changing a pose.
#[test]
#[ignore = "requires a stock midsize export in KIT_CORNER_RIG"]
fn forward_stops_leave_rearward_travel_clear() {
    let t = crash_templates::template_from_files("mirror", &kit_corner_fixture::files()).unwrap();
    let (car, _) =
        ExplicitBeams::from_desc_jbeam_raycast(&t.desc, Vec3::ZERO, Vec3::ZERO, t.settings)
            .unwrap();
    let id = |name: &str| t.desc.nodes.iter().position(|n| n.name == name).unwrap();
    let link = |a: usize, b: usize| {
        car.beams
            .iter()
            .find(|link| {
                let ends = (link.a as usize, link.b as usize);
                ends == (a, b) || ends == (b, a)
            })
            .unwrap()
    };
    for (side, sign) in [('l', 1.), ('r', -1.)] {
        let tip = id(&format!("m{side}3"));
        let carrier = id(&format!("df{side}0"));
        let lower = id(&format!("m{side}0"));
        let pivot = car.nodes[lower].pos;
        let stop = link(tip, carrier);
        assert_eq!(stop.kind, ExplicitKind::JbeamSupport);
        assert_ne!(stop.group, 0);
        assert_eq!(stop.group.abs(), link(lower, carrier).group.abs());
        let gap = |degrees: i32| {
            let turn = glam::Quat::from_rotation_y(-sign * (degrees as f32).to_radians());
            let point = pivot + turn * (car.nodes[tip].pos - pivot);
            point.distance(car.nodes[carrier].pos) - stop.rest
        };
        assert!((-75..=45).all(|a| gap(a) > 0.));
        assert!((65..=180).all(|a| gap(a) < 0.));
    }
}

#[test]
#[ignore = "requires a stock midsize export in KIT_CORNER_RIG"]
fn mirror_load_paths() {
    let t = crash_templates::template_from_files("mirror", &kit_corner_fixture::files()).unwrap();
    let d = &t.desc;
    let id = |name: &str| d.nodes.iter().position(|n| n.name == name).unwrap();
    let ext = Extent::of(d);
    let low = ext.wheel_low.unwrap_or(ext.lo.y).min(ext.lo.y);
    for (axis, stroke) in [(Vec3::ZERO, 0.), (-Vec3::Z, 0.09), (Vec3::X, 0.35)] {
        let (mut car, _) =
            ExplicitBeams::from_desc_jbeam_raycast(d, -low * Vec3::Y, Vec3::ZERO, t.settings)
                .unwrap();
        car.surface_contact = true;
        car.edge_contact = true;
        car.series_bar = true;
        car.finish();
        let owner = |i: u32| d.nodes[i as usize].self_group;
        let links = |car: &ExplicitBeams, group: u32| {
            car.beams
                .iter()
                .filter(|b| {
                    !b.broken
                        && b.kind != ExplicitKind::JbeamSupport
                        && (owner(b.a) == group) != (owner(b.b) == group)
                })
                .count()
        };
        let left = owner(id("ml3") as u32);
        let right = owner(id("mr3") as u32);
        assert_eq!(links(&car, left), 10);
        let pos = |c: &ExplicitBeams, name: &str| c.origin + c.nodes[id(name)].pos;
        let start = pos(&car, "ml3");
        let angle = |c: &ExplicitBeams| {
            let tip = pos(c, "ml3") - pos(c, "ml1");
            let fore = pos(c, "dfl10") - pos(c, "dfls2");
            tip.z.atan2(tip.x) - fore.z.atan2(fore.x)
        };
        let rest = angle(&car);
        let mut world = ExplicitBeamsWorld::new(vec![car]);
        world.enable_ledger();
        let mut peak = 0.0_f32;
        let mut previous = 10;
        let mut partial = false;
        for i in 1..=400 {
            let car = &mut world.vehicles[0];
            car.grab = (stroke > 0. && i <= 200).then_some(Grab {
                node: id("ml3") as u32,
                target: start + axis * stroke * (i as f32 * STEP / 0.1),
                k: 100_000.,
                c: 100.,
            });
            world.step();
            let c = &world.vehicles[0];
            assert!(c
                .nodes
                .iter()
                .all(|n| n.pos.is_finite() && n.vel.is_finite()));
            let n = links(c, left);
            assert_eq!(links(c, right), 10);
            if n >= 9 {
                let delta = rest - angle(c);
                peak = peak.max(delta.sin().atan2(delta.cos()).abs().to_degrees());
            }
            assert!(n <= previous);
            partial |= n > 0 && n < 9;
            if n != previous {
                println!("stroke={stroke} step={i} live={n}");
                previous = n;
            }
        }
        if axis == Vec3::ZERO {
            assert_eq!(previous, 10);
            assert!(peak < 2.);
        } else if axis == -Vec3::Z {
            // The off-axis link must release while both pins still carry the housing.
            assert_eq!(previous, 9);
            assert!(peak > 15.);
        } else {
            assert!(partial, "expected one pin to outlast the other");
            assert_eq!(previous, 0);
            let c = &world.vehicles[0];
            assert!(pos(c, "ml3").distance(pos(c, "dfl10")) > 0.40);
            assert!(
                c.beams
                    .iter()
                    .all(|b| b.broken || (owner(b.a) == left) == (owner(b.b) == left)),
                "a stop survived both pins breaking"
            );
        }
        let ledger = world.ledger.as_ref().unwrap();
        println!(
            "stroke={stroke} peak={peak} live={previous} selfContactJ={} shiftJ={}",
            ledger.w_self_contact, ledger.w_contact_shift
        );
    }
}

/// A vertical cylinder outside the body strikes only the housing. Changing the
/// side or missing it entirely must change which hardware fails. Measure
/// clearance every physics step, including steps between recorded video frames.
#[test]
#[ignore = "requires a stock midsize export in KIT_CORNER_RIG"]
fn isolated_mirror_post() {
    mirror_posts(&[1.12, -1.12, 1.30, -1.30], 50., false);
}

/// The fender and door can change the path of the housing before it reaches
/// the post. Require actual contact and local release on both approaches.
/// A mirror that a post folds at 50 km/h must come off at 80. (Only one of the
/// four at 50 had to come off, and did while the post sank 6 to 12 cm into the
/// body and dragged it along. From 0.90 to 1.05 m aside every one is off at 80,
/// 110 and 140 km/h and none at 50.)
#[test]
#[ignore = "requires a stock midsize export in KIT_CORNER_RIG"]
fn whole_car_mirror_scrape() {
    mirror_posts(&[0.82, -0.82, 0.95, -0.95], 50., true);
    assert_eq!(
        mirror_posts(&[0.95, -0.95], 80., true),
        [true, true],
        "a scrape at 80 km/h left a housing on its door"
    );
}

/// The sides whose housing came off.
fn mirror_posts(offsets: &[f32], kmh: f32, scrape: bool) -> [bool; 2] {
    use engine_softbody::explicit_beams::StaticShape;
    let t = crash_templates::template_from_files("mirror", &kit_corner_fixture::files()).unwrap();
    let d = &t.desc;
    let ext = Extent::of(d);
    let low = ext.wheel_low.unwrap_or(ext.lo.y).min(ext.lo.y);
    let radius = 0.127;
    let mut engaged = [false; 2];
    let mut detached = [false; 2];
    for &x in offsets {
        let (mut car, _) = ExplicitBeams::from_desc_jbeam_raycast(
            d,
            -low * Vec3::Y,
            Vec3::Z * (kmh / 3.6),
            t.settings,
        )
        .unwrap();
        car.surface_contact = true;
        car.edge_contact = true;
        car.series_bar = true;
        let center = Vec3::new(x, 1.5, ext.hi.z + 1. + radius);
        car.shapes.push(StaticShape::cylinder(center, radius, 1.5));
        car.finish();
        let group = |name: &str| d.nodes.iter().find(|n| n.name == name).unwrap().self_group;
        let sides = [group("ml3"), group("mr3")];
        let near = usize::from(x < 0.);
        let side = ['l', 'r'][near];
        let id = |name: String| d.nodes.iter().position(|n| n.name == name).unwrap();
        let tip = id(format!("m{side}3"));
        let hinge = id(format!("m{side}1"));
        let door = id(format!("df{side}10"));
        let anchor = id(format!("df{side}s2"));
        let yaw = |c: &ExplicitBeams| {
            let angle = |a: usize, b: usize| {
                let v = c.nodes[a].pos - c.nodes[b].pos;
                v.z.atan2(v.x)
            };
            angle(tip, hinge) - angle(door, anchor)
        };
        let rest = yaw(&car);
        let mut rearward = 0.0_f32;
        let hull = (0..6)
            .map(|i| id(format!("m{side}{i}")))
            .collect::<Vec<_>>();
        // The middle of the housing, for a loose one tumbles: any one point of it can swing past the door.
        let away = |c: &ExplicitBeams| {
            let middle = hull.iter().map(|&i| c.nodes[i].pos).sum::<Vec3>() / hull.len() as f32;
            middle.distance(c.nodes[door].pos)
        };
        let built = away(&car);
        let mut clearance = f32::MAX;
        let mut min_gap = [f32::MAX; 2];
        let mut other = f32::MAX;
        let mut first = None;
        let mut world = ExplicitBeamsWorld::new(vec![car]);
        world.enable_ledger();
        for step in 1..=800 {
            world.step();
            let c = &world.vehicles[0];
            let turn = x.signum() * (rest - yaw(c));
            rearward = rearward.max(turn.sin().atan2(turn.cos()));
            // A vertical post can meet a face between nodes. Outside a convex
            // footprint, its nearest point lies on a projected edge.
            for (k, &i) in hull.iter().enumerate() {
                let a = (c.origin + c.nodes[i].pos - center) * Vec3::new(1., 0., 1.);
                for &j in &hull[..k] {
                    let b = (c.origin + c.nodes[j].pos - center) * Vec3::new(1., 0., 1.);
                    let v = b - a;
                    let t = (-a.dot(v) / v.length_squared().max(f32::EPSILON)).clamp(0., 1.);
                    clearance = clearance.min((a + t * v).length() - radius);
                }
            }
            for (n, spec) in c.nodes.iter().zip(&d.nodes) {
                let rel = c.origin + n.pos - center;
                let gap = rel.x.hypot(rel.z) - radius;
                assert!(gap.is_finite());
                if let Some(side) = sides.iter().position(|g| *g == spec.self_group) {
                    min_gap[side] = min_gap[side].min(gap);
                } else {
                    other = other.min(gap);
                }
            }
            if first.is_none() && c.beams.iter().any(|b| b.broken) {
                first = Some(step);
            }
        }
        let c = &world.vehicles[0];
        let broken = sides.map(|g| {
            c.beams
                .iter()
                .filter(|b| {
                    b.broken
                        && (d.nodes[b.a as usize].self_group == g
                            || d.nodes[b.b as usize].self_group == g)
                })
                .map(|b| {
                    [
                        d.nodes[b.a as usize].name.as_str(),
                        d.nodes[b.b as usize].name.as_str(),
                    ]
                })
                .collect::<Vec<_>>()
        });
        let e = world.ledger.as_ref().unwrap();
        println!("post={x} min_gap={min_gap:?} other={other} first={first:?} broken={broken:?} selfJ={} staticAndGroundJ={} shiftJ={}",e.w_self_contact,e.w_ground_vertical+e.w_ground_horizontal,e.w_contact_shift+e.w_ground_shift);
        // The static surface pass acts inside the exported collision range.
        // Requiring a point to reach the cylinder itself would require it
        // to traverse that range despite a successful surface reaction.
        println!("contact range {}", c.collision_range);
        if scrape {
            assert!(other <= c.collision_range);
            assert!(min_gap[1 - near] > c.collision_range && broken[1 - near].is_empty());
            let mounts = c
                .beams
                .iter()
                .filter(|b| {
                    let on_housing = |i: u32| d.nodes[i as usize].self_group == sides[near];
                    on_housing(b.a) != on_housing(b.b)
                })
                .collect::<Vec<_>>();
            assert_eq!(mounts.len(), 11);
            let released = mounts.iter().filter(|b| b.broken).count();
            let distance = c.nodes[tip].pos.distance(c.nodes[door].pos);
            println!("post={x} clearance={clearance} released={released} tip distance={distance} m peak fold={} deg", rearward.to_degrees());
            if clearance > c.collision_range {
                assert_eq!(released, 0, "mirror came loose without a post strike");
                assert!(away(c) < 1.25 * built, "whole mounts let the housing go");
                continue;
            }
            engaged[near] = true;
            if released == mounts.len() {
                // Nothing holds it, so it falls behind and down: 0.4 s more bring it clear.
                (0..800).for_each(|_| world.step());
                let c = &world.vehicles[0];
                let (middle, tip) = (away(c), c.nodes[tip].pos.distance(c.nodes[door].pos));
                println!("post={x} 0.4 s later middle={middle} built={built} tip={tip}");
                assert!(
                    middle > 2. * built && tip > 0.40,
                    "released housing still tethered"
                );
                detached[near] = true;
            } else {
                assert!(away(c) < 1.25 * built, "held housing far from its door");
                assert!(
                    released > 0 && rearward.to_degrees() > 2.,
                    "no rearward fold"
                );
            }
            continue;
        }
        assert!(other > c.collision_range);
        for (i, links) in broken.iter().enumerate() {
            let hit = x.abs() < 1.2 && i == usize::from(x < 0.);
            assert_eq!(links.len(), usize::from(hit));
            if hit {
                let detent = [["ml3", "dfls2"], ["mr3", "dfrs2"]][i];
                assert!(
                    detent.iter().all(|end| links[0].contains(end)),
                    "a light clip must release only the detent"
                );
            }
            assert_eq!(min_gap[i] <= c.collision_range, hit);
        }
    }
    if scrape {
        assert_eq!(
            engaged,
            [true, true],
            "missing full-body scrape on one side"
        );
    }
    detached
}
