//! Pull the actual kit side mirror with a compliant tool. A free car, no
//! manually broken links and no forced hinge motion. KIT_CORNER_RIG selects
//! an audited FE_MIRRORS=1 export. Directions use the solver's +Z forward.
mod kit_corner_fixture;
use engine_softbody::{
    crash_reference::Extent,
    explicit_beams::{ExplicitBeams, Grab, STEP},
    explicit_contact::ExplicitBeamsWorld,
};
use engine_softbody_authoring::crash_templates;
use glam::Vec3;

#[test]
#[ignore = "requires an FE_MIRRORS=1 export in KIT_CORNER_RIG"]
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
                .filter(|b| !b.broken && (owner(b.a) == group) != (owner(b.b) == group))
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
#[ignore = "requires an FE_MIRRORS=1 export in KIT_CORNER_RIG"]
fn isolated_mirror_post() {
    use engine_softbody::explicit_beams::StaticShape;
    let t = crash_templates::template_from_files("mirror", &kit_corner_fixture::files()).unwrap();
    let d = &t.desc;
    let ext = Extent::of(d);
    let low = ext.wheel_low.unwrap_or(ext.lo.y).min(ext.lo.y);
    let radius = 0.127;
    for x in [1.12_f32, -1.12, 1.30] {
        let (mut car, _) = ExplicitBeams::from_desc_jbeam_raycast(
            d,
            -low * Vec3::Y,
            Vec3::Z * (50. / 3.6),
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
        let mut min_gap = [f32::MAX; 2];
        let mut other = f32::MAX;
        let mut first = None;
        let mut world = ExplicitBeamsWorld::new(vec![car]);
        world.enable_ledger();
        for step in 1..=800 {
            world.step();
            let c = &world.vehicles[0];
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
                .count()
        });
        let e = world.ledger.unwrap();
        println!("post={x} min_gap={min_gap:?} other={other} first={first:?} broken={broken:?} selfJ={} staticAndGroundJ={} shiftJ={}",e.w_self_contact,e.w_ground_vertical+e.w_ground_horizontal,e.w_contact_shift+e.w_ground_shift);
        // The static surface pass acts inside the exported collision range.
        // Requiring a point to reach the cylinder itself would require it
        // to traverse that range despite a successful surface reaction.
        println!("contact range {}", c.collision_range);
        assert!(other > c.collision_range);
        for (i, &n) in broken.iter().enumerate() {
            let hit = x.abs() < 1.2 && i == usize::from(x < 0.);
            assert_eq!(n > 0, hit);
            assert_eq!(min_gap[i] <= c.collision_range, hit);
        }
    }
}
