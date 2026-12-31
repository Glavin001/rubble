//! Test the installed liner, its mount graph and its tread supports on the
//! same export used in Chrome, including motion between recorded frames.
mod kit_corner_fixture;
use engine_softbody::{
    crash_reference::Extent,
    explicit_beams::{ExplicitBeams, ExplicitKind, Grab, STEP},
    explicit_contact::ExplicitBeamsWorld,
};
use engine_softbody_authoring::crash_templates;
use glam::Vec3;

#[test]
#[ignore = "requires FE_LINERS=1 export in KIT_CORNER_RIG"]
fn mounted_liner() {
    let t = crash_templates::template_from_files("arch", &kit_corner_fixture::files()).unwrap();
    let d = &t.desc;
    let id = |s: &str| d.nodes.iter().position(|n| n.name == s).unwrap();
    let owner = |i: u32| d.nodes[i as usize].self_group;
    let ext = Extent::of(d);
    let low = ext.wheel_low.unwrap_or(ext.lo.y).min(ext.lo.y);
    for stroke in [0., 0.55] {
        let (mut car, _) =
            ExplicitBeams::from_desc_jbeam_raycast(d, -low * Vec3::Y, Vec3::ZERO, t.settings)
                .unwrap();
        car.surface_contact = true;
        car.edge_contact = true;
        car.series_bar = true;
        car.finish();
        let left = d.nodes[id("wll0")].self_group;
        let right = d.nodes[id("wlr0")].self_group;
        let pin = id("wll9");
        assert_ne!(left, right);
        let mut supports = Vec::new();
        let mut clips = vec![];
        for side in [left, right] {
            let mut mounts = vec![];
            let mut stops = 0;
            for (j, b) in car.beams.iter().enumerate() {
                if (owner(b.a) == side) == (owner(b.b) == side) {
                    continue;
                }
                if b.kind == ExplicitKind::JbeamSupport {
                    let other = if owner(b.a) == side { b.b } else { b.a };
                    assert!(d.nodes[other as usize].name.starts_with("hub_f"));
                    assert!(
                        b.rest
                            < car.nodes[b.a as usize]
                                .pos
                                .distance(car.nodes[b.b as usize].pos)
                    );
                    assert_ne!(b.group, 0, "a free liner must not keep an axle stop");
                    assert!(
                        car.beams.iter().any(|clip| clip.group == b.group
                            && clip.kind != ExplicitKind::JbeamSupport
                            && clip.strength < 1e10
                            && (clip.a == b.a || clip.b == b.a)),
                        "stop must follow a clip on its own node"
                    );
                    stops += 1;
                    supports.push(j);
                } else {
                    assert!(b.strength < 1e10 && b.strength > 0.);
                    mounts.push(j);
                }
            }
            assert!(stops > 0 && mounts.len() >= 3);
            clips.push(mounts);
        }
        let initial = car.nodes[pin].pos + car.origin;
        let mut world = ExplicitBeamsWorld::new(vec![car]);
        world.enable_ledger();
        let mut peak = 0f32;
        let mut partial = false;
        for step in 1..=600 {
            world.vehicles[0].grab = (stroke > 0. && step <= 400).then_some(Grab {
                node: pin as u32,
                target: initial + Vec3::X * stroke * (STEP * step as f32 / 0.2),
                k: 35000.,
                c: 70.,
            });
            world.step();
            let c = &world.vehicles[0];
            for &j in &supports {
                peak = peak.max(c.beams[j].force.abs());
            }
            let lost = |ids: &[usize]| ids.iter().filter(|&&j| c.beams[j].broken).count();
            let n = lost(&clips[0]);
            partial |= n > 0 && n < clips[0].len();
            assert_eq!(lost(&clips[1]), 0, "opposite liner");
            if stroke == 0. {
                assert_eq!(n, 0, "at rest");
            }
            assert!(c
                .nodes
                .iter()
                .all(|n| n.pos.is_finite() && n.vel.is_finite()));
        }
        let e = world.ledger.unwrap();
        let c = &world.vehicles[0];
        let released = clips[0].iter().filter(|&&j| c.beams[j].broken).count();
        println!("stroke {stroke} released {released}/{} peak support {peak} N, self contact {} J, shift {} J",clips[0].len(),e.w_self_contact,e.w_contact_shift);
        if stroke == 0. {
            assert_eq!(peak, 0.);
        } else {
            assert!(partial, "expected a progressive release");
            assert_eq!(released, clips[0].len(), "liner still tethered after pull");
        }
    }
}
