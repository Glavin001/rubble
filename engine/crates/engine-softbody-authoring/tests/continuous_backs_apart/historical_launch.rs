//! The older generated vehicle used body-node (not tyre and contact
//! surface) clearance. Retain its regression cases without sharing its
//! launch assumptions with the stock Vehicle Kit scene.
use super::*;

pub(super) fn generated(kmh: f32, offset: f32) -> (ExplicitBeams, ExplicitBeams) {
    let d = engine_softbody_authoring::crash_templates::template("sedan")
        .unwrap()
        .desc;
    use engine_softbody_authoring::vehicle_compare::settings;
    let zmax = d
        .nodes
        .iter()
        .map(|n| n.position[2])
        .fold(f32::MIN, f32::max);
    let mut tb = d.clone();
    for n in &mut tb.nodes {
        n.position = [-n.position[0], n.position[1], -n.position[2]];
    }
    let spawn = |desc: &engine_softbody::desc::SoftVehicleDesc, at: Vec3, vel: Vec3| {
        let lift = 0.02
            - desc
                .nodes
                .iter()
                .map(|n| n.position[1])
                .fold(f32::MAX, f32::min);
        let (mut s, _) =
            ExplicitBeams::from_desc_jbeam_raycast(desc, at + Vec3::Y * lift, vel, settings())
                .expect("spawn");
        s.surface_contact = true;
        s.edge_contact = true;
        s
    };
    let v = kmh / 3.6;
    let sa = spawn(&d, Vec3::new(0.0, 0.0, -0.025 - zmax), Vec3::Z * v);
    let sb = spawn(&tb, Vec3::new(offset, 0.0, 0.025 + zmax), -Vec3::Z * v);
    (sa, sb)
}
