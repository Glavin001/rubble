//! Common 25 mm skin clearance and 20 mm wheel clearance for V1, V2 and V8.
use engine_softbody::{
    crash_reference::Template, explicit_beams::ExplicitBeams,
    explicit_contact::contact_surface_positions,
};
use glam::Vec3;

pub fn launcher(t: &Template, kmh: f32, mirror: bool) -> impl Fn(f32) -> (ExplicitBeams, f32) + '_ {
    move |sign: f32| {
        let mut desc = t.desc.clone();
        for n in &mut desc.nodes {
            if !mirror {
                n.position[0] *= sign;
            }
            n.position[2] *= sign;
        }
        if mirror && sign < 0. {
            // Reverse winding so paint offsets still point outwards.
            // Swap edge bits 0 and 2 with their corresponding edges.
            for tri in &mut desc.triangles {
                tri.nodes.swap(1, 2);
                let m = tri.break_sides;
                tri.break_sides = ((m & 1) << 2) | (m & 2) | ((m & 4) >> 2);
            }
            let r = desc.refs.as_mut().unwrap();
            // Swap the complete reference triad: the kit's centre and back
            // references live on a sill, not on the longitudinal axis.
            assert!(desc.elements.iter().all(|e| e.precompression_angle == 0.));
            for id in [&mut r.center, &mut r.back, &mut r.left] {
                let mut pos = desc.nodes[*id as usize].position;
                pos[0] = -pos[0];
                *id = desc
                    .nodes
                    .iter()
                    .position(|n| n.position == pos)
                    .expect("paired frame reference") as u32;
            }
        }
        let (mut b, _) = ExplicitBeams::from_desc_jbeam_raycast(
            &desc,
            Vec3::ZERO,
            Vec3::Z * (sign * kmh / 3.6),
            t.settings,
        )
        .unwrap();
        // Tyre clearance matters. The lowest body node is above the tyre bottom.
        let bottom = b
            .drive
            .as_ref()
            .unwrap()
            .config
            .wheels
            .iter()
            .map(|w| {
                (b.nodes[w.node1 as usize].pos.y + b.nodes[w.node2 as usize].pos.y) * 0.5 - w.radius
            })
            .fold(f32::MAX, f32::min);
        // Measure from the physical contact skin, including any authored offsets.
        let front = |b: &ExplicitBeams| {
            contact_surface_positions(b)
                .iter()
                .map(|p| sign * (p.z + b.origin.z))
                .fold(f32::MIN, f32::max)
        };
        let shift = sign * (front(&b) + 0.025);
        for n in &mut b.nodes {
            n.pos.y += 0.02 - bottom;
            n.pos.z -= shift;
        }
        b.surface_contact = true;
        b.edge_contact = true;
        let clearance = -front(&b);
        (b, clearance)
    }
}
