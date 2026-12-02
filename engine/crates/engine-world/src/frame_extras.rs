//! The extra copies a step's readback carries beside the counters and pose records.

use super::*;

/// The extra copies a step's readback carries.
pub(crate) fn extras<'a>(
    sim: &'a WgpuSim,
    resync: bool,
    vehicles: &[VehicleHandle],
    soft: &[SoftHandle],
    skins: &'a [(SoftHandle, engine_webgpu::SoftSkinner)],
) -> Vec<readback::Extra<'a, Extra>> {
    let mut out = Vec::new();

    let pose = engine_webgpu::POSE_RECORD_BYTES;
    if resync {
        out.push(readback::Extra {
            kind: Extra::Resync,
            buffer: sim.pose_buffer(),
            offset: 0,
            size: u64::from(sim.body_count()) * pose,
        });
    }
    for &v in vehicles {
        let [(vs, vn), (ws, wn)] = sim.vehicle_state_slots(v);
        let pool = sim.vehicle_pool_buffer();
        out.push(readback::Extra {
            kind: Extra::VehicleRecord(v),
            buffer: pool,
            offset: u64::from(vs) * 16,
            size: u64::from(vn) * 16,
        });
        out.push(readback::Extra {
            kind: Extra::VehicleWheels(v),
            buffer: pool,
            offset: u64::from(ws) * 16,
            size: u64::from(wn) * 16,
        });
    }
    for &h in soft {
        let e = &sim.soft_host().entries[h.0 as usize];
        out.push(readback::Extra {
            kind: Extra::SoftNodes(h),
            buffer: sim.pose_buffer(),
            offset: u64::from(e.first_body) * pose,
            size: u64::from(e.particles) * pose,
        });
    }
    for (k, (_, skin)) in skins.iter().enumerate() {
        let size = u64::from(skin.vertex_count()) * 16;
        let id = SkinId(k as u32);
        out.push(readback::Extra {
            kind: Extra::SkinPositions(id),
            buffer: &skin.positions,
            offset: 0,
            size,
        });
        out.push(readback::Extra {
            kind: Extra::SkinNormals(id),
            buffer: &skin.normals,
            offset: 0,
            size,
        });
        out.push(readback::Extra {
            kind: Extra::SkinFaces(id),
            buffer: &skin.faces,
            offset: 0,
            size: u64::from(skin.triangle_count()) * 16,
        });
    }
    out
}
