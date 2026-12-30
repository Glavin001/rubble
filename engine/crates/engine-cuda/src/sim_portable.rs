//! [`CudaSim`] from a saved rigid scene (`engine_exec::world_portable`'s rigid part, as
//! `WgpuSim::portable_rigid` writes it), and the settings a host that never reads the
//! counters back gives it (as `WgpuSim`'s).

use crate::{pods, CudaSim};
use engine_exec::rigid_host;
use engine_exec::world_portable::{PortableWorld, RigidHeader};
use engine_exec::ExecError;
use engine_schema::{BodyState, Collider, Material};

impl CudaSim {
    /// The rigid scene of a portable World (`engine_exec::world_portable`): its bodies
    /// (current and previous rows), colliders, hull arena, joints, materials and
    /// parameters in a world of its capacity, with this host's own step modes. The
    /// contacts start cold (the file holds the scene, not the solver's caches).
    pub fn from_portable(w: &PortableWorld) -> anyhow::Result<Self> {
        Self::from_rigid(&w.header.rigid, &|name| w.blob(name), false)
    }

    /// [`Self::from_portable`] from the rigid part alone: its header and `blob(name)` for
    /// `bodies`, `bodies_previous`, `colliders`, `hulls`, `joints` and `materials`;
    /// `canonical`: its contacts in the canonical storage ([`Self::with_storage`]).
    pub fn from_rigid<'a>(
        r: &RigidHeader,
        blob: &dyn Fn(&str) -> &'a [u8],
        canonical: bool,
    ) -> anyhow::Result<Self> {
        let mut sim = Self::with_storage(r.capacity.clone(), canonical)?;
        let e = |e: ExecError| anyhow::anyhow!("{e}");
        sim.set_params(r.params);
        sim.set_sleep_island_rounds(r.sleep_island_rounds);
        sim.set_movable_radius(r.movable_radius);
        sim.set_spec_reach_max(r.spec_reach_max);
        let mats: Vec<Material> = pods(blob("materials"));
        anyhow::ensure!(
            mats.len() <= 64,
            "{} materials, the table holds 64",
            mats.len()
        );
        sim.set_materials(&mats).map_err(e)?;
        let hulls = blob("hulls");
        anyhow::ensure!(
            hulls.len() as u64 <= sim.sizes[18],
            "the hull arena's {} records exceed the capacity's {}",
            hulls.len() / 16,
            sim.sizes[18] / 16
        );
        let records: Vec<[u32; 4]> = pods(hulls);
        sim.has_soil |= rigid_host::records_have_soil(&records);
        sim.upload(18, 0, hulls).map_err(e)?;
        let bodies: Vec<BodyState> = pods(blob("bodies"));
        anyhow::ensure!(
            bodies.len() as u32 <= r.capacity.max_bodies,
            "more bodies than the capacity"
        );
        sim.add_bodies(&bodies);
        let stride = std::mem::size_of::<BodyState>() as u64;
        sim.upload(
            0,
            u64::from(r.capacity.max_bodies) * stride,
            blob("bodies_previous"),
        )
        .map_err(e)?;
        let colliders: Vec<Collider> = pods(blob("colliders"));
        anyhow::ensure!(
            colliders.len() as u32 <= r.capacity.max_colliders,
            "more colliders than the capacity"
        );
        sim.add_colliders(&colliders);
        anyhow::ensure!(
            r.joint_count <= r.capacity.max_joints,
            "more joints than the capacity"
        );
        if r.joint_count > 0 {
            sim.upload(5, rigid_host::joint_offset(0), blob("joints"))
                .map_err(e)?;
        }
        sim.joint_count = r.joint_count;
        sim.free_joints = r.free_joints.clone();
        Ok(sim)
    }

    /// Size the broadphase grid for a moving collider of radius `radius` (m) even while
    /// none moves on the host's mirror: colliders a GPU pass can put on a dynamic body
    /// with no host write (a fracture's split). Only grows (`WgpuSim::reserve_movable_radius`).
    pub fn set_movable_radius(&mut self, radius: f32) {
        self.movable_radius = self.movable_radius.max(radius);
    }

    /// How far ahead a body's contacts are made (`WgpuSim::set_spec_reach_max`).
    pub fn set_spec_reach_max(&mut self, reach: f32) {
        self.spec_reach_max = reach;
    }

    /// Planning hints for a host that never reads the counters back (pipelined steps):
    /// the previous step's contacts (sizes the warm-start hash) and its colours (how many
    /// get their own dispatch). Leaves the asleep skip's bookkeeping alone: a hint never
    /// skips a step (`WgpuSim::set_plan_hints`).
    pub fn set_plan_hints(&mut self, contacts: u32, colors: u32) {
        self.last_counters.contact_count = contacts;
        self.last_counters.color_count = colors;
    }

    /// The previous step's manifold count as a planning hint (sizes the warm-start record
    /// hash; `WgpuSim::set_plan_manifolds`).
    pub fn set_plan_manifolds(&mut self, manifolds: u32) {
        self.last_counters.manifold_count = manifolds;
    }
}
