//! Launched islands of threshold destructibles (a child of `threshold.rs`'s `imp`, so it
//! reaches the slots' fields): a pack's launch sets a free island moving between two steps,
//! and its strike spheres join strike prediction as a projectile's colliders do.

use super::*;

    /// A launched island's strike sphere as strike prediction takes it: the body it is fixed
    /// in (slot and generation), the threshold slot whose fracture holds that body, and its
    /// shot (`at`: the point of the body's structure frame).
    #[derive(Clone, Copy, Debug)]
    pub(super) struct IslandShot {
        pub(super) body: u32,
        generation: u32,
        slot: usize,
        shot: fracture::Shot,
    }

impl World {
        /// Set a free island of a threshold destructible moving (a pack's launch,
        /// `stress_ref::launch`): the bodies made of `chunks` alone get the island's rigid
        /// motion, `velocity` at its centre of mass and `angular_velocity` (world frame, m/s
        /// and rad/s), each `v + w x (c - c_island)` at its own centre `c`. `strikes`, fixed
        /// in the island, join strike prediction as a projectile's colliders do; each moves
        /// with the body of the island chunk nearest it. Between two steps, never by
        /// re-running one. Returns the bodies set moving.
        ///
        /// An error when a chunk is out of range, or no body is made of the island's chunks
        /// alone (they are still bonded to the rest, or already broken off into pieces the
        /// rest shares), or one of them is not dynamic.
        pub fn destructible_launch_island(
            &mut self,
            id: DestructibleId,
            chunks: &[u32],
            velocity: [f64; 3],
            angular_velocity: [f64; 3],
            strikes: &[IslandStrike],
        ) -> anyhow::Result<Vec<BodyId>> {
            use engine_softbody::SoftBackend;
            let k = self.threshold_slot(id)?;
            let t = self.fracture.slots[k].as_ref().expect("live slot");
            let n = t.chunk_body.len();
            if let Some(c) = chunks.iter().find(|&&c| c as usize >= n) {
                anyhow::bail!("island chunk {c} out of range (the destructible has {n})");
            }
            anyhow::ensure!(!chunks.is_empty(), "an island needs chunks");
            let mut members: std::collections::HashMap<u32, usize> = Default::default();
            for &b in &t.chunk_body {
                *members.entry(b).or_default() += 1;
            }
            let mut count: std::collections::HashMap<u32, usize> = Default::default();
            for &c in chunks {
                *count.entry(t.chunk_body[c as usize]).or_default() += 1;
            }
            let mut moving: Vec<u32> = count
                .into_iter()
                .filter(|(b, m)| members[b] == *m)
                .map(|(b, _)| b)
                .collect();
            moving.sort_unstable();
            anyhow::ensure!(
                !moving.is_empty(),
                "no body is made of the island's chunks alone: it is not a free island"
            );
            // Mass and centre of each body (the GPU's, Y up), the island's centre of mass.
            let mut parts = Vec::with_capacity(moving.len());
            for &b in &moving {
                let slot = &self.bodies[b as usize];
                anyhow::ensure!(
                    slot.alive && slot.body_type == BodyType::Dynamic,
                    "island body {b} is not dynamic"
                );
                let r = self.sim.host_body(b);
                anyhow::ensure!(r.inv_mass > 0.0, "island body {b} has no mass");
                parts.push((b, 1.0 / r.inv_mass as f64, DVec3::from(Vec3::from(r.position))));
            }
            let mass: f64 = parts.iter().map(|p| p.1).sum();
            let com = parts.iter().fold(DVec3::ZERO, |a, p| a + p.2 * p.1) / mass;
            let (v, w) = (DVec3::from(velocity), DVec3::from(angular_velocity));
            // Each sphere on the body of the island chunk nearest it (the structure frame).
            let mut shots = Vec::with_capacity(strikes.len());
            for s in strikes {
                let p = DVec3::from(s.centre);
                let centre = |c: u32| {
                    let g = t.tables.geometry[c as usize][0];
                    DVec3::new(g[0] as f64, g[1] as f64, g[2] as f64)
                };
                let near = *chunks
                    .iter()
                    .min_by(|&&a, &&b| {
                        (centre(a) - p)
                            .length_squared()
                            .total_cmp(&(centre(b) - p).length_squared())
                            .then(a.cmp(&b))
                    })
                    .expect("an island has chunks");
                let body = t.chunk_body[near as usize];
                let r = s.radius as f32;
                shots.push((
                    body,
                    fracture::Shot {
                        body,
                        bound: 1.01 * r + 1e-3,
                        face: r,
                        mass: mass as f32,
                        modulus: t.tables.geometry[near as usize][1][3],
                        launch: 0,
                        at: Some([p.x as f32, p.y as f32, p.z as f32]),
                        body_part: None,
                    },
                ));
            }
            let mut out = Vec::with_capacity(parts.len());
            for &(b, _, c) in &parts {
                let id = BodyId::new(b, self.bodies[b as usize].generation);
                let vb = v + w.cross(c - com);
                self.body_set_velocity(id, vb.as_vec3().into(), w.as_vec3().into())?;
                out.push(id);
            }
            let f = &mut self.fracture;
            f.launches = f.launches.wrapping_add(1).max(1);
            for (body, mut shot) in shots {
                shot.launch = f.launches;
                let generation = self.bodies[body as usize].generation;
                f.island_strikes.push(IslandShot { body, generation, slot: k, shot });
            }
            f.projectiles_dirty = true;
            if !strikes.is_empty() && self.fracture.active() {
                self.sync_projectiles()?;
            }
            Ok(out)
        }

        /// Launched islands' spheres for fracture `k` (`None`: the shared one), those in the
        /// fracture that holds their bodies (their points are in that fracture's structure
        /// frames) and on live bodies. Their chunks' contact sides are the destructible's own
        /// already.
        pub(super) fn push_island_shots(&self, k: Option<usize>, shots: &mut Vec<fracture::Shot>) {
            for s in &self.fracture.island_strikes {
                let own = self.fracture.slots[s.slot]
                    .as_ref()
                    .is_some_and(|t| t.own.is_some());
                let target = if own { Some(s.slot) } else { None };
                let alive = self
                    .bodies
                    .get(s.body as usize)
                    .is_some_and(|b| b.alive && b.generation == s.generation);
                if target == k && alive {
                    shots.push(s.shot);
                }
            }
        }
}
