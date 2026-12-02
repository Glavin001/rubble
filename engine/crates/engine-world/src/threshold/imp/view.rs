//! Threshold destructibles' views, bond cuts and projectile shots (a child of
//! `threshold.rs`'s `imp`, so it reaches the slots' fields): the fracture lab's renderer's
//! chunk tables, a pack's demolition charges cut between steps, and each projectile
//! collider's strike record.

use super::*;

impl World {
        /// The GPU's tables for drawing a threshold destructible's chunks with the fracture
        /// lab's renderer (stress-rubble `Renderer`, on this world's device): each chunk's
        /// renderer object, its render centre and rotation in its structure's frame, and its
        /// colour (`fracture::ViewTables`, chunks in the stress scene's order). A destructible
        /// in the world's shared fracture must be its only one (the view is the fracture's).
        pub fn destructible_set_view(
            &mut self,
            id: DestructibleId,
            view: &fracture::ViewTables,
        ) -> anyhow::Result<()> {
            let k = self.threshold_slot(id)?;
            let gpu = self.fracture.gpu.clone().expect("a threshold destructible's GPU");
            let t = self.fracture.slots[k].as_ref().expect("live slot");
            anyhow::ensure!(
                view.chunks.len() == t.chunk_body.len(),
                "{} view chunks for {} chunks",
                view.chunks.len(),
                t.chunk_body.len()
            );
            if t.own.is_some() {
                let t = self.fracture.slots[k].as_mut().expect("live slot");
                t.own_mut().fracture.set_view(&gpu, view);
                return Ok(());
            }
            let shared = self.fracture.slots.iter().flatten().filter(|s| s.own.is_none()).count();
            anyhow::ensure!(
                shared == 1,
                "the shared fracture holds {shared} destructibles and its view draws one: give the others crushing or blast loading (their own fracture), or another world"
            );
            // The shared tables' every chunk: this destructible's at its range, the rest
            // skipped (no renderer object, `fr_view_chunks`).
            let base = t.base.chunk as usize;
            let sh = self.fracture.shared.as_mut().expect("shared fracture");
            let skip = [[0.0, 0.0, 0.0, f32::from_bits(NONE)], [0.0, 0.0, 0.0, 1.0], [0.0; 4]];
            let mut chunks = vec![skip; sh.fracture.layout.n as usize];
            chunks[base..base + view.chunks.len()].copy_from_slice(&view.chunks);
            sh.fracture.set_view(
                &gpu,
                &fracture::ViewTables { chunks, shot_bodies: view.shot_bodies.clone(), impactor_base: view.impactor_base },
            );
            Ok(())
        }

        /// The renderer's chunk objects (and, with `bonds`, its bond lines) from the
        /// pieces as the GPU has them, recorded into `encoder` after the steps (then
        /// `Renderer::draw_resident`). Returns the bond lines' vertices. Nothing is read
        /// back. `mode`: 0 materials, 1 body state, 2 bodies, 3 materials untinted.
        #[allow(clippy::too_many_arguments)]
        pub fn destructible_encode_view(
            &mut self,
            id: DestructibleId,
            encoder: &mut wgpu::CommandEncoder,
            objects: &wgpu::Buffer,
            lines: &wgpu::Buffer,
            line_capacity: usize,
            mode: u32,
            bonds: bool,
        ) -> anyhow::Result<u32> {
            let k = self.threshold_slot(id)?;
            let gpu = self.fracture.gpu.clone().expect("a threshold destructible's GPU");
            let t = self.fracture.slots[k].as_mut().expect("live slot");
            // The bond lines are the fracture's: in the shared one, up to this
            // destructible's last bond.
            let (f, n) = match t.own.as_mut() {
                Some(o) => (&mut o.fracture, t.tables.bond_count()),
                None => (
                    &mut self.fracture.shared.as_mut().expect("shared fracture").fracture,
                    t.base.bond + t.tables.bond_count(),
                ),
            };
            let bonds = bonds && 2 * n as usize <= line_capacity;
            f.encode_view(&gpu, encoder, objects, lines, mode, bonds);
            Ok(if bonds { 2 * n } else { 0 })
        }

        /// Cut a threshold destructible's bonds between steps (a demolition charge: a
        /// pack's `defaults.charges`, stress-ref `wrecking::charges_of`), as if the last
        /// step had broken them: the next step's frame breaks them (`break_bonds_sparse`:
        /// the GPU marks their bodies as it has them then), splits their bodies after it, as
        /// it splits any step's breaks (forward: nothing is stepped again), and reports them
        /// as `BondsBroken`. `pairs` name each bond by the chunks it joins, in the stress
        /// scene's order (a pack's nodes). Returns the bonds cut (those intact as the last
        /// polled frame left them); an error names a pair no bond joins.
        pub fn destructible_cut_bonds(
            &mut self,
            id: DestructibleId,
            pairs: &[[usize; 2]],
        ) -> anyhow::Result<usize> {
            let k = self.threshold_slot(id)?;
            let t = self.fracture.slots[k].as_mut().expect("live slot");
            let index: std::collections::HashMap<(u32, u32), u32> = t
                .tables
                .bonds
                .iter()
                .enumerate()
                .map(|(i, b)| ((b[0].min(b[1]), b[0].max(b[1])), i as u32))
                .collect();
            let mut cut = Vec::with_capacity(pairs.len());
            for &[a, b] in pairs {
                let (a, b) = (a as u32, b as u32);
                let i = index
                    .get(&(a.min(b), a.max(b)))
                    .copied()
                    .ok_or_else(|| anyhow::anyhow!("no bond joins chunks {a} and {b}"))?;
                if t.intact[i as usize] {
                    cut.push(i);
                }
            }
            let count = cut.len();
            match t.own.as_mut() {
                Some(o) => o.fracture.break_bonds_sparse(&cut),
                None => {
                    // In the shared tables' numbering.
                    let at: Vec<u32> = cut.iter().map(|&b| b + t.base.bond).collect();
                    let sh = self.fracture.shared.as_mut().expect("shared fracture");
                    sh.fracture.break_bonds_sparse(&at);
                }
            }
            Ok(count)
        }

        pub(super) fn threshold_slot(&self, id: DestructibleId) -> anyhow::Result<usize> {
            let d = &self.destructibles[self.live_destructible(id)?];
            d.threshold
                .map(|k| k as usize)
                .ok_or_else(|| anyhow::anyhow!("destructible {id:?} is not a Threshold one"))
        }

        /// A projectile's strike records and contact sides (one per sphere or box
        /// collider of its body, a vehicle's own included), from its body as it is now.
        pub(super) fn projectile_shots(
            &self,
            b: u32,
            p: &Projectile,
            stiffness_scale: f64,
            launch: u32,
        ) -> anyhow::Result<Vec<(fracture::Shot, u32, ColliderInfo)>> {
            let slot = &self.bodies[b as usize];
            anyhow::ensure!(
                slot.body_type == BodyType::Dynamic,
                "projectile body {b} is not dynamic"
            );
            // Its mass as set, or as its owner gave the GPU body (a vehicle's chassis).
            let mass = slot
                .mass
                .map(|m| m.mass)
                .or_else(|| {
                    let inv = engine_softbody::SoftBackend::host_body(&self.sim, b).inv_mass;
                    (inv > 0.0).then(|| 1.0 / inv)
                })
                .filter(|m| *m > 0.0)
                .ok_or_else(|| anyhow::anyhow!("projectile body {b} has no mass"))?;
            let nu = p.poisson_ratio as f64;
            let e_plane = p.youngs_modulus as f64 * stiffness_scale / (1.0 - nu * nu);
            // One world shape (a ball, a crate): a sphere at its body, as the lab's shots
            // strike (a box by its bounding sphere and its smallest half extent).
            if let [s] = slot.shapes[..] {
                let shape = &self.shapes[s as usize];
                let (face, bound) = match &shape.geometry {
                    Geometry::Sphere { radius, .. } => (*radius, 1.01 * radius + 1e-3),
                    Geometry::Box { half, .. } => (
                        half.iter().copied().fold(f32::INFINITY, f32::min),
                        1.01 * Vec3::from(*half).length() + 1e-3,
                    ),
                    _ => anyhow::bail!("projectile body {b}: only sphere and box projectiles"),
                };
                let shot = fracture::Shot {
                    body: b,
                    bound,
                    face,
                    mass,
                    modulus: e_plane as f32,
                    // The analytic strike's (`impact_local`) mark: its own debris is not
                    // struck again (the other models write no marks).
                    launch,
                    at: None,
                    body_part: None,
                };
                let info = ColliderInfo {
                    a: [NONE, b, KIND_BODY, 0],
                    b: [mass, p.youngs_modulus, face, f32::from_bits(launch)],
                };
                return Ok(vec![(shot, shape.collider, info)]);
            }
            // Otherwise each sphere and box collider of its body, posed on it, a box struck as
            // a box (a vehicle's chassis: its parts are the GPU's colliders, not world shapes).
            let mut shots = Vec::new();
            for c in 0..self.sim.collider_count() {
                let col = self.sim.collider(c);
                if col.body != b || self.free_colliders.iter().any(|f| f.0 == c) {
                    continue;
                }
                let (face, bound, body_part) = match col.shape {
                    s if s == ShapeType::Sphere as u32 => {
                        let r = col.params[0];
                        // A ball centred on its body strikes as the lab's shots do.
                        let part = (Vec3::from(col.local_pos).length() > 1e-6).then_some(
                            fracture::ShotPart {
                                centre: col.local_pos,
                                rotation: [0.0, 0.0, 0.0, 1.0],
                                half: None,
                            },
                        );
                        (r, 1.01 * r + 1e-3, part)
                    }
                    s if s == ShapeType::Box as u32 => {
                        let half = [col.params[0], col.params[1], col.params[2]];
                        (
                            half.iter().copied().fold(f32::INFINITY, f32::min),
                            1.01 * Vec3::from(half).length() + 1e-3,
                            Some(fracture::ShotPart {
                                centre: col.local_pos,
                                rotation: col.local_rot,
                                half: Some(half),
                            }),
                        )
                    }
                    _ => anyhow::bail!(
                        "projectile body {b}: only sphere and box colliders (collider {c})"
                    ),
                };
                let shot = fracture::Shot {
                    body: b,
                    bound,
                    face,
                    mass,
                    modulus: e_plane as f32,
                    launch,
                    at: None,
                    body_part,
                };
                let info = ColliderInfo {
                    a: [NONE, b, KIND_BODY, 0],
                    b: [mass, p.youngs_modulus, face, f32::from_bits(launch)],
                };
                shots.push((shot, c, info));
            }
            anyhow::ensure!(!shots.is_empty(), "projectile body {b} has no collider");
            Ok(shots)
        }
}
