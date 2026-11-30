// Sparse fracture adoption. A child of `threshold::imp`, so it sees that module's types
// and `World`'s fields.
use super::*;

impl crate::World {
        /// Sparse adoption of broken bonds and moved chunks (shared and own fractures alike).
        #[allow(clippy::too_many_arguments)]
        pub(super) fn apply_fracture_sparse(
            &mut self,
            k: usize,
            from_step: u64,
            broken_in: &[u32],
            moved_in: &[(u32, u32)],
            frames: Frames<'_>,
            crushed_now: &[u32],
            cause: BreakCause,
        ) -> anyhow::Result<Vec<DestructionEvent>> {
            let t = self.fracture.slots[k].as_mut().expect("live slot");
            let d = t.destructible as usize;
            let mut broken: Vec<u32> = broken_in
                .iter()
                .copied()
                .filter(|&b| t.intact.get(b as usize).copied().unwrap_or(false))
                .collect();
            broken.sort_unstable();
            broken.dedup();
            let mut moved_pairs: Vec<(u32, u32)> = moved_in
                .iter()
                .copied()
                .filter(|&(c, nb)| {
                    t.chunk_body
                        .get(c as usize)
                        .copied()
                        .is_some_and(|ob| ob != nb)
                })
                .collect();
            moved_pairs.sort_unstable_by_key(|&(c, _)| c);
            moved_pairs.dedup_by_key(|p| p.0);
            if broken.is_empty() && moved_pairs.is_empty() {
                return Ok(Vec::new());
            }
            for &b in &broken {
                t.intact[b as usize] = false;
            }
            let id = DestructibleId::new(d as u32, self.destructibles[d].generation);
            let mut out = Vec::new();
            if !broken.is_empty() {
                let bonds = &t.tables.bonds;
                let sent = t.support.as_ref().map(|sl| &sl.sent);
                let cause_of = |b: u32| {
                    let [a, o, _, _] = bonds[b as usize];
                    if crushed_now.contains(&a) || crushed_now.contains(&o) {
                        BreakCause::Crush
                    } else if sent.is_some_and(|s| s[b as usize]) {
                        BreakCause::SupportLoss
                    } else {
                        cause
                    }
                };
                for c in [
                    BreakCause::Stress,
                    BreakCause::Blast,
                    BreakCause::SupportLoss,
                    BreakCause::Crush,
                ] {
                    let these: Vec<u32> = broken
                        .iter()
                        .copied()
                        .filter(|&b| cause_of(b) == c)
                        .collect();
                    if !these.is_empty() {
                        out.push(DestructionEvent::BondsBroken {
                            destructible: id,
                            bonds: these,
                            cause: c,
                        });
                    }
                }
                for &b in &broken {
                    self.destructibles[d].bond_intact[b as usize] = false;
                }
            }
            if moved_pairs.is_empty() {
                return Ok(out);
            }
            let t = self.fracture.slots[k].as_mut().expect("live slot");
            let mut parents: Vec<u32> = moved_pairs
                .iter()
                .map(|&(c, _)| t.chunk_body[c as usize])
                .collect();
            parents.sort_unstable();
            parents.dedup();
            let parent_before: Vec<(u32, Vec<u32>)> = parents
                .iter()
                .map(|&p| (p, t.body_chunks.get(&p).cloned().unwrap_or_default()))
                .collect();
            let mut dests: Vec<u32> = moved_pairs.iter().map(|&(_, nb)| nb).collect();
            dests.sort_unstable();
            dests.dedup();
            let mut changed: Vec<u32> = dests.iter().copied().chain(parents.iter().copied()).collect();
            changed.sort_unstable();
            changed.dedup();
            for &(c, nb) in &moved_pairs {
                t.chunk_body[c as usize] = nb;
                t.body_chunks.entry(nb).or_default().push(c);
            }
            for &p in &parents {
                if let Some(v) = t.body_chunks.get_mut(&p) {
                    v.retain(|&c| t.chunk_body[c as usize] == p);
                }
            }
            for &nb in &dests {
                if let Some(v) = t.body_chunks.get_mut(&nb) {
                    v.sort_unstable();
                    v.dedup();
                }
            }
            let mut spare_taken = Vec::new();
            for &b in &changed {
                let taken = match t.own.as_mut() {
                    Some(o) => match o.spare.iter().position(|&s| s == b) {
                        Some(i) => {
                            o.spare.swap_remove(i);
                            true
                        }
                        None => false,
                    },
                    None => self.fracture.spare.remove(&b),
                };
                if taken {
                    spare_taken.push(b);
                }
            }
            for &b in &spare_taken {
                let slot = &mut self.bodies[b as usize];
                slot.alive = true;
                slot.generation = slot.generation.wrapping_add(1).max(1);
                slot.shapes.clear();
                slot.last_transform = None;
                slot.last_solver = None;
                slot.last_asleep = false;
                slot.asleep = false;
            }
            for &b in &changed {
                self.reframe_piece(k, b, from_step, frames)?;
            }
            let t = self.fracture.slots[k].as_ref().expect("live slot");
            for (p, members) in parent_before {
                let mut groups: Vec<u32> = members
                    .iter()
                    .map(|&c| t.chunk_body[c as usize])
                    .collect();
                groups.sort_unstable();
                groups.dedup();
                if groups.len() < 2 && groups.first() == Some(&p) {
                    continue;
                }
                let parent = self.piece_info(k, &members, p);
                let t = self.fracture.slots[k].as_ref().expect("live slot");
                let child_chunks: Vec<(u32, Vec<u32>)> = groups
                    .iter()
                    .map(|&g| {
                        let ch: Vec<u32> = members
                            .iter()
                            .copied()
                            .filter(|&c| t.chunk_body[c as usize] == g)
                            .collect();
                        (g, ch)
                    })
                    .filter(|(_, chunks)| !chunks.iter().all(|c| crushed_now.contains(c)))
                    .collect();
                let children = child_chunks
                    .into_iter()
                    .map(|(g, chunks)| self.piece_info(k, &chunks, g))
                    .collect();
                out.push(DestructionEvent::Split {
                    destructible: id,
                    parent,
                    children,
                });
            }
            let t = self.fracture.slots[k].as_ref().expect("live slot");
            let dslot = &mut self.destructibles[d];
            for &(c, b) in &moved_pairs {
                dslot.chunk_bodies[c as usize] = BodyId::new(b, self.bodies[b as usize].generation);
            }
            dslot.actor = actor_labels(&t.chunk_body);
            Ok(out)
        }

}
