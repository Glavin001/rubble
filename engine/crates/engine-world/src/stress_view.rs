//! The stress views: what the fracture's solver has worked out, for a host to draw or a tool to
//! read. Per piece its load against its strength, per joint the force it carries, per piece how
//! far the solver is from balance, and the inside of a hit. None of them changes a step.

use crate::{DestructibleId, World};

/// What a joint carries (`World::destructible_joint_forces`).
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct JointForce {
    /// Across its normal, along its two tangents (N).
    pub shear: [f32; 2],
    /// Along its normal (N): pulled positive, pressed negative.
    pub normal: f32,
    /// Its largest failure index: 1 at its strength. 0 with the forces once it is broken.
    pub load: f32,
}

/// How far a piece's forces are from balance: what the solver has left to do there.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct PieceBalance {
    /// The force left over, and the load the piece itself carries: its weight and contacts (N).
    pub left: f32,
    pub load: f32,
    /// The couple left over (N m).
    pub left_couple: f32,
    /// The most one joint puts on it (N).
    pub joint: f32,
}

impl World {
    /// The stress view: from the next step on, each step also brings every chunk's
    /// load against its strength (`Self::destructible_chunk_stress`), for a host to
    /// draw: the load path's failure indices, or the contact-force rule's demand over
    /// capacity (`Threshold`, `ImpactLocal`), or `BlastGpu`'s bond stress over its fatal
    /// limit. Off by default, and
    /// the steps' breaks are the same with it or without.
    pub fn set_stress_view(&mut self, on: bool) {
        self.fracture.stress_view = on;
        if let Some(sh) = self.fracture.shared.as_mut() {
            sh.fracture.stress_view = on;
            if !on {
                sh.view.clear();
            }
        }
    }

    /// Per chunk of a stress destructible, the largest failure index of its intact
    /// bonds as of the last polled step (0: unloaded; 1: a bond at its strength), by
    /// mode in the load path's order and overall. `None` until the stress view
    /// (`Self::set_stress_view`) has brought a frame, and for a model that solves no
    /// load.
    pub fn destructible_chunk_stress(
        &self,
        id: DestructibleId,
    ) -> anyhow::Result<Option<&[[f32; 4]]>> {
        let i = self.live_destructible(id)?;
        let k = self.destructibles[i].threshold.ok_or_else(|| {
            anyhow::anyhow!("destructible {} is not a threshold one", id.index())
        })? as usize;
        let t = self.fracture.slots[k].as_ref().expect("live slot");
        if t.own.is_some() {
            return Ok(None);
        }
        let Some(sh) = self.fracture.shared.as_ref() else {
            return Ok(None);
        };
        let (from, n) = (t.base.chunk as usize, t.chunk_body.len());
        Ok(sh.view.get(from..from + n))
    }

    /// The force view: from the next step on, each step also brings what every joint carries
    /// ([`Self::destructible_joint_forces`]) and how far every piece is from balance
    /// ([`Self::destructible_balance`]). The load path with a strike window only: an error for
    /// another model. Off by default; the steps' breaks are the same with it or without.
    pub fn set_stress_forces(&mut self, on: bool) -> anyhow::Result<()> {
        if let Some(sh) = self.fracture.shared.as_mut() {
            sh.fracture.set_force_view(on).map_err(|e| anyhow::anyhow!(e))?;
            if !on {
                sh.forces.clear();
            }
        }
        self.fracture.force_view = on;
        Ok(())
    }

    /// Per bond of a stress destructible (its scene's order), what it carries as of the last
    /// polled step. `None` until the force view has brought a frame.
    pub fn destructible_joint_forces(&self, id: DestructibleId) -> anyhow::Result<Option<Vec<JointForce>>> {
        Ok(self.force_records(id)?.map(|(bonds, _)| bonds.iter().map(|r| JointForce { shear: [r[0], r[1]], normal: r[2], load: r[3] }).collect()))
    }

    /// Per chunk of a stress destructible, how far its forces are from balance as of the last
    /// polled step. `None` until the force view has brought a frame.
    pub fn destructible_balance(&self, id: DestructibleId) -> anyhow::Result<Option<Vec<PieceBalance>>> {
        Ok(self.force_records(id)?.map(|(_, chunks)| chunks.iter().map(|r| PieceBalance { left: r[0], load: r[1], left_couple: r[2], joint: r[3] }).collect()))
    }

    #[allow(clippy::type_complexity)]
    fn force_records(&self, id: DestructibleId) -> anyhow::Result<Option<(&[[f32; 4]], &[[f32; 4]])>> {
        let i = self.live_destructible(id)?;
        let k = self.destructibles[i].threshold.ok_or_else(|| anyhow::anyhow!("destructible {} is not a stress one", id.index()))? as usize;
        let t = self.fracture.slots[k].as_ref().expect("live slot");
        let (Some(sh), false) = (self.fracture.shared.as_ref(), t.own.is_some()) else { return Ok(None) };
        let l = sh.fracture.layout;
        if sh.forces.len() != (l.e + l.n) as usize {
            return Ok(None);
        }
        let (bonds, chunks) = sh.forces.split_at(l.e as usize);
        let (b, c) = (t.base.bond as usize, t.base.chunk as usize);
        Ok(Some((&bonds[b..b + t.intact.len()], &chunks[c..c + t.chunk_body.len()])))
    }

    /// Films the strike window of the next step: the solver's own state every `every` substeps,
    /// with room for `pieces` struck pieces and `sides` of their joints and contacts.
    /// [`Self::stress_window_film`] reads it after that step. The step computes the same.
    #[doc(hidden)]
    pub fn film_stress_window(&mut self, every: u32, pieces: u32, sides: u32) -> anyhow::Result<()> {
        let f = &mut self.fracture;
        let (Some(gpu), Some(shared)) = (f.gpu.as_ref(), f.shared.as_mut()) else {
            anyhow::bail!("no destructibles share a fracture yet");
        };
        shared.fracture.film_window(gpu, every, pieces, sides).map_err(|e| anyhow::anyhow!(e))
    }

    /// What [`Self::film_stress_window`] filmed (waits on the GPU); empty when nothing was
    /// struck. Its chunks are the shared fracture's: [`Self::stress_first_chunk`].
    #[doc(hidden)]
    pub fn stress_window_film(&mut self) -> anyhow::Result<Vec<stress_gpu::window_film::FilmFrame>> {
        let f = &mut self.fracture;
        let (Some(gpu), Some(shared)) = (f.gpu.as_ref(), f.shared.as_mut()) else {
            anyhow::bail!("no destructibles share a fracture yet");
        };
        shared.fracture.window_film(gpu).map_err(|e| anyhow::anyhow!(e))
    }

    /// Where a stress destructible's chunks begin among the shared fracture's.
    #[doc(hidden)]
    pub fn stress_first_chunk(&self, id: DestructibleId) -> anyhow::Result<u32> {
        let i = self.live_destructible(id)?;
        let k = self.destructibles[i].threshold.ok_or_else(|| anyhow::anyhow!("not a stress destructible"))?;
        Ok(self.fracture.slots[k as usize].as_ref().expect("live slot").base.chunk)
    }
}
