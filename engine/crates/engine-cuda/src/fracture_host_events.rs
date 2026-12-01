//! The host's events on the CUDA fracture stage (stress-layout `host_events`), as stress-gpu's
//! `GpuFracture` takes them: the same helpers decide every write and the frame's
//! dispatches; this file only applies the writes in stream order.

use super::{err, CudaFracture};
use engine_exec::ExecError;
use stress_layout::fracture_setup as setup;
use stress_layout::host_events::{self as h, ChunkLoad, Removal};

impl CudaFracture {
    /// Remove `chunks` with the next frame: their bonds cut after its verdicts, their
    /// bodies parked after its split. Their mass leaves the simulation (the [`Removal`]).
    pub fn remove_chunks(&mut self, chunks: &[u32]) -> Result<Removal, ExecError> {
        self.state.remove_chunks(chunks).map_err(err)
    }

    /// Each `(chunk, supported)`: its support bit written now, its body re-decided by the
    /// next frame's split.
    pub fn set_supports(&mut self, changes: &[(u32, bool)]) -> Result<(), ExecError> {
        if self.solver.is_some() {
            return Err(err(h::SOLVER_SUPPORTS.into()));
        }
        let ws = self.state.set_supports(changes).map_err(err)?;
        for w in &ws {
            self.apply(w)?;
        }
        Ok(())
    }

    /// The persistent per-chunk loads (empty: none).
    pub fn set_chunk_loads(&mut self, loads: &[ChunkLoad]) -> Result<(), ExecError> {
        let ws = self.state.chunk_loads(&self.layout, loads).map_err(err)?;
        for w in &ws {
            self.apply(w)?;
        }
        Ok(())
    }

    /// A portable world's host events before frame `frame` (`world.host_calls`): its
    /// support changes, removals and loads, as the saving host made them.
    pub fn host_calls_before(
        &mut self,
        calls: &[stress_layout::portable::world::HostCall],
        frame: u32,
    ) -> Result<(), ExecError> {
        if calls.is_empty() {
            return Ok(());
        }
        let (removed, supports, loads) = stress_layout::portable::world::calls_before(calls, frame);
        if !supports.is_empty() {
            self.set_supports(&supports)?;
        }
        if !removed.is_empty() {
            self.remove_chunks(&removed)?;
        }
        if let Some(loads) = loads {
            self.set_chunk_loads(&loads)?;
        }
        Ok(())
    }

    /// The chunks parked, the error bits and the bonds cut, in all (waits; zeros without
    /// the host's events).
    pub fn host_counts(&self) -> Result<(u32, u32, u32), ExecError> {
        if self.state.host.is_none() {
            return Ok((0, 0, 0));
        }
        let w = self.read_words(
            self.own(setup::Buffer::Atom),
            h::h_base(&self.layout) as u64,
            h::H_HEAD as usize,
        )?;
        Ok((
            w[h::H_PARKED as usize],
            w[h::H_ERROR as usize],
            w[h::H_CUT_DONE as usize],
        ))
    }
}
