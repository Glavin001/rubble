//! What a stage that runs inside or right after the rigid step needs of [`CudaSim`]: a
//! place in the step to queue its own launches, and where the step's contact rows are
//! (the fracture world's in-step contact fracture and its contact ingest;
//! engine/docs/world-on-cuda.md, C6). As `WgpuSim::step_encode_with` and its contact
//! offsets.

use crate::CudaSim;
use engine_exec::ExecError;

/// A phase of the rigid plan (`rigid_plan::Cmd::Phase`) and what to queue at its end.
pub(crate) type Hook<'a> = (&'a str, &'a mut dyn FnMut(&mut CudaSim) -> Result<(), ExecError>);

impl CudaSim {
    /// [`Self::step_submit`] with `hook` called where the plan's phase `phase` ends, on
    /// the step's own stream: what it queues runs after that phase's kernels and before
    /// the next phase's (`"warm"`: contacts are made and warm-started, nothing is solved
    /// yet; a host may change bodies, colliders and contact rows there and the rest of
    /// the step sees them). Returns whether the hook was called: not when the step was
    /// skipped (every body asleep) or the plan has no such phase. A hook must leave the
    /// step's own buffers' layouts as they are.
    pub fn step_submit_with(&mut self, phase: &str, hook: &mut dyn FnMut(&mut CudaSim) -> Result<(), ExecError>) -> Result<bool, ExecError> {
        self.step_submit_hooked(Some((phase, hook)))
    }

    /// First row of the next step's contacts in the contact buffer (binding 3's rows): a
    /// hook within that step reads its rows there. The halves swap every step that runs.
    pub fn next_contact_offset(&self) -> u32 {
        if self.contacts_parity == 0 {
            0
        } else {
            self.capacity.max_contacts
        }
    }

    /// First row of the last run step's contacts (the other half).
    pub fn last_contact_offset(&self) -> u32 {
        if self.contacts_parity == 0 {
            self.capacity.max_contacts
        } else {
            0
        }
    }
}
