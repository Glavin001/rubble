//! Reverse plastic flow can reduce the residual strain of a door.
//! Its glass cannot re-form. Observe at beam rate, even without a probe.
use super::*;
use std::sync::Arc;
impl ExplicitBeams {
    pub(crate) fn latch_tempered_glass(&mut self) {
        for pane in &mut self.laminates {
            if pane.release.is_some() && !pane.shattered && !pane.holds(&self.beams) {
                // Clones of the initial vehicle stay undamaged. At most
                // one copy at failure, none during ordinary deformation.
                Arc::make_mut(pane).shattered = true;
            }
        }
    }

    /// Match a visual unit by its complete damage group in solver order.
    pub fn shattered_tempered_group(&self, beams: &[u32]) -> bool {
        self.laminates.iter().any(|p| {
            p.shattered
                && p.beams
                    .iter()
                    .copied()
                    .eq(beams.iter().map(|&b| b as usize))
        })
    }
}
