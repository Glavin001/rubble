//! The rigid step's path switches and planning hints a host sets between steps
//! (`EngineFeatures`; each takes effect from the next step).

use super::WgpuSim;

impl WgpuSim {
    /// The solver iterations in one workgroup while few are awake, or a dispatch per
    /// colour and dual (`EngineFeatures::solve_loop`).
    pub fn set_solve_loop(&mut self, on: bool) {
        self.solve_loop = on;
    }

    /// The primal's headroom colours in one tail dispatch, or one dispatch each
    /// (`EngineFeatures::primal_tail`).
    pub fn set_primal_tail(&mut self, on: bool) {
        self.primal_tail = on;
    }

    /// The island gate's quiet rounds (`EngineFeatures::gate_quiet_rounds`). Same results.
    pub fn set_gate_quiet_rounds(&mut self, on: bool) {
        self.gate_quiet_rounds = on;
    }

    /// The uniform rest query's lanes (`EngineFeatures::rest_query_lanes`). Same candidates.
    pub fn set_rest_query_lanes(&mut self, on: bool) {
        self.rest_query_lanes = on;
    }

    /// The previous step's manifold count as a planning hint beside [`Self::set_plan_hints`]:
    /// it sizes the warm-start record hash (one record per manifold), which contacts alone
    /// do not track (a collapsing pile loses contact points while manifolds rise).
    pub fn set_plan_manifolds(&mut self, manifolds: u32) {
        self.last_counters.manifold_count = manifolds;
    }
}
