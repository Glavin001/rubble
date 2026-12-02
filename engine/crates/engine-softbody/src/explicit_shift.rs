//! The contact position step's energy budget (jbeam-semantics-spec.md §37).
//!
//! A contact's normal force takes energy out of the pair in a step (its `budget`,
//! [`crate::explicit_beams::contact_response`]); the position step may store at most that
//! in the beams when it moves the pair apart. Two rules:
//!
//! - [`shift_depth`], the default: the first-order cap δ ≤ budget/|fn| per hit.
//! - [`budgeted_depth`], with [`ExplicitBeams::budgeted_shift`] (off by default,
//!   `RUBBLE_BUDGETED_SHIFT=1` for the CPU tools): the same budget with what the default
//!   leaves out. Measured on a 56 km/h wall crash (docs/fe-import-rules.md 12.ap): a 0.57 kg
//!   hood node in 17 hits against the wall (two triangles and fifteen beams that end at it)
//!   was moved 17 × 2.7 mm = 45 mm in one step and its beams stored 700 J:
//!   1. *A node of k hits was moved k times.* The surface pass shares a hit's position
//!      impulse by the sub-bodies' inverse masses k/m, so each hit moves the whole node by
//!      its δ while its cap counts one k-th of the node's force: the step stores k times
//!      the budget. Here a hit's impulse is shared by the nodes' own inverse masses (as
//!      self contact's), and the first-order energy it stores is exactly −fn·δ.
//!   2. *The second order.* Moving a node by d against beams of stiffness k stores up to
//!      Σk·|d|² more ([`node_stiffness`]); with the hits a node takes part in, a hit's
//!      share is κ·δ², κ = Σ_nodes K·hits·share² ([`kappa`]). The cap is the largest δ
//!      with κ·δ² − fn·δ ≤ budget. A hit that took nothing out (budget 0) moves the pair
//!      only as far as an outward force pays for (δ ≤ fn/κ), where the default moved it
//!      the whole 0.2·p.
//!
//! The cap is the surface pass's (a vehicle's skin against rigid shapes) and self contact's.
//! Self contact already shares a hit's impulse by the nodes' own masses, so only the second
//! order is new there, and it matters: a 1.2 kg subframe node moved 2.8 mm against the
//! body's skin after the rebound stored 32 J in its beams (14.5 J created in that step; with
//! the cap 0 J in four runs). Vehicle contact (car against car) shares by the sub-bodies'
//! masses on purpose (jbeam-semantics-spec.md §37) and is not changed here.

use crate::explicit_beams::ExplicitBeams;

/// §37: the penetration's position step, the pair's separation δ along the
/// normal this step (m), from the depth `p` in the band, the `budget` the step's
/// normal force took out of the pair ([`crate::explicit_beams::contact_response`]) and
/// the pair's normal force `fn` (from the forces at the pass's start). RoR's push moves
/// the pair 0.2·p apart per step as speed that stays; here δ = 0.2·p is a move without
/// speed, as a position impulse P = δ·m shared like the hit's force (each node by
/// its sub-body's inverse mass). Against an inward force (fn < 0) it stores |fn|·δ
/// (first order), capped to the budget: δ ≤ budget/|fn|; with fn ≥ 0 the move
/// releases energy and is not capped.
pub fn shift_depth(p: f32, budget: f32, fn_: f32) -> f32 {
    let budget = budget * shift_budget_scale();
    let full = 0.2 * p;
    if fn_ >= 0.0 || -fn_ * full <= budget {
        full
    } else {
        budget / -fn_
    }
}

/// A measurement switch (CPU only; `SHIFT_BUDGET=x`, default 1): the share of a
/// contact's budget its position step may store ([`shift_depth`]). 1 is the rule.
pub fn shift_budget_scale() -> f32 {
    static S: std::sync::OnceLock<f32> = std::sync::OnceLock::new();
    *S.get_or_init(|| std::env::var("SHIFT_BUDGET").ok().and_then(|v| v.parse().ok()).unwrap_or(1.0))
}

/// [`ExplicitBeams::budgeted_shift`]'s value for a new vehicle: off, on with
/// `RUBBLE_BUDGETED_SHIFT=1` (the CPU tools: the crash suite, `energy_probe`).
pub fn budgeted_default() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("RUBBLE_BUDGETED_SHIFT").is_ok_and(|v| v == "1"))
}

/// The position step with the whole budget rule: the largest δ in [0, 0.2·p] with
/// κ·δ² − fn·δ ≤ budget (the energy the move stores, to second order: `kappa`). With
/// κ = 0 it is [`shift_depth`]. Single precision in this order (the kernel's twin).
pub fn budgeted_depth(p: f32, budget: f32, fn_: f32, kappa: f32) -> f32 {
    if !(kappa > 0.0) {
        return shift_depth(p, budget, fn_);
    }
    let full = 0.2 * p;
    let budget = budget.max(0.0);
    let root = (fn_ * fn_ + (4.0 * kappa) * budget).sqrt();
    // The positive root of κ·δ² − fn·δ − budget (against an inward force in the form
    // without cancellation).
    let most = if fn_ < 0.0 { (2.0 * budget) / (root - fn_) } else { (fn_ + root) / (2.0 * kappa) };
    full.min(most).max(0.0)
}

/// Per node, the most its beams' stored energy can rise by, to second order, for a move
/// d of that node: K·|d|², K the sum of its beams' stiffnesses (a beam between two moved
/// nodes stores ½k(a − b)² ≤ k·a² + k·b², so each end counts the whole k; a bounded
/// beam's limit spring when stiffer). From the beam table as loaded (a broken beam still
/// counts: the bound holds and does not change with the run), in beam order.
pub fn node_stiffness(v: &ExplicitBeams) -> Vec<f32> {
    let mut k = vec![0.0f32; v.nodes.len()];
    for b in &v.beams {
        // (`limit_k` is a spring rate on a JBeam bounded beam only: elsewhere a stress.)
        let bounded = b.kind == crate::explicit_beams::ExplicitKind::JbeamBounded && b.limit_k.is_finite();
        let s = if bounded { b.k.max(b.limit_k) } else { b.k };
        if !(s > 0.0 && s.is_finite()) {
            continue;
        }
        k[b.a as usize] += s;
        k[b.b as usize] += s;
    }
    k
}

/// A hit's second-order coefficient κ: over its nodes (index, share: the node's move per
/// unit δ, parts: the sub-bodies the node is this step, for this hit), K·parts·share²
/// summed in the order given (moves d₁..dₙ of one node whose sub-bodies are the shares
/// s₁..sₙ of it store at most K·Σ|dᵢ|²/sᵢ; an equal split's parts are its hits n).
pub fn kappa(stiff: &[f32], nodes: &[(u32, f32, f32)]) -> f32 {
    let mut s = 0.0f32;
    for &(i, share, parts) in nodes {
        if share != 0.0 {
            s += (stiff[i as usize] * parts) * (share * share);
        }
    }
    s
}

/// [`ExplicitBeams::weighted_split`]'s value for a new vehicle: off, on with
/// `RUBBLE_WEIGHTED_SPLIT=1` (the CPU tools).
pub fn weighted_default() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("RUBBLE_WEIGHTED_SPLIT").is_ok_and(|v| v == "1"))
}

/// A hit's weight on a node in the weighted split's units (2⁻¹⁶, at least one): the
/// node's sums are integers, so they do not depend on the hits' order (the GPU's lanes).
pub fn split_units(w: f32) -> u32 {
    // (floor(x + ½): the kernel's rounding, exact here; x has seven bits below one.)
    ((w * 65536.0 + 0.5).floor() as u32).max(1)
}

/// The sub-bodies a node is for one of its hits (its mass over this is the hit's
/// sub-body). The equal split (§10.3, the default): the hits it takes part in, `sum`
/// their count. [`ExplicitBeams::weighted_split`]: the node's weights over this hit's,
/// `sum` their [`split_units`], so a hit takes the share of the node that it acts on.
///
/// Measured (docs/fe-import-rules.md 12.ap): a 0.57 kg node held 3 mm off a wall by its
/// own hit against 9 kN took a second hit, a beam to a neighbour whose contact point
/// weighed 0.025 on it. Split equally, that hit took half the node and answered for
/// 2.5 % of it: 4.4 kN went unopposed, the node left at 3.7 m/s and was through the
/// wall's face two steps later.
pub fn split_parts(weighted: bool, sum: u32, w: f32) -> f32 {
    if weighted {
        sum as f32 / split_units(w) as f32
    } else {
        sum as f32
    }
}

impl ExplicitBeams {
    /// A hit's position step δ: [`shift_depth`], or with [`Self::budgeted_shift`]
    /// [`budgeted_depth`] with the hit's κ over `nodes` (index, share, parts).
    pub fn shift_delta(&mut self, p: f32, budget: f32, fn_: f32, nodes: &[(u32, f32, f32)]) -> f32 {
        if !self.budgeted_shift {
            return shift_depth(p, budget, fn_);
        }
        if self.shift_stiffness.len() != self.nodes.len() {
            self.shift_stiffness = node_stiffness(self);
        }
        budgeted_depth(p, budget, fn_, kappa(&self.shift_stiffness, nodes))
    }
}

/// What a GPU upload refuses: the measurements with no kernel
/// ([`crate::explicit_crush::assert_cpu_only`], the anti-roll bar's series rule, the
/// yielded beam's unloading), and [`ExplicitBeams::budgeted_shift`] without surface
/// contact (the kernels read each node's stiffness from surface contact's records). The
/// three wall-contact switches themselves run in the kernels (explicit_beams_surface.slang
/// surfBudgeted and surfUnits, explicit_beams_nodes.slang guardPass,
/// explicit_beams_beam_phase.slang selfBudgeted). Called by
/// `engine_exec::explicit_plan::ExplicitUpload::new`, the one packer every GPU executor
/// uploads through.
pub fn assert_cpu_only(vehicles: &[ExplicitBeams]) {
    crate::explicit_crush::assert_cpu_only(vehicles);
    crate::explicit_bar::assert_cpu_only(vehicles);
    crate::explicit_relax::assert_cpu_only(vehicles);
    for (i, v) in vehicles.iter().enumerate() {
        assert!(!v.budgeted_shift || v.surface_contact, "explicit vehicles: vehicle {i} has the budgeted position step (budgeted_shift; engine-softbody explicit_shift.rs) without surface contact: on the GPU the rule needs surface_contact on (its records carry each node's stiffness)");
    }
}
