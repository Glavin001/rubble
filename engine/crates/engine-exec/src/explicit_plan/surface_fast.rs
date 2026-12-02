//! Surface contact's frame choices on the planner (a part of `explicit_plan.rs`): the
//! frame in segments with the pass's pipelines between them, and the fast schedules with
//! the pass as pipelines after each step's hits (vehicle-perf-first-principles.md §8.53).

use super::{ExplicitLayout, FramePlanner, WIDE_MAX_VEHICLES};
#[allow(unused_imports)]
use super::{schedule, Kernel};

/// Whether every vehicle's only aero feature (the `EB_AERO` modules') is slide nodes: no
/// wings, fuselage drag, centering, shocks2, triggers, commands or parking brakes. The wide
/// passes run such a fleet ([`ExplicitLayout::wide_ok`]): their node and hits passes take
/// and run the slide nodes (`EB_SLIDES`, engine_kernel_manifest::explicit::WIDE_SLIDES_PASSES;
/// the community ETK K-series has two). Surface contact's wide path stays without aero.
pub(super) fn slides_only(vehicles: &[engine_softbody::explicit_beams::ExplicitBeams]) -> bool {
    vehicles.iter().all(|v| {
        v.wings.is_empty()
            && v.fusedrag.is_none()
            && v.centering.is_empty()
            && v.shocks2.is_empty()
            && v.triggers.is_empty()
            && v.commands.is_empty()
            && v.brakes.is_empty()
    })
}

impl ExplicitLayout {
    /// The wide passes can run this fleet, or could but for its surface contact
    /// ([`Self::wide_ok`] without that term): with the surface pass as pipelines
    /// ([`FramePlanner::set_surface_fast`]) they do. A host builds its wide pipelines
    /// by this.
    pub fn wide_capable(&self) -> bool {
        self.wide_ok || (self.surface && self.spans.len() <= WIDE_MAX_VEHICLES && !self.aero)
    }
}

impl FramePlanner {
    /// Some vehicle has surface contact ([`ExplicitLayout::surface`]).
    pub fn has_surface(&self) -> bool {
        self.surface
    }

    /// A fleet with surface contact on the fast schedules (the wide passes with their
    /// reused pair list, self-collision split with vehicle contact), the surface pass as
    /// its own pipelines ([`Kernel::Surf`]) at the point of each step where the frame
    /// kernel runs it: after the step's self-collision hits are applied, before its
    /// slide nodes and closing barrier. Off (the default here; a host turns it on,
    /// [`schedule::surface_fast_default`]): such a fleet keeps a workgroup a vehicle or a
    /// group with the pass inside it, or the frame in segments. The same results bit
    /// for bit (vehicle-perf-first-principles.md §8.53). No effect without surface
    /// contact.
    pub fn set_surface_fast(&mut self, on: bool) {
        self.surface_fast = if on { 2 } else { 0 };
    }

    /// With [`Self::set_surface_fast`] on: its vehicle-contact part (self split with
    /// vehicle contact) on or off; off, a fleet with vehicle contact keeps the pass in
    /// its kernels and only a wide frame (a lone car, contact off) takes the pipelines.
    /// A host's default ([`schedule::surface_fast_contact_default`]): the part is not
    /// faster on every row on every GPU.
    pub fn set_surface_fast_contact(&mut self, on: bool) {
        if self.surface_fast != 0 {
            self.surface_fast = if on { 2 } else { 1 };
        }
    }

    /// The fleet has surface contact and runs it as pipelines on the fast schedules
    /// ([`Self::set_surface_fast`]): a wide frame's.
    pub fn surface_piped(&self) -> bool {
        self.surface && self.surface_fast != 0
    }

    /// … and with vehicle contact too ([`Self::set_surface_fast_contact`]).
    pub fn surface_piped_contact(&self) -> bool {
        self.surface && self.surface_fast == 2
    }

    /// The wide passes may run this fleet: [`ExplicitLayout::wide_ok`], and with
    /// surface contact only with the pass as pipelines ([`Self::surface_piped`]).
    pub(super) fn wide_ok(&self) -> bool {
        self.wide_ok || (self.wide_capable && self.surface_piped())
    }

    /// A host with the split modules ([`Kernel::FrameSeg`], [`Kernel::Surf`]): frames of
    /// a fleet with surface contact on the frame modules (no contact groups, not wide)
    /// run in segments, a step each, with the surface pass's pipelines between them.
    /// The same results bit for bit; more dispatches, much smaller kernels.
    pub fn set_surface_split(&mut self, on: bool) {
        self.surface_split = on;
    }

    /// This frame runs split (after [`Self::write_params`]), `wide_allowed` as
    /// [`Self::commands`] takes it.
    pub fn split_frames(&self, wide_allowed: bool) -> bool {
        self.surface_split
            && self.surface
            && wide_allowed
            && !self.contact_active()
            && !self.is_wide()
    }
}

/// Whether the upload carries the triangles' break records (gP.triBreak, one a triangle).
/// A vehicle with breakable triangles needs them; so does surface and edge contact, which
/// read a triangle's record whatever its flag (surfTriangle, ccTriangle: `gP.triBreak !=
/// 0`, and the base is never 0): "no beams" for a triangle without any. Without the
/// records they read what follows the table as beam indices: found when the budgeted
/// step's stiffness records came to follow it, an illegal address on CUDA.
pub(super) fn any_tri_break(vehicles: &[engine_softbody::explicit_beams::ExplicitBeams]) -> bool {
    vehicles.iter().any(|v| !v.tri_breaks.is_empty() || v.surface_contact || v.edge_contact)
}

/// Surface contact's segment records (`ExplicitUpload::with_sleep`'s surf_seg): per
/// vehicle (start in gLists, count, its first segment's mask, its first node's mask), the
/// global beams in gLists; `seg_mark` the first segment's mask in gAcc. Then, when a
/// vehicle has the budgeted position step (`ExplicitBeams::budgeted_shift`), per node of
/// every vehicle its beams' stiffness (`explicit_shift::node_stiffness`, float bits).
pub(super) fn surf_seg_records(
    vehicles: &[engine_softbody::explicit_beams::ExplicitBeams],
    surf_segs: &[Vec<u32>],
    mut seg_mark: u32,
    statics: &mut Vec<[u32; 4]>,
    lists: &mut Vec<u32>,
) -> u32 {
    let base = statics.len() as u32;
    let mut beam_at = 0u32;
    let mut node_mark = seg_mark + surf_segs.iter().map(Vec::len).sum::<usize>() as u32;
    for (v, segs) in vehicles.iter().zip(surf_segs) {
        statics.push([lists.len() as u32, segs.len() as u32, seg_mark, node_mark]);
        lists.extend(segs.iter().map(|&j| beam_at + j));
        beam_at += v.beams.len() as u32;
        seg_mark += segs.len() as u32;
        node_mark += v.nodes.len() as u32;
    }
    if vehicles.iter().any(|v| v.budgeted_shift) {
        for v in vehicles {
            statics.extend(engine_softbody::explicit_shift::node_stiffness(v).iter().map(|k| [k.to_bits(), 0, 0, 0]));
        }
    }
    base
}
