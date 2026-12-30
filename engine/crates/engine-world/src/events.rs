//! What a step reports back, grouped as Box3D groups its events (body moves,
//! joint events) plus Rubble's destruction stream and per-frame outputs for
//! vehicles, soft bodies and skinned meshes.

use crate::{ActorInfo, AssemblyId, BodyId, DestructibleId, JointId, Transform};
use engine_schema::{MountBreak, StepCounters};
use engine_softbody::{BeamBreak, PieceDetached, SoftHandle};
use engine_vehicle::{VehicleHandle, VehicleState};
use std::collections::BTreeMap;

/// A body whose pose or sleep state changed in a step (Box3D
/// `b3BodyMoveEvent`, plus the previous pose for interpolation; moves the host
/// made, such as teleports, are reported too). Soft-body particles are not
/// reported here: see [`Frame::soft`] and [`Frame::skins`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BodyMoveEvent {
    pub body: BodyId,
    /// The body origin's pose.
    pub transform: Transform,
    /// The pose last reported (`None` the first time: nothing to interpolate
    /// from). Hosts interpolate `previous → transform` between fixed steps.
    pub previous: Option<Transform>,
    pub fell_asleep: bool,
    pub woke: bool,
    pub user_data: u64,
}

#[derive(Clone, Debug, Default, PartialEq)]
pub struct BodyEvents {
    pub moves: Vec<BodyMoveEvent>,
    /// Bodies that left `WorldDef::kill_bounds` this step and were destroyed
    /// (their handles are now stale; their last move is in `moves`).
    pub left_world: Vec<BodyLeftWorld>,
}

/// A body destroyed for leaving the world's bounds (`WorldDef::kill_bounds`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BodyLeftWorld {
    pub body: BodyId,
    /// Its origin when it was found outside.
    pub position: [f32; 3],
    pub user_data: u64,
}

/// Something broke.
#[derive(Clone, Debug, PartialEq)]
pub enum DestructionEvent {
    /// A breakable joint or bond exceeded its limit. It stays allocated
    /// (broken) until `World::destroy_joint`.
    JointBroke {
        joint: JointId,
        force: f32,
        torque: f32,
        user_data: u64,
    },
    /// A vehicle part or wheel mount broke.
    MountBroke(MountBreak),
    /// A soft-body beam broke.
    BeamBroke(BeamBreak),
    /// A soft-body piece (a door, a bumper) came loose.
    PieceDetached(PieceDetached),
    /// A connection of an assembly (or a composed vehicle) broke: a mount
    /// sheared off, a joint past its break limit. The joint stays allocated
    /// (broken) until `World::destroy_joint`.
    ConnectionBroke {
        assembly: AssemblyId,
        connection: String,
        joint: JointId,
        force: f32,
        torque: f32,
    },
    /// Bonds of a destructible broke this step (bond indices into its asset). A step
    /// whose breaks have several causes reports one event per cause.
    BondsBroken {
        destructible: DestructibleId,
        bonds: Vec<u32>,
        cause: BreakCause,
    },
    /// An actor (connected chunks) of a destructible came apart. The parent
    /// is described by value: its chunks have already moved to the children.
    /// A crushed chunk is not a child (see `ChunkCrushed`).
    Split {
        destructible: DestructibleId,
        parent: ActorInfo,
        children: Vec<ActorInfo>,
    },
    /// A chunk was crushed (`DestructibleDef::crush`): its material comminuted, it
    /// left its structure (every bond of it broken, its body gone). Its mass went to
    /// `fragments` (`CrushMass::Conserve`) or out of the simulation (`Remove`); the
    /// host draws the dust from this.
    ChunkCrushed {
        destructible: DestructibleId,
        chunk: u32,
        /// kg, m^3.
        mass: f32,
        volume: f32,
        /// The chunk's pose when crushed: its centre of mass, and the rotation its
        /// render mesh had (its body origin's).
        pose: Transform,
        /// At the chunk (its centre of mass), m/s and rad/s.
        linear_velocity: [f32; 3],
        angular_velocity: [f32; 3],
        /// The highest mean pressure (compression positive) and deviatoric stress it
        /// met (Pa).
        peak_pressure: f32,
        peak_deviator: f32,
        cause: CrushCause,
        /// The rigid fragments carrying its mass and momentum (empty: removed).
        fragments: Vec<BodyId>,
    },
}

/// What broke a destructible's bonds.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum BreakCause {
    /// The strength model's own rule: the threshold model's contact and impact loads and
    /// its strike prediction, or the Bonds model's joint forces.
    Stress,
    /// A blast's face pressures (`World::detonate`, `DestructibleDef::blast_loading`).
    Blast,
    /// Support loss (`DestructibleDef::support_loss`): the weight a piece's bonds carry
    /// to its anchors overloads them, or it tips off its supports.
    SupportLoss,
    /// A chunk was crushed: every bond of it breaks (`ChunkCrushed`).
    Crush,
}

/// What crushed a chunk.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CrushCause {
    /// A predicted strike (a projectile, `World::body_set_projectile`).
    Impact,
    /// A blast's face pressures over its windows (`DestructibleDef::blast_loading`),
    /// with their reactions through the chunk's bonds.
    Blast,
    /// Contact loads after a step (debris, impacts the strike prediction did not see,
    /// sustained pressure), with their reactions through the chunk's bonds.
    Contact,
    /// Loads through its bonds: the support-loss flow's (`DestructibleDef::
    /// support_loss`), the weight above it carried to the anchors, the larger part of
    /// its stress.
    Load,
}

/// A vehicle's state after the step: speeds, engine, gear, and per wheel the
/// pose (spin and steer included), suspension length, spin rate and contact,
/// which is what drawing raycast wheels needs.
#[derive(Clone, Debug, PartialEq)]
pub struct VehicleOutput {
    pub vehicle: VehicleHandle,
    pub state: VehicleState,
}

/// A soft body's node positions after the step (`World::soft_enable_output`).
#[derive(Clone, Debug, PartialEq)]
pub struct SoftOutput {
    pub soft: SoftHandle,
    pub nodes: Vec<[f32; 3]>,
}

/// Two shapes started touching (either has `enable_contact_events`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ContactBeginEvent {
    pub shape_a: crate::ShapeId,
    pub shape_b: crate::ShapeId,
    /// The deepest contact point and the normal from A to B (world).
    pub point: [f32; 3],
    pub normal: [f32; 3],
    /// Closing speed along the normal at that point, before the solve (m/s).
    pub approach_speed: f32,
}

/// Two shapes stopped touching (or one was destroyed while touching).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ContactEndEvent {
    pub shape_a: crate::ShapeId,
    pub shape_b: crate::ShapeId,
}

/// Contact begin and end events, and hits: begins at or above
/// `WorldDef::hit_event_threshold` on shapes with `enable_hit_events`
/// (impact sounds, effects, damage).
#[derive(Clone, Debug, Default, PartialEq)]
pub struct ContactEvents {
    pub begin: Vec<ContactBeginEvent>,
    pub end: Vec<ContactEndEvent>,
    pub hits: Vec<ContactBeginEvent>,
}

/// A shape entered or left a sensor (`ShapeDef::is_sensor` with
/// `enable_sensor_events`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SensorEvent {
    pub sensor_shape: crate::ShapeId,
    pub visitor_shape: crate::ShapeId,
}

#[derive(Clone, Debug, Default, PartialEq)]
pub struct SensorEvents {
    pub begin: Vec<SensorEvent>,
    pub end: Vec<SensorEvent>,
}

/// A batch of queued ray casts ([`crate::World::cast_rays`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord, serde::Serialize, serde::Deserialize)]
#[serde(transparent)]
pub struct RayBatchId(pub u64);

impl RayBatchId {
    /// The ticket as one number (as a handle's `to_bits`).
    pub fn to_bits(self) -> u64 {
        self.0
    }

    pub fn from_bits(bits: u64) -> Self {
        Self(bits)
    }
}

/// A ray batch's results, traced against the step's final poses.
#[derive(Clone, Debug, PartialEq, serde::Serialize)]
#[serde(rename_all = "camelCase")]
pub struct RayBatchResult {
    pub batch: RayBatchId,
    /// One per ray, in the order queued: its closest hit, or none.
    pub hits: Vec<Option<crate::RayResult>>,
}

/// A skinned soft-body mesh ([`crate::World::soft_bind_skin`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord, Default)]
pub struct SkinId(pub u32);

/// A skinned mesh's deformed vertices and normals after the step, with the
/// damage the skinning kernel measured (`soft_skin.slang`).
#[derive(Clone, Debug, Default, PartialEq)]
pub struct SkinOutput {
    pub skin: SkinId,
    pub positions: Vec<[f32; 3]>,
    pub normals: Vec<[f32; 3]>,
    /// Per vertex: its frame stretched past 1.8× rest (torn away).
    pub torn: Vec<bool>,
    /// Per vertex: the largest crumple strain of the triangles around it.
    pub strain: Vec<f32>,
    /// Per triangle, in bind order: crumple strain against the rest triangle,
    /// −1 when torn.
    pub face_strain: Vec<f32>,
}

/// An explicit vehicle fell asleep or woke (vehicle sleep,
/// `engine_softbody::explicit_sleep`): `vehicle` in the order the vehicles were added.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ExplicitSleepEvent {
    pub vehicle: u32,
    pub asleep: bool,
}

/// The results of one step, delivered by `World::poll` in step order. Valid
/// until dropped; nothing in it refers back into the world.
#[derive(Clone, Debug, Default)]
pub struct Frame {
    /// The step these results belong to (0-based, counting every `step`).
    pub step: u64,
    /// The GPU ran this step. A step is skipped when nothing is awake and
    /// nothing was written: nothing moved and nothing happened.
    pub ran: bool,
    pub body_events: BodyEvents,
    pub destruction_events: Vec<DestructionEvent>,
    /// Every vehicle (rigid, or a soft vehicle's core).
    pub vehicles: Vec<VehicleOutput>,
    /// Soft bodies with output enabled.
    pub soft: Vec<SoftOutput>,
    /// Bound skins.
    pub skins: Vec<SkinOutput>,
    /// Ray batches queued before this step.
    pub ray_results: Vec<RayBatchResult>,
    /// Shapes that started or stopped touching this step, and hits.
    pub contact_events: ContactEvents,
    /// Shapes that entered or left sensors this step.
    pub sensor_events: SensorEvents,
    /// Overlap queries queued before this step.
    pub overlap_results: Vec<crate::OverlapResult>,
    /// Every character, as this step left it.
    pub characters: Vec<crate::CharacterOutput>,
    /// Characters that landed, lost their support or were crushed.
    pub character_events: Vec<crate::CharacterEvent>,
    /// Casts queued before this step.
    pub cast_results: Vec<crate::CastResult>,
    /// Every projectile in flight, and each one that stopped this step.
    pub projectiles: Vec<crate::ProjectileOutput>,
    /// Shapes projectiles went through or stopped in.
    pub projectile_events: Vec<crate::ProjectileEvent>,
    /// Records overwritten in the GPU event ring before they were read (more
    /// than it holds between two frames), plus touching pairs past
    /// `engine_schema::CONTACT_EVENT_CAP` in this step (such a frame ends no
    /// contacts or sensor overlaps: the pairs it could not see stay). Never
    /// silently zero.
    pub lost_events: u32,
    /// This frame's readback was dropped (`Backpressure::Drop`): it carries
    /// nothing. The next delivered frame has `resynced` set and reports every
    /// body that changed since the last delivered frame.
    pub dropped: bool,
    /// This frame reports every change since the last delivered frame (it
    /// follows dropped ones).
    pub resynced: bool,
    /// The step's counters (awake bodies, contacts, colours, overflow flags).
    pub counters: Option<StepCounters>,
    /// The open terrain region after this step's MPM substeps.
    pub terrain: Option<engine_webgpu::TerrainStepReport>,
    /// With `TerrainDef::surface`: each open area's live ground after this
    /// step's substeps (empty with none open).
    pub terrain_surface: Vec<crate::TerrainSurfaceView>,
    /// With `TerrainDef::surface` and `max_debris`: the sand in flight or
    /// above the surface, and the parcels in flight.
    pub terrain_debris: Vec<crate::TerrainDebris>,
    /// Areas that baked before this step: their heightfield's samples (and
    /// `World`'s copy of them) changed.
    pub terrain_bakes: Vec<crate::TerrainBake>,
    /// With `WorldDef::gpu_timing` on: the rigid step's GPU time.
    pub gpu_time: Option<StepGpuTime>,
    /// Explicit vehicles that fell asleep or woke since the last delivered frame (vehicle
    /// sleep on; read back as a bit per vehicle).
    pub explicit_sleep: Vec<ExplicitSleepEvent>,
    /// With [`crate::World::set_motion_totals`]: the moving bodies' mass, momentum and
    /// kinetic energy after this step.
    pub motion_totals: Option<crate::MotionTotals>,
}

/// One rigid step's GPU time from timestamp queries (`WorldDef::gpu_timing`).
#[derive(Clone, Debug, Default, PartialEq)]
pub struct StepGpuTime {
    /// Each timed pass segment, in order: the plan phase it ends with (or
    /// `"step"`, the whole step's pass, with `GpuTiming::Step`), and its
    /// GPU time in ms.
    pub segments: Vec<(&'static str, f64)>,
    /// Segments whose timestamps the device left unwritten (both zero; native
    /// Metal leaves the device's first pair and the last pass of a per-phase
    /// step so). They are not in `segments` or the totals.
    pub unmeasured: Vec<&'static str>,
    /// Sum of the segments: the step's GPU work.
    pub total_ms: f64,
    /// First measured segment's start to the last one's end (includes the
    /// gaps between passes).
    pub span_ms: f64,
}

impl StepGpuTime {
    /// From resolved timestamps (a begin and an end tick per segment) and
    /// the tick length. `None` when a written pair runs backwards (invalid
    /// evidence, never a time) or nothing was measured.
    pub fn from_ticks(names: &[&'static str], ticks: &[u64], period_ns: f64) -> Option<Self> {
        if ticks.len() < 2 * names.len() || names.is_empty() {
            return None;
        }
        let ms = |t: u64| t as f64 * period_ns * 1e-6;
        let mut out = Self::default();
        let (mut first, mut last) = (u64::MAX, 0u64);
        for (k, name) in names.iter().enumerate() {
            let (a, b) = (ticks[2 * k], ticks[2 * k + 1]);
            if a == 0 && b == 0 {
                out.unmeasured.push(name);
                continue;
            }
            if b < a || a == 0 {
                return None;
            }
            let t = ms(b - a);
            out.total_ms += t;
            out.segments.push((*name, t));
            first = first.min(a);
            last = last.max(b);
        }
        if out.segments.is_empty() {
            return None;
        }
        out.span_ms = ms(last - first);
        Some(out)
    }
}

/// Several steps' frames folded into one, for hosts that step more often than
/// they draw (`World::poll_coalesced`).
#[derive(Clone, Debug, Default)]
pub struct CoalescedFrame {
    /// The first and last step folded in (`None` when there were none).
    pub steps: Option<(u64, u64)>,
    /// Per body: the latest transform, the earliest previous transform, and
    /// the net sleep change across the steps.
    pub moves: Vec<BodyMoveEvent>,
    /// Every body destroyed for leaving the world's bounds, in step order.
    pub left_world: Vec<BodyLeftWorld>,
    /// Every destruction event, in step order, with its step.
    pub destruction_events: Vec<(u64, DestructionEvent)>,
    /// The latest output per vehicle, soft body and skin.
    pub vehicles: Vec<VehicleOutput>,
    pub soft: Vec<SoftOutput>,
    pub skins: Vec<SkinOutput>,
    /// Every ray batch's results.
    pub ray_results: Vec<RayBatchResult>,
    /// Every step's contact events, in step order.
    pub contact_events: ContactEvents,
    pub sensor_events: SensorEvents,
    /// Every overlap query's results.
    pub overlap_results: Vec<crate::OverlapResult>,
    /// The latest state per character and per projectile.
    pub characters: Vec<crate::CharacterOutput>,
    pub projectiles: Vec<crate::ProjectileOutput>,
    /// Every step's character and projectile events and cast results, in
    /// step order.
    pub character_events: Vec<crate::CharacterEvent>,
    pub cast_results: Vec<crate::CastResult>,
    pub projectile_events: Vec<crate::ProjectileEvent>,
    pub lost_events: u32,
    /// Any folded step's readback was dropped (a later one resynced it).
    pub dropped: bool,
    /// The last step that ran.
    pub counters: Option<StepCounters>,
    /// The latest delivered step's terrain report, live surface and debris.
    pub terrain: Option<engine_webgpu::TerrainStepReport>,
    pub terrain_surface: Vec<crate::TerrainSurfaceView>,
    pub terrain_debris: Vec<crate::TerrainDebris>,
    /// Every folded step's bakes, in step order.
    pub terrain_bakes: Vec<crate::TerrainBake>,
    /// Every folded step's GPU time (`WorldDef::gpu_timing`), with its step.
    pub gpu_times: Vec<(u64, StepGpuTime)>,
    /// Every folded step's explicit vehicle sleep changes, in step order.
    pub explicit_sleep: Vec<ExplicitSleepEvent>,
}

/// Folds a later report of a body into the earlier one (the coalesced move: the latest pose,
/// the earliest `previous`, the net sleep/wake).
fn fold_move(e: &mut BodyMoveEvent, m: BodyMoveEvent) {
    e.transform = m.transform;
    if m.previous.is_none() {
        e.previous = None;
    }
    if m.fell_asleep {
        e.fell_asleep = !e.woke;
        e.woke = false;
    } else if m.woke {
        e.woke = !e.fell_asleep;
        e.fell_asleep = false;
    }
}

/// `acc` (one report per body, in body order) with `next` (a later step's) folded in: one
/// linear merge of two sorted lists, where a map keyed by body took a tree insert per body.
/// A body twice in `next` folds in order, as the map's entries did.
fn merge_moves(acc: Vec<BodyMoveEvent>, mut next: Vec<BodyMoveEvent>) -> Vec<BodyMoveEvent> {
    if next.is_empty() {
        return acc;
    }
    if !next.is_sorted_by_key(|e| e.body) {
        next.sort_by_key(|e| e.body); // Stable: a body's reports stay in step order.
    }
    if acc.is_empty() {
        let mut out: Vec<BodyMoveEvent> = Vec::with_capacity(next.len());
        for m in next {
            match out.last_mut() {
                Some(e) if e.body == m.body => fold_move(e, m),
                _ => out.push(m),
            }
        }
        return out;
    }
    let mut out: Vec<BodyMoveEvent> = Vec::with_capacity(acc.len() + next.len());
    let mut a = acc.into_iter().peekable();
    for m in next {
        // Earlier reports first: everything in `acc` up to this body (a tie goes to `acc`).
        while let Some(e) = a.next_if(|e| e.body <= m.body) {
            out.push(e);
        }
        match out.last_mut() {
            Some(e) if e.body == m.body => fold_move(e, m),
            _ => out.push(m),
        }
    }
    out.extend(a);
    out
}

/// Fold frames (in step order) into one.
pub fn coalesce(frames: Vec<Frame>) -> CoalescedFrame {
    let mut out = CoalescedFrame::default();
    let (Some(first), Some(last)) = (frames.first(), frames.last()) else {
        return out;
    };
    out.steps = Some((first.step, last.step));
    // One frame (the common poll): its moves are already one per body.
    let single = frames.len() == 1;
    let mut moves: Vec<BodyMoveEvent> = Vec::new();
    let mut vehicles = BTreeMap::new();
    let mut soft = BTreeMap::new();
    let mut skins = BTreeMap::new();
    let mut characters = BTreeMap::new();
    let mut projectiles = BTreeMap::new();
    for mut f in frames {
        if single {
            // The map's order: by body.
            let mut m = std::mem::take(&mut f.body_events.moves);
            if !m.is_sorted_by_key(|e| e.body) {
                m.sort_by_key(|e| e.body);
            }
            out.moves = m;
        }
        if !single {
            moves = merge_moves(moves, std::mem::take(&mut f.body_events.moves));
        }
        out.left_world.extend(f.body_events.left_world);
        out.explicit_sleep.extend(f.explicit_sleep);
        out.destruction_events
            .extend(f.destruction_events.into_iter().map(|e| (f.step, e)));
        for v in f.vehicles {
            vehicles.insert(v.vehicle.0, v);
        }
        for s in f.soft {
            soft.insert(s.soft.0, s);
        }
        for s in f.skins {
            skins.insert(s.skin, s);
        }
        out.ray_results.extend(f.ray_results);
        out.contact_events.begin.extend(f.contact_events.begin);
        out.contact_events.end.extend(f.contact_events.end);
        out.contact_events.hits.extend(f.contact_events.hits);
        out.sensor_events.begin.extend(f.sensor_events.begin);
        out.sensor_events.end.extend(f.sensor_events.end);
        out.overlap_results.extend(f.overlap_results);
        for c in f.characters {
            characters.insert(c.character, c);
        }
        for p in f.projectiles {
            projectiles.insert(p.projectile, p);
        }
        out.character_events.extend(f.character_events);
        out.cast_results.extend(f.cast_results);
        out.projectile_events.extend(f.projectile_events);
        out.lost_events += f.lost_events;
        out.dropped |= f.dropped;
        out.terrain_bakes.extend(f.terrain_bakes);
        if let Some(t) = f.gpu_time {
            out.gpu_times.push((f.step, t));
        }
        // A delivered step's terrain is the world's as of that step.
        if f.counters.is_some() {
            out.counters = f.counters;
            out.terrain = f.terrain;
            out.terrain_surface = f.terrain_surface;
            out.terrain_debris = f.terrain_debris;
        }
    }
    if !single {
        out.moves = moves;
    }
    out.vehicles = vehicles.into_values().collect();
    out.soft = soft.into_values().collect();
    out.skins = skins.into_values().collect();
    out.characters = characters.into_values().collect();
    out.projectiles = projectiles.into_values().collect();
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn mv(body: u64, x: f32, prev: Option<f32>, slept: bool, woke: bool) -> BodyMoveEvent {
        let t = |x: f32| Transform::new([x, 0.0, 0.0], [0.0, 0.0, 0.0, 1.0]);
        BodyMoveEvent {
            body: BodyId::from_bits(body),
            transform: t(x),
            previous: prev.map(t),
            fell_asleep: slept,
            woke,
            user_data: 0,
        }
    }

    fn frame(step: u64, moves: Vec<BodyMoveEvent>) -> Frame {
        Frame {
            step,
            ran: true,
            body_events: BodyEvents { moves, ..BodyEvents::default() },
            ..Frame::default()
        }
    }

    #[test]
    fn gpu_time_sums_segments_and_spans_gaps() {
        let names = ["broadphase", "narrowphase", "tail"];
        // 1 ms, 2 ms and 0.5 ms passes with 1 ms gaps, at 1 ns ticks.
        let ticks = [
            1_000_000, 2_000_000, 3_000_000, 5_000_000, 6_000_000, 6_500_000,
        ];
        let t = StepGpuTime::from_ticks(&names, &ticks, 1.0).unwrap();
        assert_eq!(
            t.segments,
            vec![("broadphase", 1.0), ("narrowphase", 2.0), ("tail", 0.5)]
        );
        assert!((t.total_ms - 3.5).abs() < 1e-12);
        assert!((t.span_ms - 5.5).abs() < 1e-12);
        assert!(t.unmeasured.is_empty());
        // A reversed pair is not a time; nothing written is no time.
        assert!(StepGpuTime::from_ticks(&names, &[1, 2, 5, 3, 6, 7], 1.0).is_none());
        assert!(StepGpuTime::from_ticks(&names, &[0, 0, 0, 0, 0, 0], 1.0).is_none());
        assert!(StepGpuTime::from_ticks(&names, &ticks[..4], 1.0).is_none());
        // An unwritten pair is reported, not counted.
        let t = StepGpuTime::from_ticks(
            &names,
            &[1_000_000, 2_000_000, 3_000_000, 5_000_000, 0, 0],
            1.0,
        )
        .unwrap();
        assert_eq!(t.unmeasured, vec!["tail"]);
        assert!((t.total_ms - 3.0).abs() < 1e-12 && (t.span_ms - 4.0).abs() < 1e-12);
    }

    #[test]
    fn coalescing_keeps_latest_pose_earliest_previous_and_net_sleep() {
        let a = 1 << 32;
        let frames = vec![
            frame(4, vec![mv(a, 1.0, Some(0.0), false, false)]),
            frame(5, vec![mv(a, 2.0, Some(1.0), true, false)]),
            frame(6, vec![]),
            frame(7, vec![mv(a, 3.0, Some(2.0), false, true)]),
        ];
        let c = coalesce(frames);
        assert_eq!(c.steps, Some((4, 7)));
        assert_eq!(c.moves.len(), 1);
        let m = &c.moves[0];
        assert_eq!(m.transform.position[0], 3.0);
        assert_eq!(m.previous.unwrap().position[0], 0.0);
        assert!(
            !m.fell_asleep && !m.woke,
            "slept then woke nets to no change"
        );
    }

    /// The map keyed by body that `coalesce` folded moves with before the merge.
    fn coalesce_moves_by_map(frames: &[Vec<BodyMoveEvent>]) -> Vec<BodyMoveEvent> {
        let mut moves: BTreeMap<BodyId, BodyMoveEvent> = BTreeMap::new();
        for f in frames {
            for m in f.iter().copied() {
                moves
                    .entry(m.body)
                    .and_modify(|e| {
                        e.transform = m.transform;
                        if m.previous.is_none() {
                            e.previous = None;
                        }
                        if m.fell_asleep {
                            e.fell_asleep = !e.woke;
                            e.woke = false;
                        } else if m.woke {
                            e.woke = !e.fell_asleep;
                            e.fell_asleep = false;
                        }
                    })
                    .or_insert(m);
            }
        }
        moves.into_values().collect()
    }

    #[test]
    fn merged_moves_equal_the_map_fold_on_random_steps() {
        // A small deterministic generator (no dependency): several steps of unsorted and
        // sometimes repeated bodies, sleep/wake flags, first reports, empty steps.
        let mut state = 0x9e37_79b9_7f4a_7c15u64;
        let mut rnd = move |n: u64| {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            state % n
        };
        for case in 0..300 {
            let steps = 2 + rnd(4) as usize;
            let mut lists: Vec<Vec<BodyMoveEvent>> = Vec::new();
            for step in 0..steps {
                let n = if rnd(5) == 0 { 0 } else { rnd(40) as usize };
                let mut v = Vec::new();
                for k in 0..n {
                    let body = (rnd(30) << 32) | rnd(2);
                    let prev = (rnd(4) != 0).then_some((step * 100 + k) as f32);
                    v.push(mv(
                        body,
                        (step * 100 + k) as f32,
                        prev,
                        rnd(6) == 0,
                        rnd(6) == 0,
                    ));
                }
                if rnd(2) == 0 {
                    v.sort_by_key(|m| m.body);
                }
                lists.push(v);
            }
            let expect = coalesce_moves_by_map(&lists);
            let frames: Vec<Frame> = lists
                .iter()
                .enumerate()
                .map(|(i, v)| frame(i as u64, v.clone()))
                .collect();
            let got = coalesce(frames).moves;
            assert_eq!(got, expect, "case {case}");
        }
    }

    /// Cost of folding two steps of 110k moves (the ring page when two steps land in one poll):
    /// `cargo test --release -p engine-world --lib coalesce_two_ring_steps -- --ignored --nocapture`.
    #[test]
    #[ignore = "a timing, not a check"]
    fn coalesce_two_ring_steps() {
        let n = 110_000u64;
        let steps = |x: f32| -> Vec<BodyMoveEvent> {
            (0..n)
                .map(|b| mv(b << 32, x + b as f32, Some(x), false, false))
                .collect()
        };
        let lists = [steps(0.0), steps(1.0)];
        let time = |f: &dyn Fn() -> usize| {
            let mut best = f64::MAX;
            for _ in 0..20 {
                let t = std::time::Instant::now();
                let len = f();
                best = best.min(t.elapsed().as_secs_f64() * 1e3);
                assert_eq!(len, n as usize);
            }
            best
        };
        let map = time(&|| coalesce_moves_by_map(&lists).len());
        let merged = time(&|| {
            let frames = lists
                .iter()
                .cloned()
                .enumerate()
                .map(|(i, v)| frame(i as u64, v))
                .collect();
            coalesce(frames).moves.len()
        });
        println!(
            "two steps of {n} moves: BTreeMap fold {map:.2} ms, merge {merged:.2} ms \
             (best of 20; the merge includes cloning the lists)"
        );
    }
}
