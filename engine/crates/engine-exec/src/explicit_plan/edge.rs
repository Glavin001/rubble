//! Edge vehicle contact's tables in the upload (`ExplicitBeams::edge_contact`,
//! explicit_beams_vv_edges.slang; [`super::W_EDGE`]).

use super::schedule::Switches;
use super::*;

/// The owners' state by vehicle and the schedules built on it: lossless switches that edge
/// vehicle contact does not run on yet (its hits run in the small groups' own levels,
/// explicit_beams_vv_edges.slang), so an upload with it leaves them off.
pub const PERF_FLEET_FAMILY: u32 = PERF_FLEET_STATE
    | PERF_FLEET_FRONT
    | PERF_FLEET_ANY
    | PERF_FLEET_POST
    | PERF_FLEET_LEVELS
    | PERF_FLEET_HITLAT
    | PERF_LEVELS_ONCE
    | PERF_FLEET_FUSE
    | PERF_FLEET_KEEP
    | PERF_HIT_SLOT_MAP
    | PERF_FLEET_WALK_BOX;

/// Host only, never in [`W_PERF_FLAGS`] (bit 28 of the split group path's copies is the
/// level slots', [`super::FLEET_LEVEL_SLOTS_SHIFT`]): [`PERF_LEVELS_ONCE`] on an upload with
/// contact offsets too (`ExplicitBeams::contact_offset`, the generated cars' paint
/// surface), the levels-once module compiled with the offsets' code (the same leaf
/// functions as `fleetLevelsLat`'s). Without it an upload with offsets runs every
/// schedule but levels-once (edge::contact_flags). On by default (§8.65's evidence);
/// off for bisecting: `RUBBLE_PERF_FLAGS` without it (the defaults less 268435456), the
/// lab page's `levelsOnceOffsets=0`. vehicle-perf-first-principles.md §8.65.
pub const PERF_LEVELS_ONCE_OFFSETS: u32 = 268435456;

/// The upload has edge contact; each vehicle with it has two-body and dissipative contact.
pub(super) fn any_edge(vehicles: &[ExplicitBeams]) -> bool {
    // Edge vehicle contact (`ExplicitBeams::edge_contact`): the kernels run its hits as
    // two-body dissipative hits only (they read the turn's snapshot, never another hit's
    // force: explicit_beams_vv_edges.slang), so a vehicle with it needs both.
    assert!(
        vehicles.iter().all(|v| !v.edge_contact || (v.two_body_contact && v.dissipative_contact)),
        "explicit beams: edge vehicle contact needs two-body and dissipative contact on the same vehicle"
    );
    vehicles.iter().any(|v| v.edge_contact)
}

/// Edge vehicle contact's tables ([`W_EDGE`], explicit_beams_vv_edges.slang; none
/// without it): per vehicle two gStatic records, (first edge record, edges, first
/// scratch float4 in gBeams, first hit word in gNext) and (its EDGE_ACC words in gAcc:
/// hits, listed edges, listed points, its edges' box as six keys; its hit room; its
/// first triangle; its listed edges in gNext, then its listed points); per edge
/// (global i, global j, first triangle entry in gLists, triangles); per triangle
/// entry the vehicle's own triangle index, bit 31 on the outer skin. Scratch per edge
/// EDGE_SCRATCH float4 (and two a vehicle, unused); per vehicle a hit list of two
/// words a hit, room for its edges and contact points.
pub(super) fn edge_tables(
    vehicles: &[ExplicitBeams],
    statics: &mut Vec<[u32; 4]>,
    lists: &mut Vec<u32>,
    beams: &mut Vec<[f32; 4]>,
    next_init: &mut Vec<u32>,
    acc_init: &mut Vec<i32>,
) -> u32 {
    let nv = vehicles.len();
    let topo: Vec<Vec<engine_softbody::explicit_contact::EdgeTopology>> =
        vehicles.iter().map(engine_softbody::explicit_contact::skin_edge_topology).collect();
    // (A measurement switch first, `RUBBLE_EDGE_ABLATE` bits, time only: 1 the pair tests,
    // 2 the grids, 4 the edges' step data skipped; then the vehicles' records.)
    let ablate = std::env::var("RUBBLE_EDGE_ABLATE").ok().and_then(|v| v.parse().ok()).unwrap_or(0u32);
    // (`RUBBLE_EDGE_SKIN`, m: the candidate list's margin, a measurement; 0: the kernel's.)
    let skin = std::env::var("RUBBLE_EDGE_SKIN").ok().and_then(|v| v.parse::<f32>().ok()).unwrap_or(0.0);
    statics.push([ablate, skin.to_bits(), 0, 0]);
    let base = statics.len() as u32;
    let recs_at = base + 2 * nv as u32;
    let mut edge_recs: Vec<[u32; 4]> = Vec::new();
    let (mut node_at, mut tri_at) = (0u32, 0u32);
    let mut scratch_at = beams.len() as u32;
    for (v, edges) in vehicles.iter().zip(&topo) {
        let room = (edges.len() + v.contact_points.len()) as u32;
        let hits_at = next_init.len() as u32;
        let list_at = hits_at + 2 * room;
        // (The listed edges and points, then the grid's entries: EDGE_CELLS_MAX an edge, 8 a
        // point; then the long edges' list, the owner work list and its scan's block sums, the
        // frame-coherent candidates.)
        next_init.extend(std::iter::repeat_n(
            0,
            2 * room as usize
                + (3 + EDGE_CELLS_MAX) * edges.len()
                + edges.len() / 32
                + 1
                + 9 * v.contact_points.len()
                + 2 * EDGE_CAND * (edges.len() + v.contact_points.len()),
        ));
        let counter = acc_init.len() as u32;
        acc_init.extend(std::iter::repeat_n(0, EDGE_ACC));
        statics.push([recs_at + edge_recs.len() as u32, edges.len() as u32, scratch_at, hits_at]);
        statics.push([counter, room, tri_at, list_at]);
        for e in edges {
            edge_recs.push([node_at + e.i, node_at + e.j, lists.len() as u32, e.tris.len() as u32]);
            lists.extend(e.tris.iter().map(|&(t, outer)| t | (outer as u32) << 31));
        }
        // (Then two spare float4 and the nodes at the candidates' last build.)
        scratch_at += (EDGE_SCRATCH * edges.len() + 2 + v.nodes.len()) as u32;
        node_at += v.nodes.len() as u32;
        tri_at += v.triangles.len() as u32;
    }
    statics.extend(edge_recs);
    beams.extend(std::iter::repeat_n([0.0f32; 4], scratch_at as usize - beams.len()));
    base
}

/// Contact offsets' tables ([`super::W_OFFSET`], explicit_beams_members.slang contactOffsets):
/// at base - 1 the vectors' first float4 in gBeams; per global node (its outer triangles'
/// first entry in gLists, their count, its offset's bits, 0), the triangles (live outer,
/// not anti-clip-only) in their order; then per vehicle (its largest offset's bits, 0, 0, 0).
pub(super) fn offset_tables(
    vehicles: &[ExplicitBeams],
    statics: &mut Vec<[u32; 4]>,
    lists: &mut Vec<u32>,
    beams: &mut Vec<[f32; 4]>,
) -> u32 {
    let total: usize = vehicles.iter().map(|v| v.nodes.len()).sum();
    statics.push([beams.len() as u32, 0, 0, 0]);
    beams.extend(std::iter::repeat_n([0.0f32; 4], total));
    let base = statics.len() as u32;
    let mut tri_at = 0u32;
    for v in vehicles {
        let mut adj: Vec<Vec<u32>> = vec![Vec::new(); v.nodes.len()];
        for (t, tri) in v.triangles.iter().enumerate() {
            if v.tri_anti_only(t) || !v.tri_outer.get(t).copied().unwrap_or(true) {
                continue;
            }
            for &i in &tri.nodes {
                adj[i as usize].push(tri_at + t as u32);
            }
        }
        for (i, a) in adj.iter().enumerate() {
            let o = v.contact_offset.get(i).copied().unwrap_or(0.0);
            statics.push([lists.len() as u32, a.len() as u32, o.to_bits(), 0]);
            lists.extend(a);
        }
        tri_at += v.triangles.len() as u32;
    }
    for v in vehicles {
        let m = v.contact_offset.iter().copied().fold(0.0f32, f32::max);
        statics.push([m.to_bits(), 0, 0, 0]);
    }
    base
}

/// Edge vehicle contact runs only as the split group path's pass: a frame with contact
/// off that path would drop its edge hits.
pub(super) fn edge_frame_check(planner: &FramePlanner, sw: &Switches, group: bool, steps: u32) {
    assert!(!planner.continuous.on || !planner.contact_active() || group || steps == 0, "continuous contact requires the split group path");
    // (A browser host whose split path's modules still compile runs the groups' workgroup,
    // without edge hits, until they are.)
    let waiting = ["member", "tests", "group", "groupbegin", "grouplevels", "grouplv"]
        .iter()
        .any(|w| !(sw.ready)(&split_module_name(w, sw.aero, sw.lanes)));
    assert!(
        planner.words[W_EDGE] == 0 || group || waiting || !planner.contact_active() || steps == 0,
        "explicit beams: edge vehicle contact needs the split group path (group_split on, not debug)"
    );
}

pub(super) fn edge_module_ready(sw: &Switches) -> bool {
    (sw.ready)(&split_module_name("edges", sw.aero, sw.lanes))
}

/// Whether the split group path runs edge vehicle contact's pass: the frame's parameters
/// have edge contact ([`super::schedule::frame`] clears it until the module is compiled).
pub fn edge_pass_on(planner: &FramePlanner) -> bool {
    planner.words[W_EDGE] != 0
}

/// The perf flags an upload with edge contact or contact offsets runs: all but the
/// levels-once module, which has no edge pairs' residual clamp (EB_EDGE_CLAMP: the
/// groups' and the fleet levels' modules); with contact offsets it runs only with
/// [`PERF_LEVELS_ONCE_OFFSETS`] (off by default). That host-only bit never reaches the
/// words.
pub(super) fn contact_flags(flags: u32, edge: bool, offset: bool) -> u32 {
    let once_ok = !edge && (!offset || flags & PERF_LEVELS_ONCE_OFFSETS != 0);
    let flags = flags & !PERF_LEVELS_ONCE_OFFSETS;
    if once_ok {
        flags
    } else {
        flags & !PERF_LEVELS_ONCE
    }
}

/// The wide passes' vehicle table: the records with each vehicle's own range (`collision_range`,
/// as self contact reads it; the records hold the car-to-car band, `ExplicitBeams::vv_band`).
pub(super) fn own_ranges(vehicles: &[ExplicitBeams], mut recs: Vec<[u32; 4]>) -> Vec<[u32; 4]> {
    for (k, v) in vehicles.iter().enumerate() {
        recs[4 * k + 3][2] = v.collision_range.to_bits();
    }
    recs
}

/// Params word: edge vehicle contact's tables in gStatic (0: none; [`ExplicitUpload`]'s
/// `edge_base`, explicit_beams_vv_edges.slang).
pub const W_EDGE: usize = 106;
/// Params word: contact offsets' tables in gStatic (0: none; `ExplicitBeams::contact_offset`,
/// explicit_beams_members.slang contactOffsets).
pub const W_OFFSET: usize = 107;
/// Params word: self contact's bands in gStatic where a vehicle's car-to-car band differs from
/// its collision range (the vehicle record holds the car-to-car band, `ExplicitBeams::vv_band`;
/// [`self_range_table`]; 0: none; selfRangeOf).
pub const W_SELF_RANGE: usize = 108;

/// Self contact's bands ([`W_SELF_RANGE`]) when some vehicle's car-to-car band differs
/// from its collision range: per vehicle (its collision range's bits, 0, 0, 0); 0 otherwise.
pub(super) fn self_range_table(vehicles: &[ExplicitBeams], statics: &mut Vec<[u32; 4]>) -> u32 {
    if vehicles.iter().all(|v| v.vv_band().to_bits() == v.collision_range.to_bits()) {
        return 0;
    }
    let base = statics.len() as u32;
    statics.extend(vehicles.iter().map(|v| [v.collision_range.to_bits(), 0, 0, 0]));
    base
}

/// The contact offsets' tables (with `offsets`: [`offset_tables`]) and the self ranges'
/// ([`self_range_table`]): their bases.
pub(super) fn offset_and_self_tables(
    vehicles: &[ExplicitBeams],
    offsets: bool,
    statics: &mut Vec<[u32; 4]>,
    lists: &mut Vec<u32>,
    beams: &mut Vec<[f32; 4]>,
) -> (u32, u32) {
    (if offsets { offset_tables(vehicles, statics, lists, beams) } else { 0 }, self_range_table(vehicles, statics))
}
