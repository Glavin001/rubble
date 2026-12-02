// The GPU-resident coupling's contact ingest (docs/stress-fracture-gpu-resident.md,
// stages 2-3, phase 2): an engine's solved contact rows, read where the engine left them
// on the GPU, as the stress solver's contact manifolds per (chunk, other body), with no
// host round trip.
//
//   ingest_rows     one thread per contact row of an engine substep: the impulse on each
//                   side's chunk over the substep, the contact point (the anchors' mean
//                   at the substep's end), the closing speed of the material points at
//                   the frame's start, the other body's mass, modulus and radius, as
//                   stress-rubble `contacts_of_step` and world_coupling.rs
//                   `engine_contacts_to_impulses` compute them; records at fixed slots
//                   (substep, row, side), so their order is the host's;
//   ingest_wheels   one thread per raycast vehicle wheel (W5, a host's option, off unless
//                   asked for): a wheel on a chunk loads it as a contact does, with the
//                   ground's force on its chassis (the tyre's normal, longitudinal and
//                   lateral rows) reversed, at its hit point, over the step; its records
//                   fill a substep slot of their own (a row a wheel, side 0), so the merge
//                   takes them as one more substep;
//   ingest_count, ingest_scan*, ingest_scatter   the frame's records grouped by chunk
//                   (a counting sort; atomics only on integer counts);
//   ingest_merge    one thread per chunk: its records in slot order, merged per other
//                   body in order of first appearance (coupled.rs `manifolds`): summed
//                   impulse, impulse-weighted point and closing speed.
//   ingest_merge_tile   the same merge on the same grid, a group per 64 chunks with each
//                   chunk merged by the whole group (a host's option in place of
//                   ingest_merge, off unless asked for: on Metal one float of the load
//                   path's state differs from ingest_merge's in its last digits).
//
// Frames: the engine is Y-up, the stress solver Z-up: (x, y, z) -> (x, -z, y).

struct IngestParams
{
    uint row_offset;    // the substep's first row in `contacts`
    uint max_rows;      // rows per substep slot (the engine's contact capacity)
    uint substep;       // this substep's slot
    uint chunk_count;   // GPU chunks
    uint record_count;  // records in the frame (substeps x 2 x max_rows)
    uint max_bodies;    // the engine's body capacity (its previous rows follow)
    float h;            // the substep's duration (s)
    uint gate;          // the quiet gate's first slot in `gate` (`ingest_gate`)
};

// An engine body (engine-schema `BodyState`, 112 B).
struct EngineBody
{
    float4 pos_inv_mass;
    float4 rot;               // x, y, z, w
    float4 inv_inertia_flags;
    float4 vel_sleep;
    float4 ang_vel_gen;
    float4 initial_pos;
    float4 initial_rot;
};

// An engine collider (engine-schema `Collider`, 64 B): ids.x its body.
struct EngineCollider
{
    uint4 ids;
    float4 local_pos;
    float4 local_rot;
    float4 params;
};

// Persistent contact storage (`ContactStorage::Persistent`):
// 32 B ContactMeta in `contacts` (binding 15) + 64 B SolverPoint in `solver_points` (binding 16).
struct PersistentContactMeta
{
    uint4 ids;        // colliderA, colliderB, featureId, generation
    float4 normal_f;  // normal.xyz, friction
};

struct PersistentSolverPoint
{
    float4 anchor_a_c0n;
    float4 anchor_b_c0t1;
    float4 lambda_c0t2;
    float4 penalty_tag; // penalty.xyz, pairAndStick (asfloat)
};

// Per contact row, 128 B canonical (`ContactStorage::Canonical`).
struct EngineContactRow
{
    uint4 ids;               // collider a, collider b, feature, alive
    float4 normal_pen;
    float4 anchor_a;
    float4 anchor_b;
    float4 t1_lambda_n;
    float4 t2_lambda_t1;
    float4 kn_kt_lt2_c0t1;   // z: lambda_t2
    float4 tail;
};

// What the coupling knows of a collider: `a` = (GPU chunk or NONE, body code, kind,
// chunk side taken), `b` = (body mass (inf: anchored or static), Young's modulus,
// radius, -) as the other side of a contact sees it.
struct ColliderInfo
{
    uint4 a;
    float4 b;
};

static const uint NONE = 0xffffffffu;
static const uint KIND_SKIP = 0;   // retired, or not the coupling's
static const uint KIND_STATIC = 1; // ground or static geometry (no body code)
static const uint KIND_BODY = 2;

// A chunk-side record (64 B): `ids` = (GPU chunk, other body code, slot, valid);
// `point` (w: |impulse|), `impulse` (w: closing speed), `other` (mass, modulus, radius).
struct Record
{
    uint4 ids;
    float4 point;
    float4 impulse;
    float4 other;
    // The contact's identity, for an order that does not depend on where the engine's
    // atomic appends put its row: substep, this side's collider, the other side's, and
    // the engine's feature id * 2 + side.
    uint4 key;
};



[[vk::binding(0, 0)]] ConstantBuffer<IngestParams> params;
[[vk::binding(1, 0)]] StructuredBuffer<EngineContactRow> contacts;
[[vk::binding(2, 0)]] StructuredBuffer<EngineCollider> colliders;
[[vk::binding(3, 0)]] StructuredBuffer<EngineBody> bodies;       // at the substep's end
[[vk::binding(4, 0)]] RWStructuredBuffer<EngineBody> start_bodies; // at the frame's start
[[vk::binding(5, 0)]] StructuredBuffer<uint> counters;           // engine-schema `StepCounters`
[[vk::binding(6, 0)]] StructuredBuffer<ColliderInfo> collider_info;
[[vk::binding(7, 0)]] RWStructuredBuffer<Record> records;
// Per chunk: [0, n + 1) segment starts, then the sorted record slots; [n + 1, 2n + 1)
// each chunk's manifold count.
[[vk::binding(8, 0)]] RWStructuredBuffer<uint> sort;
// Per record slot (in sorted position): the manifold, as a record (point, impulse with
// closing speed, other).
[[vk::binding(9, 0)]] RWStructuredBuffer<Record> manifolds;
// Per chunk: [0, n) record counts, [n, 2n) fill cursors. Then one word: whether the frame
// has a chunk's record (`ingest_any` sets it, `ingest_gate` takes it).
[[vk::binding(10, 0)]] RWStructuredBuffer<Atomic<uint>> counts;
// Per substep: [0..512) contact row counts; [512..515) indirect args for ingest_rows;
// [515] live_records count; [516..519) indirect args for live records;
// [520..523) indirect args for ingest_copy_awake.
[[vk::binding(11, 0)]] RWStructuredBuffer<uint> row_counts;
// Per block of 1024 chunks: its count total, then its first segment start (`ingest_scan`).
[[vk::binding(12, 0)]] RWStructuredBuffer<uint> scan_blocks;
// The fracture's indirect sizes (fracture.slang `args`, 3 words a slot): the quiet gate's
// slots from `params.gate` (`ingest_gate`).
[[vk::binding(13, 0)]] RWStructuredBuffer<uint> gate;
// Engine's awake body indices from the previous step (`gAwakeList`, length `counters[0]`).
[[vk::binding(14, 0)]] StructuredBuffer<uint> awake_list;
// Persistent contact storage (`ContactStorage::Persistent`): 32 B meta + 64 B solver points.
[[vk::binding(15, 0)]] StructuredBuffer<PersistentContactMeta> contact_meta;
[[vk::binding(16, 0)]] StructuredBuffer<PersistentSolverPoint> solver_points;
// The engine's vehicle pool (engine-schema `vehicle.rs`, `gVehicleData`): `ingest_wheels`.
[[vk::binding(17, 0)]] StructuredBuffer<uint4> vehicle_pool;

// The vehicle pool's layout (engine-schema `vehicle.rs`; float4 slots).
static const uint VH_COUNTS = 0;  // uint4(maxVehicles, maxWheels, vehicleCount, wheelCount)
static const uint VH_BASES = 1;   // uint4(vehicleBase, wheelBase, -, -)
static const uint VEH_STRIDE = 44;
static const uint V_CFG = 0;      // uint4(chassisBody, ...)
static const uint V_MASS = 15;    // chassis mass, ...
static const uint WHEEL_STRIDE = 48;
static const uint W_CFG = 0;      // uint4(vehicle, ...)
static const uint W_HP = 1;       // hardpoint.xyz, radius
static const uint W_C0 = 12;      // uint4(groundBody, hitCollider, dynFlags, -)
static const uint W_C2 = 14;      // contact normal.xyz
static const uint W_C3 = 15;      // longitudinal direction.xyz
static const uint W_C4 = 16;      // lateral direction.xyz
static const uint W_F = 23;       // Fn, fL, fT (the last iteration's)
static const uint W_HIT = 25;     // hit point (world).xyz
static const uint WD_CONTACT = 1;
static const uint WD_DETACHED = 8;
static const uint WD_DISABLED = 16;

// Whether record `slot` belongs to a row of its substep (rows past the substep's count are
// neither written nor read).
bool record_live(uint slot)
{
    uint per = 2 * params.max_rows;
    return (slot % per) / 2 < row_counts[slot / per];
}

// Whether record a comes before record b in a chunk's merge order: by key, then by slot.
bool record_before(uint a, uint b)
{
    uint4 ka = records[a].key;
    uint4 kb = records[b].key;
    for (uint q = 0; q < 4; q++)
    {
        if (ka[q] != kb[q])
            return ka[q] < kb[q];
    }
    return a < b;
}

float3 rotate_q(float4 q, float3 v)
{
    float3 u = q.xyz;
    float3 t = 2.0 * cross(u, v);
    return v + q.w * t + cross(u, t);
}

float3 to_zup(float3 v)
{
    return float3(v.x, -v.z, v.y);
}

// Velocity at the frame's start of a body's material point `p` (engine frame).
float3 point_velocity(ColliderInfo info, uint body, float3 p)
{
    if (info.a.z != KIND_BODY)
        return float3(0.0);
    EngineBody s = start_bodies[body];
    return s.vel_sleep.xyz + cross(s.ang_vel_gen.xyz, p - s.pos_inv_mass.xyz);
}

[shader("compute")]
[numthreads(1, 1, 1)]
void ingest_prep_rows(uint3 id: SV_DispatchThreadID)
{
    uint live = min(counters[2], params.max_rows);
    row_counts[params.substep] = counters[2];
    row_counts[512] = (live + 63) / 64;
    row_counts[513] = 1;
    row_counts[514] = 1;
}

[shader("compute")]
[numthreads(1, 1, 1)]
void ingest_prep_merge(uint3 id: SV_DispatchThreadID)
{
    uint live_records = 0;
    uint stride = 2 * params.max_rows;
    uint nsub = stride > 0 ? (params.record_count + stride - 1) / stride : 0;
    for (uint s = 0; s < nsub; s++)
    {
        uint c = min(row_counts[s], params.max_rows);
        if (c > 0)
        {
            uint end_rec = s * stride + 2 * c;
            if (end_rec > live_records)
                live_records = end_rec;
        }
    }
    live_records = min(live_records, params.record_count);
    row_counts[515] = live_records;
    row_counts[516] = (live_records + 63) / 64;
    row_counts[517] = 1;
    row_counts[518] = 1;
}

[shader("compute")]
[numthreads(1, 1, 1)]
void ingest_prep_awake(uint3 id: SV_DispatchThreadID)
{
    uint awake = min(counters[0], params.max_bodies);
    row_counts[520] = (awake + 63) / 64;
    row_counts[521] = 1;
    row_counts[522] = 1;
}

[shader("compute")]
[numthreads(64, 1, 1)]
void ingest_copy_awake(uint3 id: SV_DispatchThreadID)
{
    uint awake = min(counters[0], params.max_bodies);
    if (id.x >= awake)
        return;
    uint b = awake_list[id.x];
    if (b < params.max_bodies)
        start_bodies[b] = bodies[b];
}

[shader("compute")]
[numthreads(64, 1, 1)]
void ingest_rows(uint3 id: SV_DispatchThreadID)
{
    uint i = id.x;
    if (i >= params.max_rows)
        return;
    uint base = 2 * (params.substep * params.max_rows + i);
    if (i == 0)
        row_counts[params.substep] = counters[2];
    if (i >= counters[2])
        return;
    Record none;
    none.ids = uint4(NONE, NONE, base, 0);
    none.point = float4(0.0);
    none.impulse = float4(0.0);
    none.other = float4(0.0);
    none.key = uint4(0);
    records[base] = none;
    none.ids.z = base + 1;
    records[base + 1] = none;
    EngineContactRow c = contacts[params.row_offset + i];
    if (c.ids.w == 0)
        return;
    float3 n = c.normal_pen.xyz;
    float3 f = n * c.t1_lambda_n.w + c.t1_lambda_n.xyz * c.t2_lambda_t1.w + c.t2_lambda_t1.xyz * c.kn_kt_lt2_c0t1.z;
    // Impulse on B's body over the substep (A's: the opposite).
    float3 jb = -f * params.h;
    if (all(jb == float3(0.0)) || any(isnan(jb)) || any(isinf(jb)))
        return;
    EngineCollider ca = colliders[c.ids.x];
    EngineCollider cb = colliders[c.ids.y];
    EngineBody ba = bodies[ca.ids.x];
    EngineBody bb = bodies[cb.ids.x];
    float3 pa = ba.pos_inv_mass.xyz + rotate_q(ba.rot, c.anchor_a.xyz);
    float3 pb = bb.pos_inv_mass.xyz + rotate_q(bb.rot, c.anchor_b.xyz);
    float3 point = (pa + pb) * 0.5;
    ColliderInfo ia = collider_info[c.ids.x];
    ColliderInfo ib = collider_info[c.ids.y];
    for (uint side = 0; side < 2; side++)
    {
        ColliderInfo mine = side == 0 ? ia : ib;
        ColliderInfo other = side == 0 ? ib : ia;
        uint mine_body = side == 0 ? ca.ids.x : cb.ids.x;
        uint other_body = side == 0 ? cb.ids.x : ca.ids.x;
        if (mine.a.x == NONE || mine.a.w == 0 || other.a.z == KIND_SKIP)
            continue;
        float3 j = side == 0 ? -jb : jb;
        float3 push = side == 0 ? -n : n;
        float closing = max(dot(point_velocity(other, other_body, point) - point_velocity(mine, mine_body, point), push), 0.0);
        Record r;
        r.ids = uint4(mine.a.x, other.a.z == KIND_BODY ? other.a.y : NONE, base + side, 1);
        float3 jz = to_zup(j);
        r.point = float4(to_zup(point), length(jz));
        r.impulse = float4(jz, closing);
        r.other = other.b;
        r.key = uint4(params.substep, side == 0 ? c.ids.x : c.ids.y, side == 0 ? c.ids.y : c.ids.x, 2 * c.ids.z + side);
        records[base + side] = r;
    }
}

static const uint PERSIST_OWNER_MASK = 0x1FFFFFFFu;

// Same contact ingest as `ingest_rows`, reading `ContactStorage::Persistent`
// (`contact_meta` 32 B + `solver_points` 64 B) instead of 128 B canonical rows.
[shader("compute")]
[numthreads(64, 1, 1)]
void ingest_rows_persistent(uint3 id: SV_DispatchThreadID)
{
    uint i = id.x;
    if (i >= params.max_rows)
        return;
    uint base = 2 * (params.substep * params.max_rows + i);
    if (i == 0)
        row_counts[params.substep] = counters[2];
    if (i >= counters[2])
        return;
    Record none;
    none.ids = uint4(NONE, NONE, base, 0);
    none.point = float4(0.0);
    none.impulse = float4(0.0);
    none.other = float4(0.0);
    none.key = uint4(0);
    records[base] = none;
    none.ids.z = base + 1;
    records[base + 1] = none;
    uint row = params.row_offset + i;
    PersistentSolverPoint pt = solver_points[row];
    uint tag = asuint(pt.penalty_tag.w);
    if ((tag & PERSIST_OWNER_MASK) == 0u)
        return;
    PersistentContactMeta meta = contact_meta[row];
    float3 n = meta.normal_f.xyz;
    float3 ref_a = abs(n.x) < 0.9 ? float3(1.0, 0.0, 0.0) : float3(0.0, 1.0, 0.0);
    float3 t1 = normalize(cross(n, ref_a));
    float3 t2 = cross(n, t1);
    float3 f = n * pt.lambda_c0t2.x + t1 * pt.lambda_c0t2.y + t2 * pt.lambda_c0t2.z;
    float3 jb = -f * params.h;
    if (all(jb == float3(0.0)) || any(isnan(jb)) || any(isinf(jb)))
        return;
    EngineCollider ca = colliders[meta.ids.x];
    EngineCollider cb = colliders[meta.ids.y];
    EngineBody ba = bodies[ca.ids.x];
    EngineBody bb = bodies[cb.ids.x];
    float3 pa = ba.pos_inv_mass.xyz + rotate_q(ba.rot, pt.anchor_a_c0n.xyz);
    float3 pb = bb.pos_inv_mass.xyz + rotate_q(bb.rot, pt.anchor_b_c0t1.xyz);
    float3 point = (pa + pb) * 0.5;
    ColliderInfo ia = collider_info[meta.ids.x];
    ColliderInfo ib = collider_info[meta.ids.y];
    for (uint side = 0; side < 2; side++)
    {
        ColliderInfo mine = side == 0 ? ia : ib;
        ColliderInfo other = side == 0 ? ib : ia;
        uint mine_body = side == 0 ? ca.ids.x : cb.ids.x;
        uint other_body = side == 0 ? cb.ids.x : ca.ids.x;
        if (mine.a.x == NONE || mine.a.w == 0 || other.a.z == KIND_SKIP)
            continue;
        float3 j = side == 0 ? -jb : jb;
        float3 push = side == 0 ? -n : n;
        float closing = max(dot(point_velocity(other, other_body, point) - point_velocity(mine, mine_body, point), push), 0.0);
        Record r;
        r.ids = uint4(mine.a.x, other.a.z == KIND_BODY ? other.a.y : NONE, base + side, 1);
        float3 jz = to_zup(j);
        r.point = float4(to_zup(point), length(jz));
        r.impulse = float4(jz, closing);
        r.other = other.b;
        r.key = uint4(params.substep, side == 0 ? meta.ids.x : meta.ids.y, side == 0 ? meta.ids.y : meta.ids.x, 2 * meta.ids.z + side);
        records[base + side] = r;
    }
}

// A raycast wheel resting or rolling on a chunk loads it as a contact would (W5): the
// tyre's rows are solved against the chunk's body (two-body rows), but the engine's
// contact rows never see them. The force is the ground's on the chassis
// (vehicle_step.slang `vehicleFinalize`: n Fn - t fL - s fT) reversed, at the wheel's hit
// point, as an impulse over the step. Its closing speed is zero: the tyre and suspension
// already filter the approach, and what they pass on is this force, so it is a sustained
// load, never a Hertz pulse. The other side is the chassis (World's body codes are engine
// bodies), its mass the chassis's and its radius the wheel's. The records go to substep
// slot `params.substep`, wheel i at row i (side 0); the slot's row count is the engine's
// wheels, so `record_live` and the merge take them as that substep's rows.
[shader("compute")]
[numthreads(64, 1, 1)]
void ingest_wheels(uint3 id: SV_DispatchThreadID)
{
    uint i = id.x;
    uint wheels = min(vehicle_pool[VH_COUNTS].w, params.max_rows);
    if (i == 0)
        row_counts[params.substep] = wheels;
    if (i >= wheels)
        return;
    uint base = 2 * (params.substep * params.max_rows + i);
    Record none;
    none.ids = uint4(NONE, NONE, base, 0);
    none.point = float4(0.0);
    none.impulse = float4(0.0);
    none.other = float4(0.0);
    none.key = uint4(0);
    records[base] = none;
    none.ids.z = base + 1;
    records[base + 1] = none;
    uint wr = vehicle_pool[VH_BASES].y + i * WHEEL_STRIDE;
    uint4 dyn = vehicle_pool[wr + W_C0];
    if ((dyn.z & WD_CONTACT) == 0 || (dyn.z & (WD_DETACHED | WD_DISABLED)) != 0)
        return;
    ColliderInfo mine = collider_info[dyn.y];
    if (mine.a.x == NONE || mine.a.w == 0)
        return;
    float4 f = asfloat(vehicle_pool[wr + W_F]);
    float3 n = asfloat(vehicle_pool[wr + W_C2].xyz);
    float3 t = asfloat(vehicle_pool[wr + W_C3].xyz);
    float3 s = asfloat(vehicle_pool[wr + W_C4].xyz);
    float3 j = -(n * f.x - t * f.y - s * f.z) * params.h;
    if (all(j == float3(0.0)) || any(isnan(j)) || any(isinf(j)))
        return;
    uint vr = vehicle_pool[VH_BASES].x + vehicle_pool[wr + W_CFG].x * VEH_STRIDE;
    uint chassis = vehicle_pool[vr + V_CFG].x;
    Record r;
    r.ids = uint4(mine.a.x, chassis, base, 1);
    float3 jz = to_zup(j);
    r.point = float4(to_zup(asfloat(vehicle_pool[wr + W_HIT].xyz)), length(jz));
    r.impulse = float4(jz, 0.0);
    // (The modulus only sizes an impact's pulse, which a wheel never makes.)
    r.other = float4(asfloat(vehicle_pool[vr + V_MASS].x), mine.b.y, asfloat(vehicle_pool[wr + W_HP].w), 0.0);
    // After every contact record of the frame (their substeps are smaller), by wheel.
    r.key = uint4(NONE, dyn.y, chassis, i);
    records[base] = r;
}

[shader("compute")]
[numthreads(64, 1, 1)]
void ingest_clear(uint3 id: SV_DispatchThreadID)
{
    if (id.x < 2 * params.chunk_count)
        counts[id.x].store(0u);
}

[shader("compute")]
[numthreads(64, 1, 1)]
void ingest_count(uint3 id: SV_DispatchThreadID)
{
    if (id.x >= params.record_count || !record_live(id.x))
        return;
    Record r = records[id.x];
    if (r.ids.w != 0)
        counts[r.ids.x].add(1u);
}

// Segment starts: an exclusive scan of the counts in three passes, so its cost spreads
// over the GPU instead of one group walking every chunk (city_scale: 732k chunks, 3.8 ms
// a frame in one group). Integer sums, so the starts are the same in any grouping.
//   ingest_scan          one group per 1024 chunks: the exclusive scan within the block,
//                        and the block's total (`scan_blocks`);
//   ingest_scan_blocks   one group: the exclusive scan of the block totals, and the
//                        frame's total (`sort[n]`);
//   ingest_scan_add      one thread per chunk: its block's start added.
groupshared uint g_scan[1024];

// The inclusive scan of `g_scan` by the group (each thread's value already stored).
void group_scan(uint tid)
{
    GroupMemoryBarrierWithGroupSync();
    for (uint step = 1; step < 1024; step <<= 1)
    {
        uint add = tid >= step ? g_scan[tid - step] : 0;
        GroupMemoryBarrierWithGroupSync();
        g_scan[tid] += add;
        GroupMemoryBarrierWithGroupSync();
    }
}

[shader("compute")]
[numthreads(1024, 1, 1)]
void ingest_scan(uint3 thread: SV_GroupThreadID, uint3 group: SV_GroupID)
{
    uint tid = thread.x;
    uint n = params.chunk_count;
    uint k = group.x * 1024 + tid;
    uint v = k < n ? counts[k].load() : 0;
    g_scan[tid] = v;
    group_scan(tid);
    if (k < n)
        sort[k] = g_scan[tid] - v;
    if (tid == 1023)
        scan_blocks[group.x] = g_scan[1023];
}

[shader("compute")]
[numthreads(1024, 1, 1)]
void ingest_scan_blocks(uint3 thread: SV_GroupThreadID)
{
    uint tid = thread.x;
    uint blocks = (params.chunk_count + 1023) / 1024;
    uint carry = 0;
    for (uint base = 0; base < blocks; base += 1024)
    {
        uint b = base + tid;
        uint v = b < blocks ? scan_blocks[b] : 0;
        g_scan[tid] = v;
        group_scan(tid);
        if (b < blocks)
            scan_blocks[b] = carry + g_scan[tid] - v;
        uint total = g_scan[1023];
        GroupMemoryBarrierWithGroupSync();
        carry += total;
    }
    if (tid == 0)
        sort[params.chunk_count] = carry;
}

[shader("compute")]
[numthreads(64, 1, 1)]
void ingest_scan_add(uint3 id: SV_DispatchThreadID)
{
    uint k = id.x;
    if (k < params.chunk_count)
        sort[k] += scan_blocks[k / 1024];
}

[shader("compute")]
[numthreads(64, 1, 1)]
void ingest_scatter(uint3 id: SV_DispatchThreadID)
{
    if (id.x >= params.record_count || !record_live(id.x))
        return;
    Record r = records[id.x];
    if (r.ids.w == 0)
        return;
    uint n = params.chunk_count;
    uint at = counts[n + r.ids.x].add(1u);
    sort[2 * n + 1 + sort[r.ids.x] + at] = id.x;
}

[shader("compute")]
[numthreads(64, 1, 1)]
void ingest_merge(uint3 id: SV_DispatchThreadID)
{
    uint k = id.x;
    uint n = params.chunk_count;
    if (k >= n)
        return;
    uint begin = sort[k];
    uint end = sort[k + 1];
    if (begin == end)
    {
        if (sort[n + 1 + k] != 0)
            sort[n + 1 + k] = 0;
        return;
    }
    uint slots = 2 * n + 1;
    // The chunk's records in contact order (`record_before`: by substep and contact
    // identity, not by the slot the engine's atomic append gave the row, nor by the
    // scatter's order): insertion sort, the segments are short.
    for (uint a = begin + 1; a < end; a++)
    {
        uint v = sort[slots + a];
        uint b = a;
        while (b > begin && record_before(v, sort[slots + b - 1]))
        {
            sort[slots + b] = sort[slots + b - 1];
            b--;
        }
        sort[slots + b] = v;
    }
    // Manifolds per other body, in order of first appearance.
    uint count = 0;
    for (uint a = begin; a < end; a++)
    {
        Record r = records[sort[slots + a]];
        uint m = NONE;
        for (uint q = 0; q < count; q++)
        {
            if (manifolds[begin + q].ids.y == r.ids.y)
            {
                m = q;
                break;
            }
        }
        if (m == NONE)
        {
            manifolds[begin + count] = r;
            count++;
            continue;
        }
        Record acc = manifolds[begin + m];
        float w0 = acc.point.w;
        float w = r.point.w;
        float total = w0 + w;
        if (total > 0.0)
        {
            acc.point.xyz = (acc.point.xyz * w0 + r.point.xyz * w) / total;
            acc.impulse.w = (acc.impulse.w * w0 + r.impulse.w * w) / total;
        }
        acc.impulse.xyz += r.impulse.xyz;
        acc.point.w = total;
        manifolds[begin + m] = acc;
    }
    sort[n + 1 + k] = count;
}

// A record merged into its manifold (`acc`, the manifold's first record so far merged):
// impulse-weighted point and closing speed, summed impulse.
Record merge_record(Record acc, Record r)
{
    float w0 = acc.point.w;
    float w = r.point.w;
    float total = w0 + w;
    if (total > 0.0)
    {
        acc.point.xyz = (acc.point.xyz * w0 + r.point.xyz * w) / total;
        acc.impulse.w = (acc.impulse.w * w0 + r.impulse.w * w) / total;
    }
    acc.impulse.xyz += r.impulse.xyz;
    acc.point.w = total;
    return acc;
}

// One chunk's merge by one thread (a chunk of more than MERGE_TILE records): its records in
// contact order (`record_before`: by substep and contact identity, not by the slot the
// engine's atomic append gave the row, nor by the scatter's order) by insertion sort, then
// its manifolds per other body, in order of first appearance.
void merge_serial(uint k, uint begin, uint end)
{
    uint n = params.chunk_count;
    uint slots = 2 * n + 1;
    for (uint a = begin + 1; a < end; a++)
    {
        uint v = sort[slots + a];
        uint b = a;
        while (b > begin && record_before(v, sort[slots + b - 1]))
        {
            sort[slots + b] = sort[slots + b - 1];
            b--;
        }
        sort[slots + b] = v;
    }
    uint count = 0;
    for (uint a = begin; a < end; a++)
    {
        Record r = records[sort[slots + a]];
        uint m = NONE;
        for (uint q = 0; q < count; q++)
        {
            if (manifolds[begin + q].ids.y == r.ids.y)
            {
                m = q;
                break;
            }
        }
        if (m == NONE)
        {
            manifolds[begin + count] = r;
            count++;
            continue;
        }
        manifolds[begin + m] = merge_record(manifolds[begin + m], r);
    }
    sort[n + 1 + k] = count;
}

// ingest_merge_tile: a group of MERGE_THREADS threads per MERGE_CHUNKS chunks (the chunks' grid,
// `plan::ingest::merge`, with more threads a group). Each of the first MERGE_CHUNKS threads
// reads its chunk's segment; thread 0 lists the chunks with records (in chunk order) and takes
// them in batches whose records fit the tile (MERGE_RECORDS). A batch is merged by every
// thread at once, each taking tile records in turn: the records' keys, slots and other
// bodies into workgroup memory; each record's place in its chunk's contact order by
// counting the chunk's records before it (`record_before`'s order is total: keys, then
// slots, so the places are those the insertion sort gives); whether the record at each
// place is its other body's first; and for each first, one thread merging the chunk's
// records of that body in place order (the same operations in the same order as
// `merge_serial` walking them). A chunk of more records than the tile is merged by thread 0
// alone (`merge_serial`). The output is the same words as `merge_serial` on every chunk.
static const uint MERGE_CHUNKS = 64;
static const uint MERGE_THREADS = 256;
static const uint MERGE_RECORDS = 320;
// Per thread of the group (its chunk): the segment's start and record count.
groupshared uint g_merge_begin[MERGE_CHUNKS];
groupshared uint g_merge_k[MERGE_CHUNKS];
// The batch: its chunks (group thread index), each one's first tile record; its counts.
groupshared uint g_batch_chunk[MERGE_CHUNKS];
groupshared uint g_batch_start[MERGE_CHUNKS];
groupshared uint g_batch_n;
groupshared uint g_batch_total;
groupshared uint g_merge_next;
// The tile: per record its key, slot and other body; per place the record there and
// whether it is its other body's first.
groupshared uint4 g_tile_key[MERGE_RECORDS];
groupshared uint g_tile_slot[MERGE_RECORDS];
groupshared uint g_tile_other[MERGE_RECORDS];
groupshared uint g_tile_perm[MERGE_RECORDS];
groupshared uint g_tile_first[MERGE_RECORDS];
groupshared uint g_merge_u_n;
groupshared uint g_merge_u_total;

// A value every thread holds alike, as a workgroup-uniform one (WGSL's analysis takes a
// workgroup read as non-uniform; thread 0's passes through `workgroupUniformLoad`, a
// barrier). Other targets return it as it is. One word each call site (Slang passes only a
// whole groupshared variable through).
uint merge_uniform_n(uint value, uint tid)
{
    __target_switch
    {
    case wgsl:
        if (tid == 0)
            g_merge_u_n = value;
        return workgroupUniformLoad(g_merge_u_n);
    default:
        return value;
    }
}

uint merge_uniform_total(uint value, uint tid)
{
    __target_switch
    {
    case wgsl:
        if (tid == 0)
            g_merge_u_total = value;
        return workgroupUniformLoad(g_merge_u_total);
    default:
        return value;
    }
}

// The batch chunk whose tile records hold tile record `t` (the last start at or before it;
// starts rise strictly: every batch chunk has a record).
uint batch_owner(uint t, uint batch_n)
{
    uint lo = 0;
    uint hi = batch_n;
    for (uint step = 0; step < 8 && hi - lo > 1; step++)
    {
        uint mid = (lo + hi) / 2;
        if (g_batch_start[mid] <= t)
            lo = mid;
        else
            hi = mid;
    }
    return lo;
}

// Whether tile record a comes before tile record b (`record_before` on their slots).
bool tile_before(uint a, uint b)
{
    uint4 ka = g_tile_key[a];
    uint4 kb = g_tile_key[b];
    for (uint q = 0; q < 4; q++)
    {
        if (ka[q] != kb[q])
            return ka[q] < kb[q];
    }
    return g_tile_slot[a] < g_tile_slot[b];
}

[shader("compute")]
[numthreads(256, 1, 1)]
void ingest_merge_tile(uint3 thread: SV_GroupThreadID, uint3 group: SV_GroupID)
{
    uint tid = thread.x;
    uint n = params.chunk_count;
    uint slots = 2 * n + 1;
    uint base = group.x * MERGE_CHUNKS;
    uint c = base + tid;
    if (tid < MERGE_CHUNKS)
    {
        uint k_own = 0;
        if (c < n)
        {
            uint b = sort[c];
            k_own = sort[c + 1] - b;
            g_merge_begin[tid] = b;
            // A chunk without records has no manifold.
            if (k_own == 0)
                sort[n + 1 + c] = 0;
        }
        g_merge_k[tid] = k_own;
    }
    if (tid == 0)
        g_merge_next = 0;
    GroupMemoryBarrierWithGroupSync();
    // Batches until every chunk with records is merged: each takes at least one chunk.
    for (uint round = 0; round <= MERGE_CHUNKS; round++)
    {
        if (tid == 0)
        {
            uint t = g_merge_next;
            uint batch = 0;
            uint total = 0;
            while (t < MERGE_CHUNKS)
            {
                uint k = g_merge_k[t];
                if (k == 0)
                {
                    t++;
                    continue;
                }
                if (k > MERGE_RECORDS && batch == 0)
                {
                    // Too many for the tile: this chunk alone, by this thread.
                    merge_serial(base + t, g_merge_begin[t], g_merge_begin[t] + k);
                    t++;
                    break;
                }
                if (total + k > MERGE_RECORDS)
                    break;
                g_batch_chunk[batch] = t;
                g_batch_start[batch] = total;
                total += k;
                batch++;
                t++;
            }
            g_merge_next = t;
            // 0 chunks and records: done (or only a chunk merged alone this round).
            g_batch_n = t >= MERGE_CHUNKS && batch == 0 && total == 0 ? 0xffffffffu : batch;
            g_batch_total = total;
        }
        GroupMemoryBarrierWithGroupSync();
        uint batch_n = merge_uniform_n(g_batch_n, tid);
        if (batch_n == 0xffffffffu)
            break;
        uint total = merge_uniform_total(g_batch_total, tid);
        // The batch's records into the tile.
        for (uint t = tid; t < total; t += MERGE_THREADS)
        {
            uint j = batch_owner(t, batch_n);
            uint own = g_batch_chunk[j];
            uint s = sort[slots + g_merge_begin[own] + t - g_batch_start[j]];
            g_tile_slot[t] = s;
            g_tile_key[t] = records[s].key;
            g_tile_other[t] = records[s].ids.y;
        }
        GroupMemoryBarrierWithGroupSync();
        // Each record's place among its chunk's: the chunk's records before it.
        for (uint t = tid; t < total; t += MERGE_THREADS)
        {
            uint j = batch_owner(t, batch_n);
            uint own = g_batch_chunk[j];
            uint s0 = g_batch_start[j];
            uint k = g_merge_k[own];
            uint place = 0;
            for (uint u = s0; u < s0 + k; u++)
            {
                if (u != t && tile_before(u, t))
                    place++;
            }
            g_tile_perm[s0 + place] = t;
            sort[slots + g_merge_begin[own] + place] = g_tile_slot[t];
        }
        GroupMemoryBarrierWithGroupSync();
        // Whether the record at each place is its other body's first in the chunk.
        for (uint p = tid; p < total; p += MERGE_THREADS)
        {
            uint s0 = g_batch_start[batch_owner(p, batch_n)];
            uint other = g_tile_other[g_tile_perm[p]];
            uint first = 1;
            for (uint q = s0; q < p; q++)
            {
                if (g_tile_other[g_tile_perm[q]] == other)
                {
                    first = 0;
                    break;
                }
            }
            g_tile_first[p] = first;
        }
        GroupMemoryBarrierWithGroupSync();
        // Each manifold by one thread, at its place among the chunk's firsts: its first
        // record, then the chunk's later records of the same other body, in place order.
        for (uint p = tid; p < total; p += MERGE_THREADS)
        {
            if (g_tile_first[p] == 0)
                continue;
            uint j = batch_owner(p, batch_n);
            uint own = g_batch_chunk[j];
            uint s0 = g_batch_start[j];
            uint end = s0 + g_merge_k[own];
            uint m = 0;
            for (uint q = s0; q < p; q++)
                m += g_tile_first[q];
            uint other = g_tile_other[g_tile_perm[p]];
            Record acc = records[g_tile_slot[g_tile_perm[p]]];
            for (uint q = p + 1; q < end; q++)
            {
                uint at = g_tile_perm[q];
                if (g_tile_other[at] == other)
                    acc = merge_record(acc, records[g_tile_slot[at]]);
            }
            manifolds[g_merge_begin[own] + m] = acc;
        }
        // Each batch chunk's manifold count.
        for (uint j = tid; j < batch_n; j += MERGE_THREADS)
        {
            uint own = g_batch_chunk[j];
            uint s0 = g_batch_start[j];
            uint count = 0;
            for (uint q = s0; q < s0 + g_merge_k[own]; q++)
                count += g_tile_first[q];
            sort[n + 1 + base + own] = count;
        }
        GroupMemoryBarrierWithGroupSync();
    }
}

// The quiet gate (fracture.rs `encode_frame_merged`): a frame in which no contact row touches
// a chunk and no chunk carries a pulse, after two such frames, leaves every word the merge,
// the loads and the threshold's breaks write as it already is (counts, starts and loads of
// zero, twice over: the pulse pool has two halves). Those passes then dispatch no group.
//   ingest_any    one thread per record: whether the frame has a chunk's record;
//   ingest_gate   one thread: the streak of such frames, and the sizes of the passes.
// Slots from `params.gate`: the fracture's per chunk and per bond (set by `fr_quiet`, zeroed
// here), the merge's (twice the chunks, the records, the scan's blocks, one, the chunks),
// then (whether no chunk carries a pulse (`fr_quiet`), the streak, whether this frame is
// skipped).
static const uint GATE_CHUNKS = 0;
static const uint GATE_BONDS = 1;
static const uint GATE_IG_CLEAR = 2;
static const uint GATE_IG_RECORDS = 3;
static const uint GATE_IG_SCAN = 4;
static const uint GATE_IG_ONE = 5;
static const uint GATE_IG_CHUNKS = 6;
static const uint GATE_STATE = 7;
static const uint GATE_STREAK = 2;

[shader("compute")]
[numthreads(64, 1, 1)]
void ingest_any(uint3 id: SV_DispatchThreadID)
{
    if (id.x >= params.record_count || !record_live(id.x))
        return;
    if (records[id.x].ids.w != 0)
        counts[2 * params.chunk_count].store(1u);
}

void gate_size(uint slot, uint groups)
{
    uint at = 3 * (params.gate + slot);
    gate[at] = groups;
    gate[at + 1] = 1;
    gate[at + 2] = 1;
}

[shader("compute")]
[numthreads(1, 1, 1)]
void ingest_gate(uint3 id: SV_DispatchThreadID)
{
    uint n = params.chunk_count;
    bool any = counts[2 * n].load() != 0;
    counts[2 * n].store(0u);
    uint state = 3 * (params.gate + GATE_STATE);
    uint streak = gate[state + 1];
    bool zero = gate[state] != 0 && !any;
    bool skip = zero && streak >= GATE_STREAK;
    gate[state + 1] = zero ? min(streak + 1, GATE_STREAK) : 0;
    gate[state + 2] = skip ? 1 : 0;
    if (skip)
    {
        gate[3 * (params.gate + GATE_CHUNKS)] = 0;
        gate[3 * (params.gate + GATE_BONDS)] = 0;
    }
    gate_size(GATE_IG_CLEAR, skip ? 0 : (2 * n + 63) / 64);
    uint live_records = row_counts[515];
    gate_size(GATE_IG_RECORDS, skip ? 0 : (live_records + 63) / 64);
    gate_size(GATE_IG_SCAN, skip ? 0 : (n + 1023) / 1024);
    gate_size(GATE_IG_ONE, skip ? 0 : 1);
    gate_size(GATE_IG_CHUNKS, skip ? 0 : (n + 63) / 64);
}
