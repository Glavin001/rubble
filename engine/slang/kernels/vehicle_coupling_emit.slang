// The coupling's chunk loads, impulse emit and sleep mask passes (cpl_loads, cpl_emit,
// cpl_sleep_mask), after the plan and query (vehicle_coupling_query.slang).

float3 to_zup(float3 v) { return float3(v.x, -v.z, v.y); }

// The point on a shape impulse's line of action nearest its reference.
float3 actionPoint(float3 ref, float3 j, float3 m)
{
    float jj = dot(j, j);
    return jj > 0.0 ? ref + cross(j, m) / jj : ref;
}

// cpl_loads for shape k of vehicle v.
void shapeLoad(uint v, uint k)
{
    uint at = srec(v, k);
    uint c = gMisc[at].z;
    uint4 info = gChunkInfo[2u * c];
    float3 j = asfloat(gMisc[at + 4u].xyz);
    if (info.x == NONE || all(j == float3(0.0))) return;
    float3 m = asfloat(gMisc[at + 5u].xyz);
    float3 ref = asfloat(gMisc[at + 6u].xyz);
    uint row = gWork[0].add(1u);
    if (row >= gP.rowCap) { gWork[1].or(ST_ROWS); return; }
    uint base = 2u * (gP.ingestSlot * gP.ingestRows + row);
    float3 jz = to_zup(j);
    float3 p = to_zup(actionPoint(ref, j, m) + asfloat(gMisc[v].xyz));
    // coupling.slang Record: ids (chunk, other body: none, slot, valid), point (|J|),
    // impulse (closing speed 0: a sustained load, J / dt), other (mass, modulus, radius),
    // key (substep, this collider, other: the vehicle, feature).
    float mass = asfloat(vehicleAt(v).z);
    gRecords[5u * base] = uint4(info.x, NONE, base, 1u);
    gRecords[5u * base + 1u] = asuint(float4(p, length(jz)));
    gRecords[5u * base + 2u] = asuint(float4(jz, 0.0));
    gRecords[5u * base + 3u] = asuint(float4(mass, 2.0e11, 1.0, 0.0));
    gRecords[5u * base + 4u] = uint4(gP.ingestSlot, c, 0x80000000u | v, 2u * k);
    gRecords[5u * (base + 1u)] = uint4(NONE, NONE, base + 1u, 0u);
}

[shader("compute")]
[numthreads(64, 1, 1)]
void cpl_loads(uint3 gid : SV_GroupID, uint3 lid : SV_GroupThreadID)
{
    uint v = listed(gid.x);
    if (v == NONE) return ebLoopCapFlush();
    if (gP.ingestRows == 0u) return ebLoopCapFlush();
    for (uint k = lid.x, kStop = EB_END(595, k, gMisc[vrec(v)].y, 64u); k < kStop; k += 64u) shapeLoad(v, k);
    ebLoopCapFlush();
}

[shader("compute")]
[numthreads(1, 1, 1)]
void cpl_loads_end(uint3 tid : SV_DispatchThreadID)
{
    if (gP.ingestRows == 0u) return ebLoopCapFlush();
    gRowCounts[gP.ingestSlot] = min(gWork[0].load(), gP.rowCap);
    ebLoopCapFlush();
}

// A proxy body's window impulse and its angular impulse about point c: the sums over
// its shapes (those of slot j) among shapes k0..k1, in shape order.
void proxyImpulse(uint v, uint j, uint k0, uint k1, float3 c, out float3 J, out float3 L)
{
    J = float3(0.0);
    L = float3(0.0);
    for (uint q = k0, qStop = EB_END(596, q, k1, 1u); q < qStop; q++)
    {
        uint aq = srec(v, q);
        if (gMisc[aq].y != j) continue;
        float3 i = asfloat(gMisc[aq + 4u].xyz);
        J += i;
        L += asfloat(gMisc[aq + 5u].xyz) + cross(asfloat(gMisc[aq + 6u].xyz) - c, i);
    }
}

// The impulse records of vehicle v's window, one per (proxy body, body its shapes belong
// to now). A proxy body of infinite mass in the window (static, anchored or kinematic: the
// vehicle met an immovable body) sends nothing: its reaction went into the ground, as the
// vehicle felt it. A proxy body still whole sends its impulse. One that split (or whose
// shapes moved to other bodies) after the frame: each piece takes the change of motion
// the whole body's impulse gives at the piece's centre of mass, m (dv + dw x r) and I dw,
// as the pieces of a split move with their parent's motion. Momentum closes; no piece
// moves faster than the whole body would have.
//
// Whether the pair (proxy body j, body `body`) is its proxy body whole (body `body` now
// and its mass unchanged), and the point its sums are about: the body's centre then, the
// proxy body's centre from the plan otherwise.
bool pairWhole(uint v, uint b, float4 c0, uint body, float4 cur, out float3 c)
{
    bool whole = gMisc[b + 3u].w == body && asuint(cur.w) == asuint(c0.w);
    c = whole ? cur.xyz - asfloat(gMisc[v].xyz) : c0.xyz;
    return whole;
}

// A piece's impulse from its proxy body's (Jp, Lp about the proxy body's centre).
void pieceImpulse(uint v, uint b, float4 c0, uint body, float4 cur, float3 Jp, float3 Lp, out float3 J, out float3 L)
{
    float4 q = asfloat(gMisc[b + 1u]);
    float3 ii = asfloat(gMisc[b + 4u].xyz);
    float3 dv = Jp * c0.w;
    float3 dw = qrot(q, ii * qrot(float4(-q.xyz, q.w), Lp));
    J = (dv + cross(dw, (cur.xyz - asfloat(gMisc[v].xyz)) - c0.xyz)) / cur.w;
    float4 rot = gBodies[7u * body + 1u];
    float3 ci = gBodies[7u * body + 2u].xyz;
    float3 lw = qrot(float4(-rot.xyz, rot.w), dw);
    float3 li = float3(ci.x > 0.0 ? lw.x / ci.x : 0.0, ci.y > 0.0 ? lw.y / ci.y : 0.0, ci.z > 0.0 ? lw.z / ci.z : 0.0);
    L = qrot(rot, li);
}

// Pair (body, key)'s impulse record, none when J and L are zero.
void emitRecord(uint v, uint body, uint key, float3 J, float3 L)
{
    if (all(J == float3(0.0)) && all(L == float3(0.0))) return;
    uint r = gScratch[gP.impulseCount].add(1u);
    if (r >= gP.impulseCap) { gWork[1].or(ST_IMPULSES); return; }
    uint w = gP.impulseBase + 8u * r;
    gScratch[w].store(body);
    gScratch[w + 1u].store(((gP.keyBase + v * 1024u + key) << 8) | IMPULSE_LINEAR_ANGULAR);
    gScratch[w + 2u].store(asuint(J.x));
    gScratch[w + 3u].store(asuint(J.y));
    gScratch[w + 4u].store(asuint(J.z));
    gScratch[w + 5u].store(asuint(L.x));
    gScratch[w + 6u].store(asuint(L.y));
    gScratch[w + 7u].store(asuint(L.z));
}

// The reference walk (tests, gP.serialPlan; `lanes` lanes, shape k by lane k % lanes):
// each shape that is its pair's first (in shape order, against every shape before it)
// emits that pair's record, its sums over every shape.
void emitPair(uint v, uint j, uint body, uint key)
{
    uint b = brec(v, j);
    float4 c0 = asfloat(gMisc[b]);
    if (!(c0.w > 0.0)) return;
    float4 cur = gBodies[7u * body];
    if (!(cur.w > 0.0)) return;
    float3 c;
    bool whole = pairWhole(v, b, c0, body, cur, c);
    float3 Jp;
    float3 Lp;
    proxyImpulse(v, j, 0u, gMisc[vrec(v)].y, c, Jp, Lp);
    float3 J = Jp;
    float3 L = Lp;
    if (!whole) pieceImpulse(v, b, c0, body, cur, Jp, Lp, J, L);
    emitRecord(v, body, key, J, L);
}

void cplEmitWalk(uint v, uint lane, uint lanes, uint ns)
{
    for (uint k = lane, kStop = EB_END(597, k, ns, lanes); k < kStop; k += lanes)
    {
        uint at = srec(v, k);
        uint j = gMisc[at].y;
        uint body = gColliders[4u * gMisc[at].z].x;
        bool first = true;
        for (uint q = 0u, qStop = EB_END(598, q, k, 1u); q < qStop; q++)
        {
            uint aq = srec(v, q);
            if (gMisc[aq].y == j && gColliders[4u * gMisc[aq].z].x == body) { first = false; break; }
        }
        if (first) emitPair(v, j, body, k);
    }
}

// Proxy body j's records (a lane a proxy body), the walk's records with less work. Every
// shape of slot j lies in the body's shape range from the plan (k0..k1; cpl_plan's serial
// walk, cplPlanShapes and cplPlanShapesScan each set it to the first and last shape of
// the body; 0, as a host writes it, means every shape), so the walk's sums over every
// shape, which skip the other slots' shapes, are the sums over the range in the same order,
// and a shape's earlier shapes of its pair lie in the range before it. A pair's first
// shape: one on the same body as the slot's shape before it is not; otherwise those before
// it are looked through (only where a proxy body's shapes are now on several bodies). The
// slot's sums are taken once each: about the body's centre for its pair still whole (at
// most one: its body the proxy's), about the proxy body's centre for every other pair.
void cplEmitBody(uint v, uint j, uint ns)
{
    uint b = brec(v, j);
    float4 c0 = asfloat(gMisc[b]);
    if (!(c0.w > 0.0)) return;
    uint range = gMisc[b + 4u].w;
    uint k0 = range == 0u ? 0u : (range & 0xFFFFu) - 1u;
    uint k1 = range == 0u ? ns : min(range >> 16, ns);
    bool seen = false;
    uint prev = 0u;
    bool pieces = false;
    float3 Jp = float3(0.0);
    float3 Lp = float3(0.0);
    for (uint k = k0, kStop = EB_END(1209, k, k1, 1u); k < kStop; k++)
    {
        uint4 h = gMisc[srec(v, k)];
        if (h.y != j) continue;
        uint body = gColliders[4u * h.z].x;
        if (seen && body == prev) continue;
        bool first = true;
        if (seen)
        {
            for (uint q = k0, qStop = EB_END(1210, q, k, 1u); q < qStop; q++)
            {
                uint4 hq = gMisc[srec(v, q)];
                if (hq.y == j && gColliders[4u * hq.z].x == body) { first = false; break; }
            }
        }
        seen = true;
        prev = body;
        if (!first) continue;
        float4 cur = gBodies[7u * body];
        if (!(cur.w > 0.0)) continue;
        float3 c;
        bool whole = pairWhole(v, b, c0, body, cur, c);
        float3 J = float3(0.0);
        float3 L = float3(0.0);
        if (whole || !pieces)
        {
            proxyImpulse(v, j, k0, k1, c, J, L);
            if (!whole)
            {
                Jp = J;
                Lp = L;
                pieces = true;
            }
        }
        if (!whole) pieceImpulse(v, b, c0, body, cur, Jp, Lp, J, L);
        emitRecord(v, body, k, J, L);
    }
}

// The window's impulse records, a lane a proxy body. The records' order in the list is
// the appends', which the rigid step never reads: it sums a body's records by key
// (ccd_step.slang apply_impulses).
[shader("compute")]
[numthreads(64, 1, 1)]
void cpl_emit(uint3 gid : SV_GroupID, uint3 lid : SV_GroupThreadID)
{
    uint v = listed(gid.x);
    if (v == NONE) return ebLoopCapFlush();
    uint4 hdr = gMisc[vrec(v)];
    if (gP.serialPlan != 0u)
    {
        // (Tests: the reference walk, serialPlan 1 on lane 0 alone, 2 on every lane.)
        uint lanes = gP.serialPlan == 1u ? 1u : 64u;
        if (lid.x < lanes) cplEmitWalk(v, lid.x, lanes, hdr.y);
        return ebLoopCapFlush();
    }
    for (uint j = lid.x, jStop = EB_END(1211, j, hdr.x, 64u); j < jStop; j += 64u) cplEmitBody(v, j, hdr.y);
    ebLoopCapFlush();
}

[shader("compute")]
[numthreads(1, 1, 1)]
void cpl_emit_end(uint3 tid : SV_DispatchThreadID)
{
    gScratch[gP.impulseFirst].store(min(gScratch[gP.impulseCount].load(), gP.impulseCap));
    ebLoopCapFlush();
}

[shader("compute")]
[numthreads(64, 1, 1)]
void cpl_sleep_mask(uint3 tid : SV_DispatchThreadID)
{
    uint t = tid.x;
    if (gP.sleepBase == 0u || 32u * t >= gP.vehicles) return ebLoopCapFlush();
    uint word = 0u;
    for (uint k = 0u; k < 32u && 32u * t + k < gP.vehicles; k++)
        word |= (gMisc[gP.sleepBase + 32u * t + k].y & 1u) << k;
    gWork[2u + gP.maxBodies + 12u * gP.vehicles + t].store(word);
    ebLoopCapFlush();
}
