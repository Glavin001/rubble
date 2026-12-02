// Slide nodes (spec §3.4): the serial pass, the frame's parallel slideNode and the
// slots' settle. Included by explicit_beams_aero.slang (EB_AERO, at this place as before)
// and by explicit_beams_slides_only.slang (EB_SLIDES: the wide passes' modules for a
// fleet whose only EB_AERO feature is slide nodes). Uses slen, snormalise and NONE.

// Slot `slot`'s value `s` plus the contributions slideNode registered this step,
// added in spawn order (slide node, then own node, rail end a, rail end b: the
// order the serial pass adds them in); clears the registration.
float3 slidePending(float3 s, uint slot, uint n)
{
    uint4 rec = gStatic[slotRecBase() + slot];
    uint m = min(n, rec.y);
    for (uint i = 1u, iStop = EB_END(42, i, m, 1u); i < iStop; i++)
    {
        uint key = gNext[gP.slotListBase + rec.x + i];
        uint j = i;
        uint jGuard = 0u;
        while (j > 0u && gNext[gP.slotListBase + rec.x + j - 1u] > key)
        {
            EB_PASS(43, jGuard);
            gNext[gP.slotListBase + rec.x + j] = gNext[gP.slotListBase + rec.x + j - 1u];
            j--;
        }
        gNext[gP.slotListBase + rec.x + j] = key;
    }
    for (uint i = 0u, iStop = EB_END(44, i, m, 1u); i < iStop; i++) s = sadd3(s, gBeams[slideContribBase() + gNext[gP.slotListBase + rec.x + i]].xyz);
    gAcc[gP.slotCntBase + slot].store(0);
    return s;
}

// The node phase: add and clear a slide target's forces (slot + 1 = slot1).
float3 slideTake(float3 f, uint slot1)
{
    uint slot = min(slot1 - 1u, max(gP.slotTotal, 1u) - 1u);
    uint at = gP.slideAcc + slot;
    float3 s = gBeams[at].xyz;
    uint n = uint(gAcc[gP.slotCntBase + slot].load());
    if (n != 0u) s = slidePending(s, slot, n);
    gBeams[at] = float4(0.0, 0.0, 0.0, 0.0);
    return sadd3(f, s);
}

void slideAdd(uint node, float3 f)
{
    uint slot1 = gStatic[gP.nodeInfoBase + node].x >> NODE_SLOT_SHIFT;
    if (slot1 == 0u) return;
    uint at = gP.slideAcc + min(slot1 - 1u, max(gP.slotTotal, 1u) - 1u);
    gBeams[at] = float4(sadd3(gBeams[at].xyz, f), 0.0);
}

// Beam j is broken as the CPU sees it after this step's beam pass: its flag, or a
// detacher-group break this step (the next node phase marks those).
bool brokenNow(uint j, uint groupOff, uint parity)
{
    if (gBeams[j * 2u + 1u].z != 0.0) return true;
    int g = asint(gStatic[gP.beamBase + j * 3u].w);
    if (g == 0) return false;
    return gGroups[groupSlot(parity, groupOff, uint(abs(g)))].load() != NO_GROUP;
}

// The nearest point of segment gs (world positions) to x, its distance and ratio.
struct SegPoint
{
    float3 q;
    float dist;
    float ratio;
};

// Slide nodes work in the vehicle's frame (positions relative to its origin, the CPU's
// `Vec3::ZERO + pos`): their rail distance keeps the same precision wherever the vehicle
// is (at 4 km World positions are 0.24 mm apart, enough to keep a parked car awake).
static const float3 SLIDE_FRAME = float3(0.0, 0.0, 0.0);

SegPoint segmentPoint(uint gs, float3 origin, float3 x)
{
    uint j = gStatic[gP.segBase + gs].x;
    uint4 bn = gStatic[gP.beamBase + j * 3u];
    float3 p1 = nf3(origin + gNodes[bn.x * 3u].xyz);
    float3 p2 = nf3(origin + gNodes[bn.y * 3u].xyz);
    float3 d = ssub3(p2, p1);
    float beta = slen(d);
    if (beta > 0.0) d = sscale(d, sdiv(1.0, beta));
    float proj = sdot(ssub3(x, p1), d);
    float m = (beta < proj) ? beta : proj;
    float tau = (0.0 < m) ? m : 0.0;
    SegPoint r;
    r.q = sadd3(p1, sscale(d, tau));
    r.dist = slen(ssub3(r.q, x));
    r.ratio = beta > 0.0 ? sdiv(tau, beta) : 0.0;
    return r;
}

uint clampSeg(uint gs) { return min(gs, max(gP.segTotal, 1u) - 1u); }

// A vehicle's slide nodes in spawn order (spec §3.4), one lane.
void slidePass(uint slideOff, uint slideCount, float3 origin, uint groupOff, uint parity)
{
    uint count = min(slideCount, gP.slideTotal - min(slideOff, gP.slideTotal));
    for (uint k = 0u, kStop = EB_END(45, k, count, 1u); k < kStop; k++)
    {
        uint gs = slideOff + k;
        float4 st = gBeams[gP.slideState + gs];
        if (st.x < 0.0) continue;
        uint cur = clampSeg(uint(st.x));
        uint4 seg = gStatic[gP.segBase + cur];
        if (brokenNow(seg.x, groupOff, parity)) continue;
        uint4 S0 = gStatic[gP.slideBase + gs * 2u];
        float4 S1 = asfloat(gStatic[gP.slideBase + gs * 2u + 1u]);
        float3 x = nf3(origin + gNodes[S0.x * 3u].xyz);
        // At most one segment's hop.
        uint best = cur;
        SegPoint bp = segmentPoint(cur, origin, x);
        if (seg.y != NONE)
        {
            SegPoint p = segmentPoint(clampSeg(seg.y), origin, x);
            if (p.dist < bp.dist) { best = clampSeg(seg.y); bp = p; }
        }
        if (seg.z != NONE)
        {
            SegPoint p = segmentPoint(clampSeg(seg.z), origin, x);
            if (p.dist < bp.dist) { best = clampSeg(seg.z); bp = p; }
        }
        bool away = st.y != 0.0;
        if (!away)
        {
            float3 w = ssub3(bp.q, x);
            float delta = slen(w);
            w = snormalise(w);
            float stretch = nf(delta - S1.z);
            float fLen = smul(-S1.x, (0.0 < stretch) ? stretch : 0.0);
            float3 P = sscale(w, fLen);
            if (slen(P) > S1.y) away = true;
            uint4 bn = gStatic[gP.beamBase + gStatic[gP.segBase + best].x * 3u];
            slideAdd(S0.x, -P);
            slideAdd(bn.x, sscale(P, nf(1.0 - bp.ratio)));
            slideAdd(bn.y, sscale(P, bp.ratio));
        }
        gBeams[gP.slideState + gs] = float4(float(best), away ? 1.0 : 0.0, 0.0, 0.0);
    }
}

// The frame runs the slide nodes in parallel, one lane each: slideNode is one
// iteration of slidePass, but instead of adding into the slots in spawn order it
// stores its contributions (at slideContrib, 3 per slide node) and registers each
// with its slot (a count and a list, capacity: every contribution the slot can
// get); the next node phase (slideTake) or the frame's end (slideSettle) adds them
// in spawn order. The same sums, bit for bit; slide nodes do not read the slots.
void slideEmit(uint node, float3 f, uint gs, uint which)
{
    uint slot1 = gStatic[gP.nodeInfoBase + node].x >> NODE_SLOT_SHIFT;
    if (slot1 == 0u) return;
    uint slot = min(slot1 - 1u, max(gP.slotTotal, 1u) - 1u);
    uint key = gs * 3u + which;
    gBeams[slideContribBase() + key] = float4(f, 0.0);
    uint4 rec = gStatic[slotRecBase() + slot];
    uint i = uint(gAcc[gP.slotCntBase + slot].add(1));
    if (i < rec.y) gNext[gP.slotListBase + rec.x + i] = key;
}

void slideNode(uint gs, float3 origin, uint groupOff, uint parity)
{
    float4 st = gBeams[gP.slideState + gs];
    if (st.x < 0.0) return;
    uint cur = clampSeg(uint(st.x));
    uint4 seg = gStatic[gP.segBase + cur];
    if (brokenNow(seg.x, groupOff, parity)) return;
    uint4 S0 = gStatic[gP.slideBase + gs * 2u];
    float4 S1 = asfloat(gStatic[gP.slideBase + gs * 2u + 1u]);
    float3 x = nf3(origin + gNodes[S0.x * 3u].xyz);
    uint best = cur;
    SegPoint bp = segmentPoint(cur, origin, x);
    if (seg.y != NONE)
    {
        SegPoint p = segmentPoint(clampSeg(seg.y), origin, x);
        if (p.dist < bp.dist) { best = clampSeg(seg.y); bp = p; }
    }
    if (seg.z != NONE)
    {
        SegPoint p = segmentPoint(clampSeg(seg.z), origin, x);
        if (p.dist < bp.dist) { best = clampSeg(seg.z); bp = p; }
    }
    bool away = st.y != 0.0;
    if (!away)
    {
        float3 w = ssub3(bp.q, x);
        float delta = slen(w);
        w = snormalise(w);
        float stretch = nf(delta - S1.z);
        float fLen = smul(-S1.x, (0.0 < stretch) ? stretch : 0.0);
        float3 P = sscale(w, fLen);
        if (slen(P) > S1.y) away = true;
        uint4 bn = gStatic[gP.beamBase + gStatic[gP.segBase + best].x * 3u];
        slideEmit(S0.x, -P, gs, 0u);
        slideEmit(bn.x, sscale(P, nf(1.0 - bp.ratio)), gs, 1u);
        slideEmit(bn.y, sscale(P, bp.ratio), gs, 2u);
    }
    gBeams[gP.slideState + gs] = float4(float(best), away ? 1.0 : 0.0, 0.0, 0.0);
}

// The frame's end: add a slot's registered contributions into it (as the serial
// pass would have left it).
void slideSettle(uint slot)
{
    uint n = uint(gAcc[gP.slotCntBase + slot].load());
    if (n == 0u) return;
    uint at = gP.slideAcc + slot;
    gBeams[at] = float4(slidePending(gBeams[at].xyz, slot, n), 0.0);
}
