// The surface pass's vehicle cull (EB_SURF_CULL, the prep of the fast schedules; the
// host's FramePlanner::set_surface_cull): a vehicle whose nodes' bounds, padded by its
// band as the per-element tests pad an element's, meet no static slot's cull box and no
// proxy's sphere, and with no fast proxy and no pair path this step, gets no find and no
// apply work, and its snapshot (read only by its applies) is not taken. Included by
// explicit_beams_surface_pipes.slang where it is defined.
//
// Why no element it drops could hit: every per-element test of a slot or a proxy starts
// with a cull on the element's box padded by r (fqNear, fqSegNear, surfProxyMay), and a
// triangle's, a segment's or a node's box is inside the vehicle's nodes' box. The pads
// are the same operations on the same values (nf3 of origin + position for the slots,
// of the position for the proxies), and min, max, a rounded add of a constant, clamp and
// a sum of squares are monotone, so a vehicle box that misses a slot or a sphere has no
// element box that meets it. A fast proxy is met by its casts whatever the boxes: none
// culled with one. A node position that is not a number culls nothing.
//
// The vehicle's record (segRec(v)) says so to the find and the apply: .z, unused without
// the pair path, SURF_CULLED (explicit_surface_find / _apply skip the vehicle).

static const uint SURF_CULLED = 0x80000000u;

// Box keys ordered like the floats (atomic minimum, maximum): world 0..5, local 6..11
// (lo xyz, hi xyz), 12 a node that is not a number.
groupshared Atomic<int> gsSurfBox[13];
int surfKey(float f)
{
    int i = asint(f);
    return i >= 0 ? i : (i ^ 0x7FFFFFFF);
}
float surfUnkey(int k) { return asfloat(k >= 0 ? k : (k ^ 0x7FFFFFFF)); }

// Lane 0, before surfPipeSkip's barrier.
void surfCullBegin(uint lane)
{
    if (lane >= 13u) return;
    gsSurfBox[lane].store(lane == 12u ? 0 : ((lane % 6u) < 3u ? 0x7FFFFFFF : int(0x80000000u)));
}

// Every lane: its nodes into the boxes (before the prep's barrier).
void surfCullNodes(uint lane, uint nodeOff, uint nodeCount, float3 origin)
{
    float3 wlo = float3(3.0e38, 3.0e38, 3.0e38);
    float3 whi = -wlo;
    float3 llo = wlo;
    float3 lhi = whi;
    bool seen = false;
    bool nan = false;
    for (uint i = lane, iStop = EB_END(1030, i, nodeCount, LANES); i < iStop; i += LANES)
    {
        float3 p = gNodes[(nodeOff + i) * 3u].xyz;
        float3 xl = nf3(p);
        float3 xw = nf3(origin + p);
        if (any(xl != xl) || any(xw != xw)) nan = true;
        wlo = min(wlo, xw);
        whi = max(whi, xw);
        llo = min(llo, xl);
        lhi = max(lhi, xl);
        seen = true;
    }
    if (nan) gsSurfBox[12].store(1);
    if (!seen) return;
    gsSurfBox[0].min(surfKey(wlo.x));
    gsSurfBox[1].min(surfKey(wlo.y));
    gsSurfBox[2].min(surfKey(wlo.z));
    gsSurfBox[3].max(surfKey(whi.x));
    gsSurfBox[4].max(surfKey(whi.y));
    gsSurfBox[5].max(surfKey(whi.z));
    gsSurfBox[6].min(surfKey(llo.x));
    gsSurfBox[7].min(surfKey(llo.y));
    gsSurfBox[8].min(surfKey(llo.z));
    gsSurfBox[9].max(surfKey(lhi.x));
    gsSurfBox[10].max(surfKey(lhi.y));
    gsSurfBox[11].max(surfKey(lhi.z));
}

float3 surfBoxAt(uint i)
{
    return float3(surfUnkey(gsSurfBox[i].load()), surfUnkey(gsSurfBox[i + 1u].load()), surfUnkey(gsSurfBox[i + 2u].load()));
}

// After the prep's barrier (every lane the same answer): whether vehicle v, its band r,
// its boxCount slots from boxOff and its proxies (none fast) meet nothing.
bool surfCulled(uint v, float r, uint boxOff, uint boxCount, uint proxies)
{
    if (gsSurfBox[12].load() != 0) return false;
    float3 rr = float3(r, r, r);
    // (No node: the boxes are empty and every test below fails; the counts are 0.)
    float3 wlo = ssub3(surfBoxAt(0u), rr);
    float3 whi = sadd3(surfBoxAt(3u), rr);
    for (uint b = 0u, bStop = EB_END(1031, b, boxCount, 1u); b < bStop; b++)
    {
        float3 lo;
        float3 hi;
        surfSlot(boxOff, b, lo, hi);
        if (all(wlo <= hi) && all(whi >= lo)) return false;
    }
#ifndef EB_NO_COUPLING
    if (proxies != 0u)
    {
        if (!cplCullOn()) return false;
        float3 llo = ssub3(surfBoxAt(6u), rr);
        float3 lhi = sadd3(surfBoxAt(9u), rr);
        for (uint k = 0u, kStop = EB_END(1032, k, proxies, 1u); k < kStop; k++)
        {
            if (surfProxyMay(v, k, llo, lhi)) return false;
        }
    }
#endif
    return true;
}
