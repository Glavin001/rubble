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
// culled with one. A node position that is not finite culls nothing.
//
// The vehicle's record (segRec(v)) says so to the find and the apply: .z, unused without
// the pair path, SURF_CULLED (explicit_surface_find / _apply skip the vehicle).

static const uint SURF_CULLED = 0x80000000u;

// Box keys ordered like the floats (atomic minimum, maximum), in SURF_CULL_BUCKETS copies
// of 13 words (a lane folds into copy lane % SURF_CULL_BUCKETS, so few lanes share a
// word's atomics; the copies are reduced after the barrier, and a minimum or maximum is
// the same whichever copy a value went through): world 0..5, local 6..11 (lo xyz, hi
// xyz); word 12 of copy 0 a node that is not finite.
static const uint SURF_CULL_BUCKETS = 16u;
groupshared Atomic<int> gsSurfBox[13u * SURF_CULL_BUCKETS];
int surfKey(float f)
{
    int i = asint(f);
    return i >= 0 ? i : (i ^ 0x7FFFFFFF);
}
float surfUnkey(int k) { return asfloat(k >= 0 ? k : (k ^ 0x7FFFFFFF)); }

// Every lane, before surfPipeSkip's barrier: the copies emptied.
void surfCullBegin(uint lane)
{
    for (uint i = lane, iStop = EB_END(1036, i, 13u * SURF_CULL_BUCKETS, LANES); i < iStop; i += LANES)
    {
        uint w = i % 13u;
        gsSurfBox[i].store(w == 12u ? 0 : ((w % 6u) < 3u ? 0x7FFFFFFF : int(0x80000000u)));
    }
}

// Every lane: its nodes into its copy of the boxes (before the prep's barrier). A
// coordinate that is not finite (NaN or infinite, tested on its bits: a compiler may fold
// x != x away) marks the vehicle as never culled.
void surfCullNodes(uint lane, uint nodeOff, uint nodeCount, float3 origin)
{
    float3 wlo = float3(3.0e38, 3.0e38, 3.0e38);
    float3 whi = -wlo;
    float3 llo = wlo;
    float3 lhi = whi;
    bool seen = false;
    bool nan = false;
    for (uint i = lane, iStop = EB_END(1033, i, nodeCount, LANES); i < iStop; i += LANES)
    {
        float3 p = gNodes[(nodeOff + i) * 3u].xyz;
        float3 xl = nf3(p);
        float3 xw = nf3(origin + p);
        uint3 el = asuint(xl) & 0x7F800000u;
        uint3 ew = asuint(xw) & 0x7F800000u;
        if (any(el == 0x7F800000u) || any(ew == 0x7F800000u)) nan = true;
        wlo = min(wlo, xw);
        whi = max(whi, xw);
        llo = min(llo, xl);
        lhi = max(lhi, xl);
        seen = true;
    }
    if (nan) gsSurfBox[12].store(1);
    if (!seen) return;
    uint c = 13u * (lane % SURF_CULL_BUCKETS);
    gsSurfBox[c].min(surfKey(wlo.x));
    gsSurfBox[c + 1u].min(surfKey(wlo.y));
    gsSurfBox[c + 2u].min(surfKey(wlo.z));
    gsSurfBox[c + 3u].max(surfKey(whi.x));
    gsSurfBox[c + 4u].max(surfKey(whi.y));
    gsSurfBox[c + 5u].max(surfKey(whi.z));
    gsSurfBox[c + 6u].min(surfKey(llo.x));
    gsSurfBox[c + 7u].min(surfKey(llo.y));
    gsSurfBox[c + 8u].min(surfKey(llo.z));
    gsSurfBox[c + 9u].max(surfKey(lhi.x));
    gsSurfBox[c + 10u].max(surfKey(lhi.y));
    gsSurfBox[c + 11u].max(surfKey(lhi.z));
}

// Word i of the box (0..11) over the copies: the least key of a low corner's (i % 6 < 3),
// the greatest of a high corner's.
float surfBoxWord(uint i)
{
    bool lo = (i % 6u) < 3u;
    int k = gsSurfBox[i].load();
    for (uint c = 1u; c < SURF_CULL_BUCKETS; c++)
    {
        int x = gsSurfBox[13u * c + i].load();
        k = lo ? min(k, x) : max(k, x);
    }
    return surfUnkey(k);
}

float3 surfBoxAt(uint i)
{
    return float3(surfBoxWord(i), surfBoxWord(i + 1u), surfBoxWord(i + 2u));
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
    for (uint b = 0u, bStop = EB_END(1034, b, boxCount, 1u); b < bStop; b++)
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
        for (uint k = 0u, kStop = EB_END(1035, k, proxies, 1u); k < kStop; k++)
        {
            if (surfProxyMay(v, k, llo, lhi)) return false;
        }
    }
#endif
    return true;
}
