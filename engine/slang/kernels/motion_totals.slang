// What the moving bodies add up to (World::set_motion_totals): mass, momentum, kinetic
// energy, the fastest speed.
//
// A tree of sums, 64 into one: level 0 adds up the bodies, each level above it the totals of
// the one below. The order is fixed, so a run gives the same bits every time, and no f32 sum
// is longer than 64 terms.
#include "../physics/common.slang"

struct MotionTotals
{
    float3 momentum;
    float mass;
    float kinetic;
    float fastest;
    uint bodies;
    uint pad;
};

struct Level
{
    uint count;  // what this level adds up: bodies, or totals
    uint from;   // the first of those totals
    uint to;     // where this level's go
    uint bodies; // 1: level 0
};

static const uint FAN_IN = 64u;

[[vk::binding(0, 0)]] StructuredBuffer<BodyState> gBodies;
[[vk::binding(1, 0)]] RWStructuredBuffer<MotionTotals> gTotals;
[[vk::binding(2, 0)]] ConstantBuffer<Level> gLevel;

MotionTotals ofBody(BodyState b)
{
    MotionTotals t = {};
    // (Static and kinematic bodies have no finite mass.)
    if (b.invMass <= 0.0 || (b.flags & BODY_KINEMATIC) != 0u)
        return t;
    float mass = 1.0 / b.invMass;
    float3 spin = quatRotate(quatConjugate(b.orientation), b.angularVel);
    float kinetic = 0.5 * mass * dot(b.linearVel, b.linearVel);
    for (uint a = 0u; a < 3u; ++a)
    {
        if (b.invInertia[a] > 0.0)
            kinetic += 0.5 * spin[a] * spin[a] / b.invInertia[a];
    }
    t.momentum = mass * b.linearVel;
    t.mass = mass;
    t.kinetic = kinetic;
    t.fastest = length(b.linearVel);
    t.bodies = 1u;
    return t;
}

[shader("compute")]
[numthreads(64, 1, 1)]
void motion_totals(uint3 tid : SV_DispatchThreadID)
{
    uint first = tid.x * FAN_IN;
    // (Thread 0 always writes: with no bodies the totals are zero.)
    if (first >= gLevel.count && tid.x != 0u)
        return;
    MotionTotals sum = {};
    for (uint k = 0u; k < FAN_IN; ++k)
    {
        uint i = first + k;
        if (i >= gLevel.count)
            break;
        MotionTotals t;
        if (gLevel.bodies != 0u)
            t = ofBody(gBodies[i]);
        else
            t = gTotals[gLevel.from + i];
        sum.momentum += t.momentum;
        sum.mass += t.mass;
        sum.kinetic += t.kinetic;
        sum.fastest = max(sum.fastest, t.fastest);
        sum.bodies += t.bodies;
    }
    gTotals[gLevel.to + tid.x] = sum;
}
