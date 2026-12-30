// A body's record and turning by its orientation: all that a kernel which only reads or
// writes bodies needs (pose_pack, motion_totals). common.slang includes it.
#ifndef ENGINE_PHYSICS_BODY_SLANG
#define ENGINE_PHYSICS_BODY_SLANG

struct BodyState
{
    float3 position;
    float invMass;
    float4 orientation;
    float3 invInertia;
    uint flags;
    float3 linearVel;
    float sleepTimer;
    float3 angularVel;
    uint generation;
    // x⁻ pose, written by predict. Kept on this record so the primal does not
    // chase gBodies[maxBodies + i] (a separate cache line per contact).
    float3 initialPos;
    float initialPad;
    float4 initialRot;
};

static const uint BODY_DYNAMIC = 1u;
static const uint BODY_KINEMATIC = 2u;
static const uint BODY_SLEEPING = 4u;
static const uint BODY_AWAKE = 8u;
// Vehicle chassis: initialPad holds asfloat(gAabbs index) of its 4-entry wheel block.
static const uint BODY_VEHICLE = 32u; // 16 is BODY_WAKE_PENDING
// Soft-body particle (3-DOF node): solved by soft_step.slang, not the rigid colours.
static const uint BODY_PARTICLE = 64u;
// Rides another body's pose (a soft body's bolted part in rigid mode, placed by
// soft_mode): in the graph and colours, but the rigid primal leaves it alone.
static const uint BODY_FOLLOW = 128u;
// Continuous collision (ccd_step.slang): uncapped look-ahead reach, the fast
// broadphase list and time-of-impact contacts. While registered for a step,
// initialPad holds asfloat(CCD slot); vehicle chassis cannot be CCD bodies.
static const uint BODY_CCD = 256u;
// Continuous collision only while fast (a crush particle): extract_velocity_sleep sets or
// clears BODY_CCD each step from the velocity it leaves the body with (|v| h past
// CCD_FAST_REACH contact offsets), so the next step sees one answer throughout.
static const uint BODY_CCD_FAST = 32768u;
static const float CCD_FAST_REACH = 2.0;
// The fracture's strike window (stress-gpu strike_window.slangh) worked out this step's hit
// for this body and everything of the same mark: the sweep check leaves two such bodies to it.
// Cleared at the step's end (extract_velocity_sleep).
static const uint BODY_STRUCK = 65536u;
// A fracture split wrote this body's frame anew (its centre of mass and axes): a contact row
// made before its `generation` has its anchors in the old frame and warm-starts nothing. Off a
// moving body at the step's end; a static one keeps it (its generation never moves on).
static const uint BODY_REFRAMED = 131072u;
// Motion locks (world axes): bits 9..11 linear x, y, z; 12..14 angular x, y, z.
// Read only by the lock_predict / lock_project passes.
static const uint BODY_LOCK_SHIFT = 9u;
static const uint BODY_LOCK_MASK = 0x7E00u;
// Kinematic bodies (BODY_KINEMATIC, no BODY_DYNAMIC): moved by their given
// velocity each step, infinite mass; contacts see their motion.

float4 quatIdentity() { return float4(0.0, 0.0, 0.0, 1.0); }

float4 quatNormalize(float4 q)
{
    float n = length(q);
    return n > 1e-12 ? q / n : quatIdentity();
}

float4 quatMul(float4 a, float4 b)
{
    return float4(
        a.w * b.x + a.x * b.w + a.y * b.z - a.z * b.y,
        a.w * b.y - a.x * b.z + a.y * b.w + a.z * b.x,
        a.w * b.z + a.x * b.y - a.y * b.x + a.z * b.w,
        a.w * b.w - a.x * b.x - a.y * b.y - a.z * b.z);
}

float4 quatConjugate(float4 q) { return float4(-q.x, -q.y, -q.z, q.w); }

float3 quatRotate(float4 q, float3 v)
{
    // Unit-quaternion form also leaves the rotation axis exact in f32. The
    // expanded q*v*conj(q) scales it by dot(q,q), losing touching ring contacts.
    float3 t = 2.0 * cross(q.xyz, v);
    return v + q.w * t + cross(q.xyz, t);
}

#endif
