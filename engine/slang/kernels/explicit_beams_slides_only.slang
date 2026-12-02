// Slide nodes without the rest of the aero section (EB_SLIDES, never with EB_AERO): the
// wide passes' modules for a fleet whose only EB_AERO feature is slide nodes (the
// community ETK K-series: two). What the slide functions use from the aero section.
#include "explicit_beams_slide_math.slang"
static const uint NONE = 0xFFFFFFFFu;
#include "explicit_beams_slides.slang"

// slideTake's sum alone (nodeUpdate takes it once and each of its forms adds it where
// slideTake would: the same sum, sadd3(f, s), from one call site).
float3 slideTakeForce(uint slot1)
{
    uint slot = min(slot1 - 1u, max(gP.slotTotal, 1u) - 1u);
    uint at = gP.slideAcc + slot;
    float3 s = gBeams[at].xyz;
    uint n = uint(gAcc[gP.slotCntBase + slot].load());
    if (n != 0u) s = slidePending(s, slot, n);
    gBeams[at] = float4(0.0, 0.0, 0.0, 0.0);
    return s;
}
