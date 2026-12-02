// Strict-arithmetic length and normalise: the aero section's (wings, brakes) and the
// slide nodes' (explicit_beams_slides.slang), included at the aero section's top.
float slen(float3 v) { return ssqrt(sdot(v, v)); }
float3 snormalise(float3 v)
{
    float l = slen(v);
    if (l > 0.0) return sscale(v, sdiv(1.0, l));
    return v;
}
