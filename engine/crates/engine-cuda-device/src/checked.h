// ENGINE_CUDA_CHECKED=1 (build.rs): every index of a buffer or an array checked, and every
// loop counted. WebGPU keeps an access inside its buffer whatever the index is, and the
// engine's WGSL stops a loop after 65536 passes (engine-webgpu `WGSL_LOOP_CAP`: build.rs's
// `RUBBLE_LOOP_CAP`; the fracture's has no cap, and is only stopped here when it never ends),
// so there neither mistake shows at all; CUDA reads or writes what lies beyond, or never ends.
// This build says which kernel did it, and goes on as the WGSL does: the last element, the
// loop left.
#include <cstdio>
__device__ unsigned int rubble_out_of_range;
template<class I>
__device__ __noinline__ void rubble_say(const char* what, I index, size_t count, size_t bytes)
{
    if (atomicAdd(&rubble_out_of_range, 1u) < 4u)
        printf("rubble: out of range: " RUBBLE_KERNEL ": index %lld of a %s of %llu (%llu bytes each)\n",
            (long long)(int)index, what, (unsigned long long)count, (unsigned long long)bytes);
}
__device__ __forceinline__ bool rubble_loop(const char* where, unsigned int pass)
{
    if (pass <= RUBBLE_LOOP_CAP)
        return true;
    if (atomicAdd(&rubble_out_of_range, 1u) < 4u)
        printf("rubble: out of range: " RUBBLE_KERNEL ": a loop of more than %u passes (%s)\n", RUBBLE_LOOP_CAP, where);
    return false;
}
// A buffer's `count` is in words (objects.rs: the binding's size, whatever its elements are).
#define SLANG_BOUND_CHECK(index, count)                                                     \
    {                                                                                       \
        const size_t n_ = (count) * 4u / sizeof(*this->data);                               \
        if (index >= n_)                                                                    \
        {                                                                                   \
            rubble_say("buffer", index, n_, sizeof(*this->data));                           \
            index = n_ ? n_ - 1 : 0;                                                        \
        }                                                                                   \
    }
#define SLANG_BOUND_CHECK_FIXED_ARRAY(index, SIZE)                                          \
    if (index >= SIZE)                                                                      \
    {                                                                                       \
        rubble_say("array", index, SIZE, 0);                                                \
        index = SIZE - 1;                                                                   \
    }
