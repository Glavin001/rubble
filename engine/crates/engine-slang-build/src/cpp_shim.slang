// CPU target shims (cpp_layout.rs), placed ahead of a kernel's source by its wrapper.
// The kernel source itself is unchanged: the build maps three things Slang's C++
// target does not support onto these with -D macros.
//
// * Workgroup barriers (`AllMemoryBarrierWithGroupSync` and its group and device
//   forms) become `rubbleCpuBarrier`, a call into engine-cpu's runtime, which runs the
//   lanes of a workgroup as fibers and switches to the next lane there.
// * `Atomic<T>` becomes `RubbleCpuAtomic<T>`: the lanes of a workgroup run on one OS
//   thread and switch only at barriers, and the runtime runs one workgroup at a time,
//   so a plain read-modify-write is atomic. (Workgroups run in parallel would need
//   real atomics here for device buffers.)
// * `groupshared` variables are left to the post-pass in cpp_layout.rs, which makes
//   the locals Slang emits for them one copy per OS thread.

void rubbleCpuBarrier() { __intrinsic_asm "rubble_cpu_barrier()"; }

struct RubbleCpuAtomic<T : __BuiltinIntegerType>
{
    T v;
    T load() { return v; }
    [mutating] void store(T x) { v = x; }
    [mutating] T add(T x) { T o = v; v = v + x; return o; }
    [mutating] T sub(T x) { T o = v; v = v - x; return o; }
    [mutating] T min(T x) { T o = v; v = (x < v) ? x : v; return o; }
    [mutating] T max(T x) { T o = v; v = (x > v) ? x : v; return o; }
    [mutating] T or(T x) { T o = v; v = v | x; return o; }
    [mutating] T and(T x) { T o = v; v = v & x; return o; }
    [mutating] T xor(T x) { T o = v; v = v ^ x; return o; }
    [mutating] T exchange(T x) { T o = v; v = x; return o; }
    [mutating] T compareExchange(T c, T x) { T o = v; if (v == c) v = x; return o; }
}
