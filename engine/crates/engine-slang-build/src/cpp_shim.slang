// CPU target shims (cpp_layout.rs), placed ahead of a kernel's source by its wrapper.
// The kernel source itself is unchanged: the build maps three things Slang's C++
// target does not support onto these with -D macros.
//
// * Workgroup barriers (`AllMemoryBarrierWithGroupSync` and its group and device
//   forms) become `rubbleCpuBarrier`, a call into engine-cpu's runtime, which runs the
//   lanes of a workgroup as fibers and switches to the next lane there.
// * `Atomic<T>` becomes `RubbleCpuAtomic<T>`: each operation a relaxed C++ atomic
//   (`rubble_atomic_*` in cpp_layout.rs), since the runtime may run a dispatch's
//   workgroups on several OS threads at once (RUBBLE_CPU_THREADS).
// * `groupshared` variables are left to the post-pass in cpp_layout.rs, which makes
//   the locals Slang emits for them one copy per OS thread.

void rubbleCpuBarrierCall() { __intrinsic_asm "rubble_cpu_barrier()"; }
// The barrier also writes memory Slang can see. A call to the body-less intrinsic alone
// reads to Slang's C++ emitter as touching no memory, so it folded a groupshared load
// into its use past the barrier (`go = flag; sync(); if (go == 0) break;` became `if
// (*flag == 0)` after the barrier): lane 0 had cleared the flag for the next pass by
// then, the other lanes left the loop and the workgroup's lanes fell out of step
// (explicit_beams_vv_group's grouping: two cars in contact listed as one twice). The
// write to a lane's own counter keeps every load on its side of the barrier.
static uint rubbleCpuBarriers;
void rubbleCpuBarrier()
{
    rubbleCpuBarrierCall();
    rubbleCpuBarriers = rubbleCpuBarriers + 1u;
}

T rubbleAtomicLoad<T : __BuiltinIntegerType>(inout T v) { __intrinsic_asm "rubble_atomic_load($0)"; }
void rubbleAtomicStore<T : __BuiltinIntegerType>(inout T v, T x) { __intrinsic_asm "rubble_atomic_store($0, $1)"; }
T rubbleAtomicRmw<T : __BuiltinIntegerType>(inout T v, T x, int op) { __intrinsic_asm "rubble_atomic_rmw($0, $1, $2)"; }
T rubbleAtomicCas<T : __BuiltinIntegerType>(inout T v, T c, T x) { __intrinsic_asm "rubble_atomic_cas($0, $1, $2)"; }

struct RubbleCpuAtomic<T : __BuiltinIntegerType>
{
    T v;
    // (A load through a non-mutating method reads a copy of `this`; the copy itself is
    // one plain read, as a relaxed load of a 32-bit word is on x86-64 and AArch64.)
    T load() { return v; }
    [mutating] void store(T x) { rubbleAtomicStore(v, x); }
    [mutating] T add(T x) { return rubbleAtomicRmw(v, x, 0); }
    [mutating] T sub(T x) { return rubbleAtomicRmw(v, x, 1); }
    [mutating] T min(T x) { return rubbleAtomicRmw(v, x, 2); }
    [mutating] T max(T x) { return rubbleAtomicRmw(v, x, 3); }
    [mutating] T or(T x) { return rubbleAtomicRmw(v, x, 4); }
    [mutating] T and(T x) { return rubbleAtomicRmw(v, x, 5); }
    [mutating] T xor(T x) { return rubbleAtomicRmw(v, x, 6); }
    [mutating] T exchange(T x) { return rubbleAtomicRmw(v, x, 7); }
    [mutating] T compareExchange(T c, T x) { return rubbleAtomicCas(v, c, x); }
}
