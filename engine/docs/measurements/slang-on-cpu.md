# The production Slang kernels on the CPU (engine-cpu)

Question (owner, 2026-12-07): can the production Slang kernels be compiled for the CPU
(Slang's C++ target), so that machines without a GPU (cloud agents, CI, laptops) can
develop and test the GPU code itself? Is that better than keeping a separate Rust
reference, and faster than running the GPU code on a software GPU (Mesa's lavapipe)?

Short answer:

- **Feasible: yes.** All 152 explicit node–beam modules build and run. The frame matches
  the Rust CPU reference **bit for bit** for every state word and every frame in three
  scenarios: one sedan at rest (60 frames), one sedan into a wall at 56 km/h (36 frames,
  393 beams bent), and two sedans head-on at 60 km/h each. This holds on 1 thread and on
  4, and with each workgroup's lanes resumed in random orders at every barrier.
- **More correct than lavapipe.** With bit-exact results on, lavapipe is *not* the
  reference bit for bit: it differs from frame 0 in the last bit. One sedan ends
  0.006 mm off; the wall ends 28 mm off; the head-on ends 534 mm off. The CPU build is
  the only GPU-free route that reproduces the reference exactly.
- **Speed.** Built at the default -O2 with the workgroups on all 4 cores
  (`RUBBLE_CPU_THREADS=4`), it is 1.3–1.4× *faster* than lavapipe on one car (58 against
  82 ms a frame) and 1.3× slower on the two-car head-on (361 against 270 ms). On one core
  it is 1.7–2.7× slower than lavapipe. It is 3–4× slower than the Rust reference. It
  starts at once, where lavapipe compiles pipelines for 16–39 s before its first frame.
- **Edit loop.** It is not faster than lavapipe after an edit to a shared kernel file.
  The time goes to Slang (slangc reruns every module that includes the file, for both
  WGSL and C++), not to the C++ compiler.
- **Debuggability is where it pays off most.** It found two real bugs in Slang's C++
  emitter (below) and a class of kernel bug: barriers some lanes skip. It gives
  `printf`, gdb and bounds checks inside a kernel, and it names the barrier each
  lane waits at.

Hardware: this cloud container, Intel Xeon @ 2.30 GHz, 4 cores, 16 GB, no GPU; g++ 13.3;
Slang 2026.19; Mesa lavapipe (llvmpipe, LLVM 20.1.2, 256-bit). Car: the **generated
sedan** (548 nodes). Frames: 1/60 s, 33 or 34 steps (`FrameClock`). Bit-exact results on.
Tests: `engine/crates/engine-cpu/tests/slang_cpu.rs`.

## What was built

- `engine-slang-build` `cpp_layout`: Slang → C++ for each module of the explicit plan,
  in a namespace of its own. It also handles three things Slang's C++ target lacks:
  - Workgroup barriers become a call into the runtime.
  - `Atomic<T>` becomes relaxed C++ atomics (`cpp_shim.slang`, `ATOMICS`).
  - `groupshared` variables become one `thread_local` copy per OS thread, zeroed at each
    workgroup's start as WGSL does.
  - The kernel sources are unchanged. Only engine-slang-build runs slangc
    (`build-architecture.md`).
- `engine-cpu`:
  - `runtime.cpp` runs a workgroup's lanes as fibers on guarded stacks. Each lane runs
    until its next barrier, so every lane reaches barrier n before any lane passes it.
  - A barrier-free kernel runs its lanes in turn on one fiber.
  - Floats are strict: no FMA contraction, and the float control words are saved with
    each fiber.
  - `RUBBLE_CPU_THREADS=n` runs a dispatch's workgroups on n OS threads.
  - `explicit.rs` replays the shared plan (`engine_exec::explicit_plan`) as the WebGPU
    and CUDA hosts do.
- Options: `ENGINE_CPU_CXXFLAGS` sets the C++ flags (default `-O2`).
  `ENGINE_CPU_CHECKED=1` adds Slang's bounds assertions on every buffer and array
  access; a C++ sanitizer can be added through `ENGINE_CPU_CXXFLAGS` (not tried yet). `RUBBLE_CPU_SHUFFLE=<seed>`
  shuffles the lanes. `RUBBLE_CPU_BARRIER_SITES=1` names the barrier each lane waits at
  when they differ. `RUBBLE_CPU_FTZ=1` flushes subnormals.

## Correctness

| scenario (generated sedan) | frames | CPU build vs Rust reference | lavapipe vs Rust reference |
|---|---|---|---|
| one sedan at rest | 60 | bit for bit, every frame | apart from frame 0 (last bit); 0.006 mm max at the end |
| one sedan into a wall, 56 km/h | 36 | bit for bit; 393 / 393 beams bent | apart from frame 0; 28 mm max at the end |
| two sedans head-on, 60 km/h each | 24 | bit for bit, both cars | apart from frame 0; 534 mm max at the end |

The CPU build also:

- gives the same state with the lanes in two random orders (wall and head-on);
- gives the same state on 1 and 4 threads;
- passes 0 non-uniform barriers in every launch (14480 at rest; 8714 on the wall).

The tests hold all of this: `slang_cpu_matches_the_rust_reference`,
`wall_frames_match_the_rust_reference_world`, `head_on_matches_the_rust_reference_world`
and `lane_order_does_not_change_results`.

### What it found

Bit for bit is a hard bar, and three bugs were found by holding the build to it. All
three are fixed on this branch.

1. **Slang's C++ prelude declares `asint(uint)` as returning `uint32_t`.** As a result,
   `asint(throttle) > 0` held for the throttle −20000 that is set after a hit, and the
   wall crash left the reference at step 28. This is the same bug as Slang's CUDA
   prelude, which `cuda_prelude.rs` already fixes. Fix: `cpp_layout` declares a signed
   `U32_asint` in each module's namespace.
2. **Slang's C++ emitter moved a `groupshared` load past a barrier.** The body-less
   barrier intrinsic reads to Slang as touching no memory. So `go = flag; sync();
   if (go == 0) break;` became `if (*flag == 0)` after the barrier, by which time lane 0
   had cleared `flag` for the next pass. The lanes then left the grouping loop of
   `explicit_beams_vv_group` at different passes, and two cars in contact were listed as
   vehicle 0 twice. The head-on then overflowed the owner room (`FL_OFFERED` past 8768).
   The WGSL output was correct. This was reproduced on a 20-line kernel
   (`go_1 = *flag; sync(); if (*flag == 0)`). Fix: the shim's barrier also writes a
   counter, so Slang keeps loads on their side of it. `__target_intrinsic` folds the
   same way. Slang's other emitters might do this too; WGSL and CUDA showed no symptom.
3. **Barriers some lanes skip** are undefined on a GPU and silent on most. The runtime
   counts each lane's barriers and reports a workgroup whose lanes passed different
   numbers (`uneven_barriers`, asserted 0). `RUBBLE_CPU_BARRIER_SITES=1` prints where
   each lane waits.

## Speed

Milliseconds per frame (median), the same frames for every route. The CPU build at
-O2 is the default build; -O1 is shown for its shorter build (75 s against 139 s from
scratch on 4 cores).

| scenario | CPU -O2, 1 thread | CPU -O2, 4 threads | CPU -O1, 4 threads | lavapipe (4 cores) | Rust reference (1 thread) |
|---|---|---|---|---|---|
| one sedan at rest | 147 | **58** | 79 | 82 | 18 |
| one sedan into a wall | 154 | **67** | 83 | 89 | 19 |
| two sedans head-on | 742 | **361** | 518 | 270 | 95–100 |

Start-up before the first frame:

- **CPU build:** none; the first frame costs what the others do.
- **lavapipe:** host set-up of 6–18 s plus 10–21 s for the first frame's pipeline
  compiles, per process: 16–39 s in all.

So in a test of a few frames the CPU build finishes first. For example,
`wall_frames_match_the_rust_reference_world` (8 frames from rest) takes 10 s in all.

Where a threaded frame goes (wall, 4 threads, -O1, 87 ms):

- self-collision pairs (`selfsplit_pairs_wide`), 16 ms;
- the self-collision list, 16 ms;
- the beam and node passes (`Wide(3)`, `Wide(7)`, `Wide(2)`, `Wide(8)`), 7–13 ms each;
- the walk, 6 ms.

Threads cut the pairs 3.1× and `Wide(3)` 2.8×, but `Wide(7)` only 1.1×: its dispatches
have few workgroups. Cost is per lane: every lane is a C++ call, and a barrier is a fiber
switch. The C++ is scalar, and Slang's C++ output is not vectorised.

### Why it does not beat lavapipe on the head-on

lavapipe runs the same WGSL but compiles it with LLVM into SIMD code that runs 8 lanes a
vector (256-bit). It also does not keep strict float order, which is why it is not bit
for bit. The CPU build runs one lane at a time with strict floats. On one car the threads
more than make up the difference. On two cars in contact, the vehicle-contact kernels
run long barrier loops in a few big workgroups, and lavapipe's 8 lanes a vector win.

## Edit to result

One edit to a shared kernel file: one character in `explicit_beams_vv_hits.slang`, which
`explicit_beams.slang` includes.

- slangc reran every module that includes the file, for both the WGSL and the C++
  builds: 147 s. Only 28 modules' C++ changed, and they compiled in 39 s at -O1, the
  other 125 kept.
- The whole build took 227 s, then 10 s for the test.
- lavapipe would pay the same slangc for WGSL, then 16–39 s of start-up per test
  process.

Other build times:

- An edit to the shim or the module wrapper recompiles all 152 modules' C++: 66–75 s at
  -O1 on 4 cores. The 2026.19 slangc took 70 s.
- With nothing changed, the build takes 0.3 s.

So the C++ compiler is not the bottleneck; slangc is. Splitting `explicit_beams.slang` so
that an edit reaches fewer modules would help both routes
(`fast-kernels-and-builds`).

## Is it worth it, and when

Worth it, as a **correctness and debugging route** beside the GPU. It is not a
replacement for the Rust reference, and it is not a faster simulator.

Use it for:

- **Developing kernel logic on a machine without a GPU.** It runs the production kernels
  and is held to the reference bit for bit, which lavapipe cannot be. A mismatch means
  the kernels are wrong (or Slang's emitter is), not float order.
- **Kernel bugs a GPU hides.** It finds barriers some lanes skip and results that depend
  on lane order (shuffle), and gives `printf`, gdb and bounds assertions
  (`ENGINE_CPU_CHECKED=1`).
- **Short tests of a few frames**, which finish before lavapipe has compiled its
  pipelines.

Do not use it for:

- Long or many-car runs (use lavapipe or CUDA on Modal).
- Timing. Its costs are not the GPU's.
- A Chrome verdict. WGSL validation still needs the Chrome check.

### The hypothesis, point by point

- *A single source of truth:* **holds.** The CPU build runs the production kernels
  unchanged. It can check them against the Rust reference, which it does not replace.
  The reference stays as the independent definition the kernels are judged against.
- *Faster than software GPU emulation:* **partly.**
  - On one car it is 1.3–1.4× faster than lavapipe with all cores, and slower on one
    core.
  - It starts 16–39 s sooner.
  - It is slower on the head-on.
  - It is not faster to iterate on after a shared-file edit, because slangc dominates.
- *Better for development:* **yes,** for the reasons above. Bit for bit against the
  reference is a sharper test than lavapipe's tolerance, and the debugging tools are
  ones no GPU route has.

## Open questions

- **Restarted frames.** Restart one frame from the Rust reference's state mid-crash, and
  the next frame differs from the reference's by 0.35 / 1.34 / 0.75 mm (frames 1–3 of
  the wall). lavapipe differs by the same amounts, and the CPU build and lavapipe also
  differ from each other by 0.1–0.4 mm. Frames run from rest are bit for bit. So the
  restart (state the snapshot does not carry) is the likely cause, not the kernels.
  `wall_per_frame_from_the_reference` is `#[ignore]` with a note until that is
  understood.
- **More speed.** Possible next steps:
  - more workgroups in `Wide(7)`'s dispatches;
  - running a barrier-free kernel's lanes in a loop the compiler can vectorise;
  - `-march=native` (results stay strict: no `-ffast-math`, no FMA contraction).
  - Making `RUBBLE_CPU_THREADS` default to the machine's cores (it is 1 now; results
    are the same bit for bit either way).
- **Scope.** Only the explicit node–beam solver (the vehicles) is built. The rigid World
  and the soft–rigid coupling kernels would need their own hosts, and the shim covers
  what they use.
- **Slang upstream.** Both emitter bugs, the unsigned `asint` and the load folded past a
  barrier, are worth reporting to shader-slang.
