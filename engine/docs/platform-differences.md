# What differs between platforms, and why

Rubble has one set of kernels (Slang) and one Rust implementation, on every platform:

- **Kernels.** `engine-kernel-manifest`'s `world.rs` lists the World's, and every Slang file
  in `stress-oracle/crates/stress-gpu/shaders` with an entry point is the stress solver's.
  engine-webgpu builds the list to WGSL (Chrome runs it as it is, wgpu turns it into Metal's
  or Vulkan's language); engine-cuda-device builds the same list to CUDA.
- **Host code.** Everything (World, the fracture, the scorecard, the films, their tests)
  is written against `wgpu::Device`. `engine-gpu` is the one place that picks which device
  that is (`RUBBLE_GPU=cuda|metal|vulkan|gpu|nvidia|software`; in a page
  `globalThis.RUBBLE_GPU`).

So a new kernel is one line in the list and a new feature is ordinary World code: neither
says anything about a platform.

This table is everything that does. `python3 tools/build-time/check.py` (CI) fails when a
file names a platform and is not here, or names one on more lines than its row allows, and
when a row is no longer true. `all`: the file or directory is a platform's own.

| Where | Lines | What, and why |
|---|---|---|
| `crates/engine-cuda-device/` | all | CUDA as a wgpu device: memory, launches, mapping, timestamps, the kernel library. wgpu has no CUDA. No physics |
| `crates/engine-gpu/` | all | Picks the device. The only place that does |
| `crates/engine-webgpu/src/metal_interop.rs` | all | An app's own Metal device and buffers shared with the World (the C library on macOS and iOS). Nothing shared depends on it |
| `crates/engine-ffi/` | all | The C library's entry points for that, and its older `metal` feature |
| `crates/engine-webgpu/src/gpu.rs` | 1 | Metal: wgpu's forced loop bound left out of the rigid kernels, 2 to 3 % of a step, the same results bit for bit (`RUBBLE_RIGID_SHADER_CHECKS_OFF=0` puts it back; vehicle-perf-first-principles.md 8.49) |
| `crates/engine-webgpu/src/explicit_beams_gpu.rs` | 2 | The same for soft-body vehicles' kernels, and a mention of WGSL's entry attribute |
| `crates/engine-webgpu/src/lib.rs` | 1 | The macro that adds the Metal interop module on Apple systems |
| `crates/engine-webgpu/src/wgsl_loop_cap.rs` | 1 | Browsers: every loop of the WGSL is capped, so that a kernel that never ends cannot take a machine down |
| `crates/engine-webgpu/src/bin/gpu_adapter.rs` | 1 | A diagnostic of a WebGPU adapter |
| `slang/physics/atomics.slang` | all | WGSL has atomic types, the others atomic operations: one set of macros. World uses the WGSL form on every platform |
| `slang/kernels/` | all | `ENGINE_WGSL` is the World's memory layout (at most 10 storage buffers a kernel, Chrome's limit), which World uses on every platform. Without it: the older Metal host's layout (`engine-metal`) |
| `stress-oracle/crates/stress-gpu/src/gpu.rs` | 4 | Metal: the stress kernels from Slang's own Metal output when the host opens the device with it. `STRESS_GPU_SHADERS=wgsl` switches to the shared path |
| `stress-oracle/crates/stress-gpu/shaders/common.slang` | 22 | WGSL asks for a proof that every thread of a group takes the same branch before a barrier (`workgroupUniformLoad`); the others need none. Metal: a cheaper barrier with the same ordering. A word another group is about to write (`load_shared`, `store_shared`): Apple's GPUs answer an atomic load from a cache for as long as the launch lasts, so it is read and written with a read-modify-write; on CUDA a volatile load is as good and cheaper. CUDA: a record nothing writes meanwhile may stay in the data cache (`load_fixed`). CUDA leaves a warp's threads apart after a loop they went around a different number of times, up to the next barrier, and runs what follows once for each party: `threads_together` is its `__syncwarp()`, and nothing on the others (T4, `house_ball_ram`'s window: 25,200 cycles a substep against 32,600 without it, bit for bit the same) |
| `stress-oracle/crates/stress-gpu/shaders/coupling.slang` | 4 | The same proof |
| `stress-oracle/crates/stress-gpu/shaders/blast_native.slang` | 2 | The same proof |
| `stress-oracle/crates/stress-gpu/shaders/blast_native_wide.slang` | 2 | The same proof |
| `stress-oracle/crates/stress-gpu/shaders/blast_common.slang` | 4 | A sum over a group: SIMD-group sums on Metal, a fixed tree elsewhere; WGSL's read of it is a barrier, elsewhere the barrier is written out |
| `stress-oracle/crates/stress-gpu/shaders/world.slang` | 17 | The same sum in the stress lab's solver, a pair's contact points shared out over a SIMD group on Metal, and an atomic OR where the target has one on a plain field |
| `stress-oracle/crates/stress-gpu/shaders/joint.slang` | 9 | Metal's fast divide, square root and power in the joint law (a few ulp) |
| `stress-oracle/crates/stress-gpu/src/bin/stress_gpu_latency.rs` | 5 | A latency measurement in WGSL |
| `stress-oracle/crates/stress-rubble/src/render.rs` | 7 | Drawing (films): vertex and fragment shaders. CUDA does not draw |
| `stress-oracle/crates/stress-rubble/src/fx.rs` | 4 | Drawing: dust particles |
| `stress-oracle/crates/stress-viz/` | all | Drawing: the CPU reference's viewer |
| `crates/engine-cuda/` | all | The older CUDA host. Soft-body vehicles only run on CUDA through it |
| `crates/engine-metal/` | all | The older Metal host (rigid bodies and soft-body vehicles without wgpu). World does not use it |
| `crates/engine-scenes/` | all | That host's benchmarks |
| `crates/engine-viewer/` | all | That host's viewer |

Everything that is to hold on one platform runs with one command, `tools/platform-tests/everything.sh
PLATFORM`: the shared tests, the scorecard and held-out hits against the T4's kept results, the
destruction matrix, a film's loads, forces and the inside of its hit, and with `BASE=REF` the
rigid scenes against a commit. GitHub's Macs run it in parts: the tests on a pull request
labelled `platforms` (`.github/workflows/platforms.yml`), the rest when one is given the label
`platform-scorecard` (`platform-scorecard.yml`). Those are in Chrome; `platforms-metal` and
`platform-scorecard-metal` are the same natively on Metal.

What a browser cannot do as a native program does (block on a result, read a file) is
`cfg(target_arch = "wasm32")` in the host code, behind `engine-gpu-wait`; it is no
difference between GPUs. The shared tests run in Chrome as they are, too
(`tools/platform-tests/run.sh chrome`: `crates/engine-world-web-tests` gives `#[test]` and
`println!` their meaning in a page). So do the tools: the scorecard's program, the
destruction matrix and the film's simulation are compiled into the same page from the files
the native programs are built from, and `tools/platform-tests/chrome.py BUILD TOOL ARGS...`
runs one with its arguments, its lines and the files it writes.

## Faster paths

A platform's faster path is an extra: the shared version runs everywhere, a switch goes back
to it, both give the same results within a tolerance set beforehand, and its gain is
measured. One without a measured gain goes.

| Path | Switch to the shared version | Same results | Gain |
|---|---|---|---|
| Metal: no forced loop bound | `RUBBLE_RIGID_SHADER_CHECKS_OFF=0` | bit for bit, 11 scenes | 1.7 to 3.3 % of a rigid step (M4 Max) |
| Metal: Slang's own Metal library for the stress kernels | `STRESS_GPU_SHADERS=wgsl` | the parity suites' tolerances | measured on a Mac (stress-gpu's PLAN.md) |
| CUDA: indirect launches without a host wait | `RUBBLE_CUDA_INDIRECT=host` | bit for bit, 16 of 17 rows of the destruction matrix (T4, 60 to 250 frames); `wall_row2_ball` breaks 693 joints against 694, and with strict floats that too is bit for bit | the host's way takes 1.5 times the GPU time at the median (1.3 to 2.3), 0.5 to 9.3 ms more a frame |
| CUDA: the strike window's kernels divide as WebGPU and Metal do (`engine-cuda-device/build.rs` `GPU_DIVISION`) | built with `ENGINE_CUDA_DIVISION=exact` | the four window rows of the destruction matrix break the same joints into the same pieces, but `wall_row2_ball` (690 joints and 230 pieces, 690 and 233 with nvcc's division; 702 and 239 with strict floats) | the worst step on the T4: 23.7 ms against 27.3 (`wall_row2_ball`), 13.6 against 16.2 (`wall_ball_ram`), 21.4 against 23.6 (`house_ball_ram`), 22.3 against 25.4 (`tall_wall_ball`) |

CUDA had SIMD-group sums of its own in the stress solver too. Measured on the T4 (2026-12-30):
the same results bit for bit and no gain (2.70 ms a frame against 2.60 with the shared sum,
5.06 against 5.06), so they went.
