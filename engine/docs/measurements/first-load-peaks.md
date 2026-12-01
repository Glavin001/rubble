# First-load peaks in Chrome (2026-12-01)

The owner's target (AGENTS.md): one physics step of 1/60 s costs at most 8 ms of GPU at its
**peak**, in WebGPU in Chrome, with self-collision on. The peak a visitor feels includes the
first seconds after the page loads. The Chrome peak gate (`tools/webgpu-profile/peak-gate.sh`,
`profiling-webgpu.md`) reports the first 8 s apart as the "first-load peak"; this note
attributes that window, removes what is plain scheduling, and says what remains.

M3 Max, system Chrome headless, release web build (`RUBBLE_WEB_PARTS="kernels world"`),
generated sedan from `vehicle_gen_rig sedan`, branch `claude/first-load-peaks` (from
`claude/vehicle-architecture` 5ed95918). "Before" is that commit's build; "after" adds the
warm-up below. Both were served from frozen copies of the page folder (`SITE=`), so one
build was measured while the other was built.

## Summary

<!-- SUMMARY -->

## How the first-load window was attributed

Measurement only (nothing the page does changes):

- `tools/webgpu-profile/pipeline-log.js`, preloaded into every gate run: every
  `createComputePipeline` / `createRenderPipeline` / `createShaderModule` and their async
  forms, with the time of the call and how long it took (an async one: until its promise
  settled).
- `profiler.mjs` logs every step call (its index, when, host ms) and the steps taken in each
  display frame, so a step's GPU time joins with the frame that took it and with any
  pipeline created in that frame.
- `peak-report.mjs` takes the worst 20 steps of the first 8 s and gives each its primary
  cause: **a** a synchronous pipeline creation in its frame (Chrome compiles it on the GPU
  process's main thread), **b** physics heavier at the start (a phase over 1.25 × its median
  after the window), **a'** an async compile in flight, **d** none of these (the steady
  cost). Catch-up is a column: see below why it is not a cause.

<!-- ATTRIBUTION -->

## (a) Pipelines compiled after the simulation started: the warm-up

**How pipelines were requested.** Two routes, both still there:

1. **The vehicles' modules** (`ExplicitBeamsGpu::compute_specs_for`): the host lists them
   for the browser, which compiles each with `createComputePipelineAsync` before the World is
   built (`warm_pipelines`, one at a time, smallest first). Modules marked `deferred` were
   compiled in the background once the page started stepping (`RUNNING`), and the paths
   that need them were gated (`pipeline_ready`): until each finished, the frames took the
   path it replaces, then switched mid-run. Deferred were the self-collision split's
   modules, the fleet's wide list, parts of the split group path, and the fallbacks.
2. **The World's own kernels** (rigid bodies, the coupling: `WgpuSim`'s `LazyKernel`s,
   about 128 on these pages) were created synchronously **at their first dispatch**: most
   in the first step, the rest in whichever step first needed them. In Chrome a synchronous
   creation returns at once to JavaScript, but its compile runs on the GPU process's main
   thread, so every command after it waits: the step's wall time stalls (and a long one
   trips the GPU watchdog in a windowed Chrome: `compute_spec.rs`, known-bugs F10).

**The fix (on by default; a UI control turns it off).** Before the first step:

- `ExplicitBeamsGpu::ahead_reachable` (a small accessor beside `prefer_self_split`; the
  planner is not touched) moves every deferred vehicle module the scene's settings can reach
  ahead of the first step. Left in the background, as before: the paths the schedule takes
  only when a faster one is off or not ready, which the warm-up makes ready from the first
  frame (the contact groups', solo and larger groups' workgroup frames, the groups' kernel
  with every pass, the split group path's member step, the fleet's plain frame, and the self
  split's own modules when self split is off).
- `warm_world` compiles the World's own kernels not built yet
  (`WgpuSim::unbuilt_specs`: the kernels in no feature group, the descriptor
  `LazyKernel::build` creates) with `createComputePipelineAsync`, four at a time, then
  creates them synchronously (`prewarm_specs`: cache hits).
- The loading card shows both stages; nothing steps meanwhile (the page's World does not
  exist to the page until they are done).
- Controls: `vehicle-lab.html` *compile every kernel before starting* (Simulation panel,
  rebuilds in place; URL `warmup=0`), `brick-ring-drive.html` the same checkbox (reloads;
  URL `warmup=0`).

What a run still creates after its first step is the gate's "pipelines created after the
first step" column.

<!-- WARMUP -->

## Identical physics

**Proven bit for bit (2026-12-01).** `tools/webgpu-profile/warmup-bitcmp.sh` runs the
8-car mountain with the generated sedan in Chrome, frame-locked (`record=1`: each step's
readback awaited, so the run does not depend on the GPU's speed), at the pages' default
arithmetic (`bitExact=0`), three times: warm-up on, off, off again. It saves the vehicles'
state at t = 2, 4 and 6 s (`vehicle-lab-record.mjs --probe --locked --ab 0 --abSaveAll`).
The saved files are not comparable byte for byte (about 1.5 MB of 20 MB differ even
between the two runs without the warm-up: scratch regions whose order is free), so they
were compared natively with `vehicle_lab --from-fixture A --compare-fixture B` (every state
word, the verdict's masking of scratch, the host state as bytes):

| t | on vs off | off vs off2 | on vs off2 |
|---|---|---|---|
| 2 s | bit for bit, host state the same | bit for bit, the same | bit for bit, the same |
| 4 s | bit for bit, the same | bit for bit, the same | bit for bit, the same |
| 6 s | bit for bit, the same | bit for bit, the same | bit for bit, the same |

So the warm-up changes when pipelines are compiled, never the results (on this scene, to
6 s: it covers the first contacts at about 3.7 s). Without the warm-up the faster paths
switch on mid-run as their modules finish compiling; that those switches are bit for bit is
the schedule's own claim, and this run agrees with it.

## (b) Physics heavier at the start

<!-- PHYSICS -->

## (c) Catch-up

<!-- CATCHUP -->

## Chrome's per-frame command cost (lab8)

Measured on the after build, `vehicle-lab.html?mode=mountain&terrain=ledges&car=gen&cars=8`
(self-collision on), steady state (from 12 s after ready, 10 s). Counts:
`tools/webgpu-profile/command-count.js` preloaded (`out/cmdcost/lab8-cmd`); thread times: a
4 s Chrome trace without the counter (`out/cmdcost/lab8-trace`).

- **Per World step** (454 steps in 10 s, 45 steps a second: the page runs behind real time):
  about 1,200 `setPipeline`, 1,184 `setBindGroup`, 1,066 indirect and 145 direct dispatches,
  20 compute passes, 58 buffer copies, 28 `writeBuffer`, 10 `submit`, 11 `createBindGroup`.
- **Chrome's GPU process main thread (CrGpuMain) is busy 967 ms of every second.** Of it:
  - decoding the page's WebGPU commands (`WebGPUDecoderImpl::HandleDawnCommands`):
    246 ms/s, 4.1 ms a display frame, about 5.4 ms a World step;
  - `Queue::Submit`: 41 ms/s (0.7 ms a frame);
  - waiting in `SwapBuffers` → `IOSurfaceImageBacking::WaitForCommandsToBeScheduled`:
    694 ms/s, a blocking wait for the GPU before the frame is presented.
- **Does it delay the step?** Not in the step's GPU time: the timestamps are written on
  the GPU around the passes, and the decode runs before them. In wall time, yes, by
  inference: the one thread that decodes the next step's commands is the thread blocked in
  the swap wait, so decode, submit and that wait run in series on CrGpuMain, which is
  saturated (97 %), while the GPU's own work is about 630 ms a second (45 × 14 ms) plus the
  drawing. Cutting decode work shortens that serial chain; it cannot lower a step's GPU ms.
  The page's own JS stays small (world.step about 0.4 ms a frame).
- **What a lossless cut would remove:** at about 3.3 µs of decode per command (246 ms/s over
  about 74,000 calls a second), each 1,000 calls a frame left out is about 3.3 ms a second.
  How many `setPipeline` / `setBindGroup` calls repeat what the pass already has set is
  measured by the counter's `setPipelineSame` / `setBindGroupSame` (see below); the
  `createBindGroup` calls (11 a step) are new objects each step, which a cached bind group
  would remove.

## The gate's coverage

<!-- GATE -->

## What remains, and why

<!-- REMAINS -->
