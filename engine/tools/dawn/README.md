# The web World on Dawn (Chrome's WebGPU) on Modal

`engine/tools/dawn/run.sh` runs the pages' physics, the same World wasm and JS the pages
ship, in Node with Dawn on a Modal T4. Dawn (with its WGSL compiler, Tint) is Chrome's
WebGPU implementation. The harness (`world_ab.mjs`, every option in its header) is a page
without its drawing:

1. Build the page's World: the vehicle lab's mountain (`--page lab`), its demolition derby
   (`--page derby`), or the brick ring drive (`--page ring`: 110,440 bricks, the page's
   scripted drive `?auto=1`), with the Vehicle Kit midsize sedan by default (`--car kit_midsize`) or the explicit authored regression
   (`--car sedan`), bit-exact results on (`--bit-exact 1`, the default; the pages ship 0).
2. Step it through moments (`--at 400,800,1100`, World steps of 1/60 s).
3. At each moment, same-state A/Bs (the vehicles' frames from one snapshot both ways, every
   state word compared): `--ab MASK` (perf word), `--ab2 MASK` (second perf word),
   `--ab-sched selfsplit|wide|widelist|groupsplit|widefused`, `--ab-cpl-bits MASK` (the
   coupling header's test bits), `--ab-sides '[A, B]'` (any two settings); `--hash` (each
   car's state hashed, for two builds of a deterministic scene).
4. The GPU time of every step from the World's timestamps: median / p90 / p99 / max per
   window between moments, the worst step's phases, every step in the RESULT
   (`compare.py` pairs two RESULTs step by step).
5. Fails loudly (exit 3): device loss, an uncaptured GPU error (Tint's validation
   included), a step not back within `--step-timeout-s`, `runConfig.coldPipelines` not
   empty, explicit errors.

```bash
# one run (engine/out/dawn/TAG.json, log on stdout); --bundle reuses a built bundle
engine/tools/dawn/run.sh --tag r1 -- \
  --page ring --car kit_midsize --at 400,800,1100 --ab-sched wide --max-compile-s 60
# several runs at once, each in its own container, each capped (DAWN_CAP 590 s, alarm 660 s)
engine/tools/dawn/batch.sh BUNDLE engine/tools/dawn/runs/alternate.txt [TAG_SUFFIX]
# this tree's bundle name without running anything
engine/tools/dawn/run.sh --build-only
```

Use a fresh kit bundle for these runs. The former `--car gen` measurements
below describe the earlier sedan. Keep them separate from current kit results.

### Timing a switch: alternate within one run

**Two runs on Modal's T4s are not comparable.** Two runs of the same bundle, setting and
driver (620.70.06) differed by up to 1.6x in GPU ms a step (ring, generated sedan: medians
48.4 against 37.7 ms; wall 449 against 187 s): other hosts, other clocks. A ratio between
two runs, or two builds, is noise at ±30 % and more.

`--alternate '[A, B]'` runs two lossless settings in turn in one process (steps A B B A;
`world.setExplicitSide`) and reports B's GPU time over A's per window, for the whole step and
the car's `explicit_frame`. With bit-exact results on both sides compute the same states, so
the groups compare like with like. `--alternate-block N` makes each A or B a run of N steps,
for a switch whose work carries between steps (kept lists, hoisted detection).
`runs/alternate.txt` has the rungs' lines. Each number is **T4, Dawn, directional**: a
ratio between two settings, never "the Chrome number".

### What is and is not deterministic

- The vehicle lab (mountain) and the derby: two runs of one bundle give identical per-car
  state hashes (mountain 20 cars at steps 120 and 420), so two builds compare by hashes.
- **The brick ring is not deterministic run to run after the impact** (generated sedan,
  impact at step 408): two plain runs of one bundle have identical car state at step 400
  and different at 800 and 1100 (three runs). On the ring only same-state A/Bs prove
  anything; a two-build hash compare there means nothing.

## The rungs (2026-12-02, integration 37617ec66, driver 620.70.06)

Full results, commands and what is inferred: `engine/docs/measurements/dawn-rung.md`.
Every A/B passed Tint's validation with no device loss, no explicit error and no cold
pipeline. Ratios are B over A, **T4, Dawn, directional**, from in-run alternation.

| Rung | Same-state verdict | T4 ratio (`explicit_frame` sum) |
|---|---|---|
| 2a fleet hoist (`--ab2 1`) | bit for bit: derby 20 @300, mountain 20 @120/420, pile 8 @840 | 0.98–1.01 (neutral) |
| 2b self split, coupled (ring) | bit for bit: generated @400/800/1100, authored @650/800/1100 | gen 0.70, authored 1.01–1.02 |
| 2d coupled-wide (ring) | bit for bit at the same six moments | gen 0.50 vs self split, 0.36 vs frame kernel; authored 0.41 / 0.43 |
| 2e slot table (two builds) | identical hashes: mountain 20 @120/420, pile 32 @180/300 | not resolvable across runs |

2c (coupling-hit bit) and item 3 (main against integration) were skipped by decision.

## Why Dawn in Node, not Chrome

Headless Chrome gets no WebGPU adapter on Modal. The sandbox (gVisor) exposes
`/dev/nvidia*` but no `/dev/dri`, and Chrome's GPU process logs
`drmGetDevices2() has not found any devices`. Five flag sets failed the same way:
ANGLE/Vulkan, in-process GPU, dev-shm, GL disabled, Graphite.

Dawn's Node bindings (the npm `webgpu` package) enumerate Vulkan devices directly. They
report `nvidia / turing / tesla-t4` with `subgroups` and `timestamp-query`.
NVIDIA's Vulkan library needs `libx11-6 libxext6 libegl1` in the image.

## How a run works

- **The build happens on Modal:** `remote_build.sh --web` (the release web build's kernels
  and World parts, kernels embedded, as the pages ship), plus the Vehicle Kit midsize sedan from the
  tree's code.
  - The bundle is stored by content.
  - A web build whose sources and settings are unchanged is reused without a build call.
    Rebuilding took 330–360 s even with nothing changed.
- **The run happens on a T4** (`dawn_run.py`), Node 22 (Node 24 crashed in V8 on load).
  Output streams live, including each kernel's compile as the lab reports it.
- **Kernels compile once per driver.** The NVIDIA driver's shader cache lives on a Volume
  (`rubble-dawn-caches`) and is committed every minute, so preemption or a time limit
  keeps finished compiles.
- **Harness options:**
  - `--max-compile-s S` stops a run as soon as any kernel compiles longer than S, naming
    the kernel and the driver. A timing run then costs cents, not a cache fill.
  - `--wait-cap S` bounds the wait for deferred kernels.
  - `--gpu-timing step|phases` sets the World's GPU timestamps (default `step`).
  - `--dawn-features a,b` passes Dawn toggles.
- **Limits:** `DAWN_CAP` (default 900 s) is enforced by a timer. The container's own limit
  is 1,800 s.
- **Local packing:** `--web DIR --car DIR` packs an existing local build instead of
  building on Modal.

## Measured (2026-11-24, T4, main at 8e4377ac, the generated sedan)

**Correctness.** `explicitAb` with `PERF_HIT_FB` (mask 1), 10 or 20 frames of 34 steps:
bit for bit on both drivers seen, 610.57.04 and 620.70.06, in every run.

**Compiles, through Dawn on NVIDIA's Vulkan driver.** Cold means a driver's empty cache;
warm means from the Volume:

| Kernel | Cold | Warm |
|---|---|---|
| `explicit_beams_split_group_wide` (deferred) | 766 s, 942 s | 0.6 s |
| `explicit_beams_split_member_wide` (deferred) | 483 s, 548 s | 1.2 s |
| `explicit_beams_contact_wide_nosurf` | 178–205 s | 0.85 s |
| `explicit_beams_wide_nosurf` (deferred) | 152–178 s | 0.74 s |
| `explicit_beams_solo_wide_nosurf` | 148–172 s | 0.84 s |
| `explicit_beams_split_grouplevels_wide` (deferred) | 106–121 s | — |
| `explicit_beams_selfsplit_list_wide`, `selfsplit_member_vv_wide` (deferred) | 84–114 s | — |
| The lab, before the deferred kernels | 346–433 s | 6.3–10 s |

- **Cold, every kernel the lab uses took about 25–30 minutes, per driver version.** Modal
  mixes at least two, and one host compiled a kernel 80× slower than another (`wide_hits`:
  33 s against 0.4 s).
- **The same applies to Chrome on Linux with NVIDIA,** which also compiles WebGPU through
  this driver. A first visit there could wait over 15 minutes for the split kernels. CI's
  first-load compile check (`compile_cost.py`, capped at 10 s) doesn't predict this driver.

**Frame time.** 2 cars, mountain, t ≈ 0.5 s, 30 frames:
- **The GPU's own time a frame** (the World's timestamps): **81 ms**, of which
  `explicit_frame` is 79 ms.
- **Wall time a frame:** 415–1,100 ms between runs.
  - The roughly 850 ms more than the GPU is Node plus Dawn: submission, readback
    callbacks, and the step loop polling each macrotask. It isn't what Chrome adds, so use
    the GPU time.
  - Process CPU time is not a host cost here: the loop spins while it waits.
  - Skipping Dawn's validation (`skip_validation`) did not lower wall time.

**Not covered.**
- A like-for-like comparison with CUDA: the same scene moment, from a portable fixture.
- Why Node plus Dawn adds hundreds of milliseconds a frame (Dawn's Node event pumping is
  in its native code).
- Rows other than two cars on the mountain.
