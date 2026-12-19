---
name: analyzing-performance-scaling
description: One command that measures how Rubble's cost scales (more bodies, more contacts, fewer awake bodies, more vehicles apart, head-on and piled up), splits every step by where its GPU time goes, and writes ranked findings with the 60/120 Hz frame budget. Use to decide what to optimize next, to check headroom for real time, after merging main, or before and after a performance change (--compare).
---

# Analyzing performance scaling

`profiling-gpu-time` explains one step. This skill shows how the cost **grows**, and why, across
the scenarios that matter. Then `improving-gpu-performance` turns a finding into a change.

## Run it
From `engine/`, on the Mac, with nothing else on the GPU (`gpu-safe-runs`):

```bash
tools/perf-scaling/run.sh [--tag TAG] [--compare OLD_TAG] [rigid] [settle] [cars] [vehicles] [cuda]
```

- **Time:** about 4 to 5 minutes for all four sweeps. Each GPU job takes the GPU lock itself
  and is killed after 150 to 300 s; do not wrap the script in `with-gpu-lock.py`.
- **Order:** run it in the background and wait on its PID.
- **Missing vehicle states** (`out/scenario-matrix/kit_midsize/ROW.fx`) and the Vehicle Kit midsize sedan are made
  on the first run.
- **Re-render without the GPU:** `python3 tools/perf-scaling/analyze.py out/perf-scaling/TAG [--compare out/perf-scaling/OLD]`.

## Outputs
Everything goes to `out/perf-scaling/TAG/` at the repository root.
- **`insights.md`:** read it first. It holds:
  - the top findings, computed from the numbers;
  - the frame budget table;
  - the rigid breakdown, the colour tail and a fitted cost model;
  - the settle sweep, the car waves and the vehicle table;
  - failures, and the comparison table when `--compare` is given.
- **`report.html` / `report.png`:** the stacked charts for each sweep, plus:
  - the biggest rigid scene by kernel group, with its colour solve dispatch by dispatch
    (red: too small to fill the GPU);
  - with `--compare`, before-and-now bars for every scenario, red past the noise band.
- **`data.json`:** every number. The raw runs are in `metal/` and `vehicles.log`.

## A/B a switch in Chrome on ONE trajectory
The peak gate runs the pages' default fast-arithmetic setting. There a switch that is
lossless is still not bit for bit (last-bit rounding differs), so "off" and "on" runs drift
onto two different crashes after the first contacts, and each repeats exactly. Comparing
them compares two piles, not two kernels: a levels fix once looked 2 ms slower at the
32-car median this way and was 13–18 % faster on the same run.
- **Judge a switch with bit-exact results on both sides:**
  `EXTRA_QUERY=bitExact=1` against `EXTRA_QUERY='bitExact=1&<switch>=1'`, twice each.
- **Or from one held state:** `tools/vehicle-lab/run.sh --probe --locked --ab MASK
  --abProfile WARM,FRAMES` times both sides per dispatch inside Chrome
  (`WebWorld.explicitProfileAb`).
- **Use the fast-setting gate for the absolute verdict** (what a visitor runs), never for a
  before-and-after of one switch.
- Bit-exact runs are slower than the fast setting (32 cars: 39 against 33 ms median), so
  never mix the two in one comparison.

## What each sweep isolates
| Sweep | Varies | Holds | Host |
|---|---|---|---|
| `rigid` | bodies, 1k to 110k (11 scenes) | – | native Metal, phases plus kernel replay |
| `settle` | Box Pile 32k: contacts 256 → 130k | awake bodies | same |
| `settle` | Brick Ring 28k: awake 28k → 0.6k | contacts | same |
| `cars` | cars parked apart, 1 to 256 | surface contact off | native Metal (the unsplit path) |
| `vehicles` | apart / head-on (surface contact **on**), piled up (pile2/8/32, **off**), plus `drive` and `bricks` (one sedan, **off**) | – | wgpu on Metal (the lab's split path) |
| `cuda` | the same 16 rows, then the World's step for drive, bricks, rocks | – | Modal T4 via `run.sh --cuda perf=0` and `--world --cuda` |

**The `cuda` sweep** (`run.sh --tag T cuda`, name it: `all` leaves it out):
- Writes `vehicles-cuda.log` (per-kernel split) and `world-cuda.log`; `analyze.py` adds a Mac-against-CUDA table and chart (kernel names mapped to the same categories by `ccat()`).
- Needs Modal set up. `COUNTERS=1` in the environment adds hardware counters (about 11 cents a row: name few rows).
- Makes missing states and portable fixtures on the Mac first. `matrix.py --make-portable` must not be wrapped in `with-gpu-lock.py` (`vehicle_lab` locks itself; it would deadlock).
- The first build of a worktree on Modal takes about 6 minutes; the script retries within the 5 minute cap, since the build goes on remotely.
- Cost: cents per run (about 2 cents for all rows). A T4 against the Mac's GPU through other hosts: directional, compare shares.
- `World` rows are only the scenario rows (3 to about 60 rigid bodies), not rigid-scale scenes.

## How to read it
- **Budget:** the cost of 1/60 s of simulated time against 16.7 ms.
  - Headroom means at most 50 % of that, at the peak moment, not on average.
  - At 120 Hz a vehicle frame simulates half as long, so its share is the same.
  - A rigid scene stepped once per 120 Hz frame has double the share.
- **The four kinds of cost** (colour them this way when you explain a chart):
  - **Serial waits:** many dependent dispatches, each too small to fill the 40 cores. The
    colour tail and the vehicle `split levels` are examples. Measure before merging them:
    - Removing a launch saves only about 4 µs.
    - A small dispatch usually costs the latency of one element's dependent chain
      (22–41 µs for one body's solve), which fusing does not remove.
    - Fusing the rigid colour tail was measured and does not help
      (`docs/measurements/primal-tail-colours.md` on `claude/primal-tail-colours`).
    - The levers are fewer rounds, or a shorter chain per element.
  - **Data movement:** `*copy*` kernels. On the product path (`WgpuSim`) resting pairs keep
    no rows already; `MetalSim` and CUDA carry them, so their copy and sleep numbers
    overstate the product's (`docs/resting-contact-store.md` on `claude/resting-store-design`).
  - **Real work:** big colours, dual solve, the car step at scale. Fix with better
    algorithms or occupancy; take an Xcode capture first.
  - **Host:** encode and poll time, seen in the browser harness.
- **Vehicle dispatch labels.** Read them right:
  - `explicit self step` (and CUDA `selfsplit_member_vv`) is each car's **whole step** in
    the self-collision split mode. It is not the self-collision tests, which are
    `self walk`, `self pairs` and `self members' hits`.
  - `split member` is a grouped car's whole step.
  - `split levels` is car-against-car resolution.
  - `fleet *` and `vv *` are car-against-car tests.
  - The mapping is `vcat()` in `analyze.py`. Fix it there when labels change.
- **Steps, not slopes.** Vehicle cost is flat while new cars fill idle cores, then jumps by
  a wave. A jump at the first step (1 → 2 cars) is a path change; trace it
  (`improving-gpu-performance` §1).
- **Limits of the numbers:**
  - A vehicle row whose `timing inflation` is over 30 % has an approximate split: timing
    each pass changed its shape. Trust its total, not its shares.
  - Kernel replay times each dispatch alone with cold caches, so their sum exceeds the
    step. Read shares.
  - Native rigid steps are not reproducible run to run. Two runs of one commit differed by
    5–18 % (60 % for a pile's first steps), while the vehicle rows agreed within 2 %.
    `--compare` marks rigid rows only past 20 %. Confirm a rigid change with a second run,
    or with `metal-profile.sh` on that scene.
- **A failure is a finding.** For example, Box Pile 32k overflowed its capacity
  (`flags=0x100`) at step 400 once on 2026-11-30, but not on the next run; and native Metal
  cannot run convex hulls. Report it. "Every body sleeps" is a skip, not a failure.
- **The fitted model** (fixed ms + ns per awake body + ns per contact) is a rough guide
  across scene shapes, not a prediction.

## Baseline (2026-11-30, M3 Max, `main` e7741257)
| Scenario | ms | Biggest cost |
|---|---|---|
| Brick Ring 110k step | 8.6 | contact copies 30 %, primal 31 % (tail 0.9 ms) |
| 100k Grid step | 9.7 | primal big colours 50 % |
| Brick Ring 28k, 98 % asleep | 1.9 (3.4 awake) | its contacts are still processed |
| 1 sedan, surface contact on (apart1) vs off (`drive`) | 6.5 vs 3.2 | car step (the bare `cars 1` 0.68 is another, parked car: not comparable) |
| 32 cars head-on | 27.8 | car step 89 %; resolution 0.8 ms |
| 32-car pile-up (mountain row, surface contact off) | 56.7 | `split levels` 58 % |
| 256 cars apart, bare | 7.2 | car step, in waves |

## The verdict is Chrome's peak
The target is the **peak** physics step at most 8 ms (120 FPS) in WebGPU in Chrome, not a
median and not a native-Metal number. The sweeps above find where the cost is; this gate
says whether it is real time.

```bash
tools/webgpu-profile/peak-gate.sh [--tag TAG] [--compare OLD_TAG] [--repeat N] [--warm-cache] [SCENARIO...]
```

- **Scenarios:** ring 110k with one car (sleep off, and as shipped with sleep on); the
  mountain lab with 8, 20 and 32 Vehicle Kit midsize sedans; the derby with 8 and 32; the
  authored-sedan 8-car row as the 2026-11-30 baseline; the late rows when named.
- **Time:** about 1.5 minutes a scenario (a late row several). Each is a headless-Chrome
  job with its own kill timer (300 s, late rows 600 s), one GPU-lock hold per scenario; do
  not wrap the script in `with-gpu-lock.py`. Run it in the
  background and wait on its PID. Needs the release web build (`profiling-webgpu.md`).
- **Output:** `out/chrome-peak/TAG/{summary.json,table.md}`. Per scenario: GPU ms per step
  (median, p90, p99, **max**), steps over 8 ms, the worst step's time and phase split, JS ms
  a frame and its top span, and a verdict. First-load steps (pipeline compiles) are a
  separate "first-load peak" column, never folded into the verdict.
- **Read the max, then the worst step's phase.** A pass needs max at most 8 ms; "FAIL: peak
  only" means p99 is fine and a few spikes break it. Compare the phase's value in the worst
  step with its median to see whether a spike or the steady state is the cost.
- **Use it as the test:** run it before and after a change with `--compare OLD_TAG`. A
  change that lowers a median but not the max has not moved the verdict.
- **Check the configuration column first.** It is read from the page's World, not the URL:
  every car's self-collision (nodes, triangles), surface contact, vehicle and rigid sleep,
  bit-exact, perf flags. A row with self-collision off fails (`FAIL: SELF-COLLISION OFF`,
  exit 4): it is a bound for analysis at most, never the verdict.
- **Repeat it:** `--repeat 3` gives each scenario's spread of median and max; one run's max
  is noisy (the ring row sits on the 8 ms line).
- **First load is part of the peak a visitor feels.** The first-load column has its own
  table: what the worst 20 steps of the first 8 s paid for (a synchronous pipeline in the
  frame, catch-up, physics heavier at the start, an async compile in flight), and the
  pipelines created after the first step (should be 0 synchronous with the pages' warm-up).
- **Late moments:** `lab20-late` (t = 25–30 s) and `lab32-late` (t = 15–20 s) run
  frame-locked to a simulated time and time every step there; name them (or `LATE=1`), since
  they take several minutes each.
- **One lock hold per scenario** (with its repeats), so a hold stays near ten minutes and
  other sessions' jobs run between scenarios. Queue the gate in the background and do other
  work; never wait on the lock. A before/after pair split across two holds is still a clean
  pair (nothing else runs during a hold).
- **Contamination:** a row with another headless Chrome running during it (an orphaned
  harness browser, a job outside the lock) is invalid and left out of the repeat spread.

## Going deeper on a finding
- **One rigid scene:** `scripts/metal-profile.sh --scene "rigid:NAME"` gives the replay's
  per-dispatch table. Add `RUBBLE_CAPTURE_STEP=N RUBBLE_METAL_DEBUG_LIB=1` for the limiter
  and per-line cost in Xcode.
- **One vehicle row:** `PROFILE_SPLIT=1 tools/scenario-matrix/run.sh perf=0 ROW`.
- **CUDA:** add `--cuda` after `matrix.py --make-portable ROW`.
- **Browser:** `tools/webgpu-profile/run.sh` (JS, Dawn and the GPU per frame).
- **Extending the sweeps:** add scenes or rows to the lists in `run.sh`. Keep every insight
  computed in `analyze.py`, never typed by hand, so it stays true when the numbers move.
