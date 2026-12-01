# Vehicle sleep in the lab and the derby, against the Chrome peak gate (2026-12-01)

Branch `claude/vehicle-sleep-lab` (from `claude/pile32-levels-chrome`). The question: does
vehicle sleep (`explicit-vehicles-in-world.md` §10, an explicit engine-wide setting the owner
approved in 2026-11) bring the lab's mountain and the derby closer to the owner's target, one
physics step of 1/60 s at most 8 ms of GPU at its PEAK in WebGPU in Chrome, and should those
pages ship with it on. Every number is on the generated sedan (`out/gen/sedan_new`, made from
this branch's generator), surface contact off (the page's default on the mountain and in the
derby), Apple M3 Max, the GPU shared with other sessions' jobs through the lock.

## Decision

**Do not turn vehicle sleep on in the lab's mountain or derby pages.** Defaults unchanged.
In the peak gate's 28 s window (8 s first load + 20 s measured) at the engine's thresholds
(0.25 m/s, 0.1 mm, 1000 steps) no car on the mountain (8, 20, 32 cars) and none in the
32-car derby falls asleep; in the 8-car derby one car does, the idle player car (car 0,
which nobody drives in the headless gate; a real player drives it). Thresholds up to
15 m/s, 400 mm (60 times the default speed, 4000 times the reach) sleep nothing on the 8-car
mountain either. Sleep cannot move the PEAK, which is a moment when the cars are crashing,
and it does not move the median: no row changes verdict, and no row has a step under 8 ms
with it on or off. With nobody asleep sleep costs 0 to 1 % natively; in Chrome the
mountain rows move 0 to 1.5 % and the derby rows within their rounds' spread (the 8-car
derby's medians up to 2 ms, unresolved by two rounds a side: §2a).

Where sleep does pay (cars parked or at rest on level ground, e.g. the flat arena, the
crash town's parked cars), it pays fully: a sleeping car costs about 0.002 ms a frame, and
with every car asleep the World skips its step (0 ms). That is the large-world default
(`ExplicitVehiclesDef::sleep`, on) and stays so.

By `deciding-tradeoffs`: sleep is a lossy setting the owner accepted with measured
thresholds; turning it on in these pages buys nothing measurable and adds a small cost and
a visible-in-principle freeze, so the rule "lossless speed-ups first; one with no measured
gain is not kept" decides it. No question for the owner.

## 1. What exists

Verified by reading the code on this branch and by the tests below.

| | |
|---|---|
| Rule | `engine_softbody::explicit_sleep` (CPU reference) and `slang/kernels/explicit_beams_sleep.slang` (GPU), one arithmetic: a car is *moving* if any node's velocity component exceeds `speed` after any step of the frame; else *displaced* if any node is farther than `reach` from its anchor along an axis (anchor = positions when the still stretch began); still count grows by the frame's steps otherwise; a solo car sleeps at `dwell` steps; a contact group (overlapping frame bounds) sleeps together when every member has reached it. Defaults 0.25 m/s, 0.1 mm, 1000 steps (0.5 s). |
| Wake | a contact group with an awake member (another car's bounds overlapping, before contact: measured 2.4 m before at 52 km/h below); the World's coupling plan finding a moving rigid body among the car's proxy candidates; host writes: a changed drive input, velocities written, the grab, `wake(v)`. |
| Asleep | not stepped at all, step counter stands; resumes bit for bit from its state at sleep. |
| Paths | every path the browser runs: a car's own step a dispatch (self-collision split, with and without vehicle contact), contact groups across workgroups (split group path), self-collision's walk and pairs, the fleet-wide contact front (a sleeping car is no one's partner), and the fleet-wide ("wide") passes for a lone car. The awake list (`explicit_beams_sleep_list`, one workgroup a frame) sizes the split dispatches over the awake cars. |
| Not with sleep | `vv_wide` (cars apart on the fleet-wide passes) stands down with sleep on (`FramePlanner::vv_wide`): the wide passes step every car in step and a sleeping car's step count stands. In a browser `vv_wide` is off by default anyway (`explicit_vv_wide_gpu::default_on`: native only, up to 8 cars), so Chrome's schedule is the same either way; natively the runs below set `RUBBLE_VV_WIDE=0` to match Chrome. The wide passes with sleep run for a lone car only (`FramePlanner::is_wide`). |
| Lossless while awake | yes: `explicit_sleep_gpu::sleep_off_and_awake_vehicles_are_bit_for_bit` (pass, below); and here every 28 s 8-car mountain run with sleep on at four thresholds (nobody asleep) ends at the sleep-off run's final node positions to 0.0 mm and its energy to the joule (−24,559.415 kJ both). |
| On in the pages? | Off. The lab page has the control: "vehicle sleep" with its three thresholds (`vehicleSleep`, `sleepSpeed`, `sleepReach`, `sleepDwell`), live, default off (`LabOptions::vehicle_sleep` false); the derby is the same page. URL parameters set it (the page reads every control from the URL), so `peak-gate.sh` runs it with `EXTRA_QUERY=vehicleSleep=1` (now documented in the script's header). The gate's rows run with it off. |

## 2. What it buys over the gate's window

### Natively (`tools/vehicle-sleep/native-window.sh`)

`vehicle_lab --measure mountain-perf`, 28 s from the start, the page's schedule
(self-collision across the GPU, `RUBBLE_VV_WIDE=0`, rockslide off, surface off). The
vehicles' GPU ms a World step (the explicit frame's dispatches and the coupling passes,
`--gpu-csv` column `vehicles_ms`) over the gate's measured window t ≥ 8 s, and the cars
asleep at t 4/8/12/16/20/24/28 s. (On the flat arena the coupling passes' timestamps
misattribute on Metal, `gpu-marks-misattribute`; §3 and §4 use the frame column there.)

| row | asleep (sleep on) | off: median / p99 / max | on: median / p99 / max | steps ≤ 8 ms |
|---|---|---|---|---|
| mountain 8 | 0 at every time | 15.38 / 18.32 / 19.24 | 15.45 / 18.31 / 19.06 | 0 % both |
| mountain 20 | 0 | 30.24 / 292.08 / 306.34 | 30.36 / 293.18 / 305.39 | 0 % both |
| mountain 32 | 0 | 61.96 / 75.65 / 87.08 | 61.93 / 76.15 / 87.93 | 0 % both |
| derby 8 | 0/1/1/1/1/1/1 (car 0, the idle player car, asleep from t 5.28 s, never woken) | 17.28 / 20.85 / 21.30 | 17.83 / 20.98 / 21.41 | 0 % both |
| derby 8, bit-exact (reproducible: the two sides differ only by sleep) | car 0 asleep from t 5.30 s | frame mean t ≥ 8 s 20.66 | 20.47 (−0.9 %) | 0 % both |
| derby 32 | 0 | 33.09 / 42.72 / 44.20 | 33.46 / 43.09 / 44.54 | 0 % both |

(The 20-car
mountain's 270 to 300 ms steps from t 25 s are real (wall clock agrees) and the same with
sleep on and off: the 20-car pile's contact levels natively, not sleep; reported here only.)

Why the mountain does not sleep (the 8-car run at t 26 s, sleep off): every car still has
nodes moving (fastest node per car 76, 2, 2, 40, 32, 2, 64, 49 km/h; the 2 km/h cars'
0.56 m/s is past the 0.25 m/s bound), torn-off parts slide hundreds of metres down the 50°
ledges (frame bounds up to 409 m), and the cars touching each other form contact groups
that sleep only together. This is §10.8's finding (`explicit-vehicles-in-world.md`) again
on the generated sedan: the slopes are past the contact's friction angles and vehicle
contact's resting cycle keeps pressed nodes ringing. The derby's cars are driven by the AI
the whole round (any changed input wakes a car).

**Thresholds on the 8-car mountain** (`tools/vehicle-sleep/threshold-sweep.sh`; speed m/s,
reach mm, dwell steps): 1/1/1000, 2/5/1000, 5/20/1000 and 15/400/1000 each sleep no car in
28 s and end at the never-sleep run's positions to 0.0 mm. (On the authored sedan §8.27
found 15/400 sleeping the pile at 24.4 s; the generated sedan's sliding parts are faster.)

### Chrome (`tools/vehicle-sleep/chrome-window.sh`: `peak-gate.sh` with `EXTRA_QUERY=vehicleSleep=0|1`, two rounds each side, alternating)

GPU ms a step over the measured 20 s (median / p99 / MAX), each round:

| row | off round 1 | off round 2 | on round 1 | on round 2 |
|---|---|---|---|---|
| lab8-gen | 13.68 / 18.86 / 21.60 | 13.58 / 18.93 / 20.75 | 13.83 / 19.07 / 21.53 | 13.85 / 19.37 / 21.81 |
| lab20-gen | 26.34 / 46.58 / 52.53 | 26.00 / 45.83 / 50.50 | 25.93 / 46.12 / 53.00 | 26.67 / 46.05 / 52.35 |
| lab32-gen | 33.29 / 63.66 / 70.70 | 33.47 / 66.90 / 71.43 | 33.52 / 64.49 / 68.30 | 33.68 / 64.95 / 72.33 |
| derby8-gen | 17.13 / 21.94 / 23.42 | 18.29 / 23.87 / 26.09 | 18.85 / 24.06 / 24.72 | 19.81 / 24.86 / 27.57 |
| derby32-gen | 27.98 / 34.07 / 34.77 | 25.86 / 31.62 / 34.18 | 28.42 / 35.63 / 36.35 | 27.32 / 34.00 / 37.21 |

Every row is FAIL (median over 8 ms) both ways; no step of any row is under 8 ms either
way. The peak does not move beyond the rounds' own spread. Chrome runs behind real time,
so the measured window covers less simulated time than natively: the window ends at about
21 s of simulated time for lab8 (1,279 steps in 28 s), 11 s for lab20, 8 s for lab32,
20 s for derby8 and 10 s for derby32: less time to come to rest than the native runs, in
which nothing slept anyway.

The derby8 rows with sleep on are 1.5 ms slower at the median in both rounds. By step range
(Chrome's per-step log): steps 330 to 600, after car 0 falls asleep, are 2.5 ms cheaper
with sleep on (15.8, 16.1 against 18.3, 19.2); steps 900 to 1,300 are 4.5 ms dearer (21.4,
21.9 against 17.0, 17.4). Natively, bit-exact, the same scene shows no such late cost
(frame 19.7 on, 20.0 off for steps 900 to 1,300). The Chrome derby is not reproducible
run to run (the AI reads results that arrive with the page's timing), so the late steps
are different crashes; the control below (sleep on with a dwell no car reaches) separates
sleep's dispatch from its effect: see §2a.

### 2a. Chrome control: sleep on, nobody asleep (derby8)

`RUN_TAG=dwellmax SLEEP_QUERY="vehicleSleep=1&sleepDwell=1000000" chrome-window.sh
derby8-gen`: sleep's dispatches on (the awake list, the awake-indexed split dispatches),
but no car can reach the dwell in the run. Median / p99 / MAX:

| | round 1 | round 2 |
|---|---|---|
| off | 17.58 / 20.65 / 21.68 | 17.58 / 22.65 / 23.34 |
| on, nobody asleep | 19.28 / 22.86 / 25.15 | 17.80 / 21.86 / 23.28 |

The Chrome derby8's medians over all eight runs: off 17.13, 18.29, 17.58, 17.58; on with
nobody asleep 19.28, 17.80; on with car 0 asleep 18.85, 19.81. The rounds of one side
differ by up to 1.5 ms (the derby is not reproducible in the page), so sleep on may cost
the Chrome derby 0 to 2 ms at the median; it is not resolved by two rounds a side. Natively,
where the derby is reproducible (bit-exact), sleep on with car 0 asleep is 0.9 % cheaper.
Either way it does not change the decision: sleep buys nothing measurable in these rows.

## 3. Quality

* **At the default thresholds nothing sleeps on the mountain or in the 32-car derby**, so
  nothing the player sees changes there: the runs with sleep on end at the never-sleep
  positions to 0.0 mm. No pile is frozen early, none stops creeping.
* **A car driven into a sleeping row** (`tools/vehicle-sleep/wake-pile.json`, flat arena,
  bit-exact; car 0 stands, then drives at four parked sedans 30 m ahead from t 8 s at
  forward 1, brakes at t 12 s): all five sleep at t 5.37 to 5.73 s; car 0 wakes on its
  input at t 8.017 s; the four wake together at t 11.18 s, when car 0 (at 52 km/h) is about
  2.4 m short (the first contact frames, the frame cost rising, at t 11.35 s in both the
  sleep and the never-sleep run). Every car woke once and none failed to wake. Energy at
  waking: the fleet's kinetic + potential at t 9, 10 and 11 s is 52.153 / 102.786 /
  188.585 kJ with sleep against 52.156 / 102.782 / 188.581 never sleeping (0.003 to
  0.004 kJ apart: the frozen cars' state is within the 0.1 mm reach of the never-slept
  one). After the crash the cars end 190, 186, 297, 302, 308 mm from the never-sleep run's
  final nodes, and with 145 J more potential energy (35.065 against 34.920 kJ). The crash
  itself amplifies any difference: twins of the never-sleep run with car 1 placed 0.02 mm
  or 0.1 mm aside (no sleep) end 56 to 182 mm (0.02 mm), 44 to 168 mm and 56 to 146 mm
  (0.1 mm, either side) from it, with 34.930, 34.888 and 35.058 kJ. Sleep perturbs every
  car by up to 0.1 mm (and froze car 0's settling for 2.3 s), so its 1.1 to 2× larger
  spread and an energy inside the twins' range read as the crash's sensitivity, not a
  failure to wake or energy added at wake. Two never-sleep runs, bit-exact, are equal to
  0.0 mm.
* The repo's sleep tests pass on this branch (below), including the GPU against the CPU
  reference through sleep and wake, a sleeping group woken by an approaching car on the
  fast paths, and a parked car woken by a falling box in the World.

## 4. What a sleeping car still costs

Measured (flat arena, bit-exact, explicit frame GPU ms, t 8.5 to 9.5 s: car 0 driving
alone toward the row, the others asleep, before any contact):

| run | cars awake / asleep | frame ms (mean of 60 steps) |
|---|---|---|
| `wake-off-a` (sleep off) | 5 / 0 (four parked, at rest) | 6.20 |
| `wake-on` | 1 / 4 | 5.99 |
| `wake16-on` (12 more parked cars 30 to 48 m aside) | 1 / 16 | 6.01 |
| `wake-lone` (car 0 alone, same drive) | 1 / 0, one car | 2.66 |
| all asleep (`wake-on`, t 5.73 to 8.0 s) | 0 / 5 | 0: the World skips its step |

* **A sleeping car costs about 0.002 ms a frame** (12 more sleepers: +0.02 ms), and with
  every car asleep the frame is not run at all. Sleeping cars cost zero within
  measurement on the paths the browser runs: their step dispatches are sized over the awake
  cars, their groups' workgroups return at once, the contact front scans skip them, and
  the awake list is one workgroup a frame. No code change was needed (none made).
* **What does remain is not per sleeper:** a fleet of several cars with one awake still
  runs the vehicle-contact schedule (the plan, the fleet front, the split dispatches a step
  each: 6.0 ms here) rather than the lone car's fleet-wide passes (2.66 ms), because the
  wide passes are chosen by the fleet's size and contact (`FramePlanner::is_wide`:
  `!contact_active() && (!sleep_on() || nv == 1)`). Closing that gap would mean running the
  awake cars on the wide passes while others sleep: the wide kernels already return at
  once for a sleeping car's elements (`sleepAsleep`) and settle one car's rule
  (`sleepSettleOne`), but they step the fleet in one step parity and a sleeping car's
  step count stands, and the choice lives in `vv_wide.rs` / the wide scheduling, which
  other work owns. The exact edit, for its owner: let `is_wide` (and `vv_wide`) hold when
  the awake list's count is 1 and contact has no group, with the wide passes reading the
  car's own step counter instead of the fleet's parity; prove it bit for bit against
  today's sleep-on results (`sleep-check.sh`, `sleep_fast_gpu`). It does not touch the
  gate's rows (no car sleeps in them).
* The 4 % frame saving in `wake-on` against `wake-off-a` (5.99 against 6.20 ms for four
  sleeping cars) is small because a few parked cars' work is small beside the frame's
  per-step launch costs (34 steps × the split path's dispatches).

## 5. The page control

Exists already (§1): "vehicle sleep" and its three thresholds on `vehicle-lab.html`,
live, default off, set from the URL as every control is. `peak-gate.sh` runs with it
through `EXTRA_QUERY=vehicleSleep=1` (header comment added); no page change was needed.

## Checks run (all on this branch)

| check | result |
|---|---|
| `engine-webgpu --test explicit_sleep_gpu` (release, GPU lock) | 3 passed |
| `engine-webgpu --test sleep_fast_gpu` | 2 passed |
| `engine-world --test explicit_sleep` | 1 passed |
| native window runs, 10 + 2 bit-exact derby + 6 sweep runs | all ran to 28 s |
| wake runs (off ×2, on, 16-car on, lone, three nudged twins) | ran to 16 s; two off runs equal to 0.0 mm |
| Chrome `peak-gate.sh` both ways, two rounds, five rows | ran, tables above |
| Chrome derby8 control (sleep on, dwell no car reaches), two rounds a side | ran, §2a |

Not run: `fast-check.sh sleep` and `sleep-check.sh` (they build the `fast` cargo profile, a
second profile the shared disk could not hold; no kernel or planner code changed here, so
no bit-for-bit rung applies) and the scenario matrix / CUDA bit-for-bit runs (question 4
needed no change).

## Commands

From `engine/`, after `cargo build --release -p engine-world-lab --example vehicle_lab`
and the generated sedan in `out/gen/sedan_new`:

```
tools/vehicle-sleep/native-window.sh [m8-off m8-on ... d32-on]   # the window, native
tools/vehicle-sleep/threshold-sweep.sh m8                        # looser thresholds
tools/vehicle-sleep/wake-runs.sh [--more | --nudge]              # wake, cost asleep, twins
tools/vehicle-sleep/window-stats.py ../out/sleep/*.csv           # the tables
tools/vehicle-sleep/chrome-window.sh [SCENARIO ...]              # Chrome, both ways
```

`vehicle_lab --gpu-csv` now has an `asleep` column (cars asleep after each step) and
records a step the World skipped as 0 ms (it repeated the last step's timing before).
