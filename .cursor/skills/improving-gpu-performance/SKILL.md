---
name: improving-gpu-performance
description: The loop for making Rubble faster without changing results: find a regression or lead from profiles, trace it to its cause, make a lossless change behind a switch, prove it bit for bit, measure it, report it. Use when asked to optimize, fix a slowdown, or act on a profiling finding, and after merging main when re-profiling shows a change.
---

# Improving GPU performance

Measure with `profiling-gpu-time` first. Write kernels by `fast-kernels-and-builds`.
Run GPU jobs by `gpu-safe-runs`. This skill is the loop between them.

## 1. Find
- **Start from the scaling sweep:** `tools/perf-scaling/run.sh --compare OLD_TAG` ranks what to
  fix for the frame budget and flags rows that moved (`analyzing-performance-scaling`).
- **Re-profile after merging `main`, and diff against the last baseline**
  (`out/metal-profile/<tag>`, `out/webgpu-profile`, the tables in
  `engine/docs/profiling-*.md`).
- **The clue is often a kernel name, not a time.** A row that is slower with the *same end
  state* (`metal_profile`'s state hash) and a *different kernel* in its table means a
  schedule or path changed, not the math.
- **Trace it to a PR before touching code.**
  - `git log --first-parent A..B` lists the window's merges.
  - `git log A..B -- <kernel or plan files>` narrows it down.
  - Read the PR descriptions (`gh pr view N`): they say what was intended and what was
    checked.

## 2. Know which path each host runs
- **The same physics runs on different paths per host.**
  - The explicit vehicles' contact runs split (the group-split and self-split paths) or
    unsplit (solo, contact and big-group kernels).
  - Native Metal is always unsplit. wgpu and CUDA are unsplit unless `RUBBLE_GROUP_SPLIT`
    is set. The lab and its fixtures run split.
- **A gate only sees its own path.** The scenario matrix replays lab fixtures (split), so
  it cannot catch an unsplit regression. Give the switch a second A/B name that turns the
  split paths off on both halves (e.g. `solo_unsplit` beside `solo`, in the wgpu host's
  `set_named_switch` and CUDA's `explicit_replay`), so that `fast-check.sh` and the
  matrix replay the same fixtures unsplit. CUDA's `explicit_ab` builds its own fleets
  unsplit (`--a env.RUBBLE_X=0 --b env.RUBBLE_X=1`). Also time `explicit_bench` (both
  native hosts) and `metal_profile` rows.

## 3. Change, losslessly and switched
- **Same results, less work.** Never drop work, contacts or iterations (`AGENTS.md`).
- **Behind a switch that is off by default** (`main`'s behaviour never changes on merge).
  - Name it in an env var (`RUBBLE_<NAME>=1`) with a setter on the planner and each host.
  - Gate it with a parameter-word bit, set only on frames that take the path. With the bit
    clear, the kernel must take exactly `main`'s path.
- **Plumbing traps:**
  - The schedule trims a frame's parameter copies to the ones its dispatches read, so mark
    every copy present, not `steps + 1`.
  - A barrier under `if (gP.x)` is fine: `gP` is uniform.

## 4. Prove it bit for bit
- **Write a test in the same build, switch off against on.** Compare every node's
  position and velocity after every frame (`f32::to_bits`), on each host it touches
  (e.g. `engine-metal/tests/explicit_solo_singletons.rs` and `engine-webgpu`'s `_gpu`
  twin).
- **The scene must hit every case the switch affects**, and the test must assert the case
  happened. "A parked car was pushed" proves a crash; "a car slowed" does not, because it
  also slows by itself.
- **Then run:**
  - the existing suites with the switch on (contact, sleep, loop caps, the other path's
    suite);
  - the frozen-kernel `explicit_beams_bitwise` with it off;
  - Chrome's `explicit-wgsl-check.mjs` (`EXPLICIT_WGSL_ONLY`, `EXPLICIT_WGSL_MODULES_ONLY=1`)
    on the touched modules;
  - `check.py`, `compile_cost.py --check` and `inline_budget.py`.

## 5. Measure
- **Use one binary**, with the switch flipped by its env var, and run the A/B twice.
- **Report each size** (1, 8, 16, 64 cars, or the rigid scales), with a row the switch
  should not move as a control.
- **Keep every job under 5 minutes** (`perl -e 'alarm 300; exec @ARGV' … </dev/null`).
- **Never wrap a binary that takes the GPU lock itself** in `with-gpu-lock.py`, unless you
  set `RUBBLE_GPU_LOCK=0` inside the wrapper.
- **CUDA:** run `tools/scenario-matrix/run.sh --cuda` on Modal.

## 6. Finish: on by default, or removed
**A flag that is off is not valuable** (owner, 2026-12-01). The switch is scaffolding for the
proof. A change is done when it is on by default in its PR.
- **Climb the whole ladder** (`AGENTS.md`, "Checking a kernel change"): rung 3
  (`perf-verify.sh`, `engine-metal` parity, Chrome's bit-for-bit A/B on the lab page) and
  rung 4 (the whole 40 s runs natively and in Chrome, every suite).
- **Get the Chrome verdict on one trajectory** (`analyzing-performance-scaling`): bit-exact
  on both sides, or one held state. No scenario's median or peak may get worse.
- **Check the content it does not target:** cars without the feature, other vehicles,
  non-vehicle rows. It must be inert or faster there.
- **Then turn it on by default in the PR**, as its own commit, with the evidence table in
  the PR body. The owner's review of the PR is the gate. Keep the switch only as an
  opt-out for bisecting.
- **If it cannot get there** (no gain, slower, cannot be proven), remove it from the branch
  and keep the finding in a doc. Do not leave parked flags.
- **Results-changing options** (a different contact order, a different colouring) need the
  owner's explicit decision. Push their evidence to completion all the same, state one
  recommendation, and have the commit that flips it ready.

## 7. Report
- **Lead with the decision** (for example "on by default in this PR: every ladder rung
  passes" or "removed: no gain").
- **Then:**
  - the cause, with its PR;
  - the before and after table;
  - every check that ran;
  - what was not run, and why.
- **Commit and push your own branch.** Opening a PR needs the owner's go-ahead unless the
  plan already has it; the default flips inside that PR (§6), never outside review.
