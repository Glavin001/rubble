# AGENTS.md

**Current destruction phase** · Follow the [CPU workflow](engine/docs/destruction-validation.md#cpu-workflow)
and [scorecard](ROADMAP.md#cpu-scorecard) before choosing work. Check the
[current task](ROADMAP.md#start-here) and [branch checklist](engine/docs/handoff/physics-integration.md) separately from integration prerequisites.
Use the [row criteria and evidence](engine/docs/v1-evidence.md) to verify scope. Start with the
failure, player consequence and priority, frozen fixture, independent answer
and bound, negative control, command and stop condition. Apply the 15/30/60/120
minute checkpoints there. Test stock defaults through the integrated scene.
Keep the baseline replayable and show convergence when changing discretization.
A slower CPU method is allowed. The former universal contact-loss percentages
are retired. Keep signed step data and production comparisons. Without a
physical work prediction, mark loss UNVERIFIED. Performance and backend
instructions below apply to the later shared WebGPU, Apple Metal and Linux
CUDA implementation and qualification, or explicit backend work.

- Assume our target is 10,000+ active rigid bodies when calculating performance at scale
- **The real-time target (owner, 2026-12-01): one physics step of 1/60 s simulated time costs
  at most 8 ms of GPU at its PEAK, in WebGPU in Chrome.** Physics runs at 60 steps a second;
  half the GPU stays free for graphics.
  - The peak counts, not the median or the average: judge the worst step.
  - The verdict is the Chrome number. Iterate on native Metal or on CUDA (Modal) where that is
    faster, since all three backends must be supported, then confirm in Chrome.
  - Measure it with `engine/tools/webgpu-profile/peak-gate.sh` (max and p99 per scenario
    against 8 ms; a single run's max is noisy, so repeat it). Skill:
    `analyzing-performance-scaling`, "The verdict is Chrome's peak".
  - Stepping more often with smaller steps (120 steps a second of 17 substeps) does not meet
    it: that halves a step's duration, not the work per simulated second.
  - **It holds with self-collision enabled** (owner, 2026-12-01): every vehicle scenario is
    measured with the cars' self-collision on, and turning it off is never a way to meet
    the target. A run with it off is a bound for analysis, labelled as one.
  - **Measure on Modal, and never block** (owner, 2026-12-01): A/B timing, per-kernel
    profiles and bit-for-bit proofs run on CUDA on Modal, in parallel containers, so runs
    do not share a GPU or queue. This Mac's GPU is for what Modal cannot do (states only
    wgpu can make, the final Chrome number): queue those in the background with a bound
    and keep working on something else; never idle on a lock or a wait.
  - Say which configuration a number is for. The pages ship with surface contact off and the
    ring with sleep on; full fidelity (surface contact on) is tracked beside it.
- Node: the repo pins its version in `.nvmrc`. Run `nvm use` (or rely on an
  nvm `cd` hook) before any `node`/`npm` command.
- Never make tests, builds or runtime code depend on `inspiration/`: it is
  gitignored and absent in CI, fresh clones and worktrees. Read it to
  understand an algorithm, then write our own tests from its definition and
  physical invariants (see `engine/crates/engine-scenes/tests/web_scenes.rs`); do not
  import or record its outputs.
- Performance work must not trade away physics quality or accuracy. Never make
  lossy changes on our own initiative: simplifying or decimating collision
  shapes, dropping contacts or solver iterations, coarsening timesteps,
  loosening tolerances, or skipping work whose result could differ. Prefer
  lossless optimizations (same results, less work). When a limit or trade-off
  is genuinely wanted:
  - make it an explicit, engine-wide configuration that fails with a clear
    error when input exceeds it, never something that silently degrades input;
  - or fix it at the source (for example, re-export assets from Shardwright with
    the desired settings) rather than altering data at load time.
  Measuring a lossy option to report its effect is fine; adopting it needs the
  user's decision.
- **Required reading: the `deciding-tradeoffs` skill** (`.cursor/skills/deciding-tradeoffs/`),
  the owner's rules for physics, accuracy, performance and visual trade-offs (2026-11-26).
  Read it before any trade-off or design choice and before asking the owner anything: decide
  by it, act, report the decision first; ask only where it says to.
- Contact never stands in for metal (owner, 2026-11-26). Crashes are metal bodies
  bending and breaking at every speed: the crash's energy goes into the beams
  (bending, crumpling, breaking), not into contact. Not acceptable, and not to be
  offered as an option: cushions or padding (a contact thickness the bodies are
  held apart by beyond the true surfaces), contact that absorbs or damps a
  crash's energy, scaling or freezing motion, or anything that makes cars crumple
  less than their beams would. Contact keeps surfaces from passing through each
  other, conserves momentum, creates no energy, and removes no more than the
  colliding surfaces' own closing; report what it removes in every crash test.
  Where drawn paint and the collision surface are far apart, fix it in the
  generator (`engine-softbody-authoring` gen2, the living rulebook for physically
  accurate vehicles: change it freely and codify why) without simply adding
  nodes (that changes the physics): place nodes on the panels' crests and
  character lines, choose diagonals that follow the curvature, fit the skin to
  the paint.
- Contact prevents crossing; it never repairs one (owner, 2026-11-28). The bug that matters is
  tunnelling and then fusing (cars that cannot back apart); brief shallow overlap is fine.
  Nothing is crossed at a step's start, continuous detection finds every pair that would
  touch within the step, and impulses stop each one closing, so nothing is crossed at its end
  and the side is always the one the pair started on. Do not add recovery layers (anti-clip
  side memory, depenetration, "push it back out", undo): once a node is inside, its side must
  be guessed (open hulls, two-sided sheets, nested folds), wrong guesses lock cars, and
  opposing pushes fight and create energy (measured: 10-13 nodes held inside, +867 / −640 kJ).
  Gaps in the collision skin defeat prevention (no triangle to stop a node), so close them in
  the generator (`collision_skin_open_edges` ratchet). Evidence:
  `docs/continuous-contact-design.md`, "Do the cars back apart?"; guard `continuous_backs_apart`.
- The new CPU crash solver (`engine/crates/engine-crash`, owner's decisions of 2026-12-24): read
  `engine/docs/crash-solver.md` and "The new crash solver" in the `deciding-tradeoffs` skill
  before changing it. Nothing in it is tuned to a crash, and it knows nothing about vehicles.
- Destruction is forward-only. Fracture is decided before or within a step and
  never by re-simulating one: no save-and-restore of the rigid engine and no
  "internal correction" pass that undoes a step and solves it again (PhysX's
  `internalCorrectionLimit`). A strike's breaks are predicted at the end of the
  frame before it and split before the engine steps. This is the routing check
  plus a predictor such as `threshold_predict` or the GPU punch
  (`engine/stress-oracle/findings/rewind-scaling.md` design C, and the charter's
  M5 routing design).
  - The correction pass (`GpuWorld::correct_frame`) exists only as a measurement,
    behind `STRESS_CORRECTION_LIMIT=1`, off by default.
  - Do not enable it in a profile or in production code.

- Modal's GPU target is CUDA (`engine-cuda`). The CUDA matrix (`run.sh --cuda`) builds on
  Modal's CPUs by default, so this machine compiles nothing: only changed source files
  leave it (`engine/tools/modal/remote_build.sh`; a Rust edit about 20 s and half a cent,
  README "Building on Modal"). Choose where any run compiles with `RUBBLE_BUILD=modal` or
  `RUBBLE_BUILD=local` (`gpu_run.sh --build modal|local`): the default is modal for the
  CUDA matrix and local for other selections and the two-build A/B. Modal runs the
  binary, seconds a container.
  `engine/tools/modal/gpu_run.sh [--fanout | --fanout-tests] -- <cargo selection>`
  runs each test binary or each test in a container of its own, all at once (built in
  local Docker). Vulkan on Modal (wgpu, the World, the matrix's `run.sh --modal`) is
  opt-in only and not for kernel edits: NVIDIA compiles each new kernel version on
  Modal's hosts, and one explicit-beams pipeline took over 28 minutes, past the cap.
  The scenario matrix runs on CUDA there too: `tools/scenario-matrix/run.sh --cuda
  SWITCH` (from `engine/`; each row's portable fixture, `matrix.py --make-portable` once
  after `--make`; `ENGINE_CUDA_FMAD=0` for strict floats when a switch runs other
  modules). Modal timing is
  directional; bit-for-bit verdicts are exact. `engine/tools/modal/README.md`.
  A performance experiment is judged commit against commit there:
  `tools/scenario-matrix/run.sh --cuda --base REF [--head REF]` (two builds, kept in a
  library by commit; `COUNTERS=1` adds each kernel's hardware counters). Read the
  `gpu-ab-on-modal` skill first.
- Checking a kernel change: climb a ladder, cheapest rung first, and do not go up a
  rung until the one below passes. Never wait minutes for an answer a rung of seconds
  gives. The bar does not move: what must be bit for bit is checked bit for bit.
  Bit-for-bit means with **bit-exact results on** (owner decision 2026-11-19):
  bit-identical results across machines are for testing and reproduction, so the
  explicit vehicles' `bit_exact` setting (`ExplicitVehiclesDef::bit_exact`, the lab's
  `bitExact`, `vehicle_lab --bit-exact 1`, `RUBBLE_BIT_EXACT=1`) is off by default in
  the World and the lab, and a perf change is proven bit for bit with it on (GPU == CPU
  reference). Every harness below turns it on itself. With it off the kernels run the
  same physics without strict float order (`engine/crates/engine-webgpu/src/fast_float.rs`);
  that setting is judged by tolerance against the scene's own last-bit spread
  (`tests/fast_arithmetic_gpu.rs`, `scenario-matrix/run.sh bitexact`), never used as a
  bit-for-bit proof.
  1. **Seconds, after every edit.** `engine/tools/explicit-2khz/fast-check.sh SWITCH
     [FIXTURE ...]` replays saved moments of the lab's multi-car run (1, 2, 4, 8 and 32
     cars; falling, first collisions, pile, rest) both ways from one state, compares
     every state word and times both: about a second a fixture, 5 s for one car count.
     It builds with `--profile fast` (no link-time optimisation, incremental; the same
     optimisation level) and the kernel compiles are cached one by one, so a rebuild is
     5 s after an edit to a small kernel file and 25 s after one to
     `explicit_beams.slang` (it was 91 s). `fast-check.sh --make` saves the fixtures
     (3 minutes, once, and again after a change of the buffers' layout). A new switch
     needs its `--ab-switch` value; a new kernel without a switch is checked against
     the committed kernels (`--ab-switch kernel --ab-kernel-dir`).
  1.5. **Half a minute: the gate for every perf change.** `engine/tools/scenario-matrix/run.sh
     SWITCH` (from `engine/`) replays a dozen saved use cases, not only the mountain: one
     soft car driving, tumbling and into a wall; piles of 2, 8 and 32; head-on and side
     impacts; a car into rigid bricks and under falling rocks; a car into a node-beam
     barrier; a loaded node-beam truss alone. Each row both ways from one state, every
     state word compared, each frame timed apart (median). One table, one verdict: **PASS
     only if every row is bit for bit and no row is slower than its off half by more than
     the calibrated noise threshold** (5 % and 0.05 ms; a row past it runs twice more and
     the median of the three decides; `docs/measurements/scenario-matrix.md`).
     A change that speeds up one row and slows another does not pass. A change to the
     World around the frame (the rigid step, the coupling's passes, the host's encoding)
     also runs `run.sh --world`: what the World adds a step on each scenario row, by wall
     clock (fails past 2.5 ms; GPU timestamps misattribute on Metal, do not judge by
     them). Rung 1 stays the
     per-edit loop (one fixture, seconds); run the matrix before keeping a change and
     before rung 2. `run.sh --baseline` prints each row's ms a frame against its target
     (one soft body 1 ms, eight in contact 3 ms); `run.sh --make` saves the states (once,
     and after a change of the buffers' layout); `PROFILE_SPLIT=1` adds each row's frame
     by dispatch kind. It runs on the Mac's GPU under the lock; `--cuda` runs it on
     Modal on CUDA (no lock, no queue; see above); `--modal` through Vulkan is opt-in,
     never after a kernel edit.
  2. **A minute.** The same with `FRAMES=20`, `EXTRA="--ab-profile"` for the frame by
     dispatch kind, `explicit_loop_cap`, and Chrome's validation of every module
     (`EXPLICIT_WGSL_MODULES_ONLY=1 node --experimental-websocket
     explicit-wgsl-check.mjs`, 5 s: Chrome rejects barriers naga accepts and has a
     workgroup storage limit Metal does not).
  3. **Before a commit that changes results or a default.** The suites that hold
     GPU == CPU reference and the paths against each other
     (`tools/explicit-2khz/perf-verify.sh default ...`), `engine-metal` parity.
     A switch that will be on by default also passes Chrome's bit-for-bit A/B on the lab
     page (minutes; from `engine/`, after the web build):
     `tools/vehicle-lab/run.sh --probe --locked --ab MASK --abUntil 40 "m8:mode=mountain&cars=8&terrain=ledges&timing=step"`
     (frame-locked, so the page's run does not depend on the GPU's speed; every simulated
     second the vehicles run 20 frames from the page's state with the switch on and off,
     `WebWorld.explicitAb`, every state word compared; the first differing state is saved
     to `out/chrome-ab/` as a fixture for `fast-check.sh perf=MASK FILE`). Two runs of
     the page with the switch on and off, compared second by second:
     `--ab 0 --abSaveAll TAG` each, then `vehicle_lab ... --from-fixture A
     --compare-fixture B`. A Chrome state that differs goes into `out/fixtures/` (rung 1).
  4. **Before a merge or a number in a doc.** The whole 40 s runs (native and the Chrome
     probe) and every suite.
  When a higher rung finds something a lower one missed, add a fixture or a test at the
  lowest rung that would have caught it, so that it is never found by a long run again.
  Timing: the fixtures' times are for ranking a change; a number for the doc comes from
  rung 4 on a GPU nothing else is using (`with-gpu-lock.py` queues GPU jobs, it does not
  keep the user's own page off the GPU).
- Build time: `engine/docs/build-architecture.md` (the crate layers, the kernel-compile
  rules, CI's `tools/build-time/check.py`: crate direction, no slangc outside
  engine-slang-build, source sizes that may only shrink). A change to how anything is
  built proves itself lossless with `tools/build-time/kernel_digest.py` (every generated
  kernel byte for byte) and its gain with `tools/build-time/measure.py`
  (`engine/docs/measurements/build-time.md`); `tools/build-time/check-builds.sh` checks
  every configuration the kernels build in (run it after touching the kernel plumbing).
  A kernel's first-load compile in the browser: `tools/build-time/compile_cost.py`
  predicts it from the WGSL (CI caps it at 10 s, `--burndown` lists what to fix first);
  a heavy helper is called from one place in a kernel, not once per case. Read the
  `fast-kernels-and-builds` skill before writing or changing Slang or kernel plumbing.
  The harness is `-p engine-world-lab --example vehicle_lab`. To iterate on pages:
  `RUBBLE_WEB_PROFILE=fast RUBBLE_WEB_PARTS="kernels world" bash engine/scripts/build-web.sh`
  (never measure with it).
- Use the **Vehicle Kit midsize sedan** (`kit_midsize`) for every vehicle benchmark,
  fixture, scenario-matrix row and integration demo. Build from current source with no
  FE, KIT or RIG experimental overrides. From `engine/` run
  `cargo run --locked --profile fast -p engine-softbody-lab --example vehicle_gen_rig -- kit_midsize --out "$PWD/out/gen/kit_midsize_new"`.
  The default matrix CAR is that directory. The lab uses `car=kit_midsize` from
  `__mods/kit_midsize_new`. Verify the loaded .pc model, physical inventory, GLB and
  .rskin together. Fail on absent assets. Regenerate the recordings, paint, films
  and saved states after design changes. See [reproduction](engine/docs/integration-baselines.md).
  Keep the older procedural design (`sedan_new`, `car=gen`), hand-authored sedan
  (`car=sedan`) and experimental NHTSA settings explicitly labelled for comparison.
  Never transfer timings or pass claims between them.
- Generated vehicles: read `engine/docs/generated-vehicles-lessons.md` first (lessons,
  measurements, decisions; add to it rather than redoing research).
- Kit vehicles and twins (a car recreated from a reference by the kit's tools): read the
  `vehicle-kit-twin` skill (the build/score loop over several layouts, diagnosing a crash
  difference, drawing-only fixes proven byte for byte, the twin-beside-reference sheets) and
  `engine/docs/handoff/vehicle-kit.md`.
- For building or vehicle destruction priorities, start with the [v1 roadmap](ROADMAP.md).
  Use the [acceptance guide](engine/docs/v1-acceptance.md) to assign CPU work.
  Freeze the input, prediction, controls and tolerances before implementation.
  Keep the same experiment and recording when another backend is added.
  Choose a player-visible outcome and its control. For v1 sign-off, verify the
  [scale targets](ROADMAP.md#scale-targets) with the same fidelity and timing in
  the live scene. A component pass qualifies only that component.
  When evidence changes a release decision, update that row and the board
  totals. Keep narrower proofs in the
  [building scorecard](engine/docs/measurements/destruction-scorecard.md) or
  [vehicle checklist](engine/docs/physics-lab-checklist.md).
- For vehicle destruction fidelity, Physics Lab work or assembly readiness, start with
  [the operating guide](engine/docs/destruction-validation.md) and
  [physics-lab-validation](.cursor/skills/physics-lab-validation/SKILL.md).
  Name the independent prediction, valid range and stopping condition before
  tuning. Use [the checklist](engine/docs/physics-lab-checklist.md) to separate
  a CPU mechanism, an authored part, a visible result and a production claim.
  Use film to find missing tests. End a parameter sweep when it cannot distinguish causes.

- For vehicle investigations, use the workflow that fits the question. The
  repository shares these skills through `.cursor/skills/`, `.agents/skills/`
  and `.claude/skills/`.
  - [vehicle-crash-validation](.cursor/skills/vehicle-crash-validation/SKILL.md) covers part
    ownership, mechanical controls, real footage, time alignment and assigning the cause.
  - [vehicle-contact-debug](.cursor/skills/vehicle-contact-debug/SKILL.md) finds matching
    recordings and separates live panel crossings, obstacle contact and painted overlap.
  - [vehicle-render-debug](.cursor/skills/vehicle-render-debug/SKILL.md) reproduces artifacts
    with frozen cameras, shader controls and a zoomable comparison.
  When an investigation reveals a reusable diagnostic, update the relevant skill
  with the shortest verified procedure, what it proves and where it can mislead.
  Commit generators, reusable checks and reproduction commands. Keep recordings
  and generated replays under `engine/out/` or in build artifacts, out of Git
  and Git LFS. Verify the Physics Lab builds from a clean checkout with the
  committed engine and stress-oracle lockfiles.
- Deformable vehicles: `engine/docs/deformable-vehicles.md` explains the model (keep it
  current when the model changes). Soft-body vehicles in the World: start with `engine/docs/handoff/soft-rigid-world.md`
  (what exists, lessons, how to run and measure) and `engine/docs/handoff/known-bugs.md`.
  Project skills live in `.cursor/skills/` (linked from `.claude/skills/`): read
  `gpu-safe-runs` before any GPU run, `physics-evidence-first` before changing physics, and
  `analyzing-performance-scaling` (one command, ranked findings), `profiling-gpu-time` then `improving-gpu-performance` before performance work: find where the time goes per kernel
  (kernel replay, Xcode capture, Instruments, browser harness;
  `engine/docs/profiling-metal.md` and `profiling-webgpu.md`) before choosing what to
  optimize.

## Cursor Cloud specific instructions

> All standard build/test/lint/web commands and prerequisites are in `CONTRIBUTING.md`.
> This section covers **only** Cloud-Agent-specific setup and caveats.

### Shell environment

Every shell session must export these before any Rust command:

```bash
export RUSTUP_TOOLCHAIN=stable
export WGPU_BACKEND=vulkan
export VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/lvp_icd.json
```

These are already appended to `~/.bashrc` by the initial setup, so new
interactive shells inherit them. For non-interactive shells (e.g. background
commands), export them explicitly.

### Running the native viewer

The virtual X11 display is at `DISPLAY=:1`. Launch the viewer with:

```bash
DISPLAY=:1 cargo run -p rubble-viewer --example demo_3d --release
```

### Chrome WebGPU in this VM

The system Chrome `.desktop` entry has been patched with the SwiftShader
WebGPU flags documented in `CONTRIBUTING.md → Chrome WebGPU without a GPU`.
If Chrome is already running without those flags, kill it and relaunch so
the web demos render properly.

### Update script scope

The VM update script installs: `mesa-vulkan-drivers`, `libxkbcommon-x11-0`,
`libxcb-xkb1`, Rust stable + `rustfmt` + `clippy`, `wasm32-unknown-unknown`
target, `cargo-nextest`, and `npm ci` for `web/`. It does **not** start any
services. See `CONTRIBUTING.md` for how to run builds, tests, and servers.
