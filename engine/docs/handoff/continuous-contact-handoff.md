# Continuous contact for node-beam cars: handoff

For a new team member joining the crash-contact work (branch
`claude/vehicle-collision-penetration-ceb79e`, [PR #163](https://github.com/Glavin001/rubble/pull/163)).
Written 2026-11-29. Everything below is measured on the **generated sedan** (548 nodes, CPU
reference unless it says GPU). The full lab notebook is `engine/docs/continuous-contact-design.md`
(about 2,100 lines, appended in date order). Read this page first, then that one from
"Velocity contact: where the zones come from" onward.

## 1. The goal

In any crash (car against car, a car against itself, a fast rigid body into a car):

- solids never visibly share space;
- cars never fuse (they can always back apart);
- it runs in real time on the GPU, with headroom, at the hardest step of a crash;
- it creates no energy;
- automated tests and authoring checks guard it, so it can't quietly regress.

Ideally it ends up in Slang on the GPU, on by default in the web vehicle lab and the other
node-beam pages.

**Status: not met.** What works, what doesn't, and the three decisions it waits on are in
sections 4 and 7.

## 2. The owner's rules (non-negotiable; read the sources)

Sources:
- `AGENTS.md` (repo root), especially "Contact never stands in for metal", "Contact prevents
  crossing; it never repairs one", and "Destruction is forward-only".
- `.cursor/skills/deciding-tradeoffs/SKILL.md`: decide by it, and ask the owner only where it says to.

The rules, briefly:

1. **No energy created**, ever: a pass's work on the conserved energy is ≤ 0 up to rounding.
2. **Momentum conserved**: linear to rounding, angular under **2 N·m·s a step** in the tests.
   Never truncate, freeze or scale motion as a failsafe.
3. **0 crossings** of collision meshes (a hard test). The drawn paint has a guard instead:
   7 cm during a hit, 3 cm from 0.3 s after it.
4. **No cushions.** Contact keeps the true surfaces apart; it never holds bodies apart beyond
   them and never absorbs a crash's energy. A crash's energy goes into the beams.
5. **Forward only**: never re-simulate a step.
6. **Prevent, never repair** (2026-11-28):
   - nothing is crossed at a step's start;
   - CCD finds every pair that would touch within the step;
   - impulses stop each one closing.

   No recovery layers: no anti-clip side memory, depenetration, push-out or undo.
   - **Why:** once a node is inside, its side has to be guessed; wrong guesses lock cars, and
     opposing pushes create energy (measured: +867 / −640 kJ).
   - **Gaps:** a gap in the collision skin has no triangle to stop a node, so gaps are closed
     in the generator.
7. **Fusion is the bug, brief overlap is not.** Tunnelling and then fusing (cars that can't back
   apart) is what matters. Shallow overlap during a hit, or at rest, is fine.
8. **Energy removal** is numerical residue: target ≤ 2 % of the pre-impact kinetic energy,
   fail above 5 %, judged over 8 runs.
9. **Real time with headroom at the peak step**, never on average. Rejected:
   - a brief slow-motion during hard crashes;
   - fewer iterations or rounds that let meshes cross.
10. **Lossless only on your own initiative.** Never drop contacts, solver iterations or rounds,
    and never loosen a tolerance. A lossy option may be measured, but adopting it needs the owner.
11. **Explicit 2 kHz beams only.** AVBD and implicit integration don't suit stiff metal.
12. **Clean room:** never copy or translate RoR or BeamNG code.

How we work:
- **Jobs:** every command ≤ 5 min (`perl -e 'alarm shift; exec @ARGV' 290 cmd </dev/null`),
  one GPU job at a time (`python3 scripts/with-gpu-lock.py`; Rust GPU examples and tests lock
  themselves, so don't double-wrap them).
- **Git:** commit and push your own branch freely; no `git stash` (it's shared across
  worktrees); never merge the PR.
- **Environment:** `nvm use` before node; in zsh, pass each env var as its own argument.
- **Size limits:** source files ≤ 1,000 lines and functions ≤ 200 (`tools/build-time/check.py`
  in CI; `ccd_vel.rs` sits at 995).

## 3. How contact works today

There are two contact paths. Both run inside the explicit 2 kHz node-beam step.

### 3.1 The default ("position response", `DAT_RESPONSE` unset)

CCD pairs are pushed apart by position projection, with rigid impact zones as the fallback.
It is on the GPU and in the lab. **It fuses cars**: after a 100+100 km/h head-on, full reverse
leaves them 3.57–3.71 m apart, moving at 0.01 m/s. Edge contact (`EDGE_CONTACT`, on by default)
helps in some runs but not reliably.

### 3.2 Velocity contact (`DAT_RESPONSE=vel`, off by default)

The only path that backs cars apart. Code: `engine/crates/engine-softbody/src/explicit_contact/`.

**One step:**
1. The CCD finds node–triangle and edge–edge pairs that would come within the gap ξ over the
   straight paths x₀ → x₁ = x₀ + h·v.
2. Each pair becomes a row on velocities, Σ wⱼ n·vⱼ ≥ −b, with b = max(s₀ − ξ, 0)/h and Newton's
   impact law on the pre-kick closing. The impact law is inelastic, e = 0 by default.
3. The rows are solved:
   - λ ≥ 0, by APGD (accelerated projected gradient, Gershgorin diagonal, 32 iterations a round);
   - impulses are summed per node in 64-bit fixed point, so the result doesn't depend on order;
   - positions follow the impulse: x₁ = x₀ + h·v⁺.
4. Up to 8 CCD rounds repeat this. A pass that's still unresolved becomes **rigid impact
   zones** (`DAT_ZONES`). Zones are the energy sink, and they can even raise the conserved
   energy, so they have to go.

The settle test (`row_settled`) is part of the energy guarantee. Each row must close no more
than 1 % of its gap, and a pushing row may do at most `PUSH_TOL` = 1e-5 J of work past its
bound. That's because a push past the bound does work λ·g/2.

Warm starts carry each pair's λ across steps.

**Files:**

| File | What it holds |
|---|---|
| `ccd.rs` | CCD, `closest`, `accd`, `CcdStats` and the zone census |
| `ccd_vel.rs` | The rows, rounds, APGD solve, settle test and dumps |
| `ccd_exact.rs` | Exact Lawson–Hanson cluster solve, f64 (`DAT_EXACT`) |
| `ccd_active.rs` | Newer measurement solvers (section 5) |
| `dat_vel.rs`, `dat.rs` | The pass's driver and stats merging |

**GPU port of velocity contact:**
- `engine-webgpu/src/explicit_continuous_gpu.rs` (`ExplicitBeamsGpu::set_continuous_velocity`);
- `engine-cuda/src/explicit/continuous.rs`;
- tests in `engine-webgpu/tests/explicit_contact_gpu/continuous.rs`.

The port exists, but it's off and far from real time: 850–1,180 ms per 34-step frame in the
first port.

## 4. Where it stands (numbers to know)

**Fusion** (`tests/continuous_backs_apart.rs`; asserts centre distance > 6 m after 1 s of full
reverse):

| Configuration | Head-on 100+100 | Offset 60+60, 0.9 m |
|---|---|---|
| Default contact | **fused** (3.6–3.7 m) | (not a test) |
| Velocity contact | 20.8 m apart | 11.9 m |
| Velocity + exact solve + whole-pass test + `DAT_LEVER=2` | 15.8 m | 8.0 m (deflected past each other) |

Two touching sedans (4.7 m long) are at most about 4.7 m apart, so the guard asserts distance
only. An offset crash can send the cars past each other, and then reversing brings them back.

**Energy removed by contact** (contact's work over the pre-impact kinetic energy, 2 runs of
0.6 s):

| Crash | Velocity contact (default solver) | Best combination (section 5) |
|---|---|---|
| Ball 100 | 17 % | 5.8 % |
| Side 60 | 4.6–4.7 % | 2.4–2.7 % |
| Head 100 | 12.5–12.7 % | 12.6–16 % |

In head 100 the rows alone remove 5–7 %. That's the inelastic impact law, not the solver.
Restitution variants were tried; none met every crash (design doc, "Restitution, tried").

**Zones and angular momentum** (head 100, 0.3 s; zone counts swing about 2× between runs):

| Configuration | Zones | Angular momentum a step |
|---|---|---|
| Default velocity contact | 5,858 | 0.85 N·m·s |
| Best combination | 436 | 0.13 N·m·s |

Every configuration had 0 crossings.

**Cost** (Metal, M3 Max):
- The beams alone are 0.27 ms a step on the head-on row, against a ~1.29 ms per-frame target
  (other sessions' PRs #153 and #161 work on the beams).
- The hardest step leaves contact about **80 µs**.
- Contact's hardest pass:

| Solver | Hardest pass |
|---|---|
| Iterative (256 products at about 2.3 µs) | about 590 µs |
| Exact cluster solve, measured (`contact_cluster_cost`) | 363 µs |
| Exact, batched (estimated, not measured) | 140–220 µs |

- 40 crashes, one workgroup each, cost the same as one, so throughput across many crashes is
  fine; the latency of the single hardest pass isn't.

## 5. What we learned (the findings that matter)

The design doc's 2026-11-28 sections hold the evidence; the short version follows.

1. **The hard solves are near-copy rows.**
   - Head 100's largest solve has 661 rows of rank 194.
   - Its free face's condition is 6e8, so f64 Gauss–Seidel doesn't converge in 20,000 sweeps.
     (`tools/contact-phase-cost/spectrum.py`.)
   - The copies come from a node against a node, seen through every pair of their edges, and a
     node near a crease.
   - No first-order dual method settles each row's push test there; every inner-solver variant
     measured moved the zones by 5–16 %.
2. **The copies can't be merged.** At crash speeds, rows 0.08° apart are different constraints:
   28 m/s × 1.4e-3 rad is 4 cm/s, far past the slack. Grouping them (`DAT_GROUP`) made things
   worse.
3. **The whole-pass energy test** (`DAT_SETTLE=sum`):
   - Every row still closes within its slack, but the pass's total work past the bounds,
     ½Σλg, must be ≤ 1e-5 J. That total is exactly the energy the pass creates, so this is
     rule 1 for the pass.
   - With MPRGP (`DAT_SOLVER=mprgp`, a conjugate-gradient method for bounded problems), zones
     fell 5,858 → 240–923 and the mean iterations halved.
   - **Not approved by the owner yet.**
4. **The exact solve works.**
   - Lawson–Hanson (one row added at a time) settles every dump to machine precision
     (`tools/contact-phase-cost/active_set.py`).
   - Its free sets are independent, 3–70 rows, conditioned about 2e3.
   - The hardest dump needs 85 changes, at most 37 in its deepest cluster, and 15–18 when rows
     sharing no node are added together.
   - The block "all at once" method (primal-dual active set) cycles on the near-copies.
5. **Why the rounds cycled:**
   - The torque-free rows (`DAT_LEVER=1`) turned the normal onto the start gap g₀.
   - The gap is then tested at the step's end, where it reads short by cos θ, so the same
     rows were re-fit every round.
   - The contact's own (natural) normal doesn't cycle, but adds 3–6 N·m·s a step (impulses
     act at the start positions, x₁ = x₀ + h·v).
   - **Fable's fix, `DAT_LEVER=2`:** keep the natural normal and move the weights to the start
     feature's point under the node along that normal (`ccd_active::shift_weights`, a 3×3
     solve). That's exactly torque-free (Σ wⱼ x₀ⱼ ∥ n, the discrete Noether condition).
     Result: 436 zones at 0.13 N·m·s.
6. **On the GPU, each barrier-separated phase costs about 1–1.5 µs** on the M3 Max, and that
   fixed cost sets the floor.
   - A dependent multiply-add costs about 24 ns and a dependent shuffle about 39 ns on a
     workgroup.
   - The exact solve's triangular solves cost 14.7 µs a change; an explicit inverse costs
     10.1 µs, of which 7.8 µs is the phases' skeleton alone.
   - `engine-webgpu/examples/contact_cluster_cost.{rs,wgsl}`: `MODE`, `INV`, `GROUPS`, `SKIP`.
7. **Ruled out, with numbers in the design doc:**
   - **Steps and the inner solver:** smaller steps (8 kHz: same loss); more iterations or rounds;
     duplicate-row removal (`DAT_DEDUP`); other preconditioners (`DAT_PRECOND`); Gauss–Seidel
     (`DAT_PGS`: fewer iterations, but too many GPU phases); block Jacobi (`DAT_BLOCK`).
   - **Rows and rounds:** speculative rows (`DAT_SPEC`); keeping old rows beside new ones
     (`DAT_KEEPROWS`); bounded rounds (`DAT_BOUNDED`).
   - **Other methods:** barrier/IPC-style contact (`DAT_BARRIER`: stalls at f32); penalty contact.
   - **Recovery layers:** forbidden; see rule 6.

## 6. Switches (all measurements, off by default)

| Switch | What it does |
|---|---|
| `DAT_RESPONSE=vel` | Velocity contact instead of the position response |
| `DAT_SOLVER=mprgp` | MPRGP solve (`ccd_active.rs`); `DAT_MPRGP_LONG`, `DAT_MPRGP_TRACE=n` |
| `DAT_SETTLE=sum` | The whole-pass energy settle test |
| `DAT_EXACT=1` | Exact cluster solve after APGD (note: `DAT_SOLVER=mprgp` skips it) |
| `DAT_LEVER=1` / `2` | Torque-free rows by normal / by weights (2 is better) |
| `DAT_RELIN_ALL`, `DAT_RELIN_LEN`, `DAT_BOUNDED`, `DAT_KEEPROWS` | Round re-fit variants |
| `DAT_PRECOND=active\|scaled\|power`, `DAT_PGS`, `DAT_BLOCK=n`, `DAT_DEDUP`, `DAT_GROUP=c` | Inner-solve variants |
| `DAT_CCD=n`, `DAT_ROW_ITERS=n` | Rounds and iterations per round |
| `DAT_E`, `DAT_RESTITUTE=newton`, `DAT_E_SELF` | Restitution variants |
| `DAT_ZONES=0` | Zones off (lets pairs cross) |

Diagnostics:

| Switch | Prints |
|---|---|
| `DAT_VDBG` | Each round: hits, fresh and re-fit rows, settled |
| `DAT_PASS_LOG=file` | Rounds and products per pass |
| `DAT_SOLVE_LOG=file` | One line per solve |
| `DAT_RELINWHY` | Why each re-fit failed |
| `DAT_ZONE_WHY` | The zone census and beam hops |
| `DAT_ROW_SPLIT` | The rows' work, split by own and cross pairs |
| `DAT_DUMP_ROWS=dir` (+ `DAT_DUMP_EVERY=n`) | Writes solves for the offline tools |

**The best combination so far:** `DAT_RESPONSE=vel DAT_EXACT=1 DAT_SETTLE=sum DAT_LEVER=2`.

## 7. Decisions waiting on the owner

1. **Approve the whole-pass energy test** (finding 3)? It changes what "settled" means. It
   doesn't loosen the energy rule, but it does change a test.
2. **Velocity contact as the default** while head 100 loses 12.6–16 % (target 2 %, fail at
   5 %) and its hardest steps run over real time? It's the only path that doesn't fuse.
3. **Real time at the hardest step:** about 280–360 µs measured exact against about 80 µs.
   - Let drawing drop frames at crash peaks (the owner's earlier rule: physics first, drawing
     gives way)?
   - Target faster GPUs (CUDA on Modal is the GPU target)?
   - Keep researching the per-phase fixed cost?

## 8. Suggested next work

- **Measure the batched exact solve's kernel** (rows sharing no node added together, rank-k
  inverse update). Then cut phases per change. Fixed cost is what's left.
- **Head 100's late-crush zones** (0.3–0.6 s) under the best combination, and the impact law's
  5–7 %. Physics evidence first: compare with the rigid-wall equivalent, not with our own runs.
- **If the owner approves 1 and 2:** port the best combination to Slang (CPU reference first,
  then GPU == CPU bit for bit with `bit_exact` on). After that, the scenario matrix (rung 1.5),
  Chrome validation, and the lab's control.
- **Guards still missing:** fusion across more scenarios (side, self, rigid ball); the open-edge
  ratchet (`collision_skin_open_edges`, 172 of 932 edges, which are by design: windows, wheel
  arches, lid outlines, the underside); a paint guard in CI.

## 9. How to run things

From `engine/`.

Build the crash test binary:

```bash
cargo test --release -p engine-softbody-authoring --test continuous_contact --no-run
```

Probe one crash (head 100, 0.3 s) with switches. `TAG` is a label, then any `VAR=value` pairs;
`CC_SCENE`, `CC_KMH` and `CC_SECS` pick the crash:

```bash
tools/contact-phase-cost/probe.sh TAG DAT_EXACT=1 DAT_SETTLE=sum DAT_LEVER=2
```

It prints crossings, zones, paint, `dp`/`dl` (momentum and angular momentum drift a step),
rounds and iterations. The script is a 6-line wrapper around
`target/release/deps/continuous_contact-* continuous_probe --ignored --nocapture` with
`DAT_RESPONSE=vel`.

Energy (2 runs of 0.6 s); prints contact's work. These fail their 2 % bar today:

```bash
target/release/deps/continuous_contact-<hash> continuous_energy_head_100 --exact --nocapture
```

Fusion guards:

```bash
cargo test --release -p engine-softbody-authoring --test continuous_backs_apart
```

Offline solve analysis (writes dumps first with `DAT_DUMP_ROWS=dir`):

```bash
uv run --with numpy python tools/contact-phase-cost/spectrum.py DIR
```

```bash
BATCH=1 CLUSTERS=1 PDAS=1 uv run --with numpy python tools/contact-phase-cost/active_set.py DIR
```

GPU cost kernels (Metal; Chrome with `tools/contact-phase-cost/chrome.mjs`):

```bash
cargo run --release -p engine-webgpu --example contact_phase_cost -- 120 200
```

```bash
cargo run --release -p engine-webgpu --example contact_cluster_cost -- out/meas/phase-real 36 100
```

Saved dumps of head 100 live in `out/meas/phase-real` and `out/meas/phase-samples/sNNNNN`.
They're local, so regenerate them with `DAT_DUMP_ROWS`.

## 10. Pitfalls we hit

- **Variance:** head 100 is chaotic, and zone counts swing about 2× between runs of nearby
  settings. Don't rank variants closer than that on one run; energy uses 2 runs, acceptance 8.
- **zsh:** `$cfg` holding several `VAR=value` words passes as one word, so a switch silently
  isn't set. Pass each as its own argument.
- **Two different energy numbers:** the "mechanical energy changed" line also counts the beams'
  share of h·Δv, so in velocity mode the asserted measure is **contact's work**.
- **Naga:** rejects `enable subgroups;` (Chrome needs it), drops unused bindings (the bind group
  then fails), and won't pass workgroup pointers into functions.
- **Earlier claims since corrected** (the design doc says so where it happened):
  - "Gershgorin's step is hundreds of times too small": in the scaled matrix it's tight; the
    real cause is the near-copies.
  - "Zones are mostly own pairs": by pair count they're 86 % car against car.
  - "3 µs a change on the GPU": measured 10–15 µs.
- **The code's sizes:** `ccd_vel.rs` is at 995 of 1,000 lines, so put new solver work in
  `ccd_active.rs` or a new child module.
- **Other sessions:** they work on the beams' cost (PR #153's plan; PR #161's browser
  schedules). Read open PRs before perf work.
