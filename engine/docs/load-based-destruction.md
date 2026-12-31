# Load-based destruction: progress record

Goal: one stress solver for a building's standing load and for hits, on the GPU, in real time.
This page says what works, what it was measured with, and what is still wrong. Newest first.
Physics numbers are from 30 Dec 2026, on software Vulkan, with free bodies settling as under
"The standing load", unless a row says otherwise. Nothing here
is on by default.

**Correction, 30 Dec 2026: the scores on this page are from a software renderer, not a GPU.** This
page, the pull request and the reports said "Tesla T4". The runs were in containers with a T4, but
those containers have no NVIDIA graphics driver, and wgpu fell back to Mesa's CPU renderer without a
word. The T4 sat at 0 % use. Benches now print and record their adapter, and `STRESS_REQUIRE_GPU=1`
refuses a software one. What did run on a T4 since, through CUDA, is under "On a real GPU".

## Where it stands

| Stage | State |
|---|---|
| 0 Baseline | done |
| 1 Impact maths on the CPU | passes the scores; the count of broken joints does not settle for large walls (below) |
| 2 On the GPU, through `World` | works for balls, boxes, bodies of several, flying blocks; `World` runs on a T4 through CUDA with the same code (`world-on-cuda.md`) and scores there as on the software device (`measurements/platform-agreement.md`) |
| 3 Street, debug view, playable scenes, videos | started: films through `World` (`destruction_film`), with each joint's force and the inside of a hit. No street, no playable page yet |
| 4 Speed | started: a step with a hit takes 36 to 87 ms at worst on a T4 for one structure; the target is 8 ms |
| 5 Mini city | not started |

## The approach: the strike window

`load_path` carries the standing load, as before. A hit adds a **window**: from the first touch
to the end of the step (5 ms at least), the struck pieces, their joints, the striker and the
contacts between them are stepped together at 16 µs. Joints break by strength and fracture
energy inside it. The bodies then leave with the momentum the window gave them, and the engine's
contacts of that step are re-anchored to the pieces. Nothing is rewound, no strike point is
placed, and there is no radius or threshold on contact.

- CPU twin: `stress-ref/src/strike_window.rs`. GPU: `stress-gpu/shaders/strike_window.slangh`.
- Choose it with `--config load_path --impact-response window` (bench) or
  `ImpactResponse { pulse: PulseModel::Window, .. }` (`World`).

## Scores against stress-ref

Mean score (outcomes right). The shots' rise from 80 is one scene, `wall_row_shot`: a coin toss
(below) that came up right this time, so do not count on it. The first three rows are the same bench on the same kind of
(software) device at the start of this work.

| Model | Standing | All impacts | Ball shots | Heavy rams | City-scale | Lost supports | Held-out hits |
|---|---|---|---|---|---|---|---|
| `load_path` | 93 (10/10) | 73 | 31 | 87 | 76 | 87 (8/8) | 67 |
| + `dynamic` | 93 (10/10) | 74 | 40 | 88 | 73 | 87 (8/8) | 67 |
| + `pulse_plug` | 93 (10/10) | 74 | 78 | 92 | 41 | 87 (8/8) | 55 |
| + `window`, one rule for every body | 96 (10/10) | 94 (15/16) | 80 (2/3) | 97 (8/8) | 97 (5/5) | 90 (8/8) | 96 (14/14) |
| **+ `window`, free bodies settle** | **99 (10/10)** | **97 (16/16)** | **97 (3/3)** | **99 (8/8)** | **96 (5/5)** | **90 (8/8)** | **96 (14/14)** |
| bar | 93 (10/10) | 84 | 79 | 93 | 74 | | |

The held-out hits (`scenes::holdouts`) were chosen before the model was tried on them. The
older models' held-out means are over the first 12 of the 14; two brick walls were added later
(`load_path` and `dynamic` score 92 on those two, `window` 99).

Broken joints are within 2x of the reference in all 16 impacts (worst 1.37x) and all 14 held-out
hits (worst 1.75x). They are not in `house_car_ball` (366 against 135) and `s_house_settlement`
(1223 against 459), which the scorecard keeps under lost supports.

## End-to-end tests through `World`

`engine-world/tests/strike_through.rs`. Expected values are stress-ref's. The tolerances were
set before the first run and have not been changed. Each test also checks that the wall breaks
in the step of contact, that the engine's step keeps the speed the hit gave, that the striker is
never stopped or turned back, that momentum balances (0.5 %) and that no energy is made (0.1 %).

| Test | Expected exit, m/s | Actual | Expected joints | Actual | Result |
|---|---|---|---|---|---|
| ball, free wall | 32.27 ± 4 | 32.91 | 196–798 | 335 | pass |
| ball, wall at an angle | 32.27 ± 4 | 32.91 | 196–798 | 338 | pass |
| ball, standing wall | 17.63 ± 2 | 17.92 | 276–1212 | 502 | pass |
| ball, two walls in one step | 19.45 ± 4 | 21.40 | 398–1648 | 675 | pass |
| ball, second wall further on | 26.88 ± 4 | 27.08 | 397–1656 | 725 | pass |
| light shot, one wall | 57.24 ± 25 | 46.63 | 43–182 | 90 | pass |
| light shot, two walls in one step | 3.19 ± 25, never below 0 | **−0.25** | 116–582 | 221 | **FAIL** |
| tap the wall can stop | −0.19 ± 0.25 | −0.27 | 0 | 0 | pass |
| ball rolls up to a wall | −0.10 ± 0.05 | −0.10 | 0 | 0 | pass |
| box, free wall | 23.81 ± 4 | 23.53 | 148–648 | 291 | pass |
| box, wall at an angle | 23.81 ± 4 | 23.53 | 148–648 | 289 | pass |
| box, edge first | 25.55 ± 4 | 25.35 | 208–904 | 385 | pass |
| box, two walls in one step | 15.56 ± 4 | 16.57 | 354–1550 | 640 | pass |
| box the wall can stop | −0.14 ± 0.12 | −0.16 | 0 | 0 | pass |
| vehicle-sized box, standing wall | 10.07 ± 1.5 | 9.84 | 381–1722 | 833 | pass |
| body of several boxes: flat | 23.81 ± 4 | 23.75 | 148–648 | 325 | pass |
| body of several boxes: edge first | 25.55 ± 4 | 25.70 | 208–904 | 374 | pass |
| flying block, one wall | 11.20 ± 4 | 9.08 | 192–774 | 310 | pass |
| flying block, two walls in one step | 4.79 ± 4 | 3.78 | 290–1196 | 598 | pass |

**The failure.** A 250 m/s ball loses almost all its speed to two walls (under 1 m/s left) and a
piece of debris nine steps later turns it back at 0.25 m/s. The reference leaves it 8.06, 1.05
and 3.19 m/s at its step, half and a quarter of it. It fails on Mesa's software OpenGL (two
builds, two runs) and passes on its software Vulkan (3.03 m/s): rounding decides it. The check stays as it is.

**The tests catch the bugs they are for.** With the old behaviour put back:

| Put back | What fails |
|---|---|
| contacts left from before the break | the step changes the speed the hit gave by 18.2 m/s (2.5 allowed) |
| the sweep's clamp left from before the break | the same by 23.6 m/s; exit −0.58 m/s; five checks in all |
| fragments and strikers tipped by the hit's couple | exit 18.81 m/s against 23.81 ± 4; four checks |
| the hit's last pushes lost (`strike_window_gpu.rs`) | ball at 43.24 m/s, its twin at 35.70 |

**Not covered.** Capsule and convex strikers (an error is raised, nothing is guessed). Vehicles
of several bodies held by joints: the hit does not pass through those joints.
`house_car_ball` repeats badly from run to run.

## What runs where

From runs, not from the defaults.

| Place | Strength model | Fracture inside the step |
|---|---|---|
| bench, `threshold` | threshold | off |
| bench, `load_path` (alone, `dynamic`, `window`) | load path | on |
| `World` with load path and `window` | load path | on |
| city (4 houses), broadside, timber yard | **threshold** | **off**; strikes predicted a frame ahead |
| showcase | no stress model ran in 90 steps | — |
| impact preset | could not be run (assets, limits) | not known |

So no playable scene uses this work yet.

## Bugs found on the way

- **The last pushes of a hit were lost** (fixed, `f00d2293`). A ball still pushing when the
  window ended kept momentum the pieces had been given too. Every hit that ended mid-push had it.
- Contacts made in the step between a fragment and a fixed wall started rigid, and the load path
  read the huge first force as a real load (fixed, `131992ff`).
- The window's 25 kernels were missing from the list the Metal path builds from (fixed). Metal
  itself has not been run.
- **Cars fell apart before anything touched them** (114 of 115 joints in a second). Two causes,
  both fixed. A wheel on wide ground was now and then given a contact at the ground's far rim,
  200 m off (`convex_sat_body.slang`: an edge pair that does not cross; the engine's narrow phase,
  so it could happen to any hull). And the standing load swung past what it settles to (next
  section). `engine-world/tests/car_stands.rs` has both, with the old behaviour as its control.
- A chunk that moved twice in one step (its body split by the hit, then again by the loads) could
  be left on the wrong body in the host's copy, and the run stopped later with `fracture frame of
  body … missing` (fixed; unit test in `threshold_adopt.rs`).

## The three mismatches asked about

- **`wall_row_shot`** (stops, should go through). First a buffer that filled up; fixed. What is
  left is a coin toss: with the ball moved 3 to 12 mm the reference gets through 5 times of 8,
  this model 3 of 8 (before free bodies settled), and at half its step the reference passes by
  2 cm. It now leaves at 3.1 m/s (reference 8.2).
- **`wall_row2_ball`** was 33.9 m/s, now 22.6 (reference 20.5, 20.1, 19.4 as its step shrinks).
- **`wall_shot_spall`** was 28.8 m/s, now 25.1 (reference 9.4). The reference has no settled
  answer: 9.4, 28.9 and 13.5 m/s at its step, half and a quarter. Joints: 53 against 73 to 75.

## The standing load: which bodies swing

The load path does 16 sweeps a frame and carries its state over. Its old rule (a constant momentum)
swings a new load to as much as 2.04 times what it settles to, over 46 to 163 frames. For a
building that loses a column at once that is close to right: the real frame swings to 1.94 times
(exact integration; 1.00 if the column goes slowly). For a car it is wrong: a car rings through
many times within a step and carries what it settles to.

So the rule now depends on the body. **On supports: as before. Free (a car, debris): a momentum
that grows from nothing and starts again when it works against the loads**, 1.08 times at most and
settled in 6 frames for the car, against 3.00 and 184.

Tried first: the new rule everywhere. It is the exact static answer, and with it
`b8_frame_sudden` and `s_supports_one_by_one` stand where the reference collapses (lost supports
90 to 71), though `s_house_settlement` breaks 404 joints rather than 1259 (reference 459).

What is still wrong: a building's swing has the right size and the wrong time, several times too
slow. The remedy is the building's own mass in this solve. Four ways were tried in a prototype
against exact integration, on seven structures of 17 to 1332 pieces, with a rule set beforehand
(peak within 10 % for a sudden and a slow loss, at today's work a frame). None passed:

| Way | What it needs |
|---|---|
| implicit step, conjugate gradients | 60 to 400 iterations a step |
| implicit step, Chebyshev | 80 to 4,600 |
| each body as one oscillator round its settled answer | within 10 % on five of seven, but only given that answer exactly |
| implicit step, multigrid | 4 to 25 cycles, two to ten times today's work |

All four fail for one reason: a load crosses a building too slowly at 16 sweeps. It waits for
stage 4, whose coarse solve is what fixes that.

## Does it settle as the step shrinks?

The CPU twin, first hit only, 9 ms window. Joints and speed along the hit at 16, 8, 4 and 2 µs.

| Hit | 16 µs (used) | 8 µs | 4 µs | 2 µs |
|---|---|---|---|---|
| `house_ball_ram` | 236, 3.48 | 239, 3.42 | 241, 3.38 | 240, 3.38 |
| `house_heavy_ram_v5` | 212, 3.58 | 210, 3.57 | 213, 3.56 | 212, 3.56 |
| `wall_ball_ram` | 333, 33.90 | 334, 33.68 | 391, 33.73 | 430, 33.53 |
| `b5_ball_v15` | 396, 13.64 | 492, 13.59 | 618, 13.51 | 716, 13.48 |
| `b5_ball_v40` | 878, 36.45 | 886, 36.55 | 1053, 36.59 | 991, 36.59 |
| `tall_wall_ball_v75` | 854, 23.56 | 929, 21.81 | 1054, 20.86 | 1216, 18.73 |
| `wall_shot_perforate` | 68, 66.34 | 110, 50.96 | 88, 50.28 | 81, 43.73 |
| `ho_thick_shot_v300` | 37, 62.33 | 39, 56.72 | 99, 41.57 | 95, 29.68 |

(House rows run at 11.6, 5.8, 2.9 and 1.4 µs.) Houses settle. Rams settle in speed. **Joint
counts in large walls keep rising, by up to 1.8x, and fast small shots do not settle.** The
acceptance line "independent of step size beyond the reference's own spread" is not met there.

Energy made in a window, of the striker's: 0.6 % or less in the scorecard's impacts except
`wall_glance45_v60` (1.2 %) and the wall rows (1.0 to 1.2 %); 1.7 % at worst in the held-out
hits at the step the GPU uses; at 4 µs it is 0.3 % or less everywhere. Momentum of a
free wall and its ball balances to 3e-7.

## On a real GPU

Since 30 Dec 2026 `World`, the scorecard and the films run on a T4 through CUDA as they are:
`world-on-cuda.md`, `measurements/platform-agreement.md`. What follows came before: six saved hits
on a Tesla T4, replayed by the CUDA host of the time (deleted since), each launch timed.

**Results hold.** Every hit repeats bit for bit. Joints and exit speeds are those of the software
renderer to within the scene's own spread: moving the ball of `wall_row2_ball` by 1 to 5 micrometres
gives 692 to 763 joints and 20.6 to 23.1 m/s (reference 20.5); the T4 gives 693 and 22.6. The T4 did
show one real fault, a kernel Slang's CUDA output got wrong (fixed; the build now refuses the
pattern).

**Speed**, the fracture's part of the worst step of each hit, ms:

| Hit | Pieces | Before | Now |
|---|---|---|---|
| `wall_ball_ram` | 220 | 64 | 36 |
| `house_ball_ram` | 319 | 78 | 50 |
| `b5_ball_v20` | 840 | 82 | 53 |
| `tall_wall_ball_v75` | 2440 | 132 | 87 |

What made the difference, none of it changing a result (five scenes hash the same on software
Vulkan before and after):

- a joint is worked out once, not once for each of its pieces;
- pairs that cannot have closed their gap yet are passed over (about 90 % of them);
- the points of a near pair are shared out over the threads of a group, not left to one thread;
- a piece adds its forces eight at a time, not one read after another.

**A substep waits for its slowest thread, not for the amount of work.** Found by doing one kind of
work twice and seeing what got slower: twice the joints cost nothing, twice the contact points of a
near pair doubled the pass.

Tried and dropped: every substep in one launch of one group. It saves the launches (about 10 ms) but
leaves the work to one of the GPU's 40 processors: 142 ms for the house against 81, same kernels.

**Not good enough yet.** With the window on, a step in which nothing is struck still costs 7.5 ms
on the T4: its 2,064 empty launches. Nothing here has been timed in Chrome.

Rigid scenes against the base branch (30 Dec 2026, software Vulkan, `rigid_gate`, sleep off, eight
checkpoints over 60 steps, a CCD ball fired in at step 20): six of seven scenes hash bit for bit the
same. The seventh, `Wall Smash (2k)`, is the same to step 50 and other at 60, once the ball meets the
wall, and one fix accounts for all of it: the sweep's nearest point on a triangle (`triangleClosest`,
`ccd_step.slang`), which from corner weights stopped a cast 2 mm short on a floor 200 m across.
With the old formula put back the scene hashes as the base does. Speed: no difference beyond the
software renderer's noise (alternating runs; `Wall Smash`, the one in doubt: 14 pairs, the new build
slower in 8, median ratio 1.02 where one build's own runs differ by up to 1.3 times).

## Films

`engine-world-lab/examples/destruction_film` runs a take through `World` and draws it: loads,
the force in every joint, or the inside of one hit. Nothing in a take is scripted but what is
thrown. All of it is on a software device so far, so it says nothing about speed.

- One 100 kg ball at 0.7, 12 and 60 m/s (`speeds`). The reference: nothing breaks and it comes
  back at 0.1 m/s; through, leaving at 4.3 m/s (379 joints); through, at 32.7 m/s (565). The take
  has not been run yet with these speeds.
- One car at 3, 10 and 25 m/s (`cars`): it stops at a wall that holds; both are damaged; both are
  wrecked. **The reference disagrees at 3 m/s**: two steps in, its wall has lost 118 joints and
  its car 74. Its runs are not finished, so none of the three is compared yet.
- A car and a bus into a row of shops at 15 m/s (`storefront`) runs to the end of its third second
  now that a piece no longer goes missing, but 3,071 of about 3,800 joints break. That looks like
  too many for two vehicles, and has not been checked against the reference.
- A skidding car loses 2 to 8 joints before it reaches anything. The reference loses 6 standing
  and 68 in 0.1 s of skidding at 25 m/s: this car is fragile there too.
- The engine's friction overshoots on a sliding ball: launched at 1.00 m/s without spin, it goes
  to 0.56 and back to 0.80 m/s round the 0.71 m/s it should roll at. No energy is made. Not fixed;
  it matters for the rolling ball.

## Other tests

- `strike_window_gpu.rs`: GPU against twin in three scenes; same joints (54, 90, 335), exit
  within 0.5 m/s; passes on software Vulkan.
- `stress-gpu` on software Vulkan: six tests fail, and three of its `blast` test programs crash the
  driver. The six fail the same way on the code from before this work (`a0485c0b`):
  `every_method_is_classified` (eight method switches that came with #209), `two_sum_and_two_product…`,
  `coupled_frames…`, `solve_modes…`, `overhang_snaps…` and `catalogue_matches…`.
- CI builds the wasm pages, the C library on three systems and the kernels for CUDA.
- One `World` test, a vehicle-sized box through a wall, crashed the software Vulkan driver in the
  engine's own broad phase. It is Mesa's bug: it reads a buffer's size through a null address in a
  branch no lane takes. `tools/software-vulkan/null_lane.c` steps over it, and the test passes.
- `fracture_models.rs`: two of 12 fail, `a_strike_keeps_momentum_and_a_slow_shot_does_not_pass`
  and `holed_at_and_above_the_ballistic_limit_and_exit_speed_rises`. They test the older
  `impact_local` model and fail with the same numbers on `a0485c0b`, from before this work.
- Not run: Metal, Chrome, the lab page's new `window` choice.

## The questions asked at the start

1. *Anything landed since?* `main` merges cleanly into #209's head; nothing found after 30 Dec.
2. *The reference on big scenes.* A house hit by a car-sized ball: 19 s on 2 cores for 0.25 s.
   A house rammed or shot: 235 to 356 s for 0.5 s. Settlement: 131 s for 0.25 s. No vehicle of
   parts and no building falling on another has been run in it for this work.
3. *`load_path` on a city of 10k, 100k, 700k pieces.* Not measured.
4. *Controls that exist.* `play.html` and `broadside.html` shoot balls. Driving, flying and a
   rolling ball inside a fracture scene: not checked.
5. *GPU.* Modal T4 and L4 through CUDA only: their containers no longer carry the driver Vulkan
   needs (checked on both, in sandboxes and functions). Locally only software Vulkan.
6. *Reference results in the repo.* 44 before; the 14 held-out hits are added.

## Next

1. The street (stage 3): a debug view, playable hits, videos.
2. Speed (stage 4). First the empty launches of a step with no hit. Then tiles: a group that takes
   100 to 200 pieces and their neighbours a few substeps on in its own memory, so that a launch does
   four or more substeps. (The stop rule set before this round, 50 ms a hit on one house without
   changing a result, is just met.)
3. `house_car_ball`: why 2.7 times the joints. 603 at first; 366 since free bodies settle. A
   shorter window is not the answer (tried before that: 1 ms 516 joints, 5 ms 473).
4. The joint count's rise with finer steps in large walls.

## Reproduce

From `engine/stress-oracle`, with `slangc` on the path:

```bash
cargo run --release -p stress-rubble --example stress_bench -- --solver fracture-gpu --set impacts --seconds 0.5 --repeats 1 --config load_path --impact-response window > run.jsonl
```

```bash
python3 scripts/destruction_score.py --reference ../docs/measurements/destruction-scorecard/reference/impacts__*.json --run window=run.jsonl --md run.md
```

```bash
cargo test --release -p stress-rubble --test strike_window_gpu -- --nocapture
```

```bash
cargo run --release -p stress-ref --example strike_window -- impacts --ms 9 --safety 0.3825
```

From `engine`:

```bash
cargo test --release -p engine-world --features stress --test strike_through -- --nocapture
```
