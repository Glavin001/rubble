# The primal tail from the first small colour: measured, not adopted

2026-12-01, M3 Max (40-core GPU), branch `claude/primal-tail-colours` on `origin/main`
222de9276, release builds, GPU shared with other sessions under the lock.

## Result

**No populated colour is cheaper inside the single-workgroup tail than as its own dispatch.**
A colour of at most 8 bodies (one batch at 8 lanes) costs the same either way; from about 19
bodies (3 batches) the fused colour is slower, and it grows with the batches: +0.13 to +0.23
ms a step on Brick Ring 110k for a 19-body colour, +1.2 ms for a 125-body one, +12 ms for a
1,028-body one. Only empty colours (the plan's headroom) are cheaper fused, by about 0.01
ms a step (Sphere Pile 1k). The crossover body count is therefore **about 9 bodies (one
batch); there is no populated colour where fusing wins**, so the mode stays off and is not
proposed as a default.

**What the tail costs instead: the latency of one body's solve.** A small colour's dispatch
costs about one batch of the single workgroup (12 to 16 us in sequence on Metal, 23 to 35 us
alone with cold caches): one body's whole chain (its CSR edges, each contact's rows, the
reduction over its lanes, the 6x6 LDLT, the pose write), a run of dependent loads with no
other work to hide them. The dispatch around it adds only its launch and barrier (about 2
us on Metal: the replay's launch floor is 0.002 ms). Fusing removes the launch; it cannot
remove the latency, and every batch past the first adds a full latency. Making the tail
cheaper means fewer colours (each colour is one latency per iteration) or a shorter
per-body chain (more lanes per body in small colours shortens the accumulation; it changes
the reduction's summation order, so results would differ within tolerance, as 8eg's lane
policy did: an owner decision, not measured here).

## Method

The mode (`StepModes::primal_tail_below`, `ENGINE_PRIMAL=colours[:T]`, off by default) is
the generalised bit-identical tail:

- `write_color_args` (`world_step_coloring.slang`) finds this step's first colour with fewer
  than T bodies (`primalTailFirst`, from the GPU colour counts), gives that colour's and
  every later colour's indirect dispatch no workgroups, and writes the colour + 1 to
  `StepCounters` byte 76 (`_pad3` / `_pad5`, unused before). T is host word 30 bits 16..31.
- `solve_primal_sparse_tail` (`world_step_primal.slang`, `primalTailBounds`) with pass bit 24
  (`TAIL_FROM_SMALL`) starts at the earlier of the pass's first colour `h` and that GPU
  colour, and solves every colour to the last with its dispatch's lanes (the 8-lane sparse
  lanes from `q`, as without the mode). No CPU readback in the step.
- The host encodes colour dispatches for `[0, h)` with `h` = last step's first small colour
  + 1 (`TAIL_COLOUR_HEADROOM`), from the counters it already reads back (`set_plan_tail_hint`
  for the pipelined World); a wrong `h` changes only the cost. The pass table gains a slot
  per `(h, q)`, `0 <= h <= q <= 32`, both passes (`tail_colour_pass`, 1,122 slots), so
  the tail is one dispatch an iteration plus one for stabilisation, with no 8-colour limit.

Measured with a same-input A/B in one process: `metal_profile --tail-ab 0,9,33,...` replays
the next step's whole plan (one command buffer, as MetalSim encodes it) 7 times from one
snapshot for each threshold, three rounds, with the plan built as after a step with the
mode on (`set_plan_tail_hint`), and hashes the bodies after each run
(`profile::replay_whole`). Sleep off (`--no-sleep`), 120 warm-up steps, so every body is
awake and the scene has settled. Command (from `engine/`):

```
LIMIT=300 scripts/metal-profile.sh --scene "rigid:Brick Ring (110k)" --no-sleep --warm 120 \
  --steps 5 --split 0 --reps 7 --no-replay --tail-ab 0,9,33,160,500,1200,2500,5000 --tag tab-ring110k
```

Outputs: `out/metal-profile/tab-ring110k/`, `out/metal-profile/tab-small/` (not committed).

## Colours (step 125, the replayed step's input; bodies, largest CSR degree)

| scene | colours |
|---|---|
| Brick Ring 110k | 36305, 34097, 20922, 10804, 4396, 2345, 1028, 394, 125, 19, 4, 1, 0, 0, 1 (degree 14; the 1-body colours 2 to 4) |
| Brick Ring 9k | 2994, 1512, 1266, 1026, 900, 706, 447, 213, 57, 9, 1 (degree 12 down to 5) |
| Box Pile 32k | 10634, 7870, 5904, 4126, 2478, 864, 119, 5 (degree 11 to 13) |
| Sphere Pile 1k | 400, 440, 160 (degree 2) |

Per colour alone (kernel replay, Brick Ring 110k step 141, first iteration, us; workgroups
in parentheses): 250 (2270), 248 (2120), 182 (1301), 115 (673), 69 (279), 49 (305), 39
(141), 37 (55), 34 (19), 33 (4), 35 (1), 23 (1). From 141 workgroups down the time is flat
at 23 to 39 us: one body's latency, not work. The 16 empty headroom dispatches an iteration
have no workgroups.

## Whole step (ms, median of 7 runs from one input, three rounds; delta against T = 0)

**Brick Ring 110k** (125 dispatches at T = 0):

| T | tail from colour | dispatches | round 1 | round 2 | round 3 | delta |
|---|---|---|---|---|---|---|
| 0 (off) | - | 125 | 10.646 | 10.778 | 10.596 | 0 |
| 9 | 10 (4, 1, 0, 0, 1 bodies) | 93 | 10.675 | 10.795 | 10.676 | +0.03, +0.02, +0.08 |
| 33 | 9 (+19) | 89 | 10.778 | 11.011 | 10.800 | +0.13, +0.23, +0.20 |
| 160 | 8 (+125) | 85 | 11.867 | 11.968 | 11.791 | +1.2 |
| 500 | 7 (+394) | 81 | 14.991 | 15.286 | 14.948 | +4.3 to +4.5 |
| 1200 | 6 (+1028) | 77 | 22.890 | 23.397 | 22.759 | +12.2 to +12.6 |
| 2500 | 5 | 73 | 40.35 | 40.97 | 39.70 | +29 to +30 |
| 5000 | 4 | 69 | 64.19 | 65.37 | 65.11 | +54 |

**Brick Ring 9k** (109): T = 9 (colour 10 on, 1 body) +0.006, +0.013, -0.044; T = 17/33 (colour
9 on, 9 bodies) +0.04, +0.09, -0.02 / +0.03, +0.33, -0.01; T = 65 (57 bodies) +0.30, +0.25,
+0.18; T = 257 (213) +1.1 to +1.2; T = 1025 +9.2.

**Box Pile 32k** (97; rounds 2 and 3 were disturbed, spread to 1.4 ms on equal plans): T = 9
(colour 7 on, 5 bodies) +0.02, +0.02, +0.15; T = 129 (119 bodies) +1.2 in the quiet round;
T = 1025 +5.3 to +5.5.

**Sphere Pile 1k** (130): T = 9 to 129 (only the empty headroom colours) -0.015, -0.008,
-0.009 (0.63 ms a step, 1.5 %); T = 257 (160 bodies) +0.78; T = 1025 +4.85.

Batch cost from these (Brick Ring 110k, 4 iterations): colour 8 (125 bodies, 16 batches)
adds 1.0 ms over T = 33, about 16 us a batch; colour 9 (19 bodies, 3 batches) adds 0.1 to
0.2 ms, 12 to 16 us a batch less the dispatch it saved. A dispatch of such a colour costs
about one batch.

## Bit for bit

Every threshold gave the same body hash after the whole step, in every run and round, on
all four scenes (one distinct hash per scene across 8 thresholds x 3 rounds x 7 runs:
110k `0276fd22a428e6bb`, 9k `77ef8bec1021025a`, Box Pile 32k and Sphere Pile 1k one each).
The results do not depend on the threshold. This is MetalSim from one input; the WgpuSim
same-state test suite was not written because the mode is not proposed for adoption.

## Native wgpu (WgpuSim through the World, naga on Metal)

`BR_SECS=2.2 BR_TAIL_AB=0,9,33,160 BR_TAIL_AB_AT=120 scripts/gpu-lock.sh --limit 300 --
target/release/examples/brick_ring_drive_probe`: the demo ring110k (no car, sleep off, every
brick awake), step 120, `WgpuSim::kernel_replay` whole step (one pass) 9 runs from one input
per threshold, three rounds. Colours: 36436, 34280, 21058, 10715, 4307, 2222, 933, 355, 112,
20, 2, 0, 1.

| T | tail from colour | round 1 | round 2 | round 3 | delta |
|---|---|---|---|---|---|
| 0 (off) | - | 12.059 | 12.110 | 12.107 | 0 |
| 9 | 10 (2, 0, 1 bodies) | 12.149 | 12.148 | 12.250 | +0.09, +0.04, +0.14 |
| 33 | 9 (+20) | 12.323 | 12.404 | 12.347 | +0.26, +0.29, +0.24 |
| 160 | 8 (+112) | 13.992 | 13.865 | 13.857 | +1.9, +1.8, +1.8 |

Same shape as Metal, slightly worse: naga's primal code makes each batch slower (the
backend-gap study's 40 to 60 %), and the tail runs its batches one after another. The
replay has no state hash, so this run checks timing only.

## Not run, and why

- **Chrome**: the page control and the Chrome run were not built: the native data already
  shows no populated colour wins, so the stop rule of the task applied. Chrome's launch and
  barrier per dispatch may be larger than Metal's; it would change only the one-batch
  colours (a few dispatches a step), and a Chrome A/B needs the page control first.
- **Same-state WgpuSim tests, rigid gate, Chrome WGSL validation, compile cost**: not run
  for the same reason. The kernel edits are on the branch for reproduction only.
