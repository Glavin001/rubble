# The WebGPU rung: Dawn on a Modal T4 (2026-12-02)

**Verdict.**
- Every switch tested gives the same states bit for bit through Dawn and Tint. This
  covers the fleet hoist, the coupled self split, coupled-wide, and the slot table
  (two builds).
- Every switch passed Tint's validation, with no device loss and no cold pipeline.
- In-run T4 timing agrees in direction with CUDA:
  - coupled-wide roughly halves the generated car's `explicit_frame` on the ring;
  - the self split helps the generated car and is neutral for the authored one;
  - the hoist is neutral.

Setup:
- Integration head 37617ec66 (bundle `7ebce3e44c1d09bc428c6195`), plus the harness on
  `claude/dawn-rung`.
- NVIDIA driver 620.70.06, the only driver seen in every run.
- Harness and options: `engine/tools/dawn/README.md`. Run lists: `engine/tools/dawn/runs/`.

## Measured

**Correctness.** Same-state A/Bs (`world_ab.mjs`, bit-exact on) compare every state word
from one snapshot.

- **2a, fleet hoist** (`--ab2 1`): bit for bit at:
  - derby, 20 cars, step 300;
  - mountain, 20 cars, steps 120 and 420;
  - mountain pile, 8 cars, step 840.
- **2b, self split under coupling** (ring, 110,440 bricks, scripted drive). Sides: the
  frame kernel against the self-split frame. Bit for bit for:
  - the generated sedan at steps 400, 800 and 1100 (impact at step 408);
  - the authored sedan at steps 650, 800 and 1100 (impact at step 648).

  The self-split side reported `selfSplitUsed`.
- **2d, coupled-wide** (`--ab-sched wide`): bit for bit at the same six moments. The new
  side ran `wide`; the old side ran the self split (the integration default).
- **2e, slot table.** Two builds: 724d0cea4 (bundle `44f738f…`) against c33088097 (bundle
  `d1665e…`). Per-car state hashes were identical for:
  - all 20 cars, mountain 20, steps 120 and 420;
  - all 32 cars, lab pile 32, steps 180 and 300.

  Control: two runs of the base build gave identical hashes.

**Timing.** Every number is **T4, Dawn, directional**. B over A is the GPU-time sum from
`--alternate`: the two sides take turns in one run, on the same trajectory. Below 1 means
the new side is faster.

| Switch | Scene | Old (A) | `explicit_frame` B/A | Whole step B/A |
|---|---|---|---|---|
| 2a hoist (single-step turns) | derby 20 | hoist off | 1.013 | — |
| 2a hoist (single-step turns) | mountain 20 | hoist off | 1.014 | — |
| 2a hoist (30-step blocks) | derby 20 | hoist off | 0.982 (median 0.99) | — |
| 2a hoist (30-step blocks) | mountain 20 | hoist off | 0.991 | — |
| 2a hoist (30-step blocks) | pile 8 to step 840 | hoist off | 0.981 (median 0.979) | 0.981 |
| 2b self split | ring, generated | frame kernel | 0.704 (windows 0.60, 0.75, 0.74) | — |
| 2b self split | ring, authored | frame kernel | 1.01–1.02 | — |
| 2d coupled-wide | ring, generated | self split | 0.503 (windows 0.54, 0.49, 0.50) | 0.69 |
| 2d coupled-wide | ring, generated | frame kernel | 0.359 | 0.53 |
| 2d coupled-wide | ring, authored | self split | 0.414 | 0.63 |
| 2d coupled-wide | ring, authored | frame kernel | 0.429 | 0.64 |

The CUDA numbers below are from other sessions, listed for comparison:
- 2b: −27 to −38 % for the generated car, +4.7 to +11 % for the authored one.
- 2d: 14.1 → 5.9 ms, a ratio of 0.42.
- 2e: −2.1 % and −4.5 %.

**2e timing is not resolved here.** The two builds run as two processes on two hosts, and
two runs vary by up to 1.6x (next section).

**Cross-run noise.** Two runs of the same bundle and setting (`2d-gen-new`, `2d-gen-new2`)
gave:
- step medians of 54.7 against 34.5 ms (steps 0–400);
- container times of 449 against 187 s.

Both used the same driver. Only in-run alternation gives a usable ratio.

**Ring determinism.** `ring-gen-hash` and `ring-gen-hash2` are plain runs of the same
bundle with the generated sedan.
- Their car state is identical at step 400 and different at steps 800 and 1100. The impact
  is at step 408.
- The alternated run `alt-2d-gen-wide` matches them at step 400 and differs after.

The lab, the mountain and the derby are deterministic run to run.

**Cache fills** (driver 620.70.06, the integration bundle unless noted):

| Fill | Time | Cost | Main compile |
|---|---|---|---|
| 1 | 1500 s (cap) | $0.38 | `split_group_wide` 725 s |
| 2 | 602 s | $0.15 | `split_member_wide` 480 s |
| 3 | 48 s, segfault | $0.01 | — |
| 4 | 52 s | $0.01 | — |
| 5 | 268 s | $0.07 | `wide_nosurf` 144 s |
| Ring | 225 s | $0.06 | `selfsplit_step_wide` 189 s |
| hit-application 724d0cea4 | 1204 s | $0.30 | `split_group_wide` 773 s |

In total, about seven fills for about $0.98, all on one driver version. The wasm's
`warm_pipelines` fixes the compile order; the harness cannot change it.

**Wall time.** About 0.25 s a step on the ring and 0.5–1 s on the lab with 8–32 cars. This
is Node and Dawn overhead, not GPU time.

## Inferred

- The hoist is neutral on the T4 within about ±3 %. Single-step and 30-step blocks give
  opposite signs at the 1–2 % level.
- The coupled-wide gain is the largest of these switches and holds on both cars. Chrome on
  the M3 Max should show it too, but that is not measured here.
- The ring's run-to-run divergence starts at the impact. The most likely source is
  scheduling order in the rigid World's contact or fracture, not the vehicle switches: the
  plain runs differ too. It was not traced further.

## Needs Chrome on the Mac

- Peak step times on the M3 Max, against the 8 ms target.
- Metal and Chrome compile times.
- Page behaviour.
- Main against integration (item 3, skipped here).
- Any two-build timing ratio (2e).
