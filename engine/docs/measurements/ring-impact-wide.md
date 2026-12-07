# The ring's impact on the wide passes (2026-12-02)

Branch `claude/ring-impact-wide` (from `claude/wide-floor`). Page `brick-ring-drive.html`:
the generated sedan into the 110,440-brick ring at 100 km/h run-up, rigid sleep on. In
Chrome, steps 407–416 (t 6.78–6.93) take 8.2–8.8 ms, step 411 10.6 ms. The car's frame is
5.6–5.9 ms there, against 3.3–3.6 elsewhere.

## Verdict

**The coupling's candidate lists are rebuilt for a third of the nodes every substep.**
Each rebuild scans every proxy shape (160–207 at the impact). The coupling's count runs on
the list dispatch's coupling workgroup, one per car (`wideCoupleApart` → `cplFoldC` →
`cplCountListedGr`), so those scans run on one GPU core.

- **Rebuilds** (`cplListMode` returns 2 after the frame's first step), per car frame of 34
  steps from the state, of 548 × 33 = 18,084 node-steps:

  | step | rebuilds | proxies |
  |---|---|---|
  | 398 | 0 | 0 |
  | 405 | 5,686 (31 %) | 183 |
  | 411 | 6,521 (36 %) | 207 |
  | 416 | 2,647 (15 %) | 160 |
  | 440 | 0 | 75 |

- **Correction:** most rebuilds are nodes **over the cap** (16 shapes). The kernel counts
  this, in a measurement build with counters in the list words. `coupling_list_stats` at
  the saved state (no node over the cap) does not show it. The cause of the difference is
  not found. Builds per car frame, and how many are over the cap:

  | step | builds | over the cap | shapes a build, mean (max) |
  |---|---|---|---|
  | 405 | 6,165 | 3,956 | 25.6 (105) |
  | 411 | 7,298 | 4,356 | 20.6 (90) |
  | 416 | 2,547 | 1,649 | 15.7 (90) |
  | 440 | 548 | 0 | 5.7 |

  A node over the cap keeps no list. It scans every shape and builds again at the next
  substep.
- Leaving the shapes' travel `E` out of the decision gains only 0.15–0.4 ms. The skin
  (`cplListMargin`: 1.25 × the node's speed at the build over the frame's remaining steps)
  is what runs out, as the nose's nodes change speed in the crush.

The list workgroup itself (the self pair list) is not the cause. It is about 0.86 ms a frame
before, during and after the impact. The kept self pair list does not grow: 6,300–7,300 pairs
a build at every state. All 574 triangles are tested in every step, before the impact too.
Builds a frame: 1 before, 6–8 at 405, 2–3 at 411, 1 from 416. A build costs about 0.12 ms
on Metal (rebuilding every step costs 6.3–7.1 ms against 2.25).

## Measurements (M3 Max, wgpu Metal; `brick_ring_drive_probe` BR_BOUND)

The car's frame alone, from the World's state after step K: 34 steps, median of 10
frames, best of 2 rounds, GPU ms. Every switch is applied again after each restore. A
restore puts back the coupling's and the drive's header words; runs before this fix
measured "coupling off" with the coupling on.

| state | base | coupling off | count pass off (time only) | phase B off | lists kept every step (time only) | candidate list off |
|---|---|---|---|---|---|---|
| 398 | 2.22–2.27 | 2.21–2.25 | 2.23 | 2.22 | 2.59 (2.57 base) | 2.27 |
| 405 | 5.29–5.81 | 2.78–3.07 | 3.42 | 5.26 | 3.33 | 5.07–5.78 |
| 411 | 5.37–5.44 | 2.71 | | | | 5.07 |
| 416 | 4.49–5.20 | 2.67–2.96 | 3.33 | 4.51 | 3.51 | 4.94–5.00 |
| 440 | 3.20–3.52 | 2.64–3.00 | 3.59 | 3.46 | 3.48 | 4.02–4.50 |

- The list dispatch (each dispatch timed apart) is 3.05–3.32 ms at 405 and 411 and
  2.1–2.8 at 416. With the coupling's workgroup returning at once it is 0.89–0.97.
- With the count off, the list dispatch is 0.85–0.91.
- The drive (wheels' pass off, no throttle, brakes) changes nothing.
- The "count off", "phase B off" and "lists kept every step" columns come from throwaway
  kernel builds that read the beam order's pad bits 18/19. They were never committed;
  `out/wf/throwaway*.py` in the worktree holds them.
- The rebuild counts come from a throwaway build with two more list words a vehicle
  (`out/wf/throwaway4.patch`). The probe prints them with BR_BOUND_REBUILDS=1.

## Self hits on the wide passes

- The hits pass grows 0.53–0.81 → 1.06–1.13 ms a frame from the impact on, with 4–11 self
  hits a substep. That count is under `HITS_LOCAL_CAP` (48), so the step takes
  `selfApplyLocal`.
- `selfApplyLocal` is a fixed chain of barriers, the same for 1 hit or 48. Each of its 4
  items a hit also loads the node's beam sum (`beamSum`).
- The slot map's clear runs over all 548 nodes on a step with hits.
- The chain is latency, not work. No lossless change of 2 % or more was found in it outside
  `beamSum` (not ours).

## Rigid step

During the impact the rigid step is 2.3–2.9 ms, against 1.5–1.85 before it. It follows the
awake bodies: about 95 before, 98 → 1,209 through steps 404–416, and 1,581–2,795 after.

## Rows

`ring_impact` (step 405) and `ring_impact_411` are portable-only matrix rows (CUDA):
`tools/scenario-matrix/matrix.py` RING_ROWS says how the probe makes them. The rigid World
is not in them: the `.pfx` holds the car's frame with the proxies as the window placed
them. The `.wfx` (36 MB) is over Modal's data cap.

On CUDA (T4, `run.sh --cuda cplon ring_impact ring_impact_411`, time only: the halves differ
by design), the car's frame with the coupling on against off is 10.07 against 4.34 ms at
405 and 9.88 against 4.43 at 411. The cause reproduces there, larger: 5.5–5.7 ms of
coupling a frame. Any fix's single-build A/B runs on these rows.

## The fix: skin levels (`PERF2_CPL_LIST_SHRINK`, on by default)

Perf2 bit 7, bit 17 of the word after the beam order. `explicit_beams_rigid_count.slang`
`cplListLevels`, `cplListLevelWord`.

A node's build takes the skin m / 2^L. L (0..3) is the node's level, kept in the low two bits
of its list's validity word. That word is lowered by 3 units in the last place first, so it
never states more validity than the build's.

- An over-cap build raises the level.
- A build whose shapes within twice its skin fit the cap lowers it.

Any skin's list holds every shape the node is inside, in shape order, so the results are the
same bit for bit.

**The design differs from the brief:**

- **Candidate 1 is dropped.** It took the skin from a bound that holds through the crush: the
  fastest node, 41.9 / 24.0 / 15.1 / 9.9 m/s at 405 / 411 / 416 / 440. It put more nodes past
  the cap: 4,823 / 4,847 / 2,590 over-cap builds at 405 / 411 / 416. It slowed 416 and 440:
  4.87 against 4.65 ms, and 3.33 against 3.24.
- **Candidates 2 and 3 do not fit the kernels.** `cplCountListedGr` is inlined 6 times in
  the self-split kernels, inside further copies (selfsplit_frame calls `cplFoldC` and
  `coupleStep` three times each). A second pass over the shapes for over-cap nodes alone, at
  83 statements, added 1,605 to `--dup-check`'s sum, against 616 of headroom.
- **What fits:** the levels add 2 statements to `cplCountShapes` net. The margin is no longer
  under a branch, since only builds use it.

Over-cap builds, from the levels-on run:

| step | levels off | levels on |
|---|---|---|
| 405 | 4,053 | 308 |
| 411 | 3,896 | 352 |
| 416 | 1,681 | 209 |

Rebuilds fall from 5,635 to 3,924 at 405 and from 6,030 to 4,448 at 411. At 416 they rise
from 2,074 to 2,719, the smaller skins expiring sooner, but that frame is faster too.

**Metal**, the car frame (34 steps, GPU ms, best of 2 × 10). The run went with the levels on
from the start (`RUBBLE_PERF_FLAGS2=225`), and each state was toggled off from the same
snapshot. Every state word is equal after a frame.

| step | on | off | delta |
|---|---|---|---|
| 398 | 2.267 | 2.262 | 0 |
| 405 | 4.998 | 5.292 | -5.6 % |
| 411 | 4.829 | 5.337 | -9.5 % |
| 416 | 4.168 | 4.370 | -4.6 % |
| 440 | 3.212 | 3.228 | -0.5 % |

**CUDA** (T4, `run.sh --cuda perf2=128`): ring_impact 9.33 against 10.16 ms (-8.1 %), and
ring_impact_411 9.05 against 10.09 (-10.3 %), bit for bit. The full matrix is bit for bit on
every row, with none slower past the gate.

- drive: +4.1 % in the first run, -0.1 % when run again.
- bricks: +1.2 % and +1.4 %, in the noise.
- Every other row is within ±0.6 %.

The ring fixtures were saved with the levels off, so their first frames run from levels that
the saved words' low bits give. That is lossless, and those frames are slower than steady
state.

**Tests:**

- `explicit_vehicles` `the_coupling_candidate_list_*` add runs with the levels on, and on at
  the ceiling skin (4 m, nodes past the cap), compared bit for bit.
- The probe's `BR_BOUND_P2=128` toggles the switch and compares state words after a frame.
- UI: vehicle-lab.html "coupling list skin levels"; brick-ring-drive.html "contact list
  skin levels" (`setExplicitKnob('couplingListLevels', on)`).

## The approach (t 0.5–6.5 s): the first two seconds are over 8 ms

Neither ring row judged the drive up to the wall: the unlocked rows count their first 8 s as first
load, and `ring-gen-lock` starts at 6.5 s. The frame-locked row `ring-gen-approach-lock` (t 0.5–6.5 s)
does. Chrome, M3 Max, 2 runs, this branch merged with the rest query in lanes (PR #198), no other GPU
user seen. GPU ms per step, median of each simulated half second (run 1 / run 2):

| Sim s | Step | Rigid `step` | Car frame | Steps over 8 ms (of 30) |
|---|---|---|---|---|
| 0.5–1.0 | 12.55 / 12.17 | 9.85 / 9.50 | 2.55 / 2.51 | 30 / 30 |
| 1.0–1.5 | 10.38 / 10.12 | 7.75 / 7.43 | 2.51 / 2.53 | 30 / 30 |
| 1.5–2.0 | 8.68 / 8.27 | 6.02 / 5.56 | 2.55 / 2.52 | 30 / 21 |
| 2.0–2.5 | 8.10 / 7.70 | 5.39 / 5.05 | 2.53 / 2.49 | 20 / 2 |
| 2.5–3.0 | 7.33 / 6.86 | 4.64 / 4.14 | 2.51 / 2.48 | 0 / 0 |
| 3.0–3.5 | 6.38 / 6.19 | 3.70 / 3.49 | 2.54 / 2.49 | 0 / 0 |
| 4.0–4.5 | 4.31 / 4.41 | 1.55 / 1.71 | 2.52 / 2.49 | 0 / 0 |
| 6.0–6.5 | 3.15 / 3.96 | 0.53 / 1.39 | 2.53 / 2.48 | 0 / 0 |

Worst step 13.80 / 12.63 ms, 110 / 83 steps over 8 ms, all before t 2.5 s. The car's frame is flat at
2.5 ms; the whole excess is the rigid step while the 110,000 bricks, which start awake, fall asleep.
The first half second is not recorded here.
