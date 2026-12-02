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

- No node's list is over the cap (16 shapes) at any of these states
  (`coupling_list_stats`). The lists are valid sets that go stale: each node's own travel
  passes its skin.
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
