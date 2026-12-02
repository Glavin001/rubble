# One car's own step: what the floor is made of, and the physical minimum (2026-12-02)

Branch `claude/own-step-floor` (off `claude/own-step-scaling`). Measurement only: no kernel
change is proposed as built. The question: one generated sedan driving alone (`own1`,
surface contact off, no hits) costs about 113 µs a substep timed on the wide passes and
142 µs on one workgroup a car. What are those microseconds made of, and what is the least
this car's substep can cost on this GPU under each design?

Car: `out/gen/sedan_new` (548 nodes, 4,343 beams, 574 collision triangles, 426 contact
candidates, raycast wheels, centred damping on). Mac: native wgpu on Metal, M3 Max, the
fast profile, bit-exact on, 34 substeps a 60 Hz frame; µs a substep = ms a frame / 34 ×
1000. The GPU is shared with other sessions through the GPU lock, so frame figures move
by ±0.3 ms between processes; only the A/B deltas within one process are read.
Logs: `out/floor/logs/` in the worktree; scripts: `tools/own-step-floor/`.

## Already answered elsewhere (cited, not re-measured)

| question | answer | where |
|---|---|---|
| fixed cost of a dependent dispatch of a small kernel | 2.2–2.7 µs (4.4–5 at 32k threads); +0.2 µs a sequential load a thread; the dispatch waits for its longest thread | perf doc §8.1 |
| in-frame dependent dispatch; empty indirect; timestamp cost | ≈2 µs; ≈1 µs; ≈3.4 µs added per timed pass | perf doc §8.31 |
| one workgroup: throughput or longest chain? | a full-lane phase is bound by the core's throughput (0.35 ns a warp-instruction), not its longest chain; a barrier 0.073 µs; scattered device loads 23–29 ns a warp-load | perf doc §8.42 (microbenchmarks) |
| floor of this car on one workgroup | 31–37 µs a substep (1.04–1.10 ms a frame fast, 1.25 strict), core + centred damping + self-collision + contact, **no wheels, no coupling** | perf doc §8.42 |
| the member step (one workgroup) by phase | 145.7 µs: body 90 (self-collision 19, nodes 15, wheels 11, coupling 2, beams + centred + barriers ≈43), prologue 3, dispatches 9 | `car-step-floor.md` §1.3 |
| the cars run side by side | Mac: member step flat 1→16 cars; T4: grows past 4 MB L2 | `own-step-scaling.md` |
| hits with levels | the per-hit dependent chain, paid once a level; nothing scales with the group | PR #193 |

So step 3's per-phase split is §1.3's and is not repeated; only the "half the beams" test
was new.

## 1. The wide path, one car (`own1`), per unit

The schedule a substep (`FramePlanner::wide_plan`, the lab's default with the reused pair
list and fused aux): nodes → centred beams → centred nodes → beams (+ tested triangles'
geometry) → list → [walk, rebuild steps only] → pairs → hits (+ the next step's tyres).

| unit | workgroups (256 threads) | timed, µs a substep | in-frame by repeat, µs a substep | repeat bit for bit | depends strictly on the unit before? |
|---|---|---|---|---|---|
| nodes (+ coupling header, slot and grid clears) | ⌈(548 + slots + 1,024)/256⌉ ≥ 7 | 16.5 | not measurable (a second integration diverges; the run hung to its alarm) | — | yes (prev. beams' forces, prev. hits) |
| centred beams | 17 | 6.2 | 7.1 (time only) | no | yes (each node's Δv) |
| centred nodes | 3 | 9.1 | (29: state diverges, not usable) | no | yes (every incident record's correction) |
| beams (+ triangle geometry) | 21 | 16.2 | **11.8** | yes | yes (corrected v) |
| list (one workgroup a car; + next step's coupling, wheel rays) | 1 | 35.0 | **24.7** | yes | **no on beams**: needs positions only (geometry sits on the beams dispatch by placement) |
| walk (≈1 a frame) | indirect | (timed figure 8.16 ms a frame is an artefact) | 0.23 ms a frame | yes | yes (list) |
| pairs | indirect | 12.9 | **9.4** | yes | yes (list) |
| hits (+ deferred breaks, list bookkeeping, next tyres) | 1 | 24.1 | ≈28–34 (time only) | no | yes (pairs; beams' deferred breaks) |
| **frame** | | 113 (timed) | **94** (3.19 ms untimed) | | |

Of the 6 per-substep units (nodes, centred beams, centred nodes, beams, self-collision,
hits) **5 are strictly dependent on the one before; the self-collision unit is not** (it
needs the corrected positions, not the beam forces), so the critical path today is
nodes → cb → cn → list → pairs → hits with beams beside it in principle.

Timed minus untimed, for the three bit-for-bit units: beams 4.4, list 10.3, pairs 3.5 µs —
the timestamp artefact of §8.31 (≈3.4 µs) plus, for the list, its own phases' serialisation.

## 2. Fixed against work-proportional latency of a non-empty dispatch

Repeat A/B (`--ab-switch repeat`, `RUBBLE_REPEAT_LAUNCH=<unit>`: the unit encoded twice in
a row, an idempotent unit ends bit for bit, its in-frame cost is the wall delta). One car
against eight (the default fleet path runs the same wide kernels for 8 cars apart;
`--wide 1` is refused at 8 and 32: `wide passes: false`, and at 32 the wide units do not
run at all, so 32 is not a Mac point):

| unit | 1 car | 8 cars | items a car | fit: fixed + per item |
|---|---|---|---|---|
| beams | 11.8 µs | 19.7–21.2 µs | 5,343 (beams + candidates + triangles) | **≈10.5 µs + 0.25 ns an item** |
| centred beams | 7.1 µs | 16.5–18.2 µs | 4,343 | ≈5.8 µs + 0.31 ns a beam |
| list (a workgroup a car) | 24.7 µs | 30.6 µs | — | ≈24 µs a car, cars in parallel |
| pairs | 9.4 µs | 20.6–26.5 µs | listed pairs (5–10k) | ≈8 µs + ≈0.2 ns a pair |

T4 (CUDA, kernel times from the profiler, `own-step-scaling`'s run
`prof_cuda_vvwide.log`; µs a substep):

| cars | 1 | 2 | 4 | 8 | 16 | 32 |
|---|---|---|---|---|---|---|
| beams | 11.6 | 16.7 | 19.9 | 35.1 | 75.8 | 145.4 |
| centred beams | 5.3 | 8.1 | 11.6 | 20.4 | 41.1 | 82.1 |
| nodes | 21.5 | 24.1 | 30.4 | 37.4 | 46.2 | 83.4 |
| centred nodes | 14.1 | 18.2 | 18.4 | 19.1 | 26.1 | 43.3 |
| hits (a workgroup a car) | 14.6 | 15.8 | 25.5 | 26.8 | 27.4 | 28.3 |
| list (a workgroup a car) | 29.2 | 34.3 | 44.3 | 46.7 | 67.2 | 91.2 |

T4 fit for beams: ≈10–14 µs fixed at 1–2 cars, then 0.86 ns an item from 8 to 32 cars
(L2 spill, `own-step-scaling.md`). Centred nodes: ≈18 µs flat to 8 cars.

**Reading.** Throughput accounts for 1.3 µs of the beams' 11.8 on the Mac (5,343 × 0.25
ns) and ≈1 µs on the T4. Dispatch boundary ≈2 µs (§8.31). The remaining ≈8–9 µs is the
**serial work inside the longest thread**: its dependent device-load chain (§8.1: 0.2–0.4
µs a load; a beam thread reads its record, both ends' position and velocity, its group and
state words, and writes its force: ≈25–40 loads). So the ~19 µs timed per wide unit is
≈3.4 timestamp + ≈2 dispatch + ≈8–10 longest-thread chain + ≈1 throughput. It is not
thread spin-up and not a fixed cost of "a dispatch that does work".

## 3. The one-workgroup path: the 142 µs

Per phase: `car-step-floor.md` §1.3 (above). New here, own1 `--wide 0`, the ablation module
(time only, second pass after warm-up; ms a frame):

| mask | ms a frame | µs a substep |
|---|---|---|
| nothing skipped | 4.61 | 135.6 |
| half the beam entries (EB_A2 16384, new) | 4.68–4.69 | 137.8 |
| no beams (`ablate` 32) | 4.47–4.50 | 131.9 |
| each step only a sync (EB_A2 1024) | 1.50 | 44.1 |

- Beams cost **≈4 µs a substep** in the one-workgroup step, and **halving them changes
  nothing** measurable. 4,343 beams on 512 lanes is ≈8.5 items a lane; at §8.42's
  throughput that is a few µs. So the step is **not** bound by beam throughput.
- The body (91 µs) is the other phases' chains: per §1.3, self-collision 19, node update 15,
  wheels 11, coupling 2, and ≈39 for centred damping and the barriers' phases. They are
  few-item, long-chain phases: node gathers (a node's incident beams in order), centred node
  sums, the wheels' rays, the list upkeep.
- Doing the member step twice in a frame costs +145 µs a substep: serial, no overlap.
- At 8 cars, any nonzero mask swaps in the old contact-group kernel (`car-step-floor.md`
  §1.3), so the ablation is not usable there.

So **a car's one-workgroup step is bound by its phases' longest lane chains, not by one
core's throughput**. §8.42's kernel shows what a layout without those chains costs: 31–37 µs.

## 4. The physical minimum for this car's substep

**(a) One workgroup, minimal work.** §8.42 measured 31–37 µs (fast–strict) for everything
but wheels and coupling. Wheels and coupling with no proxies near are a few lanes' short
chains (§8.1: 0.3 + 0.11·L µs a phase, about 3–5 phases): +2–5 µs. **Floor (a) ≈ 35–42 µs
a substep.** Today's 142 µs is 3.4–4× it.

**(b) Wide, minimal dependent dispatches.** Cost a level = boundary (≈2 µs) + the longest
thread's chain (measured 8–10 µs for beams; nodes' gather chain similar) + throughput
(0.25 ns an item, ≈1 µs a car).
- The brief's 2 levels ([hits' impulses + gather + integrate], [beams + self tests]):
  **2 × ≈12 = ≈24 µs**. That holds only without centred damping and with no ordered hits.
- **This car has centred damping on**, and its data flow is two more strict levels (a
  record's correction needs both ends' Δv; a node's sum needs all its records): +2 × ≈7–9 µs.
  **Floor (b) for this car ≈ 38–42 µs a substep at rest, no hits.**
- With hits: the per-hit dependent chain once a level (PR #193). It does not shrink by
  going wide.

Today's wide untimed figure is **94 µs** (113 timed). (b)'s floor is well under 60 µs, so
a design is worth having. Its merit over (a) is scale, not one car: per car it adds ≈1 µs
a level on the Mac until a dispatch passes ≈10k threads. On the T4 that holds only until
the cars' data leaves L2.

### What stands between today's units and (b), and which moves are lossless

| item | today, µs a substep (untimed) | move | lossless? |
|---|---|---|---|
| list kernel: throttles, tested list, grid, coupling and wheel rays on one workgroup a car | 24.7 | its per-triangle work on threads of the beams' dispatch (geometry already moved: `PERF_WIDE_GEO`); a car's few-lane parts beside the beams | yes: same functions, same inputs (positions only) |
| list → pairs dependency (2 levels for self tests) | pairs 9.4 + boundary | pairs on the beams' dispatch from the kept list; the rebuild decision a level earlier | only if the rebuild decision reads the same words; needs a check, not assumed |
| hits unit with zero hits | ≈20 (bookkeeping, deferred breaks, next tyres) | indirect dispatch only when hits > 0; deferred breaks and list bookkeeping on the next node pass; tyres on the list/aux threads | yes for placement; the hits' ordered apply stays |
| ordered hit apply (rounds, residual pass) | 0 at rest | none: it is the reference's sequential order | no (that order is the physics; PR #193) |
| centred damping, 2 levels | ≈7 + ≈6–9 | none | no (fusing changes the sums' order) |
| beams' longest-thread chain | ≈8–9 of 11.8 | fewer dependent loads a thread (hot records streamed, ends' state in one load) | yes |
| nodes: coupling header, slot and grid clears in the same dispatch | ≈12 | clears on threads of another dispatch | yes |
| coupling, tyres, aero | in list, hits, beams | already fused; aero records are beams | — |
| timestamps | +3.4 a pass when timed | — | not in real frames |

The order of the gain: the list unit (−≈20 µs), the empty hits unit (−≈15–20), then the
pairs level (−≈10). That reaches about 45–50 µs at rest without touching the physics, near
(b)'s 38–42.

## Deviations and what was not run

- **The CUDA side was not re-measured.** The T4 table is `own-step-scaling`'s profiler run.
  The repeat A/B and the half-beams test were not run on CUDA.
- **No small body (truss or low-resolution sedan).** The fit uses 1 against 8 cars. `--wide 1`
  is refused for 8 and 32 cars, so there is no wide point at 32 on the Mac.
- **Non-idempotent units (nodes, centred nodes, hits) cannot be timed by repeating them.** A
  second integration diverges the state (the nodes run hung to its 540 s alarm). Their figures
  are the timed profile minus ≈3.4–4 µs.

## Measurement code (kept, off unless asked)

- `ExplicitBeamsGpu::set_repeat_launch` and `RUBBLE_REPEAT_LAUNCH`: a named launch encoded
  twice. Select it in `vehicle_lab` with `--ab-switch repeat`.
- `explicit_beams_frame.slang`: under `EB_ABLATE`, EB_A2 16384 halves the sorted beam entries.
