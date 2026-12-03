# The ring's opening: why 110k bricks take 4 s to fall asleep

The Chrome row `ring-gen-approach-lock` (ring-impact-wide.md, last table) is over 8 ms a step until
t ≈ 2.2 s. The whole excess is the rigid step while the bricks fall asleep. This is a measurement only,
taken natively on Metal/wgpu, M3 Max, with `ring_opening_probe` (engine-world-lab). The setup is the
drive's ring (`drive_ring`: 110,440 bricks of 1 × 0.5 × 0.5 m, 25 kg) with the page's sleep (0.5 s
below 0.15 m/s and 0.15 rad/s; `ring_drive.rs`), no car and no ball, stepped from rest.

## 1. Per step: awake bodies, contacts and the rigid step's GPU ms

| t (s) | step GPU ms | awake | contacts | manifolds |
|---|---|---|---|---|
| 0.5 | 10.52 | 110,440 | 1,140,241 | 205,628 |
| 1.0 | 9.53 | 84,184 | 913,423 | 166,375 |
| 1.5 | 6.90 | 57,646 | 616,613 | 115,224 |
| 2.0 | 6.21 | 45,845 | 483,342 | 92,641 |
| 2.5 | 5.40 | 40,135 | 420,687 | 82,030 |
| 3.0 | 4.87 | 35,806 | 375,784 | 74,255 |
| 3.5 | 3.56 | 22,505 | 236,837 | 47,906 |
| 4.0 | 2.22 | 8,869 | 92,821 | 19,448 |
| 4.5 | 1.68 | 1,977 | 21,183 | 4,679 |
| 5.0 | 1.54 | 592 | 6,199 | 1,409 |
| 6.0 | 0 (nothing awake) | 0 | 0 | 0 |

**The curve is the awake count.** A fit over every step gives GPU ms = 1.67 + 0.086 × (awake / 1000),
with residuals within ±0.7 ms. Per awake brick that is 95 ns at 110k, 125 ns at 48k, 151 ns at 25k,
237 ns at 10k and 740 ns at 2.4k. The constant part grows as a share as the count falls: broadphase,
then the fixed passes. There are about 10 contacts per awake brick throughout. The rigid step fits
5.5 ms (8 ms minus the car's 2.5) at about **44k awake**, which this run reaches at t ≈ 2.2 s, as in
Chrome.

Kernel split (kernel replay, each dispatch timed alone):

| | step 45 (95k awake, 9.94 ms) | step 120 (46k awake, 6.01 ms) |
|---|---|---|
| `solve_primal_color_compact` (×36–40) | 4.47 ms (45 %) | 2.93 ms (49 %) |
| `solve_dual_compact` (×4) | 1.45 ms (15 %) | 0.55 ms (9 %) |
| `broadphase_query` | 0.85 ms (9 %) | 0.57 ms (10 %) |
| narrowphase (fresh + defer copy) | 1.41 ms (14 %) | 0.77 ms (13 %) |
| `persist_list_copy_persistent` | 0.54 ms (5 %) | 0.34 ms (6 %) |
| `sleep_island_gate` (×8) | 0.47 ms (5 %) | 0.28 ms (5 %) |

The broadphase phase stays at 0.6–1.1 ms at every awake count, down to 6k awake. It is most of the
fixed 1.67 ms.

## 2. Why the bricks stay awake

The bricks are not at rest. 83,177 of the 110,440 bricks reach the sleep speed at some point. **The
wall sinks into its own contacts:** each course drops about 8–9 mm more than the one below. The final
drop by course group (medians) is:

| courses | 0–4 | 5–9 | 10–14 | 15–19 | 20–24 | 25–29 | 30–34 | 35–39 |
|---|---|---|---|---|---|---|---|---|
| drop | 18 mm | 49 mm | 80 mm | 120 mm | 185 mm | 255 mm | 312 mm | 326 mm |

The sideways motion is small: outward up to about 20 mm (p90) and along the ring up to 45 mm (p90). The
top courses move at 0.2–0.4 m/s (median of the moving bricks) for 1–3 s. The last motion per brick is
at p50 1.1 s, p90 3.1 s and p99 3.9 s. The largest displacement is p50 71 mm, p90 263 mm and max 434 mm.

Each awake brick falls into one of three classes:

- **Moving**: at or above the sleep speed.
- **Dwell**: below the sleep speed, but its timer is under 0.5 s.
- **Held**: a sleep candidate that the island gate kept awake.

| t (s) | asleep | moving | dwell | held |
|---|---|---|---|---|
| 0.25 | 0 | 65,149 | 45,291 | 0 |
| 0.5 | 10,340 | 21,732 | 58,967 | 19,401 |
| 1.0 | 27,472 | 30,571 | 28,329 | 24,068 |
| 2.0 | 64,597 | 10,684 | 24,315 | 10,844 |
| 3.0 | 73,861 | 3,039 | 16,864 | 16,676 |
| 4.0 | 98,546 | 169 | 2,640 | 9,085 |

- **Dwell** is almost always the sleep time after real motion. At t 1.0 s, 28,276 of the 28,329 dwell
  bricks had moved, a median 0.13 s earlier. The 0.5 s (30 steps) is `solver.sleep_time`, set to 0.5 by
  `ring_drive.rs` (the page's `sleep`) and by the probes' `BR_SLEEP=1`. The ring's own definition has
  1e6 (no sleep).
- **Held** bricks are kept awake by the gate (`sleep_island_gate`):
  - **What revokes a candidate:** any awake non-candidate that touches it, whether moving *or still
    dwelling*.
  - **How far the revocation travels:** 8 rounds a step (`WgpuSim::sleep_island_rounds`, gpu.rs), in
    place, with quiet rounds on. Each round moves it at least one contact hop, and further depending on
    thread scheduling. The held bricks' hops to the nearest awake non-candidate are mostly 1–8. At
    2.5–3 s about 1.7k are 11+ hops away; that is the in-place multi-hop spread.
  - **Island size:** the gate does not wait on whole islands, but the islands are large. Each radial
    row is its own running-bond sheet around the whole ring (rows are 2 cm apart and do not touch), so
    there are 10 islands of 10k–19k bricks.
- **Re-waking is minor:** 2,052 bricks woke again (2,129 wakes).
- **The delay from a brick's last motion to its first sleep** is p10 0.58 s, p50 0.85 s, p90 1.80 s
  and p99 3.12 s, against the 0.5 s floor. 77k of 81k bricks slept past the sleep time plus 2 steps.
  The excess is the gate waiting on neighbours that are still moving or dwelling.
- **Bricks that never moved** (26,963) slept at p50 0.73 s and p90 1.28 s, not at 0.5 s: they were held.

## 3. Options, ranked by bound

**Lossless (the same results):**

1. **Broadphase over awake colliders only** while sleep events keep the resting table stale. The
   query runs over all 110k colliders every step: 0.6–0.9 ms. Bound: about 0.5 ms a step at 45k awake.
   It saves nothing at the 110k peak, where every brick is awake. This is the other session's file.
2. **A cheaper gate deciding the same.** `sleep_island_gate` costs 0.47 ms at 95k (8 dispatches) and
   0.28 ms at 46k. That is the bound. "Deciding the same" is ill-defined for the in-place gate, whose
   reach depends on scheduling (native runs differ: 0 vs 328 awake at 6 s).
3. **Work that motionless bricks do not need:** none is lossless. Held and dwell bricks still move
   slightly (dwell speed p50 0.05 m/s), so skipping their solve changes results.

**Labelled comparisons (each changes when bricks sleep, or the content; not adopted):**

| comparison | step GPU ms at 0.5 / 1.0 / 1.5 / 2.0 / 3.0 s | steps over 5.5 ms | last over 5.5 ms |
|---|---|---|---|
| as is (0.5 s, 0.15) | 10.07 / 7.82 / 6.21 / 5.70 / 4.30 | 140 | 2.75 s |
| sleep time 0.25 s | 7.78 / 5.91 / 4.73 / 4.12 / 3.18 | 82 | 3.72 s |
| sleep speed 0.30 | 9.65 / 6.12 / 4.16 / 3.40 / 1.73 | 85 | 1.43 s |

These are medians of each half second (the half second starting at the time shown).

- **Starting from the settled wall:** bricks laid at their equilibrium heights (about 8 mm lower per
  course), re-exported at the source. This removes the moving class, which is the root cause. Bound:
  everything asleep from about 0.5–0.6 s, so steps fit 5.5 ms after about 0.5 s.
- **Bricks starting asleep:** the step is at the 1.5–1.7 ms floor from the start. The wall then
  settles when it is touched.
- **No island gate (each candidate sleeps on its own timer):** the held class's cost is 1.7 ms at
  0.5 s, 2.1 ms at 1 s, 0.9 ms at 2 s and 1.4 ms at 3 s (held × 0.086 ms per 1k). It was not run: the
  gate's rounds have no setter.

Logs: engine/out/ring-opening-*.log, CSV per step in engine/out/ring-opening/ (gitignored).

## 4. Why the wall sinks

Verdict: **B, a designed contact depth the builder ignores (about 92 % of the sink), plus C, load
compression (about 8 %)**. There is no A. Measured natively on Metal/wgpu, M3 Max, at the page's
settings (4 iterations, sleep 0.5 s below 0.15) unless stated. Probes: `brick_column_probe` (a
column of the ring's bricks under `ring_world_def`) and `ring_sink_probe` (the drive's ring, per
course and per interface).

**From the code**
- **A, authored gap: none.**
  - `RingSpec::bricks` lays course c at `GROUND + s·(0.25 + 0.5·c)`.
  - The collider is a native box (`Geometry::Box`: no hull, no shrink, no rounding) with half
    extents `[0.5, 0.25, 0.25]·s`. The pitch equals the box height exactly.
  - The rows 0.52 apart and the bricks 1.02 apart along a course are horizontal clearances only.
  - The other builders do the same: `engine-scenes` `web::ring`, `web::wall` and `web::gables`
    lay courses at `0.75 + 0.5·course`, with flags `REUSE` only.
- **B, designed depth.**
  - `ring_world_def` sets `solver.flags = FLAG_REUSE_CONTACTS` without `FLAG_CONTACT_GAP`.
    `contact_offset` is the default 0.01 m.
  - A contact's step-start offset is then `C0 = gap + contact_offset`
    (`world_step_margins.slang` `contactC0N`). A resting contact therefore targets gap = −0.01 m:
    **10 mm a contact**, as `params.rs` documents.
  - The approach is α-regularized: `Ĉ = C0·(1 − α) + J·Δx` with α = 0.99. The remaining offset
    closes by about 1 % a step (a time constant of about 100 steps, 1.7 s): the creep that lasts
    several seconds.
- **C, compression.**
  - The contact is a penalty that ramps (k_start 1,000, β 10,000), and λ decays by α·γ each
    step, so a loaded contact rests about |λ|/k deeper.
  - That depends on the load and the iterations, so it is not a constant.

**Column test** (`brick_column_probe`, 10 s, no sleep, the ring's World):

| case | depth of each contact |
|---|---|
| 1 brick on the ground | 9.98 mm (= contact_offset) |
| 40-high column, 4 iterations | 10.14 mm at the top contact, 17.36 mm at the ground (10 kN): +0.74 mm per kN |
| the same at 8 / 16 iterations | ground 13.59 / 11.68 mm, top 10.06 / 10.02 mm: the load term halves per doubling |
| contact_offset 0.005 / 0 | top 5.16 / 0.19 mm, ground 12.41 / 7.52 mm: the constant follows the offset |
| FLAG_CONTACT_GAP | top 0.23 mm, ground 7.40 mm |
| density 1 (or β ×100) | ground 12.87 mm (the load term scales with load/β; the two runs are identical) |

Each interface is therefore **10.0 mm (B) + a load term (C)**. One unloaded brick shows B alone.

**The ring per interface** (`ring_sink_probe`, 6 s). Depth is measured from the lower brick's top
face to this brick's bottom face, along the lower brick's up axis.

| course | page run: depth p50, all rows / row 0 (mm) | row 0 drop (mm) | laid at rest depth: depth p50 (mm) | no sleep, 10 s: depth p50 (mm) |
|---|---|---|---|---|
| 0 (ground) | 7.38 / 14.73 | 14.7 | 14.39 | 13.85 |
| 1 | 5.57 / 10.70 | 25.5 | 11.43 | 11.40 |
| 10 | 5.79 / 10.23 | 119.4 | 10.81 | 11.09 |
| 20 | 8.33 / 9.58 | 218.7 | 10.39 | 10.74 |
| 30 | 7.85 / 8.72 | 310.8 | 10.09 | 10.21 |
| 39 | 2.44 / 2.44 | 31.0 | 10.04 | (toppled) |

- **Row 0 is B.** Row 0 is the inner sheet, the only one at full height. It sinks about 10 mm an
  interface all the way up.
- **The load term (C) is small in the ring.** At brick–brick interfaces in the running bond it adds
  0.1 to 1.5 mm (two supports share each brick's load). At row 0's ground contact it adds 4.9 mm.
- **How the sink splits.** In the wall laid at rest depth, everything that still moves is C, and
  the top of row 0 drops **28.5 mm**, against 350 mm in the page run. So B is about 92 % of the
  sink and C about 8 %.
- **Why the course medians grow upward.**
  - Each radial row is its own sheet, 4·(10 − j) courses high.
  - The low courses' medians are mostly the short outer rows. Their bricks fell asleep before
    their contacts reached the designed depth (5.6–6 mm of 10).
  - The high courses exist only in the tall inner rows, which kept sinking until nearly 10 mm an
    interface.
- **Why it flattens at the top: bricks are left in the air.**
  - Each row's top 2–3 courses are slow at first and fall asleep early (about 0.5 s). The courses
    under them keep sinking, and nothing wakes the sleepers.
  - At 6 s, **2,617 bricks are asleep and hovering** above all their supports (gap p50 97 mm, max
    374 mm). They are in courses 13–14, 17–18, … 37–38, the tops of each row.
  - Row 0's courses 38–39 dropped 29–31 mm, while course 37 dropped 350 mm.
  - The project's rule is that nothing is left in the air (`tests/unsupported_sleepers.rs`). That
    rule catches a support that is removed, not one that sinks away. This is a sleep-gate defect,
    reported as a follow-up and not fixed here.
- **The motion is vertical.** Horizontal motion is small in the page run (by course median:
  outward at most 8 mm, along the ring at most 24 mm, tilt p90 at most 0.65°). The wall sinks; it
  does not spread.
- **Without sleep the wall does not stay standing either.** With sleep off (the ring's own
  `sleep_time` of 1e6), the inner row's top courses, one brick thick, lean inward and topple
  within 10 s (courses 36–39 moved 3.4–4 m inward). This is an observation only, at the drive's
  25 kg bricks.
- **The 28k ring starts moving too** (radius 40, 20 courses, tier 2, page sleep): 222 bricks above
  the sleep speed at 0.5 s and 659 asleep in the air at 5 s. Every step stays under 5.5 ms.

**The fix: lay the ring at the designed depth** (built, off by default).
- `RingSpec::rest_depth` is in metres; 0 is the demo's layout, bit for bit.
- `RingSpec::resting(&WorldDef)` sets it to `solver.contact_offset` without `FLAG_CONTACT_GAP`,
  and to 0 with it. The pitch becomes box height − offset, and the first course is set that far
  into the ground.
- Nothing else changes: solver, sleep, iterations and the page's default are untouched.
- `tests/ring_rest_depth.rs`: with the option, no brick reaches the sleep speed at any step
  (fastest 0.063 m/s), and all 110,440 are asleep at step 30, the dwell itself.

| | 0.5 s | 1 s | 2 s | 3 s | steps over 5.5 ms (first 3 s) |
|---|---|---|---|---|---|
| default layout: ms / awake | 10.94 / 110,440 | 10.07 / 83,553 | 6.04 / 44,737 | 4.94 / 34,652 | 149, last at 2.57 s |
| rest depth: ms / awake | 10.60 / 110,440 | 0 / 0 | 0 / 0 | 0 / 0 | 30, last at 0.50 s |

The ms are the rigid step's GPU time at that step; 0 means nothing is awake. The first 30 steps
cost the same 10.6–11 ms in both layouts: the dwell is the floor until bricks can start asleep. No
brick hovers in the rest-depth run.

**Recommended: the rest-depth layout.** It comes from the constant the solver documents, and B is
what sets the wall moving. What it does not cover:
- **The load term still settles.** C is 28.5 mm at the top of row 0 at 4 iterations, and it
  settles below the sleep speed. Authoring it in too would hide a solver accuracy limit, and it
  depends on the iterations.
- **At 8 iterations the rest-depth ring was not quiet.** 29,575 bricks were above the sleep speed
  at 0.5 s; all were quiet by 1.5 s. This is not explained; the page runs 4 iterations.
- **`FLAG_CONTACT_GAP` on the ring** (measured only, not adopted):
  - Contacts rest at the load term alone.
  - The wall is less quiet: 57,852 bricks above the sleep speed at 0.5 s, and 295 steps over
    5.5 ms (the last at 5.83 s).
  - Row 0's top leans inward and falls (821 bricks off their supports).
  - Its effect on a car's impact was not measured.
- **The page does not use it yet.** The option is a builder setting; the page (`ring_drive.rs`)
  keeps the default and has no control for it.

Logs: `~/Development/rubble-artifacts/ring-sink/` (col_*.log, ring_*.log). CSV per step:
`engine/out/ring-sink/` (gitignored).

## 5. Chrome: the approach row with the rest depth on (measurement, 2026-12-03)

Same build, one run each, frame-locked (`peak-gate.sh --warm-cache ring-gen-approach-lock`,
simulated 0.5 to 6.5 s, generated sedan, sleep on, M3 Max). The on half is `drive_ring()`
with `rest_depth: 0.01` (the solver's `contact_offset`; the drive's World has no
`FLAG_CONTACT_GAP`), changed for the run only and not committed.

| Rest depth | Median | p90 | p99 | Max | Steps over 8 ms | Verdict |
|---|---:|---:|---:|---:|---:|---|
| 0 (default) | 5.42 | 10.57 | 12.34 | 12.39 | 84 of 360 | FAIL |
| 10 mm | 3.05 | 3.12 | 3.15 | 3.44 | 0 of 360 | PASS |

What the row does not see: it starts at 0.5 s. With the rest depth on, every brick is
still awake for the first 30 steps (the sleep dwell), at about 10.6 ms of rigid step
natively (section 4), so the first half second stays over 8 ms unless the bricks also
start asleep. The layout changes where every brick starts, so it changes results: it is
the owner's decision, and the default stays 0.
