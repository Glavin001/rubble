# The strike's force from the structure's own response: measured in the twin, not built

Date 2026-11-28. Machine: Apple M3 Max (the twin, the GPU traces), Modal CPUs (the
reference, 2 cores a scene). Branch `claude/doc-strikeforce`, base `4eb3b124e` (the
over-break diagnosis, `load-path-strike-overbreak.md`). Nothing here changes a default, a
profile or a kernel. The reference's two open disagreements hold for everything below:
**b5 at 40 m/s** (OpenCourant pushes over, the explicit reference punches a hole) and the
**100 m/s ball passing** (`wall_shot_spall`) below stress-ref's analytic ballistic limit of
about 151 m/s; conclusions on `b5_ball_v40` and `wall_shot_spall` lean on those.

## Summary

**The combined verdict does not close the gap, and the GPU option was not built.** It
gets the rams' far-field force right, but it is no better than `pulse` on any scene class:

| Option | Standing | Impact | Ball shots | Rams | City | b5_v10 bonds (ref 423) | house_ball_ram bonds (ref 215) | Ball-shot classes right | Exit speed (spall, perforate; ref 9.4, 49.7) | Cost of the force estimate |
|---|---|---|---|---|---|---|---|---|---|---|
| load_path (GPU) | 93 | 73 | 30 | 87 | 74 | 1741 | 669 | 0 / 3 | 44.2, 104.4 | none |
| pulse (GPU) | 93 | 69 | 71 | 90 | 33 | 1555 | 124 | 2 / 3 | 0.8, 1.3 | 2 group reductions |
| response (twin, in-step bonds only) | unchanged (strikes only) | not run | = pulse, bond for bond | in step 0.4 to 0.7 of the reference's in-frame bonds | = pulse or fewer | 163 in step (pulse 421; ref 393 in the frame) | 56 in step (pulse 65; ref 109 in the frame) | = pulse (same bonds) | = pulse (same bonds) | converged shape: free to ~450 chunks; b5 8192 sweeps or 256 CG its; tall wall > 1500 CG its |

The GPU rows are the diagnosis' scorecard. The response row is the f64 twin only (the
in-step verdict, no GPU run), so its scorecard columns cannot be filled: where its in-step
bonds equal pulse's bond for bond (the three ball shots, `house_ball_v60`,
`tall_wall_ball_v25`) the GPU would run pulse's step. The brief's bar for building it on the
GPU (clearly better than every row on the impact scenes) is not met: on the city hits it
breaks the same bonds as pulse (1/5 city right), and on the rams it breaks fewer bonds in
the step than pulse, already under the reference's in-frame count.

What the measurements say (each below with its numbers):
1. **For rams the structure's spring-and-mass force is right in the far field.** On bonds
   the reference does not break, the twin's index over the reference's peak is 0.98 and
   0.92 at 0.75 to 1.5 m on b5 at 10 m/s, 1.07 beyond 3 m on the heavy house ram, 0.73 on
   the house ram. The rigid-bound force (load_path, pulse) is 5 times over there.
2. **For short pulses it is wrong, and the converged shape makes it worse.** On the thin
   walls the twin's index on unbroken bonds is 0.16 to 0.44 of the reference's at 0.2 to
   0.75 m; on the tall wall 0.00 to 0.03 (the converged shape's modal mass is 45,083 kg on a
   5,856 kg wall: the shape is the cantilever's sway, which a 0.6 ms pulse does not reach).
   A single trial vector, the static shape, carries the structure's lowest mode; a pulse
   shorter than that mode's period loads the region it reaches within the pulse, which the
   static shape does not describe. (The 256 sweeps' unconverged shape is closer there:
   factor 0.26 against 0.010 converged.)
3. **The rule is right; the remaining error is the demand.** Outside the member's depth,
   93 to 99 % of the reference's in-frame breaks reached their own ductility (the
   fracture-energy rule), no unbroken bond reached it, and 65 to 1,894 bonds per scene passed
   index 1 and survived (which the strength rule would break). This is the reference's bond
   law (`joint.rs`) seen bond by bond on 11 scenes; `strike_verdict` already has the test
   against the law to the step.
4. **The rams' under-break in the step is neither the force nor the rule.** At 0.2 to
   0.75 m from the hit (beyond the 0.2 m member depth) the reference breaks 70 of 72, 181 of
   260 and 65 of 472 bonds on b5 at 10 m/s, their peaks reaching their ductility (8 to 24),
   where one linear solve of even the rigid-bound force gives indices 2 to 6: deformation
   localises around the failing core as it softens. A single linear solve on the intact
   network cannot give that; a forward in-step cascade (re-solve after the near field breaks)
   would be the next measurement.
5. **Passage:** the balls that should pass are stopped by a jam, not by too few breaks in
   general. Pulse (and response) free a crater (the front layer's 3 x 3 chunks and one chunk
   behind it) where the reference frees a through-member plug (the same 7 chunks in both
   layers). The ball, as wide as the one-chunk hole left in the back layer, and its plug stop
   in two frames; the static wall body takes 671 of the ball's 1,028 N s on the perforation
   and 653 of 767 N s on the tall wall.

**Recommendation:** adopt nothing. Two next measurements, both in the twin first:
(a) a near field measured from the strike's line through the member (Saint-Venant's zone of
the plug, below: the twin frees a through plug, 9 + 9 chunks, on both thin-wall shots) as
the passage fix's precondition; (b) for the demand, a forward in-step cascade for long
pulses and a short-pulse response from the region reached within the pulse (not the
converged static shape) for short ones. The single spring-mass belongs to the rams' far
field only.

## A. The force model

`stress-ref/src/strike_response.rs` (new, tested; used only by `strike_demand`). The
structure at the point struck is one spring and one mass, from the static solve of the
Hertz peak `F0` (contact point displacement along the strike `x_hit`, shape `x`):
`k = F0 / x_hit`, `m_e = (x . M x) / x_hit^2` (Rayleigh-Ritz with the static shape; a free
structure's shape first loses its mass-weighted rigid translation and rotation). The
striker (`m`; on a free structure the striker against its rigid motion, `m_eff`) meets it
through the Hertz contact linearised to the same duration (`k_c = mu (pi / t_H)^2`,
`mu = m m_e / (m + m_e)`), perfectly inelastic (as the load path's `J = m v` already
assumes; the reference's striker does not rebound): the contact loads until the two close
at one speed, then they move as one on `k`. Closed form: two modes for the contact phase,
a harmonic oscillator after the lock. Limits (`the_limits` test): rigid contact
`m v sqrt(k / (m + m_e))`; light shot `J omega`; heavy ram `v sqrt(k m)`. The closed form
matches a direct integration to 0.2 % (`the_closed_form_matches_the_integrated_strike`).

When each term matters: the series contact changes the force by under 1 % for `k_c >= k`
(the test's 12 cases: 0.3 % at `k_c = k`, because the lock removes the contact's elastic
recovery). In the 16 scenes `k_c / k` is 1.4 to 39, so it never matters. The modal mass
matters whenever `m` is not small against `m_e` (rams: b5 `m / m_e` = 0.42). On a free wall
hit by a heavier striker (`wall_ball_ram`: `m_eff` 144 kg, `m_e` 32 kg, `k_c / k` 0.9) the
lock model gives 1.56 of the Hertz peak. It is capped at the peak here (the rigid
structure's Hertz peak bounds a contact's force; the row `response` is that cap).

Per scene (converged shape, `twin/*.twin.txt`):

| Scene | k N/m | m_e kg | omega rad/s (256 sweeps) | F_s / Hertz peak | DLF | in step: static, pulse, response | ref in frame |
|---|---|---|---|---|---|---|---|
| wall_shot_spall | 3.46e8 | 633 | 740 (758) | 0.115 | 0.119 | 358, 43, 43 | 75 |
| wall_shot_perforate | 3.46e8 | 633 | 740 (758) | 0.096 | 0.099 | 466, 55, 55 | 102 |
| wall_ball_ram (free) | 9.60e8 | 32 | 5491 (4617) | 1.56 (capped 1) | 1.77 | 504, 313, 210 | 377 |
| b5_ball_v10 | 8.71e7 | 2394 | 191 (738) | 0.271 | 1.14 | 1763, 421, 163 | 393 |
| b5_ball_v40 | 8.71e7 | 2394 | 191 (738) | 0.206 | 0.90 | 1949, 1081, 408 | 836 |
| house_ball_ram | 1.99e8 | 2036 | 313 (318) | 0.669 | 0.72 | 295, 65, 56 | 109 |
| house_ball_v60 | 1.99e8 | 2036 | 313 (318) | 0.207 | 0.21 | 363, 17, 17 | 198 |
| house_heavy_ram_v5 | 1.99e8 | 2036 | 313 (318) | 0.966 | 1.24 | 321, 183, 121 | 190 |
| tall_wall_ball_v25 | 3.02e7 | 45083 | 26 (650) | 0.010 | 0.26 | 1524, 47, 47 | 410 |
| tall_wall_ball_v75 | 3.02e7 | 45083 | 26 (650) | 0.008 | 0.21 | 2747, 251, 48 | 693 |
| wall_glance45_v60 | 1.61e8 | 4078 | 199 (798) | 0.067 | 0.27 | 1610, 1177, 1119 | 566 |

`ref in frame`: the reference's bonds broken before the end of the strike's frame. By
distance from the hit, with the attribution of each wrong bond: `by_distance.md`; the force
on bonds the reference keeps: `force_on_unbroken.md` (both from `compare.py`, `elastic.py`).

The glancing hit's member depth walk follows the wall's plane (0.92 m, 1,274 bonds near):
an existing flaw of `member_depth` for oblique strikes, neither the force nor the rule. Along
the contact normal the depth is 0.20 m (38 bonds near) and the response verdict breaks 38
bonds (the reference 566): the far field then breaks nothing (factor 0.067).

### Convergence and cost of the shape

Measured in the twin (`twin/*.twin.txt`, the `sweeps N` / `cg N` lines: the GPU's sweep
recurrence from rest, `IMPACT_LOWER`; block-Jacobi conjugate gradients from rest):

| Structure | chunks | response_sweeps | F_s at response_sweeps | sweeps to 1 % | CG to 1 % |
|---|---|---|---|---|---|
| thin wall (anchored) | 220 | 388 | -0.2 % | 388 | 128 |
| free wall | 220 | 388 | +0.3 % | 388 | 128 |
| house | 319 | 438 | +0.05 % | 438 | 128 |
| b5 / glance wall | 840 | 604 | +87 % / +122 % | 8192 | 256 |
| tall wall | 2440 | 862 | +1250 % | not in 16384 (+322 %) | not in 512 (+454 %); converged at 1563 |

Gravity's shape (the converged standing solve, what carrying the standing load's stiffness
would give): Rayleigh 5318, 2726, 924, 333 rad/s against 740, 191, 26, 313 rad/s for the
strike's shape on the thin wall, b5, the tall wall and the house: a wall's weight loads it
axially, a strike laterally; it gives the right frequency only on the house. Not usable.

Cost (estimate from the measured 1.7 ms for 256 sweeps of one workgroup on a 220-chunk wall,
`docs/stress-threshold-gpu.md`; about 6.6 us a sweep a 256-chunk pass): b5's 8192 sweeps
about 216 ms in the strike step; 256 CG iterations (a sweep's work plus two group
reductions) about 10 ms; the tall wall's 1563 about 140 ms. The force itself (two sums, a
scalar closed form) costs what `gi_factor` costs. **And the converged shape is the wrong
one for short pulses** (point 2 above): convergence buys the rams' far field only.

## A.2 The rule

`strike_verdict::energy_breaks` is joint.rs's brittle law at its ductility (tested to the
step in tension, bending and shear). The reference bond by bond, outside the member's depth,
bonds broken within the strike's frame (`reference/`, the 11 scenes):

| scene | broke in frame | of them peak >= ductility | unbroken, peak >= ductility | unbroken, 1 <= peak < ductility |
|---|---|---|---|---|
| wall_shot_spall | 52 | 45 | 0 | 264 |
| wall_shot_perforate | 79 | 76 | 0 | 243 |
| wall_ball_ram | 329 | 303 | 0 | 118 |
| b5_ball_v10 | 345 | 326 | 0 | 898 |
| b5_ball_v40 | 788 | 732 | 0 | 850 |
| house_ball_ram | 108 | 106 | 0 | 70 |
| house_ball_v60 | 197 | 192 | 1 | 65 |
| house_heavy_ram_v5 | 189 | 181 | 0 | 72 |
| tall_wall_ball_v25 | 362 | 342 | 0 | 1717 |
| tall_wall_ball_v75 | 645 | 600 | 0 | 1894 |
| wall_glance45_v60 | 91 | 90 | 0 | 318 |

The near field (within the member's depth): strength at the Hertz peak's increment, as
pulse; the reference breaks every bond within 0.1 m and 19 to 44 of 41 to 44 within 0.2 m on
every scene, the twin 39 to 44: no change is supported there.

## A.3 Per scene, which error is which

From `by_distance.md` (the response verdict; force: the twin's index is on the other side
of the threshold from the reference's peak; rule: the reference's own peak is on the other
side from its break; later: the reference broke it after the strike's frame). Note that a
broken bond's peak is its ductility or more by construction, so for bonds the reference
breaks "force" means the twin's demand on them is too low, whatever its cause:

| scene | response breaks (of them the ref's) | wrong: force (twin-only / ref-only) | rule | later | what it is |
|---|---|---|---|---|---|
| wall_shot_spall | 43 (22) | 0 / 46 | 21 / 7 | 0 | short-pulse demand low at 0.2-0.75 m (0.16-0.22 of ref) |
| wall_shot_perforate | 55 (24) | 9 / 76 | 22 / 2 | 0 | same (0.41-0.66) |
| wall_ball_ram | 210 (201) | 9 / 165 | 0 / 11 | 1 | demand low at 0.3-0.75 m |
| b5_ball_v10 | 163 (97) | 66 / 277 | 0 / 19 | 61 | localisation at 0.2-0.75 m (neither); far field right (0.92-0.98) |
| b5_ball_v40 | 408 (287) | 121 / 544 | 0 / 38 | 11 | same; far field 1.5-1.8 over (open disagreement) |
| house_ball_ram | 56 (43) | 13 / 76 | 0 / 2 | 94 | half the ref's breaks are later frames |
| house_heavy_ram_v5 | 121 (71) | 50 / 121 | 0 / 8 | 24 | far field right (1.07) |
| house_ball_v60 | 17 (17) | 0 / 178 | 0 / 4 | 14 | short-pulse demand low (0.02-0.38) |
| tall_wall_ball_v25 | 47 (47) | 0 / 343 | 0 / 20 | 125 | short-pulse demand 100x low (static shape's sway) |
| tall_wall_ball_v75 | 48 (48) | 0 / 600 | 0 / 45 | 19 | same |
| wall_glance45_v60 | 1119 (457) | 122 / 128 | 540 / 1 | 14 | the depth walk (neither) |

## B. Passage and exit speed

`STRESS_BENCH_TRACE=1` (new, stress_bench, off by default): after each frame the shot's
speed, the dynamic pieces' mass and momentum along the path, the momentum change of shot and
pieces (what the static bodies took: nothing else acts along a level path), the last
substep's contact rows by kind, and the moving chunks near the path (`trace/`). Mac GPU under
the lock, `trace.sh OPTION SCENE SET`.

**wall_shot_perforate, pulse** (4.11 kg at 250 m/s, 1,028 N s): frame 1 (the strike) the
ball 140.8 m/s, 10 chunks free (24 kg, 147 N s), the static wall took 302 N s; frame 2 the
ball 1.5 m/s, pieces 351 N s, the static wall 369 N s more; then nothing. The freed chunks:
the front layer's 3 x 3 around the hit and only the struck column's chunk in the back layer
(`plugs.txt`). The ball (0.1 m across) and the column (0.1 m) are in a hole as wide as they
are, lined by the back layer's static chunks; the front ring is pushed into the static back
layer. By the last substep of frames 2-4 the shot has no row against a static body and 47
to 87 rows join pieces to the static body; the substeps of the strike frame, where the
momentum went, are not read (the trace sees the last substep only).
**Default load_path** (464 bonds, 184 pieces free): the ball 199 then 102 m/s, the static
body 62 + 58 N s: the over-break lets it through.
**tall_wall_ball_v25, pulse** (30.7 kg at 25 m/s, 767 N s): 8 chunks free, a 2 x 2 column
through both layers (0.2 m; the ball 0.195 m across); frame 2 the ball 0 m/s, the pieces
113 N s, the static wall 653 N s. The reference here topples the wall (535 bonds, 410 in the
strike's frame at 0.2 to 1.5 m): a short-pulse demand error, not a passage one.

**The reference at the same moment** (`plugs.txt`, final state): a through-member plug, the
same chunks free in both layers (0, 0.1 and 0.2 m off the line), the ball out at 55.7 m/s
(20 us frames; 49.7 in the scored run) with 102 bonds broken, all within the strike's frame.
The reference has no static body: its supports hold the base row, and the plug leaves through
a hole wider than the ball.

**Options** (proposals; none is bench- or host-side and lossless for existing rows, so none
was built):
1. **The near field as the member's thickness along the strike's line** (a cylinder of the
   member's depth in radius from the face struck through the depth; Saint-Venant's zone of
   the plug instead of a sphere about the front contact). No parameter. Twin: the perforation
   frees 9 + 9 chunks (a through plug 0.3 m wide), the spall 8 + 9, the tall wall unchanged
   (its 2 x 2 column was already through); in-step bonds 71, 59 (ref 102, 75). It changes
   which bonds break, so it is a new verdict option, then GPU, then the scorecard. It
   conserves everything the engine conserves: it only decides breaks.
2. **Hand the striker the in-step outcome:** after the split, apply between the striker and
   the freed plug the inelastic exchange (common velocity, momentum kept) and take from their
   relative kinetic energy the fracture energy of the bonds the verdict broke
   (`sum G_f A lambda`), as `impact_local` does for a perforating shot. It is a
   momentum-conserving impulse pair (striker and plug), not a truncation; energy only falls.
   On the perforation it would set ball + plug at 36.5 m/s (4.11 kg and 24 kg), less the
   energy term. It does not stop the jam that follows if the hole is as narrow as the ball:
   it needs option 1 first.
3. **Leave the contact alone.** What takes the momentum is the engine's momentum-conserving
   contact with a static body in a zero-clearance hole; changing that would be a failsafe.

## Evidence and commands

All 2026-11-28, from `engine/stress-oracle` unless noted, at `4eb3b124e` plus this
branch's uncommitted changes (committed together with this file).

```bash
cargo build --offline --release -p stress-ref --example strike_demand
# the twin, every impact scene (0.6 to 5.6 s each); out/sf/<scene>/bonds.csv, chunks.csv
findings/strike-force-from-structure-response/twin_all.sh
# the reference bond by bond, on Modal CPUs (cpu_run.py --demand, new; 16 to 293 s a scene)
engine/tools/modal/modal.sh deploy engine/tools/modal/cpu_run.py            # from the repo root
engine/tools/modal/modal.sh run engine/tools/modal/cpu_run.py::submit --demand --scenes wall_shot_spall,wall_shot_perforate,wall_row_shot,wall_ball_ram,b5_ball_v10,b5_ball_v40,house_ball_ram,house_ball_v60,house_heavy_ram_v5,tall_wall_ball_v25,tall_wall_ball_v75,wall_glance45_v60 --args "--frames 30 --seconds 0.5"
engine/tools/modal/modal.sh run engine/tools/modal/cpu_run.py::collect --key demand-86b2c0eb782adac5 --out /repo/out/sf/modal
# the tables (from out/sf)
python3 compare.py . modal/demand-86b2c0eb782adac5 SCENE...   # by_distance.md
python3 elastic.py modal/demand-86b2c0eb782adac5 SCENE...     # force_on_unbroken.md
python3 plug.py modal/demand-86b2c0eb782adac5 SCENE...        # plugs.txt
# the GPU traces (Mac GPU, under the lock)
cargo build --offline --release -p stress-rubble --example stress_bench
findings/strike-force-from-structure-response/trace.sh pulse wall_shot_perforate shots
findings/strike-force-from-structure-response/trace.sh none wall_shot_perforate shots
findings/strike-force-from-structure-response/trace.sh pulse tall_wall_ball_v25 impacts
```

The key `demand-86b2c0eb782adac5` is strike_demand as first submitted (before the response
columns were added; its reference columns do not depend on them). The reference records
(bonds.csv per scene, 0.1 to 1.2 MB) stay in the Modal volume; `reference/` keeps each run's
summary lines. The 20 us frames move the reference a little (spall 75 bonds, 27.3 m/s; scored
74, 9.4).

**Inert when off.** The bench's trace is read only with `STRESS_BENCH_TRACE=1`. Rows
`load_path` and `load_path_instep_pulse` rerun in full (26 scenes x 3 repeats each) against
the third edition's and the diagnosis' committed lines: 156 of 156 digests identical
(`inertness/inertness.tsv`, the diagnosis' `inert.py`). No kernel, `gi_mode` or GPU option
changed, so no CUDA matrix was run.

**Suites.** `cargo test --offline --release -p stress-ref`: every test passes (96 in the
library, among them the two new `strike_response` tests; 13 binaries). `-p stress-layout`:
pass. `tools/build-time/check.py` (from `engine/`): ok. No GPU suite was run (no shared GPU
code changed).

**Timing.** No frame time is reported. Load average 7 to 20 during the GPU traces (other
sessions); the traces' results are momenta and counts, not times.

## Not checked

- The response verdict on the GPU and its scorecard (not built: the twin did not clear the
  bar). Its rams' outcome after the strike frame (the later frames, which added 400 to 1,100
  bonds under pulse) is unknown.
- The trace reads the last substep of each frame only; the strike frame's substeps (where
  the momentum went) were not read row by row. The static body's share is from the momentum
  balance, not from rows.
- The line-cylinder near field and the in-step outcome exchange: twin bonds only, no GPU run.
- A short-pulse response model; an in-step cascade. Both proposed, neither built.
- `wall_row2_ball`, `b5_ball_v15` to `v30` and `wall_row_shot` against the reference bond by
  bond (the twin ran them; `wall_row_shot`'s first wall is the perforation's).
