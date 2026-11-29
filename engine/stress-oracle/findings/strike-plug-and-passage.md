# The strike's plug through the member and the striker's in-step outcome

Date 2026-11-28. Machine: Apple M3 Max (the twin, the GPU rows, wgpu on Metal), Modal CPUs
(the reference, 2 cores a scene), Modal T4 (the CUDA matrix). Branch `claude/doc-plug`, base
`a9e46b651`. Code: `8e6e17f79` (twin, stress-ref `strike_plug.rs`, strike_demand's plug twin),
`d7f46ec09` (GPU options, test, rows); the bench trace's energy column and this file in the
commit after. Nothing here changes a default or a profile: two opt-in measurement options,
`--impact-response pulse_line` (`gi_mode` 6) and `pulse_plug` (`gi_mode` 7).

The reference's open disagreements hold for everything below: **the 100 m/s ball passes the
wall** (`wall_shot_spall`) below stress-ref's own analytic ballistic limit of about 151 m/s;
**its exit speed depends on the frame**: 9.4 m/s in the scored run (1/60 s frames), 27.3 m/s
with 20 us frames over the strike (and 49.7 against 55.7 on the perforation); **b5 at 40 m/s**
(OpenCourant pushes over, the explicit reference punches a hole). Conclusions on the spall's
class and on exit speeds lean on these.

## Summary

**The balls that should punch through now pass, with the right damage, and momentum is kept:
`pulse_plug` is the best impact row measured so far (74), and the best on the ball shots (79)
and the rams (93); it does not fix the city hits (40).** Full scorecard, 26 scenes x 3
repeats, every row deterministic (`strike-plug-and-passage/runs/`):

| Option | Standing | Impact | Ball shots | Rams | City | Ball-shot classes | Exit spall / perforate / row (ref 9.4 / 49.7 / 8.2) | b5_v10 bonds (ref 423) | house_ball_ram bonds (ref 215) | Static body took, spall / perforate (N s, of 411 / 1028) |
|---|---|---|---|---|---|---|---|---|---|---|
| load_path (default) | 93 (10/10) | 73 (12/16) | 30 (0/3) | 87 (8/8) | 74 (4/5) | 0/3 | 44.2 / 104.4 / 1.8 | 1741 | 669 | not traced |
| load_path_instep_pulse | 93 | 69 (11/16) | 71 (2/3) | 90 | 33 (1/5) | 2/3 | 0.8 / 1.3 / 0.0 | 1555 | 124 | 256 / 677 |
| **pulse_line** (new) | 93 | 70 (11/16) | 74 (2/3) | 92 | 33 (1/5) | 2/3 | 43.9 / 103.3 / 1.3 | 1477 | 173 | 58 / 221 |
| **pulse_plug** (new) | 93 | **74 (11/16)** | **79 (2/3)** | **93 (8/8)** | 40 (1/5) | 2/3 | **8.8** / 21.7 / 1.5 | 1612 | 167 | **14 / 9** |
| impact_local | 63 | 25 (1/16) | 55 (1/3) | 17 | 21 | 1/3 | 2.3 (stops) / 25.0 / 8.5 | 0 | 0 | not traced |
| threshold | 63 | 43 (4/16) | 33 (1/3) | 59 | 22 | 1/3 | 100 / 250 / 250 | 297 | 18 | not traced |

(The third edition's best impact row, `load_path_instep_dynamic`, also scored 74, with the
ball shots 41 and the city 71.) Per ball shot, pulse_plug: spall through, holed, 8.8 m/s, 79
bonds [99]; perforation through, holed, 21.7 m/s, 95 bonds [96]; the row shot stops at the
second wall [40].

1. **The near field through the member frees a through plug** (`pulse_line`): 9 + 9 chunks on
   the perforation, 8 + 9 on the spall, where pulse frees a crater and a one-chunk column. In
   the step the twin breaks 95 and 75 bonds (the reference 102 and 75 within the strike's
   frame; pulse 55 and 43). Outside the cylinder the verdict and its force are pulse's, so the
   far field does not break more. On the GPU the ball then passes by the engine's own contact:
   the static wall took 58 and 221 N s (pulse: 256 and 677), but the ball keeps too much speed
   (43.9 and 103.3 m/s): it pushes only the column of pieces in its path.
2. **The striker's in-step outcome** (`pulse_plug`): the fracture work of the broken bonds
   (`sum G A`, the reference's own bond law) taken from the striker by an impulse with the
   structure, then the striker and the plug's pieces leave together, momentum kept. On the GPU
   the ball leaves at the twin's closed form to the last digit printed (21.535 and 8.427 m/s in
   `strike_verdict_gpu`); the static wall takes 8.7 N s on the perforation (the work's) and
   nothing after; kinetic energy only falls (128,445 J to 10,971 J in the strike's frame: the
   twin's 10,969 J). The spall's exit is right (8.8 against 9.4); the perforation's is half the
   reference's (21.7 against 49.7), about impact_local's (25.0).
3. **Why the perforation's exit is low:** the reference's plug does not move as one body. At
   the end of its strike frame the ball keeps 229 N s, the freed chunks near the line 758 N s,
   but at speeds from 0 to 130 m/s: the two column chunks ahead of the ball fly at 130 and 71
   m/s, the ring at 18 to 48, the rest near 0 (`plugs.txt`). Recht and Ipson's premise (striker
   and plug at one speed), which pulse_plug shares with impact_local, gives the ball 88 N s.
   The momentum the static structure takes is right (the reference's supports 32 N s, pulse_plug
   9); its split between the ball and the plug is not.
4. **The city hits stay wrong, for the reasons the previous step found**: the tall walls and
   the glancing hit need a short-pulse demand the static shape does not give (the reference
   breaks 410 to 693 bonds within the frame, every verdict here 47 to 283); pulse_plug passes
   the ball through a plug on both tall walls (9.0 and 25.8 m/s; the reference 4.2 and 23.2)
   but holes where the reference topples. The house at 60 m/s is held by every verdict (18
   bonds against 198). The row shot fails on a new limit: the plug's pieces, flying ahead of
   the ball, hit the second wall, and debris is not a striker of the in-step contact fracture
   (`cs_side` takes only a body collider), so the second wall stops them and the ball.

**Recommendation:** adopt nothing yet (the owner's decision); keep both as measurement
options. pulse_plug is the first option that gets the thin-wall ball shots right in class,
bonds and passage while keeping the static structure's momentum share near the reference's,
and it improves the rams too; its two known faults are the city hits' short-pulse demand
(unchanged from pulse) and debris that cannot strike. Next, in this order: (a) pieces freed by
a strike as strikers of the in-step contact fracture (the row shot); (b) the short-pulse
response for the city hits; (c) the rams' in-step localisation (section C). The plug's exit
speed (3 above) is a refinement after those: a sequential, not a common-speed, exchange along
the striker's column.

**Deviation from the brief, stated first:** the brief's bar for building on the GPU was exit
speeds "clearly closer to the reference than every existing row". The twin met it on the spall
(8.9 against 9.4; the best existing row with the right class was 20.7) but not on the
perforation (21.5 against 49.7; impact_local 25.0 and the end-of-frame analytic rows 25.0 are
as close, `load_path_instep_dynamic`'s 51.0 closer but with the wrong damage class). I built B
anyway, because the twin cannot answer the question the brief puts first (does the engine pass
the ball after the plug is freed, and is momentum kept), and both options are opt-in and inert.

## A. The twin

`stress-ref/src/strike_plug.rs` (tested: momentum and energy of the exchange, the cylinder,
Hertz's radius, each family's `G A`); `examples/strike_demand_parts/plug.rs` (the twin's
plug: each near field's verdict, the pieces, the predicted exit, impact_local on the same
strike, and the reference's chunk and shot velocities at the end of the strike's frame and the
run, `chunks.csv`).

### A.1 The near field: the rule for the cylinder's radius

Saint-Venant's principle puts the contact's own stresses within the member's depth `H` of the
loaded patch. The patch is the Hertz contact (radius `a = sqrt(r h0)`, the same Hertz numbers
the in-step strike's duration comes from), on the face struck. So the zone is the patch
widened by `H`, through the member's depth: **a cylinder about the line of the contact force
(the contact normal, into the member), from the face to the depth `H` along it, of radius
`H + a`**, joined with pulse's sphere of `H` (which it contains within the member). Neither the
striker's radius nor the chunk size enters: the striker's radius sets `a` through Hertz only,
and the chunks only resolve the cylinder (a bond is in it by its centroid). `H` is walked along
the contact normal (`member_depth` along the normal), which fixes the glancing hit: along the
path the walk follows the wall's plane (0.92 m), along the normal it is 0.20 m. The GPU's
in-step record's direction already is the contact normal, so the GPU's pulse row walked the
normal all along; the twin's pulse column of the previous step walked the path, which is why
its glancing-hit count (1,177) differed from the GPU's (40).

Values here: `a` = 0.020 to 0.074 m, so `H + a` = 0.22 to 0.32 m. Sensitivity, measured and
not used to choose (`twin/*.twin.txt`, the perforation): radius `r_striker` (0.05) is pulse
(a one-chunk column, the jam); `H` frees the same 9 + 9 chunks as `H + a` with 71 bonds
instead of 95 (the 24 bonds between the second ring's chunks, centroids 0.206 m off the line);
`H + r_striker` (0.25, on the chunks' faces) frees 13 + 13 with 119 bonds.

### A.2 The exchange: closed form

Known: the striker's mass `m` and closing speed `v` along the normal, the plug's mass `M` (the
pieces lying wholly within the cylinder by their chunks' centres, holding no support), the
fracture work `E_f = sum G A` of the bonds the verdict broke (each in its breaking family:
`G_t`, `G_s` or `G_c`; joint.rs dissipates exactly `G A` a bond), the direction. Recht and
Ipson's sequence, as impact_local's: the work first, against the structure, which takes
`m (v - v1)`, `v1 = sqrt(v^2 - 2 E_f / m)` (the striker stops if `E_f >= 1/2 m v^2`); then a
perfectly inelastic meeting with the plug, momentum kept:

    v_out = m / (m + M) * sqrt(v^2 - 2 E_f / m)

Momentum: `(m + M) v_out` in striker and plug, `m (v - v1)` in the structure; energy falls by
`E_f` plus the meeting's `1/2 m M / (m + M) v1^2`. It applies when the striker's own chunk is
in the plug and every chunk its path through the member crosses is (else the engine's contact
decides, the work's impulse already applied).

### A.3 The twin's score per scene

Twin bonds in the step (pulse; pulse_line) against the reference's within the strike's frame;
the plug; the predicted exit (`twin/*.twin.txt`, `plug rule` lines) against the reference's;
chunk by chunk within 0.25 m of the line, twin and reference both freed / twin only / reference
only (`plugs.txt`, `plug_compare.py`; the reference's set is what its breaks within the frame
free):

| Scene | Ref in frame | Pulse | pulse_line | Plug (chunks, kg) | Near the line: both / twin / ref | pulse_plug exit (twin) | Ref exit: frame end (20 us) / scored | impact_local (twin) |
|---|---|---|---|---|---|---|---|---|
| wall_shot_perforate | 102 | 55 | 95 | 18, 43.2 | 6 / 12 / 8 | 21.5 | 55.7 / 49.7 | perforates, 19.0 (v_bl 151) |
| wall_shot_spall | 75 | 43 | 75 | 17, 40.8 | 6 / 11 / 4 | 8.9 | 27.3 / 9.4 | stops (spall) |
| wall_row_shot (first wall) | 102 | 55 | 95 | 18, 43.2 | as the perforation | 21.5 | 6.0 / 8.2 (two walls) | perforates, 19.0 |
| tall_wall_ball_v25 | 410 | 47 | 73 | 18, 43.2 | 18 / 0 / 10 | 9.4 | 1.1 / 4.2 | stops |
| tall_wall_ball_v75 | 693 | 251 | 283 | 24, 57.6 | 32 / 0 / 0 | 25.6 | 22.9 / 23.2 | stops (spall) |
| wall_glance45_v60 | 566 | 103 (normal) | 155 | 24, 57.6 | 24 / 0 / 12 | 14.3 along the normal | 12.1 along the path / 27.0 | stops |
| house_ball_v60 | 198 | 17 | 18 | none (held) | (hull chunks) | engine | 0.9 / 4.7 (stops) | stops |
| house_ball_ram | 109 | 65 | 66 | none | | engine | 5.1 / 6.4 | stops |
| house_heavy_ram_v5 | 190 | 183 | 184 | none | | engine | 3.7 / 4.1 | stops |
| b5_ball_v10 | 393 | 421 | 431 | path held | | engine | 8.7 / 9.5 | stops |
| b5_ball_v40 | 836 | 1081 | 1087 | 46, 110.4 | 32 / 0 / 0 | 35.8 | 36.4 / 36.4 | perforates, 31.1 |
| wall_ball_ram | 377 | 313 | 315 | 32, 76.8 | 32 / 0 / 0 | 28.5 | 32.5 / 32.3 | perforates, 4.2 |

The reference's plug on the thin walls is a strip through both layers (13 + 13 chunks within
0.35 m of the line on the perforation, offsets 0 to 0.32 m along one direction; 7 + 7 within
0.25 m), where the twin frees a 3 x 3 disk through both. Both are through-member: the class
(holed) and the passage agree, the chunks half.

**Why the exchange does better than impact_local, and where not.** impact_local stops what
the reference passes because its energy is not the reference's: its ballistic limit takes
`E_bl` = 47.1 kJ (penetration and 45 degree cone formulas) where the reference's bonds within
the frame dissipate about 1.2 kJ (75 bonds; the twin's sum 1,177 J): the 100 m/s ball (20.6 kJ)
cannot pass `E_bl`, and the 25 and 60 m/s city balls cannot either. pulse_plug's work is the
reference's own bond law on the bonds the verdict breaks, so it is small wherever the reference
passes. impact_local also judges nothing beyond its zones (b5 and the house: 0 bonds). Where
both perforate (250 m/s) both use the same inelastic meeting and land near each other (21.7
and 25.0), both under the reference, for the reason in Summary 3.

## B. On the GPU

`fracture.slang` (only new functions, and one early return in `gi_verdict`):
`gp_in_cylinder`, `gp_fracture_energy`, `gp_verdict_break`, `gp_verdict` (before the split, in
`fr_gi_solve`'s group: the cylinder, the breaks, the work's sum and its impulse `il_impulse`,
the chunks' marks), and five entries after the split, one thread per chunk unless noted:
`fr_gp_pieces` (a piece with a chunk outside the cylinder is not the plug's), `fr_gp_mass`
(the plug's mass; whether the striker's chunk and its path are in it), `fr_gp_carry` (each
plug piece's velocity), `fr_gp_striker` (one thread per struck structure: the striker's
velocity, and its place moved on by `(closing - v_out) t_in` as `il_carry` does: the meeting is
at `t_in` within the step), `fr_gp_clean`. Every loop is over a chunk's bonds or a group's
chunks (`gi_depth`'s walk keeps its 64-hop cap). Storage: `w_carry` (free while the analytic
strike is off), `a_il` words, `lp_body(s) + 0`; no new buffer; `binding_limits` 4/4. Host:
`stress-gpu/src/fracture.rs` and `stress-layout/src/plan.rs` encode the five after
`fr_cs_fix` only for `gi_mode` 7 (`ContactOpts::plug`); `MODEL_ENTRIES`, `ENTRIES`,
`lib.rs`'s workgroup table.

How it resolves the contact, forward only: as the analytic strike in the step. The verdict
splits before the step solves; `fr_cs_fix` re-anchors the contact rows to their pieces and drops
their warm start (unchanged); pulse_plug then sets striker and plug pieces to one speed along
the normal, so their rows do not close, and the rigid step solves every contact by impulses as
before. Nothing disables a contact. Design choices that differ from `il_carry`: the structure's
velocity is saved before the split and the striker is written by one thread after the plug's
pieces (`il_carry` reads the striker's velocity and place while other threads of the same
dispatch write them, which can race; not chased here, `impact_local_ccd`'s known intermittent
digest may be that).

**The hole as wide as the ball.** With the cylinder, the hole is the plug's width (0.3 m, the
ball 0.1 m), and the plug's pieces leave with the ball; no case of a ball in a hole of its own
width arose in the twin's ball shots. The reference itself frees the plug (a strip) and sends
its column ahead of the ball faster than the ball (130 m/s against 55.7); it does not carry a
ball and plug through a hole of the ball's width either.

**GPU against the twin** (`tests/strike_verdict_gpu.rs`, on the GPU's own strike): PulseLine
95 = 95 at 250 m/s, 79 = 79 at 100 m/s; PulsePlug the same breaks, plug 43.2 kg, work 2,173 and
1,214 J, the striker after the frame 21.535 and 8.427 m/s, the twin's exchange 21.535 and
8.427.

**Momentum and energy** (`STRESS_BENCH_TRACE=1`, the bench's per-frame line, now with the shot's
and pieces' translational kinetic energy; `trace/balance.txt` from `balance.py`). Along the
path, what the static bodies took (frame changes of shot and pieces; nothing else acts along a
level path), and the kinetic energy across the strike's frame:

| Scene | Option | Shot after the strike frame, at the end | Static took: strike frame, run | KE before, after the strike frame (J) |
|---|---|---|---|---|
| wall_shot_spall | pulse | 65.7, 0.65 | 87, 256 | 20,551, 9,485 |
| | pulse_line | 84.5, 42.9 | 10, 58 | 20,551, 15,271 |
| | pulse_plug | 8.43, 8.43 | 12.3, 13.7 | 20,551, 1,681 |
| wall_shot_perforate | pulse | 140.8, 0.95 | 302, 677 | 128,445, 45,216 |
| | pulse_line | 199.1, 99.1 | 62, 221 | 128,445, 85,968 |
| | pulse_plug | 21.54, 21.54 | 8.7, 8.7 | 128,445, 10,971 |
| wall_row_shot | pulse_plug | 21.54, -0.38 | 8.7, 1,026 (the second wall) | 128,445, 10,971 |
| tall_wall_ball_v75 | pulse_plug | 25.3, 25.3 | 64.6, 64.6 | 86,246, 28,306 |
| wall_ball_ram (free wall) | pulse_plug | 28.6, 28.6 | 0.4, 0.4 | 160,000, 113,088 |
| b5_ball_v10 | pulse_plug | 9.59, 7.99 | 411 (the work), 858 | 50,054, 46,092 |

No frame shows the moving bodies gaining momentum from the static ones beyond 2 N s on the
ball shots and city hits; on b5 they gain up to 140 N s in one frame under pulse_plug (frame 3,
after the split: the toppling wall's pieces against the static footing, the engine's contact;
pulse shows 8.6 and pulse_line 11.1 there). Later frames' kinetic energy rises only by falls
(17 to 68 J on the shots and city hits, up to 954 J on b5's toppling wall, under every option).
The rotation of pieces is not in the energy column.

## C. What is still wrong for rams, and a proposal

pulse_plug's rams score 93 (b5 at 15 to 40 m/s 485 to 1,182 bonds against the reference's 602
to 833; the house ram 167 against 215). What remains is the previous step's finding, unchanged
here: at 0.2 to 0.75 m from the hit the reference breaks 70 of 72, 181 of 260 and 65 of 472
bonds on b5 at 10 m/s within the strike's frame, its bonds reaching their ductility (8 to 24),
while one linear solve of the intact network gives indices 2 to 6 there. A ram's push lasts
longer than the frame (24 ms against 16.7) and the bonds around the failing core soften while
it pushes: deformation concentrates there. One linear solve on the intact network cannot give
that, at any force.

**Proposal (not built): softening within the strike's solve.** In `fr_gi_solve`, after each
block of `B` sweeps of the strike's increment, evaluate every bond of the struck structure under
the current increment and advance its damage by joint.rs's own law (`D` from the history
maximum of its index and its ductility, monotone, never healing), and solve the next block with
each bond's stiffness times `(1 - D)` (a bond at `D = 1` removed). The verdict is the bonds at
`D = 1` when the solve settles (or at the sweep cap). This is forward-only: all within the
strike's step, before the rigid engine solves it, nothing re-simulated, the network only ever
losing stiffness. The load is a ram's sustained force (the spring and mass at the point struck,
right in the far field, recomputed from the softened stiffness at each block), so the rule is
the strength rule with softening, the reference's law under a sustained load. A short pulse
would keep pulse's energy rule.

Cost per strike (from the measured 1.7 ms for 256 sweeps of one 256-thread group on a 220-chunk
wall, `docs/stress-threshold-gpu.md`): one solve of b5 (840 chunks, 604 sweeps, four chunks a
thread) about 16 ms; a bond pass every `B` = 32 sweeps costs about one sweep each (19 passes);
if the softened solve needs 2 to 3 times the sweeps to settle, 30 to 50 ms in the strike's
step on b5, once per strike, not per frame. That is a frame's worth, so it needs either the
multi-group solve or a converged solver (256 CG iterations cost about 10 ms on b5,
`strike-force-from-structure-response.md`) before it is real time; the number of blocks would
be an explicit engine-wide cap that reports when a strike reaches it. Measure it in the twin
first (`strike_demand`: the softening loop on `net.sweep`/`net.solve`, judged bond by bond at
0.2 to 0.75 m against the reference's records already on Modal).

## Inert when off

- `load_path`, `load_path_instep_pulse`, `threshold`, `impact_local` rerun in full (26 scenes x
  3 repeats each) at `d7f46ec09` against the third edition's and the diagnosis' committed lines:
  312 of 312 digests identical (`inertness.tsv`).
- CUDA: `tools/destruction-matrix/run.sh --base a9e46b651` (from `engine/`; head the working
  tree at `d7f46ec09`): **PASS**, all 14 rows bit for bit with the base's build and repeating,
  none slower past the threshold (one T4, 2026-11-28).
- The bench trace's new energy column is read only with `STRESS_BENCH_TRACE=1`.

## Evidence and commands

All 2026-11-28, from `engine/stress-oracle` unless noted.

```bash
cargo build --offline --release -p stress-ref --example strike_demand
target/release/examples/strike_demand SCENE --no-reference --out OUT    # the twin; twin/*.twin.txt
# the reference bond by bond and chunk by chunk, on Modal CPUs (from the repo root)
engine/tools/modal/modal.sh deploy engine/tools/modal/cpu_run.py
engine/tools/modal/modal.sh run engine/tools/modal/cpu_run.py::submit --demand --scenes wall_shot_spall,wall_shot_perforate,wall_row_shot,wall_ball_ram,b5_ball_v10,house_ball_ram,house_ball_v60,house_heavy_ram_v5,tall_wall_ball_v25,tall_wall_ball_v75,wall_glance45_v60,b5_ball_v40 --args "--frames 30 --seconds 0.5"
engine/tools/modal/modal.sh run engine/tools/modal/cpu_run.py::collect --key demand-848dc811fe6ef99d --out /repo/out/plug/modal
python3 -I findings/strike-plug-and-passage/plug_compare.py MODAL_DIR SCENE ...   # plugs.txt
# GPU (Mac, under the lock)
crates/stress-gpu/scripts/compile_shaders.sh          # fracture.metal, fracture.wgsl only
cargo build --offline --release -p stress-rubble --example stress_bench
scripts/destruction_scorecard.sh engine/docs/measurements/destruction-scorecard/reference out/plug/score \
  load_path_instep_pulse_line load_path_instep_pulse_plug load_path load_path_instep_pulse threshold impact_local   # from the repo root
STRESS_BENCH_TRACE=1 stress_bench --solver fracture-gpu --set SET [--seconds 0.5] --only SCENE --repeats 1 --config load_path --impact-response OPTION
python3 -I findings/strike-plug-and-passage/balance.py TRACE.err ...
```

`plugs.txt`'s "exit" columns come from the Modal binary, built before the twin's fracture work
was taken by each bond's breaking family; the exits in A.3 are from the local twin (`plug rule`
lines). The Modal records (bonds and chunks per scene, 0.1 to 1.2 MB) stay in the Modal volume;
`reference/` keeps each run's summary.

**Suites.** `cargo test --offline --release -p stress-ref`: the library (100, with the four new
`strike_plug` tests) and 12 binaries passed in one run, cut by the 290 s cap during `hulls`;
the 6 binaries after it rerun one by one, all pass (multirate 7, principles 9, refinement 3,
showcases 7, snapshot 1, solve_modes 10); `hulls` test by test: 3 of 4 pass,
`scene_packs_import_and_stand` alone does not finish within 290 s on this loaded machine (load
20 and more; it imports scene packs and touches nothing changed here): not verified.
`-p stress-layout`: pass (with the new dispatch count for `plug`). Mac GPU, each binary under
the lock: threshold_split 1/1, fracture_models 11/11, threshold_crush 2/2, fracture_log 1/1,
blast_gpu_world 9/9, fracture 7/7 (+1 ignored), ingest_gpu 1/1, fracture_setup 2/2,
strike_verdict_gpu 1/1 (with PulseLine and PulsePlug at 250 and 100 m/s), binding_limits 4/4.
Chrome: `scripts/chrome_wgsl_check.mjs fracture` ok (Node 22.22.2). `tools/build-time/check.py`
(from `engine/`): ok.

**Timing.** No frame time is reported or used. Load average 9 to 26 during every GPU run (other
sessions' jobs, the CUDA matrix's local Docker builds); the scorecard's frame columns are as
measured and not clean.

## Not checked

- The exchange's premise against the reference beyond the momentum partition: the reference's
  plug pieces separate (Summary 3); a sequential exchange along the column is not built.
- Free structures: the work's impulse goes to the whole structure before the split (as
  `il_strike`); measured on wall_ball_ram and wall_row2_ball only.
- A striker meeting two structures in one step (both groups write it: a race, as in
  `il_strike`'s impulse); no scene here does.
- Debris as strikers (the row shot), the short-pulse demand (city hits), the softening solve
  (section C): proposed only.
- Anything at the 10,000-body scale; clean frame times.
