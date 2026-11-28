# Destruction scorecard

Each real-time destruction model of the GPU fracture world (`stress_rubble::threshold::ThresholdWorld`,
`stress_bench --solver fracture-gpu`) scored against the CPU reference solver (`stress-ref`,
f64, `stress_bench --solver oracle` in its `realtime` configuration), scene by scene. This
page measures; nothing in it was tuned or fitted. Second edition: 22 scenes (10 standing,
12 impact) and 13 rows; the first had 5 scenes and 12 rows ("What changed", below).

- Date: 2026-11-28.
- Real-time rows: M3 Max, wgpu on Metal, release build of `stress_bench` at commit
  `14823f16d` (branch `claude/doc-scorecard2`), one set of one row at a time under the GPU
  lock.
- Reference: `stress_bench_oracle` on Modal CPU containers, 2 cores each, key
  `bench-e0ec788f3b0308d1` (the key covers stress-ref, `bench_sets.rs`, `scenes.rs`, the
  example and the house pack; it changed from the first edition's `bench-1b37e9dc5631af1d`
  because this branch moved the shots scenes into `scenes.rs` and added the standing set).
  The five shots-set records have the same digests under both keys (the plate's
  `7420ad318bf88e05` as before).
- Every row is deterministic here: each row's 3 repeats gave the same digest on every scene.
- Inputs and output are committed beside this page: `destruction-scorecard/reference/`
  (23 reference records), `destruction-scorecard/runs/` (each row's JSON lines, all three
  sets), `destruction-scorecard/score.json`, and `destruction-scorecard/inertness.tsv`
  (the flag-absent digest check below).

## Summary

Standing-load score: mean over 10 standing scenes. Impact score: mean over 12 impact scenes.
Steady frame: the largest "worst frame after the first 5" over the row's 22 scenes; the last
column counts the scenes whose steady frame exceeds 8.33 ms (120 Hz), 16.7 ms (60 Hz) and
the scene's own frame (two scenes, `arch` and `floor_drop_1m`, step 1 ms frames, so they are
real time only under 1 ms; every other scene steps 1/60 s frames).

| Model | Standing-load score | Impact score | Steady frame ms, worst (scene) | Scenes over 8.3 / 16.7 ms / own frame |
|---|---|---|---|---|
| threshold | 63 (6/10 outcomes) | 81 (12/12 outcomes) | 9.2 (floor_drop_1m) | 1 / 0 / 2 of 22 |
| threshold_instep | 63 (6/10 outcomes) | 81 (11/12 outcomes) | 11.4 (floor_drop_1m) | 1 / 0 / 2 of 22 |
| load_path | 93 (10/10 outcomes) | 75 (11/12 outcomes) | 16.9 (b5_v10) | 8 / 1 / 3 of 22 |
| load_path_eof | 93 (10/10 outcomes) | 83 (12/12 outcomes) | 11.9 (wall_row_shot) | 4 / 0 / 2 of 22 |
| load_path_eof_analytic | 93 (10/10 outcomes) | 56 (7/12 outcomes) | 10.7 (wall_row2_late) | 1 / 0 / 2 of 22 |
| load_path_eof_analytic_static | 93 (10/10 outcomes) | 56 (7/12 outcomes) | 10.5 (wall_row2_late) | 1 / 0 / 2 of 22 |
| load_path_eof_analytic_dynamic | 93 (10/10 outcomes) | 56 (7/12 outcomes) | 10.5 (wall_row2_late) | 2 / 0 / 2 of 22 |
| load_path_instep_dynamic | 93 (10/10 outcomes) | 79 (11/12 outcomes) | 11.2 (floor_drop_1m) | 1 / 0 / 2 of 22 |
| impact_local | 63 (6/10 outcomes) | 58 (8/12 outcomes) | 10.7 (wall_row2_late) | 2 / 0 / 2 of 22 |
| blast_gpu | 69 (7/10 outcomes) | 83 (12/12 outcomes) | 15.4 (overhang_thin) | 5 / 0 / 2 of 22 |
| blast_gpu_section | 81 (9/10 outcomes) | 82 (12/12 outcomes) | 11.1 (floor_drop_1m) | 2 / 0 / 2 of 22 |
| threshold_ccd | 63 (6/10 outcomes) | 49 (7/12 outcomes) | 9.1 (floor_drop_1m) | 1 / 0 / 2 of 22 |
| impact_local_ccd | 63 (6/10 outcomes) | 37 (4/12 outcomes) | 10.2 (wall_row2_late) | 2 / 0 / 2 of 22 |

Split by where the scenes come from (from `score.json`; the command is under "Commands"):

| Model | Standing: first 2 / new 8 | Impact: 3 ball shots / 9 accuracy-set rams |
|---|---|---|
| threshold | 58 / 65 | 66 / 86 |
| threshold_instep | 58 / 65 | 69 / 85 |
| load_path | 93 / 93 | 64 / 79 |
| load_path_eof | 93 / 93 | 66 / 88 |
| load_path_eof_analytic | 93 / 93 | 58 / 55 |
| load_path_eof_analytic_static | 93 / 93 | 63 / 54 |
| load_path_eof_analytic_dynamic | 93 / 93 | 63 / 54 |
| load_path_instep_dynamic | 93 / 93 | 75 / 80 |
| impact_local | 58 / 65 | 71 / 53 |
| blast_gpu | 58 / 72 | 66 / 89 |
| blast_gpu_section | 36 / 93 | 66 / 87 |
| threshold_ccd | 58 / 65 | 86 / 37 |
| impact_local_ccd | 58 / 65 | 37 / 36 |

Frame time flags (steady frame, 1/60 s scenes):
- Over 16.7 ms (60 Hz): one, `load_path` on `b5_v10` (16.9 ms).
- Over 8.33 ms (120 Hz): `load_path` on b5 at 10 to 40 m/s, `house_ram` and `wall_row2_late`
  (12.4 to 16.9 ms); `load_path_eof` on the three ball shots (11.3 to 11.9 ms; 3.7 to 4.4 ms
  in the first edition with the same digests: not investigated);
  `load_path_eof_analytic*`, `impact_local` and `impact_local_ccd` on `wall_row2_late`
  (10.2 to 10.7 ms); `blast_gpu` on `overhang_thin` (15.4 ms, one frame of one repeat; the
  other repeats' worst is about 6 ms) and `overhang_thick`, b5_v30, b5_v40 (8.4 to 8.5 ms);
  `blast_gpu_section` on `house_ram` (9.9 ms).
- The two 1 ms-frame scenes run at 2 to 13 ms a frame in every row: 2 to 13 times slower
  than real time at their own step. (The reference itself is 0.1 to 10,000 ms a frame on
  2 Modal cores; shown for scale only.)
- With 15 frames a run (the 0.25 s sets), p95 is a first frame's (pipeline creation).

## Commands

From the repo root.

```bash
# Reference, on Modal's CPUs (one regime a container, cached by content):
engine/tools/modal/modal.sh deploy engine/tools/modal/cpu_run.py
engine/tools/modal/modal.sh run engine/tools/modal/cpu_run.py::submit --bench shots
engine/tools/modal/modal.sh run engine/tools/modal/cpu_run.py::submit --bench standing --args "--seconds 1"
engine/tools/modal/modal.sh run engine/tools/modal/cpu_run.py::submit --bench accuracy \
    --scenes wall_ram,wall_ram_late,wall_row2_late,house_ram,b5_v10,b5_v15,b5_v20,b5_v30,b5_v40,house_car
engine/tools/modal/modal.sh run engine/tools/modal/cpu_run.py::collect
# -> engine/stress-oracle/reference/modal/bench-e0ec788f3b0308d1/{shots,standing,accuracy}__*.json

# Real-time rows on the Mac GPU, and the score (one row per call: ROW ...):
(cd engine/stress-oracle && cargo build --offline --release -p stress-rubble --example stress_bench)
engine/stress-oracle/scripts/destruction_scorecard.sh \
    engine/stress-oracle/reference/modal/bench-e0ec788f3b0308d1 out/scorecard2/rows [ROW ...]

# The split table above, from score.json:
python3 -c "import json; r=json.load(open('engine/docs/measurements/destruction-scorecard/score.json')); \
  S={'wall_shot_spall','wall_shot_perforate','wall_row_shot','plate_weight','house_idle'}; \
  [print(n, {k: round(sum(v)/len(v)) for k, v in __import__('itertools').groupby(sorted( \
   (s['kind'] + (' first' if s['regime'] in S else ' new'), s['configs'][n]['score']) for s in r['scenes']), \
   key=lambda x: x[0]) for v in [[y[1] for y in v]]}) for n in r['summary']]"
```

On 2026-11-28 this machine's port-53 DNS was down, so the Modal commands ran through an
equivalent of `modal.sh` that resolved Modal's hosts over DNS-over-HTTPS (`docker run
--add-host`); the commands and results are otherwise the same. The reference's runs took
0.2 s (arch) to 144 s (house_ram) each on Modal. Each row's three GPU calls together took
under 290 s (the cap they ran under); none reached the lock's 240 s limit.

`destruction_scorecard.sh` runs each row as three `stress_bench --solver fracture-gpu
--repeats 3 <row's flags>` calls, each its own GPU lock: `--set shots` (0.25 s), `--set
standing --seconds 1`, and `--set accuracy --only <the nine impact regimes>` (0.25 s), then
`engine/stress-oracle/scripts/destruction_score.py`. The rows:

| Row | Flags | What it is |
|---|---|---|
| threshold | `--config threshold` | threshold rule; strikes predicted at the end of the frame before them (Hertz force) |
| threshold_instep | `--config threshold --contact-fracture on` | threshold rule with the in-step contact fracture (shots TOI CCD) |
| load_path | `--config load_path` | load path; the profile's own in-step contact fracture |
| load_path_eof | `--config load_path --contact-fracture off` | load path; strikes predicted at the end of a frame (Hertz) |
| load_path_eof_analytic | `... --contact-fracture off --strike-prediction on --strike analytic` | load path with the analytic local strike (end of frame) |
| load_path_eof_analytic_static | the same `--impact-response static` | plus the strike's structural response, pulse peak as a static load |
| load_path_eof_analytic_dynamic | the same `--impact-response dynamic` | plus the structural response with the dynamic load factor |
| load_path_instep_dynamic | `--config load_path --impact-response dynamic` | in-step contact fracture, structural response in place of the static peak |
| impact_local | `--config impact_local` | threshold rule with the analytic strike |
| blast_gpu | `--config blast_gpu` | vibe-land's GPU stress solver deciding the bonds |
| blast_gpu_section | `--config blast_gpu --section-bending on` | the same with the solver's section bending (a measurement row, new) |
| threshold_ccd | `--config threshold --toi-ccd on` | threshold, end of frame, shots as TOI CCD bodies (a measurement row) |
| impact_local_ccd | `--config impact_local --toi-ccd on` | impact_local with TOI CCD shots (a measurement row) |

### `--section-bending` (new, off by default)

- `stress_bench --solver fracture-gpu --config blast_gpu --section-bending on` sets
  `STRESS_BLAST_SECTION_BENDING=1`, which `threshold::blast_settings` (stress-rubble
  `src/threshold.rs`, the one change there) reads into `BlastSettings::section_bending`.
  Any other solver or profile with the flag is refused.
- The GPU solve implements it: `blast_material.slang` takes the moment at the bond's centroid
  and, for a bond without an authored section (every bond here: `blast_graph_derived`), the
  square patch `6 |M| / a^3` and twist `4.24 |T| / a^3` (`stress-layout` `section_rows`
  supplies the levers). stress-gpu's `tests/blast_native_vs_reference.rs`
  (`section_bending_bearing_and_friction_match_the_reference_formula`) checks it against the
  CPU reference's formula; that test was not rerun here.
- Inert when absent: every existing row on the shots set, built at `aeba20f40` (before) and
  at `14823f16d` (after), gives the same digest on every scene, 60 of 60, and the same as
  the first edition's committed runs (`inertness.tsv`; 1 repeat each, M3 Max, 2026-11-28).
- The record's `profile.section_bending` says which ran (true on all 66 lines of that row).

## Scenes, and how solid each reference outcome is

The reference is `stress-ref` in its real-time configuration (adaptive, every feature on).
"Solid" says whether something outside the reference backs its outcome here.

| Scene | Set | What it tests | Reference outcome | Solid? |
|---|---|---|---|---|
| wall_shot_spall, wall_shot_perforate, wall_row_shot | shots | 4.1 kg ball at 100 / 250 / 250 m/s into 0.2 m anchored walls | through at 9.4 / 49.7 / 8.2 m/s | No external oracle. The 100 m/s ball passes, against stress-ref's own analytic ballistic limit of about 151 m/s (`impact_local.rs`, which `impact_local` follows and which stops it). Open. |
| plate_weight (shots, 0.25 s), plate_weight_a10, plate_weight_a05 | shots, standing | 250 kg on a 0.8 m concrete cantilever plate's tip, 0.1 m and 0.05 m chunks | breaks at the root (3 and 12 bonds: the root section's bonds at each size; 2 pieces) | Yes: beam theory puts the root at 1.13 x the tensile strength (`findings/blast-gpu-standing-loads.md`); b2 validates the chunked cantilever (README). |
| plate_idle_a10, plate_idle_a05 | standing | the plate under its own weight | stands | Yes: 0.115 x the strength by beam theory and the load path's twin. |
| overhang_thin, overhang_thick | standing | slab on a neck sized to 97 % / 40 % of its bending strength | stands (at 1 s) | Yes for 1 s: the neck is sized analytically below its strength. The thin one snaps at 8.8 s in the reference by static fatigue (README showcase); not covered by a 1 s run. |
| arch | standing | 15-voussoir masonry arch, own weight, 1 ms frames | stands | Asserted by the reference's showcase test only (no external oracle). |
| floor_drop_1m | standing | 0.1 m slab dropped 1 m onto a corner-supported slab, 1 ms frames | breaks (100 bonds, 35 pieces) | Showcase only ("dropped slab breaks the lower slab; the same weight as a static load does not"). Classed standing by the scorer (no impactor), though it is a falling slab. |
| wall_ram, wall_ram_late, wall_row2_late | accuracy | 200 kg box ram at 40 m/s into one or two free walls (no gravity) | through at 35.0 / 35.1 / 24.0 m/s | No external oracle. The walls are free, so "through" here means the ram ended past the walls' starting far side, which a ram pushing a wall along also does. |
| house_ram | accuracy | 400 kg box at 12 m/s into the house-1story pack | stops at 3.0 m/s, 187 bonds | No external oracle. |
| b5_v10, _v15, _v20, _v30, _v40 | accuracy | 1000 kg box ram into a 2 x 2 x 0.2 m wall on a fixed footing | through at 8.4 / 12.6 / 17.1 / 26.3 / 35.6 m/s; the scene's own metric says push-over at every speed | Partly. README: at 10 m/s push-over and speed lost agree with OpenCourant (1 %); at 40 m/s it is **open** (OpenCourant pushes over, the explicit reference punches a hole; the 0.25 s real-time reference here reports push-over). 15, 20 and 30 m/s have no oracle. Through/stops does not separate push-over from a hole: the wall falls and the ram passes its starting far side either way. |

Every accuracy-set ram is a box. The fracture world launches the scene's first impactor as a
sphere of its smallest half extent and the same mass (now recorded on each line,
`profile.shot.box_as_sphere`): b5's 0.4 x 0.5 x 0.4 m ram becomes a 0.2 m sphere, the
200 kg ram a 0.1 m sphere, the 400 kg box a sphere of its smallest half extent. These rams
also start within one frame's travel of the wall (the reference's set-up), so a strike
predicted at the end of the frame before it cannot see the first contact (the shots set
starts each ball 1.5 frames away for that reason). Both differences are the fracture world's,
not the reference's, and they are in every row's impact numbers on these nine scenes.

## How it is scored

`destruction_score.py`'s docstring is the definition; the formula is the first edition's:

- Outcome class. Impact scenes (shot starting at 1 m/s or more): **through** when the shot's
  centre ended past every structure's far side along its initial direction (`shot_depth` > 0;
  each chunk bounded by its sphere where it started), else **stops**. Standing scenes:
  **breaks** when at least one bond broke, else **stands**. A mismatch is in bold.
- Exit speed: the shot's speed at the end, and its difference from the reference's.
- Bonds and fragments: the count, and log2((x + 1) / (x_ref + 1)).
- Scene score, 0 to 100. Impact: 50 for the class, 25 x max(0, 1 - |exit-speed error| /
  initial speed), 25 x max(0, 1 - |log2 bonds| / 3). Standing: 50 for the class, 50 x
  max(0, 1 - |log2 bonds| / 3). A model's standing-load and impact scores are the means over
  the scenes of that kind.
- New (not scored): the summary's steady frame and the counts past 8.33 ms, 16.7 ms and the
  scene's own frame (`frame_dt`), with a unit test (`test_destruction_score.py`).

## Scorecard (2026-11-28)

| Scene | Model | Outcome | Exit m/s (error) | Bonds (log2) | Fragments (log2) | Frame ms median / p95 / worst after 5 | Score |
|---|---|---|---|---|---|---|---|
| wall_shot_spall (impact, 100 m/s) | reference | through | 9.4 | 74 | 15 | 677.2 / 741.2 / 741.2 | |
| | threshold | through | 100.0 (+90.7) | 119 (+0.68) | 35 (+1.17) | 3.5 / 50.8 / 4.4 | 72 |
| | threshold_instep | through | 46.3 (+37.0) | 119 (+0.68) | 35 (+1.17) | 4.0 / 89.0 / 5.1 | 85 |
| | load_path | through | 44.2 (+34.8) | 356 (+2.25) | 112 (+2.82) | 4.5 / 92.5 / 5.1 | 73 |
| | load_path_eof | through | 100.0 (+90.7) | 119 (+0.68) | 35 (+1.17) | 3.4 / 54.3 / 11.4 | 72 |
| | load_path_eof_analytic | **stops** | 2.3 (-7.1) | 45 (-0.71) | 3 (-2.00) | 3.1 / 51.6 / 3.6 | 42 |
| | load_path_eof_analytic_static | **stops** | 2.3 (-7.1) | 100 (+0.43) | 3 (-2.00) | 2.3 / 61.2 / 2.4 | 45 |
| | load_path_eof_analytic_dynamic | **stops** | 2.3 (-7.1) | 90 (+0.28) | 3 (-2.00) | 2.3 / 60.2 / 3.0 | 46 |
| | load_path_instep_dynamic | through | 18.8 (+9.5) | 110 (+0.57) | 11 (-0.42) | 4.1 / 88.2 / 4.9 | 93 |
| | impact_local | **stops** | 2.3 (-7.1) | 45 (-0.71) | 3 (-2.00) | 2.8 / 52.5 / 3.6 | 42 |
| | blast_gpu | through | 100.0 (+90.7) | 119 (+0.68) | 35 (+1.17) | 5.5 / 56.3 / 5.8 | 72 |
| | blast_gpu_section | through | 100.0 (+90.7) | 119 (+0.68) | 35 (+1.17) | 6.2 / 58.0 / 7.2 | 72 |
| | threshold_ccd | through | 20.7 (+11.3) | 119 (+0.68) | 35 (+1.17) | 3.4 / 86.8 / 4.0 | 92 |
| | impact_local_ccd | **stops** | 2.3 (-7.1) | 45 (-0.71) | 3 (-2.00) | 2.9 / 87.2 / 3.4 | 42 |
| wall_shot_perforate (impact, 250 m/s) | reference | through | 49.7 | 89 | 18 | 720.4 / 775.6 / 745.9 | |
| | threshold | through | 250.0 (+200.3) | 388 (+2.11) | 140 (+2.89) | 3.0 / 48.6 / 3.7 | 62 |
| | threshold_instep | through | 104.2 (+54.5) | 387 (+2.11) | 139 (+2.88) | 4.1 / 88.6 / 4.3 | 77 |
| | load_path | through | 104.4 (+54.7) | 464 (+2.37) | 185 (+3.29) | 4.1 / 89.5 / 4.9 | 75 |
| | load_path_eof | through | 250.0 (+200.3) | 388 (+2.11) | 140 (+2.89) | 3.8 / 50.0 / 11.3 | 62 |
| | load_path_eof_analytic | through | 25.0 (-24.7) | 28 (-1.63) | 2 (-2.66) | 3.3 / 52.2 / 3.9 | 84 |
| | load_path_eof_analytic_static | through | 25.0 (-24.7) | 69 (-0.36) | 2 (-2.66) | 2.0 / 58.3 / 2.4 | 95 |
| | load_path_eof_analytic_dynamic | through | 25.0 (-24.7) | 64 (-0.47) | 2 (-2.66) | 2.0 / 57.9 / 2.1 | 94 |
| | load_path_instep_dynamic | through | 51.0 (+1.3) | 305 (+1.77) | 70 (+1.90) | 3.9 / 88.3 / 4.4 | 85 |
| | impact_local | through | 25.0 (-24.7) | 28 (-1.63) | 2 (-2.66) | 3.2 / 51.6 / 3.6 | 84 |
| | blast_gpu | through | 250.0 (+200.3) | 388 (+2.11) | 140 (+2.89) | 5.6 / 56.7 / 5.9 | 62 |
| | blast_gpu_section | through | 250.0 (+200.3) | 388 (+2.11) | 140 (+2.89) | 6.1 / 57.7 / 7.0 | 62 |
| | threshold_ccd | through | 76.9 (+27.2) | 388 (+2.11) | 140 (+2.89) | 3.8 / 87.5 / 4.7 | 80 |
| | impact_local_ccd | **stops** | 0.2 (-49.5) | 28 (-1.63) | 2 (-2.66) | 3.2 / 86.9 / 4.0 | 31 |
| wall_row_shot (impact, 250 m/s) | reference | through | 8.2 | 291 | 71 | 1628.7 / 2183.3 / 1766.2 | |
| | threshold | through | 250.0 (+241.8) | 776 (+1.41) | 280 (+1.96) | 3.4 / 50.9 / 3.9 | 64 |
| | threshold_instep | **stops** | 1.8 (-6.4) | 387 (+0.41) | 140 (+0.97) | 3.9 / 88.6 / 5.0 | 46 |
| | load_path | **stops** | 1.8 (-6.4) | 473 (+0.70) | 187 (+1.38) | 4.1 / 88.6 / 4.6 | 44 |
| | load_path_eof | through | 250.0 (+241.8) | 776 (+1.41) | 280 (+1.96) | 4.1 / 50.6 / 11.9 | 64 |
| | load_path_eof_analytic | **stops** | 1.1 (-7.1) | 255 (-0.19) | 56 (-0.34) | 3.4 / 52.3 / 3.9 | 48 |
| | load_path_eof_analytic_static | **stops** | 1.1 (-7.1) | 296 (+0.02) | 56 (-0.34) | 3.0 / 59.4 / 3.2 | 49 |
| | load_path_eof_analytic_dynamic | **stops** | 1.1 (-7.1) | 291 (+0.00) | 56 (-0.34) | 3.0 / 58.7 / 3.2 | 49 |
| | load_path_instep_dynamic | **stops** | 2.0 (-6.2) | 223 (-0.38) | 50 (-0.50) | 3.8 / 86.6 / 4.6 | 46 |
| | impact_local | through | 8.5 (+0.4) | 108 (-1.42) | 34 (-1.04) | 3.8 / 52.4 / 4.3 | 88 |
| | blast_gpu | through | 250.0 (+241.8) | 776 (+1.41) | 280 (+1.96) | 6.0 / 57.1 / 6.2 | 64 |
| | blast_gpu_section | through | 250.0 (+241.8) | 776 (+1.41) | 280 (+1.96) | 6.4 / 58.0 / 7.1 | 64 |
| | threshold_ccd | through | 12.8 (+4.6) | 778 (+1.42) | 282 (+1.97) | 4.1 / 89.2 / 5.4 | 88 |
| | impact_local_ccd | **stops** | 0.5 (-7.6) | 108 (-1.42) | 34 (-1.04) | 3.7 / 87.5 / 4.5 | 37 |
| plate_weight (standing, 0 m/s) | reference | breaks | — | 3 | 2 | 33.8 / 35.0 / 35.0 | |
| | threshold | **stands** | — | 0 (-2.00) | 1 (-0.58) | 1.9 / 49.9 / 3.9 | 17 |
| | threshold_instep | **stands** | — | 0 (-2.00) | 1 (-0.58) | 4.0 / 88.4 / 4.2 | 17 |
| | load_path | breaks | — | 6 (+0.81) | 3 (+0.42) | 3.8 / 87.1 / 5.2 | 87 |
| | load_path_eof | breaks | — | 6 (+0.81) | 3 (+0.42) | 2.1 / 51.0 / 3.9 | 87 |
| | load_path_eof_analytic | breaks | — | 6 (+0.81) | 3 (+0.42) | 3.3 / 50.6 / 4.2 | 87 |
| | load_path_eof_analytic_static | breaks | — | 6 (+0.81) | 3 (+0.42) | 2.0 / 50.1 / 3.3 | 87 |
| | load_path_eof_analytic_dynamic | breaks | — | 6 (+0.81) | 3 (+0.42) | 2.1 / 50.4 / 2.4 | 87 |
| | load_path_instep_dynamic | breaks | — | 6 (+0.81) | 3 (+0.42) | 4.1 / 88.1 / 4.9 | 87 |
| | impact_local | **stands** | — | 0 (-2.00) | 1 (-0.58) | 3.3 / 51.3 / 3.4 | 17 |
| | blast_gpu | **stands** | — | 0 (-2.00) | 1 (-0.58) | 4.4 / 56.2 / 4.6 | 17 |
| | blast_gpu_section | breaks | — | 12 (+1.70) | 5 (+1.00) | 5.2 / 56.1 / 6.2 | 72 |
| | threshold_ccd | **stands** | — | 0 (-2.00) | 1 (-0.58) | 2.9 / 85.9 / 3.6 | 17 |
| | impact_local_ccd | **stands** | — | 0 (-2.00) | 1 (-0.58) | 3.4 / 85.9 / 3.6 | 17 |
| house_idle (standing, 0 m/s) | reference | stands | — | 0 | 1 | 222.5 / 224.1 / 223.6 | |
| | threshold | stands | — | 0 (+0.00) | 1 (+0.00) | 2.6 / 77.7 / 3.4 | 100 |
| | threshold_instep | stands | — | 0 (+0.00) | 1 (+0.00) | 3.7 / 116.8 / 3.9 | 100 |
| | load_path | stands | — | 0 (+0.00) | 1 (+0.00) | 4.0 / 116.8 / 4.4 | 100 |
| | load_path_eof | stands | — | 0 (+0.00) | 1 (+0.00) | 2.0 / 80.2 / 3.4 | 100 |
| | load_path_eof_analytic | stands | — | 0 (+0.00) | 1 (+0.00) | 3.4 / 80.0 / 4.2 | 100 |
| | load_path_eof_analytic_static | stands | — | 0 (+0.00) | 1 (+0.00) | 2.1 / 79.5 / 4.5 | 100 |
| | load_path_eof_analytic_dynamic | stands | — | 0 (+0.00) | 1 (+0.00) | 2.1 / 80.7 / 3.5 | 100 |
| | load_path_instep_dynamic | stands | — | 0 (+0.00) | 1 (+0.00) | 4.1 / 116.3 / 4.7 | 100 |
| | impact_local | stands | — | 0 (+0.00) | 1 (+0.00) | 3.1 / 79.6 / 3.2 | 100 |
| | blast_gpu | stands | — | 0 (+0.00) | 1 (+0.00) | 4.6 / 84.2 / 4.9 | 100 |
| | blast_gpu_section | **breaks** | — | 13 (+3.81) | 1 (+0.00) | 5.3 / 86.0 / 7.7 | 0 |
| | threshold_ccd | stands | — | 0 (+0.00) | 1 (+0.00) | 3.2 / 114.8 / 3.2 | 100 |
| | impact_local_ccd | stands | — | 0 (+0.00) | 1 (+0.00) | 3.3 / 114.8 / 3.4 | 100 |
| plate_weight_a10 (standing, 0 m/s) | reference | breaks | — | 3 | 2 | 41.9 / 45.8 / 46.8 | |
| | threshold | **stands** | — | 0 (-2.00) | 1 (-0.58) | 1.8 / 2.8 / 3.6 | 17 |
| | threshold_instep | **stands** | — | 0 (-2.00) | 1 (-0.58) | 2.6 / 4.0 / 4.0 | 17 |
| | load_path | breaks | — | 6 (+0.81) | 3 (+0.42) | 2.6 / 4.8 / 4.8 | 87 |
| | load_path_eof | breaks | — | 6 (+0.81) | 3 (+0.42) | 2.0 / 4.0 / 4.0 | 87 |
| | load_path_eof_analytic | breaks | — | 6 (+0.81) | 3 (+0.42) | 2.4 / 4.1 / 4.2 | 87 |
| | load_path_eof_analytic_static | breaks | — | 6 (+0.81) | 3 (+0.42) | 2.0 / 4.2 / 3.6 | 87 |
| | load_path_eof_analytic_dynamic | breaks | — | 6 (+0.81) | 3 (+0.42) | 2.0 / 4.4 / 3.3 | 87 |
| | load_path_instep_dynamic | breaks | — | 6 (+0.81) | 3 (+0.42) | 2.9 / 4.9 / 5.1 | 87 |
| | impact_local | **stands** | — | 0 (-2.00) | 1 (-0.58) | 2.4 / 3.4 / 3.6 | 17 |
| | blast_gpu | **stands** | — | 0 (-2.00) | 1 (-0.58) | 4.2 / 5.6 / 5.0 | 17 |
| | blast_gpu_section | breaks | — | 12 (+1.70) | 5 (+1.00) | 4.4 / 6.9 / 7.2 | 72 |
| | threshold_ccd | **stands** | — | 0 (-2.00) | 1 (-0.58) | 2.5 / 3.7 / 3.7 | 17 |
| | impact_local_ccd | **stands** | — | 0 (-2.00) | 1 (-0.58) | 2.6 / 3.7 / 3.7 | 17 |
| plate_weight_a05 (standing, 0 m/s) | reference | breaks | — | 12 | 2 | 803.6 / 863.7 / 863.7 | |
| | threshold | **stands** | — | 0 (-3.70) | 1 (-0.58) | 1.8 / 4.1 / 3.7 | 0 |
| | threshold_instep | **stands** | — | 0 (-3.70) | 1 (-0.58) | 3.0 / 4.6 / 4.6 | 0 |
| | load_path | breaks | — | 22 (+0.82) | 4 (+0.74) | 2.8 / 5.1 / 4.1 | 86 |
| | load_path_eof | breaks | — | 22 (+0.82) | 4 (+0.74) | 2.1 / 4.6 / 3.9 | 86 |
| | load_path_eof_analytic | breaks | — | 22 (+0.82) | 4 (+0.74) | 2.4 / 4.3 / 3.9 | 86 |
| | load_path_eof_analytic_static | breaks | — | 22 (+0.82) | 4 (+0.74) | 2.1 / 4.6 / 4.3 | 86 |
| | load_path_eof_analytic_dynamic | breaks | — | 22 (+0.82) | 4 (+0.74) | 2.1 / 4.4 / 4.4 | 86 |
| | load_path_instep_dynamic | breaks | — | 22 (+0.82) | 4 (+0.74) | 3.2 / 5.1 / 5.1 | 86 |
| | impact_local | **stands** | — | 0 (-3.70) | 1 (-0.58) | 2.3 / 3.8 / 3.6 | 0 |
| | blast_gpu | **stands** | — | 0 (-3.70) | 1 (-0.58) | 4.6 / 4.9 / 4.9 | 0 |
| | blast_gpu_section | breaks | — | 12 (+0.00) | 2 (+0.00) | 4.6 / 7.9 / 7.5 | 100 |
| | threshold_ccd | **stands** | — | 0 (-3.70) | 1 (-0.58) | 2.4 / 4.1 / 4.2 | 0 |
| | impact_local_ccd | **stands** | — | 0 (-3.70) | 1 (-0.58) | 2.5 / 4.2 / 4.3 | 0 |
| plate_idle_a10 (standing, 0 m/s) | reference | stands | — | 0 | 1 | 4.0 / 4.1 / 4.3 | |
| | threshold | stands | — | 0 (+0.00) | 1 (+0.00) | 1.5 / 3.1 / 3.0 | 100 |
| | threshold_instep | stands | — | 0 (+0.00) | 1 (+0.00) | 2.5 / 3.4 / 3.5 | 100 |
| | load_path | stands | — | 0 (+0.00) | 1 (+0.00) | 2.8 / 3.8 / 4.0 | 100 |
| | load_path_eof | stands | — | 0 (+0.00) | 1 (+0.00) | 1.7 / 3.5 / 3.5 | 100 |
| | load_path_eof_analytic | stands | — | 0 (+0.00) | 1 (+0.00) | 2.3 / 3.2 / 3.3 | 100 |
| | load_path_eof_analytic_static | stands | — | 0 (+0.00) | 1 (+0.00) | 1.7 / 3.6 / 3.5 | 100 |
| | load_path_eof_analytic_dynamic | stands | — | 0 (+0.00) | 1 (+0.00) | 1.7 / 3.6 / 3.5 | 100 |
| | load_path_instep_dynamic | stands | — | 0 (+0.00) | 1 (+0.00) | 3.5 / 4.0 / 4.0 | 100 |
| | impact_local | stands | — | 0 (+0.00) | 1 (+0.00) | 2.6 / 2.8 / 3.0 | 100 |
| | blast_gpu | stands | — | 0 (+0.00) | 1 (+0.00) | 4.0 / 4.7 / 4.2 | 100 |
| | blast_gpu_section | stands | — | 0 (+0.00) | 1 (+0.00) | 4.3 / 6.7 / 6.6 | 100 |
| | threshold_ccd | stands | — | 0 (+0.00) | 1 (+0.00) | 2.7 / 3.0 / 3.0 | 100 |
| | impact_local_ccd | stands | — | 0 (+0.00) | 1 (+0.00) | 2.9 / 3.1 / 3.1 | 100 |
| plate_idle_a05 (standing, 0 m/s) | reference | stands | — | 0 | 1 | 43.5 / 44.6 / 44.9 | |
| | threshold | stands | — | 0 (+0.00) | 1 (+0.00) | 1.5 / 3.1 / 3.1 | 100 |
| | threshold_instep | stands | — | 0 (+0.00) | 1 (+0.00) | 3.0 / 3.5 / 3.6 | 100 |
| | load_path | stands | — | 0 (+0.00) | 1 (+0.00) | 2.9 / 4.2 / 4.7 | 100 |
| | load_path_eof | stands | — | 0 (+0.00) | 1 (+0.00) | 1.7 / 3.4 / 3.4 | 100 |
| | load_path_eof_analytic | stands | — | 0 (+0.00) | 1 (+0.00) | 2.4 / 3.4 / 3.4 | 100 |
| | load_path_eof_analytic_static | stands | — | 0 (+0.00) | 1 (+0.00) | 1.7 / 3.8 / 3.7 | 100 |
| | load_path_eof_analytic_dynamic | stands | — | 0 (+0.00) | 1 (+0.00) | 1.7 / 3.8 / 3.8 | 100 |
| | load_path_instep_dynamic | stands | — | 0 (+0.00) | 1 (+0.00) | 3.9 / 4.3 / 4.7 | 100 |
| | impact_local | stands | — | 0 (+0.00) | 1 (+0.00) | 2.7 / 2.9 / 2.9 | 100 |
| | blast_gpu | stands | — | 0 (+0.00) | 1 (+0.00) | 4.3 / 7.1 / 7.1 | 100 |
| | blast_gpu_section | stands | — | 0 (+0.00) | 1 (+0.00) | 4.5 / 7.1 / 6.9 | 100 |
| | threshold_ccd | stands | — | 0 (+0.00) | 1 (+0.00) | 2.2 / 3.0 / 3.0 | 100 |
| | impact_local_ccd | stands | — | 0 (+0.00) | 1 (+0.00) | 2.4 / 3.1 / 3.2 | 100 |
| overhang_thin (standing, 0 m/s) | reference | stands | — | 0 | 1 | 2.3 / 2.3 / 2.4 | |
| | threshold | stands | — | 0 (+0.00) | 1 (+0.00) | 1.5 / 3.0 / 3.0 | 100 |
| | threshold_instep | stands | — | 0 (+0.00) | 1 (+0.00) | 2.5 / 3.4 / 3.4 | 100 |
| | load_path | stands | — | 0 (+0.00) | 1 (+0.00) | 1.9 / 4.1 / 4.1 | 100 |
| | load_path_eof | stands | — | 0 (+0.00) | 1 (+0.00) | 1.6 / 3.4 / 3.5 | 100 |
| | load_path_eof_analytic | stands | — | 0 (+0.00) | 1 (+0.00) | 2.5 / 3.3 / 3.3 | 100 |
| | load_path_eof_analytic_static | stands | — | 0 (+0.00) | 1 (+0.00) | 1.5 / 3.3 / 3.1 | 100 |
| | load_path_eof_analytic_dynamic | stands | — | 0 (+0.00) | 1 (+0.00) | 1.7 / 3.5 / 3.5 | 100 |
| | load_path_instep_dynamic | stands | — | 0 (+0.00) | 1 (+0.00) | 3.6 / 4.0 / 4.1 | 100 |
| | impact_local | stands | — | 0 (+0.00) | 1 (+0.00) | 2.6 / 2.9 / 2.9 | 100 |
| | blast_gpu | stands | — | 0 (+0.00) | 1 (+0.00) | 5.0 / 9.8 / 15.4 | 100 |
| | blast_gpu_section | stands | — | 0 (+0.00) | 1 (+0.00) | 4.3 / 7.5 / 7.2 | 100 |
| | threshold_ccd | stands | — | 0 (+0.00) | 1 (+0.00) | 2.4 / 2.9 / 3.0 | 100 |
| | impact_local_ccd | stands | — | 0 (+0.00) | 1 (+0.00) | 2.8 / 3.1 / 3.2 | 100 |
| overhang_thick (standing, 0 m/s) | reference | stands | — | 0 | 1 | 2.7 / 2.9 / 4.7 | |
| | threshold | stands | — | 0 (+0.00) | 1 (+0.00) | 1.5 / 3.1 / 3.1 | 100 |
| | threshold_instep | stands | — | 0 (+0.00) | 1 (+0.00) | 2.9 / 3.4 / 3.6 | 100 |
| | load_path | stands | — | 0 (+0.00) | 1 (+0.00) | 1.9 / 4.1 / 3.5 | 100 |
| | load_path_eof | stands | — | 0 (+0.00) | 1 (+0.00) | 1.5 / 3.1 / 3.1 | 100 |
| | load_path_eof_analytic | stands | — | 0 (+0.00) | 1 (+0.00) | 2.3 / 3.2 / 3.5 | 100 |
| | load_path_eof_analytic_static | stands | — | 0 (+0.00) | 1 (+0.00) | 1.5 / 3.2 / 3.3 | 100 |
| | load_path_eof_analytic_dynamic | stands | — | 0 (+0.00) | 1 (+0.00) | 1.7 / 3.5 / 3.5 | 100 |
| | load_path_instep_dynamic | stands | — | 0 (+0.00) | 1 (+0.00) | 3.0 / 3.8 / 3.9 | 100 |
| | impact_local | stands | — | 0 (+0.00) | 1 (+0.00) | 2.6 / 2.8 / 2.8 | 100 |
| | blast_gpu | stands | — | 0 (+0.00) | 1 (+0.00) | 5.8 / 8.3 / 8.5 | 100 |
| | blast_gpu_section | stands | — | 0 (+0.00) | 1 (+0.00) | 4.2 / 7.7 / 7.3 | 100 |
| | threshold_ccd | stands | — | 0 (+0.00) | 1 (+0.00) | 2.7 / 3.0 / 3.0 | 100 |
| | impact_local_ccd | stands | — | 0 (+0.00) | 1 (+0.00) | 2.8 / 3.0 / 3.1 | 100 |
| arch (standing, 0 m/s, 1 ms frames) | reference | stands | — | 0 | 1 | 0.0 / 0.0 / 0.1 | |
| | threshold | stands | — | 0 (+0.00) | 1 (+0.00) | 1.5 / 1.7 / 2.9 | 100 |
| | threshold_instep | stands | — | 0 (+0.00) | 1 (+0.00) | 2.7 / 3.3 / 3.8 | 100 |
| | load_path | stands | — | 0 (+0.00) | 1 (+0.00) | 1.9 / 2.0 / 2.5 | 100 |
| | load_path_eof | stands | — | 0 (+0.00) | 1 (+0.00) | 1.6 / 2.3 / 3.4 | 100 |
| | load_path_eof_analytic | stands | — | 0 (+0.00) | 1 (+0.00) | 1.7 / 2.3 / 3.4 | 100 |
| | load_path_eof_analytic_static | stands | — | 0 (+0.00) | 1 (+0.00) | 1.7 / 2.4 / 3.2 | 100 |
| | load_path_eof_analytic_dynamic | stands | — | 0 (+0.00) | 1 (+0.00) | 2.2 / 2.4 / 3.5 | 100 |
| | load_path_instep_dynamic | stands | — | 0 (+0.00) | 1 (+0.00) | 2.7 / 3.5 / 4.0 | 100 |
| | impact_local | stands | — | 0 (+0.00) | 1 (+0.00) | 2.5 / 2.8 / 3.4 | 100 |
| | blast_gpu | stands | — | 0 (+0.00) | 1 (+0.00) | 4.9 / 5.8 / 7.5 | 100 |
| | blast_gpu_section | stands | — | 0 (+0.00) | 1 (+0.00) | 4.0 / 4.2 / 6.1 | 100 |
| | threshold_ccd | stands | — | 0 (+0.00) | 1 (+0.00) | 2.2 / 2.8 / 3.1 | 100 |
| | impact_local_ccd | stands | — | 0 (+0.00) | 1 (+0.00) | 2.2 / 2.8 / 3.1 | 100 |
| floor_drop_1m (standing, 0 m/s, 1 ms frames) | reference | breaks | — | 100 | 35 | 20.7 / 50.6 / 61.6 | |
| | threshold | **stands** | — | 0 (-6.66) | 2 (-3.58) | 5.4 / 5.8 / 9.2 | 0 |
| | threshold_instep | **stands** | — | 0 (-6.66) | 2 (-3.58) | 5.8 / 6.1 / 11.4 | 0 |
| | load_path | breaks | — | 359 (+1.83) | 199 (+2.47) | 2.8 / 3.3 / 9.9 | 69 |
| | load_path_eof | breaks | — | 359 (+1.83) | 199 (+2.47) | 2.5 / 3.2 / 10.8 | 69 |
| | load_path_eof_analytic | breaks | — | 359 (+1.83) | 199 (+2.47) | 2.6 / 3.0 / 7.9 | 69 |
| | load_path_eof_analytic_static | breaks | — | 359 (+1.83) | 199 (+2.47) | 2.6 / 3.0 / 8.0 | 69 |
| | load_path_eof_analytic_dynamic | breaks | — | 359 (+1.83) | 199 (+2.47) | 2.6 / 3.0 / 9.0 | 69 |
| | load_path_instep_dynamic | breaks | — | 359 (+1.83) | 199 (+2.47) | 2.8 / 3.3 / 11.2 | 69 |
| | impact_local | **stands** | — | 0 (-6.66) | 2 (-3.58) | 5.4 / 5.8 / 9.6 | 0 |
| | blast_gpu | breaks | — | 16 (-2.57) | 6 (-2.36) | 5.1 / 10.7 / 12.8 | 57 |
| | blast_gpu_section | breaks | — | 348 (+1.79) | 188 (+2.39) | 5.0 / 8.6 / 11.1 | 70 |
| | threshold_ccd | **stands** | — | 0 (-6.66) | 2 (-3.58) | 5.5 / 5.8 / 9.1 | 0 |
| | impact_local_ccd | **stands** | — | 0 (-6.66) | 2 (-3.58) | 5.6 / 6.0 / 9.2 | 0 |
| wall_ram (impact, 40 m/s) | reference | through | 35.0 | 31 | 6 | 543.4 / 607.0 / 550.9 | |
| | threshold | through | 40.0 (+5.0) | 0 (-5.00) | 1 (-1.81) | 2.9 / 51.7 / 3.5 | 72 |
| | threshold_instep | through | 34.7 (-0.3) | 414 (+3.70) | 157 (+4.50) | 3.9 / 85.8 / 4.9 | 75 |
| | load_path | through | 37.4 (+2.4) | 483 (+3.92) | 195 (+4.81) | 4.0 / 99.9 / 5.2 | 73 |
| | load_path_eof | through | 40.0 (+5.0) | 0 (-5.00) | 1 (-1.81) | 3.8 / 53.9 / 4.1 | 72 |
| | load_path_eof_analytic | through | 40.0 (+5.0) | 0 (-5.00) | 1 (-1.81) | 2.0 / 50.9 / 3.1 | 72 |
| | load_path_eof_analytic_static | through | 40.0 (+5.0) | 0 (-5.00) | 1 (-1.81) | 2.0 / 51.0 / 2.7 | 72 |
| | load_path_eof_analytic_dynamic | through | 40.0 (+5.0) | 0 (-5.00) | 1 (-1.81) | 2.7 / 50.6 / 4.4 | 72 |
| | load_path_instep_dynamic | through | 34.1 (-0.9) | 506 (+3.99) | 218 (+4.97) | 3.7 / 96.5 / 4.3 | 74 |
| | impact_local | through | 40.0 (+5.0) | 0 (-5.00) | 1 (-1.81) | 3.5 / 53.0 / 3.7 | 72 |
| | blast_gpu | through | 40.0 (+5.0) | 0 (-5.00) | 1 (-1.81) | 4.9 / 59.5 / 5.2 | 72 |
| | blast_gpu_section | through | 40.0 (+5.0) | 0 (-5.00) | 1 (-1.81) | 4.9 / 61.6 / 5.6 | 72 |
| | threshold_ccd | through | 9.5 (-25.5) | 5 (-2.42) | 2 (-1.22) | 3.2 / 88.1 / 4.1 | 64 |
| | impact_local_ccd | through | 9.5 (-25.5) | 5 (-2.42) | 2 (-1.22) | 2.3 / 86.4 / 3.2 | 64 |
| wall_ram_late (impact, 40 m/s) | reference | through | 35.1 | 24 | 6 | 662.9 / 790.6 / 675.9 | |
| | threshold | through | 37.1 (+2.0) | 414 (+4.05) | 157 (+4.50) | 3.5 / 51.9 / 4.5 | 74 |
| | threshold_instep | through | 36.6 (+1.5) | 414 (+4.05) | 157 (+4.50) | 4.3 / 88.1 / 5.1 | 74 |
| | load_path | through | 35.5 (+0.4) | 483 (+4.28) | 195 (+4.81) | 4.2 / 91.1 / 5.7 | 75 |
| | load_path_eof | through | 37.1 (+2.0) | 414 (+4.05) | 157 (+4.50) | 3.7 / 53.8 / 4.4 | 74 |
| | load_path_eof_analytic | through | 11.6 (-23.5) | 37 (+0.60) | 2 (-1.22) | 2.1 / 52.3 / 2.3 | 80 |
| | load_path_eof_analytic_static | through | 11.9 (-23.2) | 136 (+2.45) | 7 (+0.19) | 2.3 / 58.6 / 2.5 | 65 |
| | load_path_eof_analytic_dynamic | through | 11.9 (-23.2) | 141 (+2.51) | 7 (+0.19) | 2.3 / 59.9 / 2.8 | 65 |
| | load_path_instep_dynamic | through | 35.5 (+0.4) | 507 (+4.34) | 219 (+4.97) | 3.8 / 88.0 / 4.3 | 75 |
| | impact_local | through | 11.7 (-23.4) | 53 (+1.11) | 8 (+0.36) | 3.7 / 52.9 / 4.7 | 76 |
| | blast_gpu | through | 37.1 (+2.0) | 414 (+4.05) | 157 (+4.50) | 6.3 / 60.3 / 7.0 | 74 |
| | blast_gpu_section | through | 37.1 (+2.0) | 424 (+4.09) | 162 (+4.54) | 6.4 / 61.9 / 7.6 | 74 |
| | threshold_ccd | through | 35.8 (+0.7) | 414 (+4.05) | 157 (+4.50) | 3.6 / 87.2 / 4.3 | 75 |
| | impact_local_ccd | through | 11.3 (-23.8) | 46 (+0.91) | 6 (+0.00) | 2.5 / 85.6 / 3.3 | 78 |
| wall_row2_late (impact, 40 m/s) | reference | through | 24.0 | 396 | 127 | 1117.6 / 2415.5 / 1337.0 | |
| | threshold | through | 37.1 (+13.1) | 828 (+1.06) | 314 (+1.30) | 3.7 / 52.8 / 4.7 | 83 |
| | threshold_instep | through | 29.9 (+5.9) | 794 (+1.00) | 298 (+1.22) | 4.5 / 89.2 / 5.6 | 88 |
| | load_path | through | 30.4 (+6.3) | 966 (+1.28) | 390 (+1.61) | 4.5 / 87.0 / 12.4 | 85 |
| | load_path_eof | through | 37.1 (+13.1) | 828 (+1.06) | 314 (+1.30) | 3.9 / 53.6 / 4.4 | 83 |
| | load_path_eof_analytic | through | 9.5 (-14.6) | 65 (-2.59) | 17 (-2.83) | 10.2 / 52.5 / 10.7 | 69 |
| | load_path_eof_analytic_static | through | 9.4 (-14.7) | 163 (-1.28) | 18 (-2.75) | 10.2 / 59.4 / 10.5 | 80 |
| | load_path_eof_analytic_dynamic | through | 9.4 (-14.7) | 170 (-1.22) | 18 (-2.75) | 10.2 / 60.1 / 10.5 | 81 |
| | load_path_instep_dynamic | through | 30.5 (+6.5) | 1012 (+1.35) | 436 (+1.77) | 3.8 / 88.7 / 7.0 | 85 |
| | impact_local | through | 9.6 (-14.4) | 157 (-1.33) | 49 (-1.36) | 9.1 / 53.2 / 10.7 | 80 |
| | blast_gpu | through | 37.1 (+13.1) | 828 (+1.06) | 314 (+1.30) | 6.5 / 62.4 / 7.2 | 83 |
| | blast_gpu_section | through | 37.1 (+13.1) | 838 (+1.08) | 319 (+1.32) | 6.2 / 60.3 / 7.8 | 83 |
| | threshold_ccd | through | 32.3 (+8.2) | 828 (+1.06) | 314 (+1.30) | 3.9 / 88.2 / 4.7 | 86 |
| | impact_local_ccd | through | 8.6 (-15.4) | 149 (-1.40) | 47 (-1.42) | 9.6 / 86.3 / 10.2 | 79 |
| house_ram (impact, 12 m/s) | reference | stops | 3.0 | 187 | 31 | 10328.7 / 10837.7 / 10601.0 | |
| | threshold | stops | 2.6 (-0.5) | 17 (-3.38) | 1 (-4.00) | 3.2 / 80.5 / 3.7 | 74 |
| | threshold_instep | stops | 2.2 (-0.9) | 17 (-3.38) | 1 (-4.00) | 4.2 / 118.9 / 4.7 | 73 |
| | load_path | stops | 6.4 (+3.4) | 628 (+1.74) | 146 (+2.20) | 4.9 / 121.5 / 13.9 | 78 |
| | load_path_eof | stops | 2.7 (-0.3) | 98 (-0.93) | 21 (-0.54) | 3.6 / 82.9 / 3.7 | 92 |
| | load_path_eof_analytic | stops | 2.6 (-0.5) | 87 (-1.10) | 10 (-1.54) | 2.8 / 79.9 / 2.9 | 90 |
| | load_path_eof_analytic_static | stops | 2.6 (-0.5) | 87 (-1.10) | 10 (-1.54) | 2.8 / 79.9 / 3.1 | 90 |
| | load_path_eof_analytic_dynamic | stops | 2.6 (-0.5) | 87 (-1.10) | 10 (-1.54) | 2.8 / 80.1 / 3.2 | 90 |
| | load_path_instep_dynamic | stops | 7.3 (+4.3) | 387 (+1.05) | 84 (+1.41) | 3.7 / 131.6 / 3.9 | 82 |
| | impact_local | stops | 2.6 (-0.5) | 5 (-4.97) | 1 (-4.00) | 2.7 / 80.0 / 5.3 | 74 |
| | blast_gpu | stops | 2.6 (-0.4) | 145 (-0.36) | 20 (-0.61) | 6.3 / 85.7 / 7.8 | 96 |
| | blast_gpu_section | stops | 2.4 (-0.6) | 587 (+1.65) | 122 (+1.94) | 7.5 / 86.7 / 9.9 | 85 |
| | threshold_ccd | stops | 2.2 (-0.9) | 17 (-3.38) | 1 (-4.00) | 3.0 / 116.0 / 4.4 | 73 |
| | impact_local_ccd | stops | 2.2 (-0.9) | 10 (-4.10) | 1 (-4.00) | 2.0 / 116.3 / 4.4 | 73 |
| b5_v20 (impact, 20 m/s) | reference | through | 17.1 | 514 | 107 | 2710.1 / 3465.3 / 2775.3 | |
| | threshold | through | 19.5 (+2.3) | 510 (-0.01) | 171 (+0.67) | 3.8 / 62.9 / 4.8 | 97 |
| | threshold_instep | through | 19.0 (+1.9) | 708 (+0.46) | 245 (+1.19) | 4.1 / 102.4 / 5.1 | 94 |
| | load_path | through | 19.0 (+1.9) | 1904 (+1.89) | 745 (+2.79) | 5.0 / 106.8 / 13.1 | 82 |
| | load_path_eof | through | 19.5 (+2.3) | 510 (-0.01) | 171 (+0.67) | 3.9 / 61.9 / 4.9 | 97 |
| | load_path_eof_analytic | **stops** | 3.1 (-14.0) | 1780 (+1.79) | 623 (+2.53) | 4.0 / 62.9 / 5.7 | 18 |
| | load_path_eof_analytic_static | **stops** | 3.1 (-14.0) | 1780 (+1.79) | 623 (+2.53) | 4.0 / 60.0 / 4.5 | 18 |
| | load_path_eof_analytic_dynamic | **stops** | 3.1 (-14.0) | 1780 (+1.79) | 623 (+2.53) | 4.0 / 61.9 / 4.5 | 18 |
| | load_path_instep_dynamic | through | 19.0 (+1.9) | 1846 (+1.84) | 687 (+2.67) | 4.4 / 128.0 / 4.7 | 82 |
| | impact_local | **stops** | 2.8 (-14.3) | 94 (-2.44) | 31 (-1.75) | 4.7 / 61.5 / 5.3 | 12 |
| | blast_gpu | through | 19.5 (+2.3) | 510 (-0.01) | 171 (+0.67) | 7.1 / 70.9 / 7.7 | 97 |
| | blast_gpu_section | through | 19.5 (+2.3) | 510 (-0.01) | 171 (+0.67) | 6.3 / 69.7 / 6.9 | 97 |
| | threshold_ccd | **stops** | 2.3 (-14.8) | 10 (-5.55) | 3 (-4.75) | 3.6 / 100.5 / 4.4 | 6 |
| | impact_local_ccd | **stops** | 2.3 (-14.8) | 10 (-5.55) | 3 (-4.75) | 2.4 / 101.2 / 2.6 | 6 |
| b5_v10 (impact, 10 m/s) | reference | through | 8.4 | 318 | 45 | 2613.5 / 3063.2 / 2663.2 | |
| | threshold | through | 9.4 (+1.0) | 254 (-0.32) | 79 (+0.80) | 3.6 / 62.8 / 4.1 | 95 |
| | threshold_instep | through | 9.7 (+1.3) | 292 (-0.12) | 97 (+1.09) | 4.7 / 103.2 / 5.3 | 96 |
| | load_path | through | 9.7 (+1.3) | 1752 (+2.46) | 595 (+3.70) | 5.8 / 105.8 / 16.9 | 76 |
| | load_path_eof | through | 9.4 (+1.0) | 254 (-0.32) | 79 (+0.80) | 3.8 / 61.9 / 4.3 | 95 |
| | load_path_eof_analytic | **stops** | 2.1 (-6.3) | 1743 (+2.45) | 585 (+3.67) | 4.7 / 62.1 / 6.0 | 14 |
| | load_path_eof_analytic_static | **stops** | 2.1 (-6.3) | 1743 (+2.45) | 585 (+3.67) | 4.9 / 61.3 / 5.6 | 14 |
| | load_path_eof_analytic_dynamic | **stops** | 2.1 (-6.3) | 1743 (+2.45) | 585 (+3.67) | 4.9 / 61.3 / 5.5 | 14 |
| | load_path_instep_dynamic | through | 9.7 (+1.3) | 1508 (+2.24) | 422 (+3.20) | 5.7 / 123.5 / 6.3 | 78 |
| | impact_local | **stops** | 2.1 (-6.3) | 68 (-2.21) | 21 (-1.06) | 4.6 / 63.6 / 5.6 | 16 |
| | blast_gpu | through | 9.4 (+1.0) | 254 (-0.32) | 79 (+0.80) | 7.2 / 69.7 / 8.0 | 95 |
| | blast_gpu_section | through | 9.4 (+1.0) | 254 (-0.32) | 79 (+0.80) | 6.8 / 69.7 / 7.8 | 95 |
| | threshold_ccd | **stops** | 2.5 (-6.0) | 10 (-4.86) | 3 (-3.52) | 3.4 / 98.5 / 4.0 | 10 |
| | impact_local_ccd | **stops** | 2.5 (-6.0) | 10 (-4.86) | 3 (-3.52) | 2.5 / 99.6 / 2.6 | 10 |
| b5_v15 (impact, 15 m/s) | reference | through | 12.6 | 367 | 77 | 3107.1 / 3613.1 / 3147.8 | |
| | threshold | through | 14.1 (+1.6) | 380 (+0.05) | 125 (+0.69) | 3.8 / 63.6 / 4.3 | 97 |
| | threshold_instep | through | 14.5 (+1.9) | 492 (+0.42) | 169 (+1.12) | 4.5 / 105.1 / 5.7 | 93 |
| | load_path | through | 14.5 (+1.9) | 1866 (+2.34) | 707 (+3.18) | 5.4 / 106.0 / 15.7 | 77 |
| | load_path_eof | through | 14.1 (+1.6) | 380 (+0.05) | 125 (+0.69) | 3.9 / 62.1 / 5.0 | 97 |
| | load_path_eof_analytic | **stops** | 0.9 (-11.7) | 46 (-2.97) | 10 (-2.83) | 3.8 / 62.5 / 5.5 | 6 |
| | load_path_eof_analytic_static | **stops** | 0.9 (-11.7) | 46 (-2.97) | 10 (-2.83) | 3.3 / 61.2 / 4.3 | 6 |
| | load_path_eof_analytic_dynamic | **stops** | 0.9 (-11.7) | 46 (-2.97) | 10 (-2.83) | 3.8 / 61.5 / 5.6 | 6 |
| | load_path_instep_dynamic | through | 14.5 (+1.9) | 1740 (+2.24) | 585 (+2.91) | 4.8 / 126.0 / 5.2 | 78 |
| | impact_local | **stops** | 0.9 (-11.7) | 39 (-3.20) | 11 (-2.70) | 3.1 / 62.6 / 3.2 | 6 |
| | blast_gpu | through | 14.1 (+1.6) | 380 (+0.05) | 125 (+0.69) | 7.0 / 70.6 / 7.3 | 97 |
| | blast_gpu_section | through | 14.1 (+1.6) | 380 (+0.05) | 125 (+0.69) | 6.8 / 69.4 / 7.6 | 97 |
| | threshold_ccd | **stops** | 2.5 (-10.1) | 9 (-5.20) | 3 (-4.29) | 3.3 / 100.1 / 4.2 | 8 |
| | impact_local_ccd | **stops** | 2.5 (-10.1) | 9 (-5.20) | 3 (-4.29) | 2.6 / 99.3 / 2.8 | 8 |
| b5_v30 (impact, 30 m/s) | reference | through | 26.3 | 599 | 107 | 2863.7 / 3464.1 / 2941.8 | |
| | threshold | through | 30.1 (+3.8) | 732 (+0.29) | 259 (+1.27) | 4.4 / 62.9 / 5.1 | 94 |
| | threshold_instep | through | 28.2 (+1.9) | 1160 (+0.95) | 417 (+1.95) | 4.5 / 105.2 / 5.2 | 90 |
| | load_path | through | 28.2 (+1.9) | 1929 (+1.69) | 770 (+2.84) | 5.4 / 106.2 / 15.8 | 84 |
| | load_path_eof | through | 30.1 (+3.8) | 732 (+0.29) | 259 (+1.27) | 4.2 / 62.5 / 5.1 | 94 |
| | load_path_eof_analytic | through | 30.1 (+3.8) | 0 (-9.23) | 1 (-5.75) | 2.8 / 62.4 / 3.8 | 72 |
| | load_path_eof_analytic_static | through | 30.1 (+3.8) | 0 (-9.23) | 1 (-5.75) | 2.0 / 61.8 / 3.2 | 72 |
| | load_path_eof_analytic_dynamic | through | 30.1 (+3.8) | 0 (-9.23) | 1 (-5.75) | 2.0 / 62.0 / 3.2 | 72 |
| | load_path_instep_dynamic | through | 28.2 (+1.9) | 1934 (+1.69) | 775 (+2.85) | 4.2 / 120.5 / 4.4 | 84 |
| | impact_local | through | 30.1 (+3.8) | 0 (-9.23) | 1 (-5.75) | 2.9 / 62.8 / 3.4 | 72 |
| | blast_gpu | through | 30.1 (+3.8) | 732 (+0.29) | 259 (+1.27) | 7.4 / 70.7 / 8.4 | 94 |
| | blast_gpu_section | through | 30.1 (+3.8) | 732 (+0.29) | 259 (+1.27) | 7.3 / 69.7 / 8.2 | 94 |
| | threshold_ccd | **stops** | 2.5 (-23.8) | 9 (-5.91) | 3 (-4.75) | 3.3 / 101.9 / 4.2 | 5 |
| | impact_local_ccd | **stops** | 2.5 (-23.8) | 9 (-5.91) | 3 (-4.75) | 2.7 / 96.6 / 3.4 | 5 |
| b5_v40 (impact, 40 m/s) | reference | through | 35.6 | 437 | 78 | 3434.8 / 3611.6 / 3611.6 | |
| | threshold | through | 40.1 (+4.5) | 886 (+1.02) | 313 (+1.99) | 3.8 / 62.4 / 4.5 | 89 |
| | threshold_instep | through | 37.4 (+1.8) | 1604 (+1.87) | 615 (+2.96) | 4.7 / 99.5 / 5.9 | 83 |
| | load_path | through | 37.3 (+1.8) | 1938 (+2.15) | 779 (+3.30) | 5.1 / 106.1 / 14.8 | 81 |
| | load_path_eof | through | 40.1 (+4.5) | 886 (+1.02) | 313 (+1.99) | 4.0 / 62.6 / 4.8 | 89 |
| | load_path_eof_analytic | through | 40.1 (+4.5) | 0 (-8.77) | 1 (-5.30) | 2.0 / 62.2 / 3.1 | 72 |
| | load_path_eof_analytic_static | through | 40.1 (+4.5) | 0 (-8.77) | 1 (-5.30) | 2.0 / 61.2 / 3.2 | 72 |
| | load_path_eof_analytic_dynamic | through | 40.1 (+4.5) | 0 (-8.77) | 1 (-5.30) | 2.9 / 61.8 / 3.8 | 72 |
| | load_path_instep_dynamic | through | 37.4 (+1.9) | 1947 (+2.15) | 788 (+3.32) | 4.0 / 125.4 / 4.2 | 81 |
| | impact_local | through | 40.1 (+4.5) | 0 (-8.77) | 1 (-5.30) | 2.8 / 61.1 / 3.8 | 72 |
| | blast_gpu | through | 40.1 (+4.5) | 886 (+1.02) | 313 (+1.99) | 7.1 / 70.5 / 8.4 | 89 |
| | blast_gpu_section | through | 40.1 (+4.5) | 886 (+1.02) | 313 (+1.99) | 6.9 / 69.4 / 8.1 | 89 |
| | threshold_ccd | **stops** | 2.5 (-33.1) | 9 (-5.45) | 3 (-4.30) | 3.5 / 97.6 / 4.2 | 4 |
| | impact_local_ccd | **stops** | 2.5 (-33.1) | 9 (-5.45) | 3 (-4.30) | 2.7 / 96.6 / 3.8 | 4 |

## What changed since the first scorecard

- Scenes: 5 → 22. Added the standing set (plates at 0.1 m and 0.05 m chunks with and without
  the weight, both overhangs, the arch, the floor drop; 1 s each) and nine of the accuracy
  set's impact scenes (b5 at 10, 15, 20, 30, 40 m/s, wall_ram, wall_ram_late,
  wall_row2_late, house_ram).
- Row: `blast_gpu_section` (vibe-land's GPU stress solver with its section bending).
- Every first-edition row reproduces its first-edition digests on the shots set, so the five
  first scenes' rows are unchanged; the new scenes moved the means:
  - standing: the load-path rows stay at 93 (10 of 10 classes); threshold, impact_local and
    the TOI CCD rows go from 58 to 63; blast_gpu from 58 to 69 (it breaks the dropped floor).
  - impact: threshold_ccd, best in the first edition (86 on the shots), falls to 49: its TOI
    CCD sphere stops the b5 rams at about 2 m/s with 9 or 10 bonds, where the reference's
    ram pushes the wall over and keeps 85 to 89 % of its speed. load_path_eof (83),
    blast_gpu (83) and blast_gpu_section (82) now lead, mostly by keeping the ram's speed
    on the b5 and free-wall scenes ("Reading it").
- The scorer's summary gained the frame-time columns; the formula did not change.
- `stress_bench`: `--section-bending`, `--set standing`, `--only A,B`, a refusal of scenes
  with loads or scheduled events, the launched shot on each line.

## Reading it

- **Standing loads.**
  - The load path (every `load_path*` row) gets all 10 standing classes: it breaks both
    plates under the weight at both chunk sizes and leaves both idle plates, both overhangs,
    the arch and the house standing; it breaks the dropped floor. It breaks about twice the
    reference's bonds on the plates (6 against 3, 22 against 12) and 359 against 100 on the
    floor drop.
  - The threshold rule, `impact_local` and the TOI CCD rows break nothing on any standing
    scene (6 of 10: the six that stand).
  - `blast_gpu` stands on both weighted plates at both chunk sizes, as the finding's capped
    bending gain predicts (it is 20x low at 0.1 m and 40x at 0.05 m, so finer chunks cannot
    flip its verdict here: it already stands at 0.1 m). It breaks the dropped floor (16 bonds
    against 100).
  - `blast_gpu_section` breaks both weighted plates (12 bonds at both sizes; the reference's
    12 at 0.05 m, 4x its 3 at 0.1 m), the floor drop (348), and stands on the idle plates, the
    overhangs and the arch, but **breaks 13 bonds of the idle house** (the reference: 0), so
    its standing score is 81 with 9 of 10 classes. Which house bonds break was not looked at.
  - No verdict changed with chunk size for any model: each row gives the same class on the
    0.1 m and the 0.05 m plate, with and without the weight.
- **Impacts.** The three ball shots are as in the first edition. On the nine accuracy-set
  rams:
  - the reference's ram keeps most of its speed everywhere but house_ram (b5: 84 to 89 %;
    free walls 60 to 88 %), so a model that barely touches the wall scores high on exit
    speed. `threshold`, `load_path_eof` and both `blast_gpu` rows keep 94 to 100 % of the
    ram's speed on b5 (the reference 84 to 89 %) and break 254 to 886 bonds (the reference
    318 to 599): close on these two numbers, with a sphere for the box.
  - on `wall_ram` (the ram starts touching), the end-of-frame rows without TOI CCD let it
    through untouched: 0 bonds at 40 m/s (threshold, load_path_eof, the analytic rows,
    impact_local, both blast_gpu rows); the analytic rows and impact_local do the same on b5
    at 30 and 40 m/s. That is the set-up difference above, not a verdict on those models.
  - the in-step rows (`threshold_instep`, `load_path`, `load_path_instep_dynamic`) strike
    every ram; `load_path` and `load_path_instep_dynamic` break 3 to 4 times the
    reference's bonds on b5 (1508 to 1947 against 318 to 599).
  - the TOI CCD rows stop the b5 rams (2 m/s, 9 or 10 bonds), and the analytic rows stop
    them at 10 to 20 m/s; the reference pushes the wall over.
  - house_ram (the one ram the reference stops): every row stops it; `blast_gpu` is
    nearest (145 bonds, 2.6 m/s, against 187 and 3.0).
- **One model for both load types.** What this data supports:
  - The load path is the only standing model that gets every standing class here, at both
    chunk sizes, with no false break; its impact score depends on the strike model it is
    paired with (54 to 83).
  - Among the rows run, `load_path_eof` is the only one with every class right on all 22
    scenes (93 standing, 83 impact), and `load_path_instep_dynamic` has 21 of 22
    (93 / 79; it stops the ball in the two-wall row). Their strikes come from the threshold
    rule's Hertz prediction (`load_path_eof`) or the in-step contact fracture.
  - `blast_gpu` with section bending fixes the plates but breaks the idle house; as
    configured (capped gain) it misses every bending failure.
  What it does not yet support:
  - Lost supports and removed members (b4, b8, the arch without its keystone, supports one
    by one, house settlement) are not scored: the fracture world cannot apply them (below).
    The standing score is therefore about intact structures under their loads, plus a drop.
  - The impact score on the accuracy rams is confounded by the sphere stand-in and the
    start within a frame, and its class point is uninformative there (the reference is
    "through" on 8 of 9, by push-over as much as by perforation).
  - Bond counts differ from the reference by up to 4x even where the class matches; the
    fragments are not scored.
  - Frame time: only `load_path` (in-step) crosses 16.7 ms, on one b5 scene; at 120 Hz the
    load path's in-step and end-of-frame rows and `blast_gpu` cross 8.33 ms on several
    scenes. Nothing here was run at the 10,000-body scale.
  - No row has crushing, static fatigue (the thin overhang's snap at 8.8 s) or authored
    (Shardwright) sections.

## What the harness cannot set or did not measure

- **Scheduled events (support and chunk removal) and scene loads.** `ThresholdWorld` applies
  neither `scene.events` nor `scene.loads`; `stress_bench` now refuses such a scene for
  fracture-gpu with that error rather than running a different scene. That excludes:
  - `b4_sudden` (one event; also `sim.fracture = false`, a dynamic-amplification check with
    nothing to break: the reference breaks 0 bonds by construction),
  - `b8_sudden` (the floor load, 1.5 kN/m on every beam chunk, and the column removal),
  - `s_arch_keystone_removed`, `s_supports_one_by_one` (line loads and two removals),
    `s_house_settlement` (support removal), and
  - `house_car` (the roof's 30 kPa dead load; its reference record is committed but not
    scored).
  What it would take, from the bench, with existing host APIs: `GpuFracture::break_bonds_sparse`
  can break a removed chunk's bonds at the scheduled frame, but the chunk then stays in the
  world as a free rigid body in contact with its neighbours (a cut column keeps carrying
  load by contact), where the reference removes it and ramps its bond forces to zero over the
  event's duration. Expressing "remove" needs a host API that takes a chunk out of the rigid
  engine (or disables its collider) and a ramped release; applying `scene.loads` needs a
  per-chunk external force in the fracture world's step (`BlastFrame::set_chunk_loads` feeds
  only vibe-land's solver, not the rigid bodies). Neither exists in `ThresholdWorld`; neither
  was added (a solver feature, out of scope).
- **Hole against push-over** (b5's own `failure_mode` metric) is not scored: the fracture
  world's run produces no `Observation`, so the scene's metrics are not evaluated on the GPU
  side. The class used (through/stops) does not separate them.
- **The impactor's shape**: box rams run as spheres in the fracture world (see "Scenes").
  Sphere versions of the accuracy scenes for both sides were not made.
- **Durations**: 0.25 s for the shots and accuracy sets, 1 s for the standing set. The thin
  overhang's static-fatigue snap (8.8 s) and anything slower are outside them.
- `blast_gpu_section`'s 13 broken bonds in the idle house, and why `blast_gpu` breaks 16 on
  the floor drop and 145 on house_ram, were not investigated. The house imports without the
  profile's Blast authoring here (derived graph), as in the finding.
- The first edition's caveats still hold: `STRESS_FRACTURE_STRIKE=analytic` with
  `--config load_path` alone is the same as `load_path`; crushing (`--crush on`) fails on
  these scenes' concrete (no crush parameters); the World API's options (`StrengthModel`,
  `DestructibleDef::support_loss`, `StrikeRule`) are not reachable from this bench.
- stress-rubble's `tests/contact_fracture.rs` builds `FractureOptions` without its `strike`
  and `impact_response` fields (lines 141 and 354), so it does not compile on this branch.
  Pre-existing; not touched.
