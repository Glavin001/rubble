# Destruction scorecard

Each real-time destruction model of the GPU fracture world (`stress_rubble::threshold::ThresholdWorld`,
`stress_bench --solver fracture-gpu`) scored against the CPU reference solver (`stress-ref`,
f64, `stress_bench --solver oracle` in its `realtime` configuration), scene by scene. This
page measures; nothing in it was tuned or fitted. Third edition: 26 scored scenes (10
standing, 16 impact) and the same 13 rows. The second edition's nine box-ram scenes are kept
in the appendix, marked confounded, and no longer scored ("What changed", below).

- Date: 2026-11-28.
- Real-time rows: M3 Max, wgpu on Metal, release build of `stress_bench` on branch
  `claude/doc-impacts` (commit `e455ee712` and its parent `01cf3132e` for everything the
  bench runs), one call at a time under the GPU lock.
- Reference: `stress_bench_oracle` on Modal CPU containers, 2 cores each, key
  `bench-f26a753743feb4e1` for the shots and impacts sets (13 impact scenes: 16 to 356 s of
  Modal time each). The standing set's records are the second edition's (key
  `bench-e0ec788f3b0308d1`): its lines carry no striker, so nothing in them changed. The five
  shots records give the same digests under both keys.
- Every row is deterministic: each row's 3 repeats gave one digest on every scene.
- **Frame times in this edition are not clean.** While the rows ran (18:28 to 18:45) other
  sessions held the GPU lock between this edition's calls, and the machine ran Blender, a
  Chrome GPU helper at about 100 % of a core, Rust test binaries and compiles (load average
  10). The lock keeps other locked jobs off the GPU during a call, not unlocked ones. The
  frame columns are printed as measured and are not used for any conclusion; the second
  edition's frame numbers stand for the shots and standing sets (same digests), and the
  impacts set has no clean frame times yet.
- Committed beside this page: `destruction-scorecard/reference/` (the reference records),
  `destruction-scorecard/third-edition/` (each row's JSON lines, `score.json`, `score.md`, and
  `inertness.tsv`), and the second edition's `runs/` and `score.json`, unchanged.

## Summary

Standing-load score: mean over 10 standing scenes (unchanged from the second edition: every
row's 39 shots and standing lines have the second edition's digests). Impact score: mean
over 16 impact scenes: the 3 ball shots of the shots set and the 13 of the new impacts set.
An impact's class now has two parts, passage (through / stops) and damage (held / holed /
toppled), and both must match ("How it is scored").

| Model | Standing | Impact (classes) | 3 ball shots | 8 like-for-like rams | 5 city-scale hits |
|---|---|---|---|---|---|
| threshold | 63 | 43 (4/16) | 33 (1/3) | 59 (3/8) | 22 (0/5) |
| threshold_instep | 63 | 51 (5/16) | 53 (1/3) | 60 (3/8) | 37 (1/5) |
| load_path | 93 | **73 (12/16)** | 30 (0/3) | 87 (8/8) | 74 (4/5) |
| load_path_eof | 93 | 52 (6/16) | 33 (1/3) | 68 (4/8) | 38 (1/5) |
| load_path_eof_analytic | 93 | 26 (1/16) | 58 (1/3) | 18 (0/8) | 21 (0/5) |
| load_path_eof_analytic_static | 93 | 41 (2/16) | 63 (1/3) | 31 (0/8) | 44 (1/5) |
| load_path_eof_analytic_dynamic | 93 | 51 (5/16) | 63 (1/3) | 50 (3/8) | 47 (1/5) |
| load_path_instep_dynamic | 93 | **74 (12/16)** | 41 (0/3) | 88 (8/8) | 71 (4/5) |
| impact_local | 63 | 25 (1/16) | 55 (1/3) | 17 (0/8) | 21 (0/5) |
| blast_gpu | 69 | 53 (6/16) | 33 (1/3) | 68 (4/8) | 40 (1/5) |
| blast_gpu_section | 81 | 48 (5/16) | 33 (1/3) | 67 (4/8) | 26 (0/5) |
| threshold_ccd | 63 | 49 (4/16) | 53 (1/3) | 60 (3/8) | 28 (0/5) |
| impact_local_ccd | 63 | 20 (0/16) | 37 (0/3) | 12 (0/8) | 21 (0/5) |

Passage and damage separately, impact classes right out of 16 (passage / damage):
threshold 15 / 4, threshold_instep 14 / 5, load_path 14 / 12, load_path_eof 15 / 7,
load_path_eof_analytic 9 / 2, _static 9 / 8, _dynamic 9 / 8, load_path_instep_dynamic 14 / 12,
impact_local 10 / 2, blast_gpu 15 / 7, blast_gpu_section 15 / 5, threshold_ccd 16 / 4,
impact_local_ccd 7 / 2 (from `score.json`; the command is under "Commands").

The impact score with passage alone, as the second edition scored it, is not shown: on the
new scenes passage separates little (the reference is "through" on 10 of 13, mostly by
toppling the wall).

## Lost supports (a fourth group, 2026-11-28)

The five reference scenes the third edition could not score (b4, b8, the arch without its
keystone, supports removed one by one, the house's settlement), each sudden and gradual where
the reference has both, and the house's 30 kPa roof load under a strike, now run in the
fracture world: `stress_bench --set lost_supports` applies each scene's scheduled removals and
support changes and its loads through the fracture world's host events
(`stress_rubble::host_events::SceneEvents`; stress-layout `host_events.rs`; the design and what
was built: `engine/stress-oracle/findings/lost-support-in-the-fracture-world.md`). Each scene
runs at its own duration and frame (1 ms, the supports and the settlement at 1/60 s).

- Real-time rows: M3 Max, wgpu on Metal, release `stress_bench`, branch
  `claude/doc-lostsupport` at `805c82f0e` (the stress solver's two settlement lines at
  `fd8db1203`, which refuses them), `--repeats 2`, one call a row under the GPU lock
  (21:48 to 22:03; load average 8 to 17 from other sessions: **frame times not clean**, shown,
  not used). Every row's two repeats gave one digest on every scene.
- Reference: `stress_bench_oracle --set lost_supports` on Modal CPU containers (2 cores), key
  `bench-cb2e0842a3461e40`, 0.5 s to 131 s of Modal time a scene; records in
  `destruction-scorecard/reference/lost_supports__*.json`.
- Committed: `destruction-scorecard/lost-supports/` (each row's lines in `runs/`, `score.md`,
  `score.json`, `inertness.tsv`, and `shed/`: the load path's frames to break).
- Inert when absent: the bench's new path runs only for a scene with loads or events. Every
  row of the scorecard (the 13 rows and the three `load_path_instep_*` rows, 26 scenes each,
  one repeat, the same build) gave the committed digest on all 416 scene lines
  (`lost-supports/inertness.tsv`, against `third-edition/runs/` and
  `findings/load-path-strike-overbreak/runs/`).

**Classes** (`destruction_score.py`, new kind): **collapses** when a chunk ended at least 0.1 m
below where it started, else **cracks** when a bond broke (a removal's own cut bonds are not
counted, as the reference does not count its removed bonds), else **stands**. Score: 50 for the
class, 25 x the fallen chunk sets' Jaccard index, 25 x timing, `1 - |log2((t + dt) / (t_ref +
dt))| / 2` with `t` from the first event to the fall (half the chunks that end fallen down
0.1 m), or to the first break when not both collapse (a factor of 4 gets none). The fall's
half, not its first chunk: on b8 the load path's first chunk was down 0.1 m at +0.038 s, a
chip pushed loose, while the bulk fell at +0.19 s.

| Model | Lost-support score (classes) | |
|---|---|---|
| threshold, threshold_instep, threshold_ccd | 48 (4/8) | stands on every lost support (0 bonds); right only where the reference also stands, and on the car's hit |
| impact_local, impact_local_ccd | 40 (3/8) | as the threshold rule; the car's hit only cracks |
| load_path (and every `load_path*` row) | **86 to 87 (8/8)**; `_eof_analytic` 80 (7/8) | collapses wherever the reference does, stands where it stands; about twice the fallen mass on b8 and the settlement |
| load_path at 60 Hz (`STRESS_BENCH_FRAME_DT=0.0166667`, a measurement) | 87 (8/8) | the same classes; the b8 fall 0.27 s later than at 1 ms frames |
| blast_gpu, blast_gpu_section (the stress solver) | 46 (4/8) | stands on b8, the arch and the supports; the settlement is refused (below) |

| Scene | Reference: class, fallen (mass), fall / first break after the event | threshold | load_path | load_path_60hz | blast_gpu | impact_local |
|---|---|---|---|---|---|---|
| b4_support_loss_sudden | stands, 0 (0 %), — / — | stands, break —: 100 | stands, break —: 100 | stands, break —: 100 | stands, break —: 100 | stands, break —: 100 |
| b4_support_loss_gradual | stands, 0 (0 %), — / — | stands, break —: 100 | stands, break —: 100 | stands, break —: 100 | stands, break —: 100 | stands, break —: 100 |
| b8_frame_sudden | collapses, 47 (36 %), +0.151 s / +0.024 s | **stands**, break —: 0 | collapses, 111 (84 %), fall +0.186 s: 82 | collapses, 47 (36 %), fall +0.417 s: 82 | **stands**, break —: 0 | **stands**, break —: 0 |
| b8_frame_gradual | stands, 0 (0 %), — / — | stands, break —: 100 | stands, break —: 100 | stands, break —: 100 | stands, break —: 100 | stands, break —: 100 |
| s_arch_keystone_removed | collapses, 8 (50 %), +0.263 s / +0.032 s | **stands**, break —: 0 | collapses, 14 (88 %), fall +0.354 s: 84 | collapses, 14 (88 %), fall +0.283 s: 88 | **stands**, break —: 0 | **stands**, break —: 0 |
| s_supports_one_by_one | collapses, 12 (55 %), +8.850 s / +8.733 s | **stands**, break —: 0 | collapses, 12 (55 %), fall +1.067 s: 75 | collapses, 12 (55 %), fall +1.067 s: 75 | **stands**, break —: 0 | **stands**, break —: 0 |
| s_house_settlement | collapses, 255 (38 %), +0.867 s / +0.683 s | **stands**, break —: 0 | collapses, 550 (82 %), fall +1.233 s: 80 | collapses, 617 (92 %), fall +1.183 s: 80 | refused (set_supports with the stress solver): 0 | **stands**, break —: 0 |
| house_car_ball | collapses, 9 (1 %), +0.145 s / +0.017 s | collapses, 7 (1 %), fall +0.238 s: 86 | collapses, 16 (2 %), fall +0.214 s: 80 | collapses, 444 (67 %), fall +0.150 s: 75 | collapses, 144 (21 %), fall +0.259 s: 66 | **cracks**, break +0.016 s: 24 |

Not shown: the other `load_path*` rows (within a point of `load_path` on every scene but the
car's hit, `score.md`).

**What each model does when a support is lost** (forward only in every case: the removal and
the support change are made at the end of the frame before the event's time, and the next
step runs without them).

- **Threshold rule** (and `impact_local`): it breaks a bond only when a contact load on one of
  its chunks beats its strength, and a structure that still holds one support is one static
  body with no contact loads: b8 with a column gone, the arch without its keystone, the beam on
  two posts and the settling house all stand, whole, indefinitely ("hang in the air"). The
  World's support-loss flow (`engine-world/src/support_loss.rs`) is what would make them fall;
  it runs in `World` on the CPU at readback (`threshold.rs`, `lost_support` then `failing`),
  and the bench cannot run it: stress-rubble sits below engine-world, and the flow triggers on
  a frame's broken bonds, which a set_supports never makes. Exercising it needs either this
  group run through `World` (the later step), or the flow moved below `World` with a trigger
  for a changed support set as well as for broken bonds.
- **Load path**: its equilibrium sees the removal at once (the next frame's solve has the
  chunk's bonds gone, or the support free) and its sweeps carry the load to the remaining
  supports frame by frame; where that overloads bonds they break and the pieces fall. It gets
  every class right and the timing close at the reference's 1 ms frames (b8's fall +0.19 s
  against +0.15 s, the arch +0.35 against +0.26), and breaks too much (b8: 84 % of the mass
  down against 36 %; the settlement 82 % against 38 %), as it does under standing loads. On the
  supports-one-by-one beam it drops at +1.07 s, the reference at +8.85 s: the reference's beam
  creaks under static fatigue for seconds, the load path has no fatigue and breaks as soon as
  the second post's ramp ends.
- **How fast the load path sheds a sudden loss** (`lost_support_shed`, its largest failure
  index frame by frame; `lost-supports/shed/`): the index climbs from its standing value
  (0.16 on b8, 0.10 on the arch) past 1 in **10 frames on b8 and 4 on the arch**, the same at
  1 ms and at 1/60 s frames (16 sweeps a frame from the last frame's state: frames, not
  seconds). At the scene's 1 ms frames that is +10 ms and +4 ms (the reference's first breaks:
  +24 and +32 ms); at 60 Hz, +0.17 s and +0.07 s. A loss whose overload is large breaks within
  a few frames; one that only just overloads needs the slow modes: on the table of
  `stress-rubble/tests/host_events_gpu.rs` (a 4 x 4 slab on four columns, one column's top
  removed, nothing overloaded) the feet carried the new distribution within 2 % after 67
  frames and within 0.1 % after about 300, which at 60 Hz is 1.1 s and 5 s. A building on the
  margin of its strength can hang for that long before the load path breaks it.
- **The stress solver** (`blast_gpu`): it stands on b8, the arch and the beam (0 bonds) with
  the removed chunks gone from its graph (their bonds cut, their nodes alone). Its supports
  are its graph's node weights, fixed when the solver is made, so `set_supports` is refused
  with the stress solver (a clear error, both hosts): the settlement scores 0 as failed.

**Commands** (from the repo root, 2026-11-28):

```bash
engine/tools/modal/modal.sh run engine/tools/modal/cpu_run.py::submit --bench lost_supports
engine/tools/modal/modal.sh run engine/tools/modal/cpu_run.py::collect
(cd engine/stress-oracle && cargo build --offline --release -p stress-rubble --example stress_bench --example lost_support_shed)
# each row (destruction_scorecard.sh now runs it as a row's fourth call):
python3 engine/scripts/with-gpu-lock.py --limit 240 -- env RUBBLE_GPU_LOCK=0 \
  engine/stress-oracle/target/release/examples/stress_bench --solver fracture-gpu --set lost_supports --repeats 2 <row's flags>
# 60 Hz (a measurement): the same with STRESS_BENCH_FRAME_DT=0.0166667 --config load_path
python3 engine/stress-oracle/scripts/destruction_score.py --reference engine/docs/measurements/destruction-scorecard/reference/lost_supports__*.json \
  --run NAME=engine/docs/measurements/destruction-scorecard/lost-supports/runs/NAME.jsonl ... --md score.md --json score.json
engine/stress-oracle/target/release/examples/lost_support_shed --scene b8_frame_sudden --profile load_path [--frame-dt 0.0166667]
```

Limits of this group: a pressure load (the house's roof) is applied over each face's exposed
area at the start (the reference re-computes the exposure as bonds break); a removal's
replacement load is sized by the GPU world's own structure in linear-elastic equilibrium at
the event, not by the reference's bond forces; `b4` runs with fracture off in the reference
(the fracture world has no "fracture off"; it broke nothing either).

## Commands

From the repo root, on 2026-11-28.

```bash
# Reference, on Modal's CPUs (one regime a container, cached by content):
engine/tools/modal/modal.sh run engine/tools/modal/cpu_run.py::submit --bench shots
engine/tools/modal/modal.sh run engine/tools/modal/cpu_run.py::submit --bench impacts --args "--seconds 0.5"
engine/tools/modal/modal.sh run engine/tools/modal/cpu_run.py::collect
# -> engine/stress-oracle/reference/modal/bench-f26a753743feb4e1/{shots,impacts}__*.json
#    (copied to engine/docs/measurements/destruction-scorecard/reference/)

# Real-time rows on the Mac GPU, and the score:
(cd engine/stress-oracle && cargo build --offline --release -p stress-rubble --example stress_bench)
engine/stress-oracle/scripts/destruction_scorecard.sh engine/docs/measurements/destruction-scorecard/reference OUT [ROW ...]
python3 -I engine/stress-oracle/scripts/test_destruction_score.py
```

`destruction_scorecard.sh` runs each row as three `stress_bench --solver fracture-gpu
--repeats 3 <row's flags>` calls, each under its own GPU lock: `--set shots` (0.25 s),
`--set standing --seconds 1`, `--set impacts --seconds 0.5`, then `destruction_score.py`.
This edition's calls ran the same commands from a loop that capped each call at 290 s
(`out/impacts/rows.sh` in the worktree, not committed); all 39 exited 0. The rows' flags
are the second edition's (table below). The split columns and the passage / damage counts
are from `third-edition/score.json` by scene group.

On 2026-11-28 this machine's port-53 DNS was down for the reference runs, so the Modal
commands ran through an equivalent of `modal.sh` that resolved Modal's hosts over
DNS-over-HTTPS (`docker run --add-host`); the commands and results are otherwise the same.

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
| blast_gpu_section | `--config blast_gpu --section-bending on` | the same with the solver's section bending (a measurement row) |
| threshold_ccd | `--config threshold --toi-ccd on` | threshold, end of frame, shots as TOI CCD bodies (a measurement row) |
| impact_local_ccd | `--config impact_local --toi-ccd on` | impact_local with TOI CCD shots (a measurement row) |

### New in the bench (off unless asked for)

- `stress_bench --set impacts` and `stress_bench_oracle --set impacts` (`scenes::impacts`),
  and `cpu_run.py --bench impacts`. A new set: no existing set or scene changed.
- `damage` on every line with a striker (`bench_sets::damage`): computed after the run from
  each chunk's fragment, on both sides by one function. It reads state and writes none.
- Inert when absent: every row's 15 shots lines and 24 standing lines (13 rows, 507 lines)
  have the second edition's digests (`third-edition/inertness.tsv`, against commit
  `85ec35333`'s runs).
- `blast_standing_loads` (a diagnostic example): `house` mode and `BLAST_DIAG_BONDS=1`
  (`findings/blast-gpu-standing-loads.md`, addendum).


### `--section-bending` (second edition, unchanged)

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

**Why the box rams left the score.** The fracture world's shots are spheres only: the engine
body of a shot is `BodyGeometry::Sphere` (`ThresholdWorld::with_options`), and strike
prediction's shot record (`fracture::Shot`) is a bound radius, a face radius, a mass and a
modulus. So it launched each box ram as a sphere of the box's smallest half extent, while the
reference rammed with the box. The rams also started within one frame's travel of the wall,
so an end-of-frame strike prediction could not see them, and the end-of-frame rows let the
ram through untouched (0 bonds on `wall_ram`). No solver was changed to take boxes. Instead
the reference now gets the same sphere: the impacts set gives every striker a steel sphere
of the box's mass and its smallest half extent, and starts it as the shots set starts its
balls (`scenes::aimed_ball`: its front `1.5 |v| dt + 0.15` m before the structures' near
side along its path, the shots set's gap; near side from each chunk's box faces or hull
points). The reference and every row run the identical scene.

| Scene | What it tests | Reference: passage, damage, exit m/s, bonds | Solid? |
|---|---|---|---|
| wall_shot_spall, wall_shot_perforate, wall_row_shot (shots set, 0.25 s) | 4.1 kg ball at 100 / 250 / 250 m/s into 0.2 m anchored walls | through, holed, 9.4, 74 / through, holed, 49.7, 89 / through, holed + toppled, 8.2, 291 | No external oracle. **Open in the reference:** the 100 m/s ball passes, against stress-ref's own analytic ballistic limit of about 151 m/s (`impact_local.rs`), so wall_shot_spall's class depends on that disagreement. |
| wall_ball_ram | `wall_ram`'s free wall (no gravity), 200 kg sphere r 0.1 m, 40 m/s (`wall_ram` and `wall_ram_late` differ only by start, so with the start rule they are this one scene) | through, toppled, 32.3, 391 | No external oracle. Free wall: "toppled" means no piece kept half the mass. |
| wall_row2_ball | `wall_row2_late`'s two free walls, the same sphere | through, toppled + toppled, 20.5, 824 | No external oracle. |
| b5_ball_v10, _v15, _v20, _v30, _v40 | b5's 2 x 2 x 0.2 m wall on its fixed footing, 1000 kg sphere r 0.2 m at mid-height | through, toppled at every speed (9.5, 14.1, 18.5, 27.4, 36.4 m/s; 423 to 833 bonds); b5's own `failure_mode`, which the reference also reports, says push_over at every speed, the same verdict | Partly. README: for b5's box ram at 10 m/s push-over and speed lost agree with OpenCourant; **at 40 m/s it is open** (OpenCourant pushes over, the explicit reference punches a hole). With a sphere and the new start no oracle was run. 15 to 30 m/s have no oracle. |
| house_ball_ram | the house-1story pack, 400 kg sphere r 0.15 m at 12 m/s into the middle of its -x face | stops, holed, 6.4, 215 | No external oracle. |
| house_ball_v60 | the house, 30.7 kg steel ball (r 0.0977 m) at 60 m/s | stops, holed, 4.7 (the ball falls), 213 | No external oracle. |
| house_heavy_ram_v5 | the house, 2000 kg sphere r 0.4 m at 5 m/s | stops, holed, 4.1, 225 | No external oracle. |
| tall_wall_ball_v25, _v75 | b5's wall 6 m tall (three storeys; 2440 chunks), the 30.7 kg ball at 1.5 m height | through, toppled, 4.2, 482 / through, toppled, 23.2, 695 | No external oracle. The idle tall wall stands in the reference for 0.5 s (0 bonds; a local run of the same scene without the ball, not committed). "Toppled" here: the piece left on the footing kept under half the mass (the wall broke across). |
| wall_glance45_v60 | b5's 2 m wall, the 30.7 kg ball at 60 m/s, 45 degrees from the wall's normal, at 1 m | through, toppled, 27.0, 626 | No external oracle. |

Every impacts-set scene runs 0.5 s. Exit speeds are the shot's speed at the end, fall
included (a stopped ball reads about 4.6 m/s after 0.5 s), the same on both sides. For the
house, `shot_depth` bounds the house's chunks by their spheres, so "through" needs the ball
well past the far wall; every house scene is "stops" on every side.

## How it is scored

`destruction_score.py`'s docstring is the definition. Unchanged from the first edition
except the class of an impact with a damage class on both lines:

- Passage (impact scenes, shot starting at 1 m/s or more): **through** when the shot's
  centre ended past every structure's far side along its initial direction (`shot_depth` >
  0), else **stops**. Standing scenes: **breaks** when at least one bond broke, else
  **stands**.
- Damage (new, `bench_sets::damage`, the same function for the reference's observation and
  the fracture world's chunk bodies), per structure, as stress-ref's `failure_mode` for b5
  but with the striker's path as the impact region:
  - main piece: the fragments holding a supported chunk (for a structure without supports,
    the heaviest fragment, stress-ref's own "main piece");
  - path chunks: chunks whose starting centre is ahead of the striker's start and within its
    radius plus the chunk's bounding radius of its line;
  - **toppled** when the main piece keeps less than half the structure's mass, else
    **holed** when a path chunk is off the main piece, else **held**; a scene with several
    structures joins theirs with "+".
  - On the reference's b5 lines it agrees with b5's own `failure_mode` (push_over) on all
    five.
- Class: with a damage class on both lines the pair ("through, holed"), and both parts must
  match; otherwise passage alone (older lines). A mismatch is in bold.
- Scene score, 0 to 100. Impact: 50 for the class, 25 x max(0, 1 - |exit-speed error| /
  initial speed), 25 x max(0, 1 - |log2 bonds| / 3). Standing: 50 for the class, 50 x
  max(0, 1 - |log2 bonds| / 3). Fragments and frame time are shown, not scored.
- `test_destruction_score.py` checks the pair, the fallback to passage alone, and the score
  of a damage mismatch against hand-worked numbers.

## Scorecard (2026-11-28)

Frame columns: see the caveat at the top (not clean in this edition).

| Scene | Model | Outcome | Exit m/s (error) | Bonds (log2) | Fragments (log2) | Frame ms median / p95 / worst after 5 | Score |
|---|---|---|---|---|---|---|---|
| wall_shot_spall (impact, 100 m/s) | reference | through, holed | 9.4 | 74 | 15 | 889.9 / 1011.1 / 1011.1 | |
| | threshold | through, holed | 100.0 (+90.7) | 119 (+0.68) | 35 (+1.17) | 3.0 / 50.8 / 3.7 | 72 |
| | threshold_instep | through, holed | 46.3 (+37.0) | 119 (+0.68) | 35 (+1.17) | 3.0 / 88.1 / 3.8 | 85 |
| | load_path | **through, toppled** | 44.2 (+34.8) | 356 (+2.25) | 112 (+2.82) | 4.7 / 88.9 / 5.9 | 23 |
| | load_path_eof | through, holed | 100.0 (+90.7) | 119 (+0.68) | 35 (+1.17) | 3.0 / 51.5 / 3.7 | 72 |
| | load_path_eof_analytic | **stops, holed** | 2.3 (-7.1) | 45 (-0.71) | 3 (-2.00) | 2.7 / 55.3 / 3.4 | 42 |
| | load_path_eof_analytic_static | **stops, holed** | 2.3 (-7.1) | 100 (+0.43) | 3 (-2.00) | 2.9 / 63.9 / 3.1 | 45 |
| | load_path_eof_analytic_dynamic | **stops, holed** | 2.3 (-7.1) | 90 (+0.28) | 3 (-2.00) | 2.8 / 61.9 / 3.1 | 46 |
| | load_path_instep_dynamic | **through, toppled** | 18.8 (+9.5) | 110 (+0.57) | 11 (-0.42) | 4.5 / 92.7 / 5.1 | 43 |
| | impact_local | **stops, holed** | 2.3 (-7.1) | 45 (-0.71) | 3 (-2.00) | 2.6 / 51.9 / 2.8 | 42 |
| | blast_gpu | through, holed | 100.0 (+90.7) | 119 (+0.68) | 35 (+1.17) | 4.4 / 55.0 / 5.7 | 72 |
| | blast_gpu_section | through, holed | 100.0 (+90.7) | 119 (+0.68) | 35 (+1.17) | 7.0 / 85.2 / 8.4 | 72 |
| | threshold_ccd | through, holed | 20.7 (+11.3) | 119 (+0.68) | 35 (+1.17) | 5.5 / 91.3 / 8.8 | 92 |
| | impact_local_ccd | **stops, holed** | 2.3 (-7.1) | 45 (-0.71) | 3 (-2.00) | 3.6 / 99.2 / 4.3 | 42 |
| wall_shot_perforate (impact, 250 m/s) | reference | through, holed | 49.7 | 89 | 18 | 813.6 / 864.2 / 826.8 | |
| | threshold | **through, toppled** | 250.0 (+200.3) | 388 (+2.11) | 140 (+2.89) | 3.2 / 49.3 / 3.6 | 12 |
| | threshold_instep | **through, toppled** | 104.2 (+54.5) | 387 (+2.11) | 139 (+2.88) | 3.4 / 87.2 / 3.5 | 27 |
| | load_path | **through, toppled** | 104.4 (+54.7) | 464 (+2.37) | 185 (+3.29) | 4.3 / 89.9 / 4.6 | 25 |
| | load_path_eof | **through, toppled** | 250.0 (+200.3) | 388 (+2.11) | 140 (+2.89) | 3.2 / 51.9 / 3.5 | 12 |
| | load_path_eof_analytic | through, holed | 25.0 (-24.7) | 28 (-1.63) | 2 (-2.66) | 4.1 / 54.7 / 6.6 | 84 |
| | load_path_eof_analytic_static | through, holed | 25.0 (-24.7) | 69 (-0.36) | 2 (-2.66) | 2.5 / 61.3 / 3.3 | 95 |
| | load_path_eof_analytic_dynamic | through, holed | 25.0 (-24.7) | 64 (-0.47) | 2 (-2.66) | 2.5 / 63.3 / 3.3 | 94 |
| | load_path_instep_dynamic | **through, toppled** | 51.0 (+1.3) | 305 (+1.77) | 70 (+1.90) | 4.0 / 92.1 / 4.8 | 35 |
| | impact_local | through, holed | 25.0 (-24.7) | 28 (-1.63) | 2 (-2.66) | 2.7 / 49.8 / 3.6 | 84 |
| | blast_gpu | **through, toppled** | 250.0 (+200.3) | 388 (+2.11) | 140 (+2.89) | 4.9 / 54.0 / 5.6 | 12 |
| | blast_gpu_section | **through, toppled** | 250.0 (+200.3) | 388 (+2.11) | 140 (+2.89) | 7.7 / 58.9 / 8.3 | 12 |
| | threshold_ccd | **through, toppled** | 76.9 (+27.2) | 388 (+2.11) | 140 (+2.89) | 4.4 / 91.7 / 4.9 | 30 |
| | impact_local_ccd | **stops, holed** | 0.2 (-49.5) | 28 (-1.63) | 2 (-2.66) | 3.1 / 94.1 / 3.7 | 31 |
| wall_row_shot (impact, 250 m/s) | reference | through, holed+toppled | 8.2 | 291 | 71 | 1626.2 / 2084.9 / 1697.9 | |
| | threshold | **through, toppled+toppled** | 250.0 (+241.8) | 776 (+1.41) | 280 (+1.96) | 3.5 / 52.7 / 4.0 | 14 |
| | threshold_instep | **stops, toppled+held** | 1.8 (-6.4) | 387 (+0.41) | 140 (+0.97) | 4.0 / 87.8 / 5.8 | 46 |
| | load_path | **stops, toppled+held** | 1.8 (-6.4) | 473 (+0.70) | 187 (+1.38) | 3.8 / 88.9 / 4.3 | 44 |
| | load_path_eof | **through, toppled+toppled** | 250.0 (+241.8) | 776 (+1.41) | 280 (+1.96) | 3.6 / 52.7 / 3.8 | 14 |
| | load_path_eof_analytic | **stops, holed+held** | 1.1 (-7.1) | 255 (-0.19) | 56 (-0.34) | 3.8 / 53.6 / 4.4 | 48 |
| | load_path_eof_analytic_static | **stops, holed+held** | 1.1 (-7.1) | 296 (+0.02) | 56 (-0.34) | 3.6 / 61.7 / 4.7 | 49 |
| | load_path_eof_analytic_dynamic | **stops, holed+held** | 1.1 (-7.1) | 291 (+0.00) | 56 (-0.34) | 3.6 / 55.5 / 3.9 | 49 |
| | load_path_instep_dynamic | **stops, toppled+held** | 2.0 (-6.2) | 223 (-0.38) | 50 (-0.50) | 4.0 / 91.2 / 4.8 | 46 |
| | impact_local | **through, holed+holed** | 8.5 (+0.4) | 108 (-1.42) | 34 (-1.04) | 3.4 / 52.9 / 4.2 | 38 |
| | blast_gpu | **through, toppled+toppled** | 250.0 (+241.8) | 776 (+1.41) | 280 (+1.96) | 4.3 / 54.7 / 5.8 | 14 |
| | blast_gpu_section | **through, toppled+toppled** | 250.0 (+241.8) | 776 (+1.41) | 280 (+1.96) | 6.3 / 57.6 / 12.2 | 14 |
| | threshold_ccd | **through, toppled+toppled** | 12.8 (+4.6) | 778 (+1.42) | 282 (+1.97) | 4.2 / 92.4 / 5.2 | 38 |
| | impact_local_ccd | **stops, holed+holed** | 0.5 (-7.6) | 108 (-1.42) | 34 (-1.04) | 5.5 / 93.0 / 9.0 | 37 |
| plate_weight (standing, 0 m/s) | reference | breaks | — | 3 | 2 | 63.6 / 66.4 / 66.1 | |
| | threshold | **stands** | — | 0 (-2.00) | 1 (-0.58) | 1.8 / 49.6 / 2.9 | 17 |
| | threshold_instep | **stands** | — | 0 (-2.00) | 1 (-0.58) | 4.2 / 88.6 / 4.6 | 17 |
| | load_path | breaks | — | 6 (+0.81) | 3 (+0.42) | 3.4 / 88.5 / 4.9 | 87 |
| | load_path_eof | breaks | — | 6 (+0.81) | 3 (+0.42) | 2.2 / 51.2 / 3.2 | 87 |
| | load_path_eof_analytic | breaks | — | 6 (+0.81) | 3 (+0.42) | 3.9 / 53.0 / 6.1 | 87 |
| | load_path_eof_analytic_static | breaks | — | 6 (+0.81) | 3 (+0.42) | 5.7 / 59.2 / 8.4 | 87 |
| | load_path_eof_analytic_dynamic | breaks | — | 6 (+0.81) | 3 (+0.42) | 3.0 / 49.8 / 4.8 | 87 |
| | load_path_instep_dynamic | breaks | — | 6 (+0.81) | 3 (+0.42) | 4.2 / 90.4 / 5.0 | 87 |
| | impact_local | **stands** | — | 0 (-2.00) | 1 (-0.58) | 3.3 / 51.3 / 3.5 | 17 |
| | blast_gpu | **stands** | — | 0 (-2.00) | 1 (-0.58) | 3.7 / 53.4 / 5.6 | 17 |
| | blast_gpu_section | breaks | — | 12 (+1.70) | 5 (+1.00) | 4.5 / 54.8 / 5.6 | 72 |
| | threshold_ccd | **stands** | — | 0 (-2.00) | 1 (-0.58) | 5.1 / 93.0 / 6.2 | 17 |
| | impact_local_ccd | **stands** | — | 0 (-2.00) | 1 (-0.58) | 6.5 / 144.2 / 15.0 | 17 |
| house_idle (standing, 0 m/s) | reference | stands | — | 0 | 1 | 262.8 / 280.3 / 268.5 | |
| | threshold | stands | — | 0 (+0.00) | 1 (+0.00) | 2.3 / 77.5 / 3.6 | 100 |
| | threshold_instep | stands | — | 0 (+0.00) | 1 (+0.00) | 2.1 / 115.1 / 4.4 | 100 |
| | load_path | stands | — | 0 (+0.00) | 1 (+0.00) | 2.4 / 115.3 / 2.9 | 100 |
| | load_path_eof | stands | — | 0 (+0.00) | 1 (+0.00) | 2.0 / 80.3 / 2.3 | 100 |
| | load_path_eof_analytic | stands | — | 0 (+0.00) | 1 (+0.00) | 4.1 / 81.7 / 4.8 | 100 |
| | load_path_eof_analytic_static | stands | — | 0 (+0.00) | 1 (+0.00) | 4.0 / 81.2 / 4.4 | 100 |
| | load_path_eof_analytic_dynamic | stands | — | 0 (+0.00) | 1 (+0.00) | 3.3 / 81.1 / 4.2 | 100 |
| | load_path_instep_dynamic | stands | — | 0 (+0.00) | 1 (+0.00) | 4.2 / 123.0 / 5.3 | 100 |
| | impact_local | stands | — | 0 (+0.00) | 1 (+0.00) | 3.1 / 79.1 / 3.3 | 100 |
| | blast_gpu | stands | — | 0 (+0.00) | 1 (+0.00) | 3.8 / 83.7 / 6.1 | 100 |
| | blast_gpu_section | **breaks** | — | 13 (+3.81) | 1 (+0.00) | 5.1 / 85.9 / 13.7 | 0 |
| | threshold_ccd | stands | — | 0 (+0.00) | 1 (+0.00) | 3.5 / 120.7 / 4.2 | 100 |
| | impact_local_ccd | stands | — | 0 (+0.00) | 1 (+0.00) | 6.6 / 175.0 / 19.0 | 100 |
| plate_weight_a10 (standing, 0 m/s) | reference | breaks | — | 3 | 2 | 41.9 / 45.8 / 46.8 | |
| | threshold | **stands** | — | 0 (-2.00) | 1 (-0.58) | 2.5 / 3.7 / 4.1 | 17 |
| | threshold_instep | **stands** | — | 0 (-2.00) | 1 (-0.58) | 2.8 / 4.1 / 4.3 | 17 |
| | load_path | breaks | — | 6 (+0.81) | 3 (+0.42) | 2.4 / 5.3 / 2.9 | 87 |
| | load_path_eof | breaks | — | 6 (+0.81) | 3 (+0.42) | 1.8 / 4.3 / 4.9 | 87 |
| | load_path_eof_analytic | breaks | — | 6 (+0.81) | 3 (+0.42) | 2.5 / 4.4 / 4.4 | 87 |
| | load_path_eof_analytic_static | breaks | — | 6 (+0.81) | 3 (+0.42) | 2.5 / 4.2 / 4.2 | 87 |
| | load_path_eof_analytic_dynamic | breaks | — | 6 (+0.81) | 3 (+0.42) | 2.6 / 4.4 / 4.6 | 87 |
| | load_path_instep_dynamic | breaks | — | 6 (+0.81) | 3 (+0.42) | 6.8 / 11.7 / 17.6 | 87 |
| | impact_local | **stands** | — | 0 (-2.00) | 1 (-0.58) | 2.2 / 3.4 / 3.4 | 17 |
| | blast_gpu | **stands** | — | 0 (-2.00) | 1 (-0.58) | 2.8 / 3.9 / 4.5 | 17 |
| | blast_gpu_section | breaks | — | 12 (+1.70) | 5 (+1.00) | 3.3 / 5.3 / 6.0 | 72 |
| | threshold_ccd | **stands** | — | 0 (-2.00) | 1 (-0.58) | 2.3 / 3.7 / 3.7 | 17 |
| | impact_local_ccd | **stands** | — | 0 (-2.00) | 1 (-0.58) | 3.2 / 8.9 / 56.7 | 17 |
| plate_weight_a05 (standing, 0 m/s) | reference | breaks | — | 12 | 2 | 803.6 / 863.7 / 863.7 | |
| | threshold | **stands** | — | 0 (-3.70) | 1 (-0.58) | 2.3 / 4.0 / 4.1 | 0 |
| | threshold_instep | **stands** | — | 0 (-3.70) | 1 (-0.58) | 2.8 / 4.6 / 4.7 | 0 |
| | load_path | breaks | — | 22 (+0.82) | 4 (+0.74) | 2.5 / 5.3 / 4.1 | 86 |
| | load_path_eof | breaks | — | 22 (+0.82) | 4 (+0.74) | 1.9 / 4.3 / 4.2 | 86 |
| | load_path_eof_analytic | breaks | — | 22 (+0.82) | 4 (+0.74) | 2.4 / 4.4 / 3.9 | 86 |
| | load_path_eof_analytic_static | breaks | — | 22 (+0.82) | 4 (+0.74) | 2.5 / 4.4 / 4.0 | 86 |
| | load_path_eof_analytic_dynamic | breaks | — | 22 (+0.82) | 4 (+0.74) | 2.6 / 4.5 / 6.1 | 86 |
| | load_path_instep_dynamic | breaks | — | 22 (+0.82) | 4 (+0.74) | 4.3 / 7.7 / 12.5 | 86 |
| | impact_local | **stands** | — | 0 (-3.70) | 1 (-0.58) | 2.3 / 3.9 / 3.8 | 0 |
| | blast_gpu | **stands** | — | 0 (-3.70) | 1 (-0.58) | 3.4 / 4.3 / 5.0 | 0 |
| | blast_gpu_section | breaks | — | 12 (+0.00) | 2 (+0.00) | 5.1 / 8.0 / 13.7 | 100 |
| | threshold_ccd | **stands** | — | 0 (-3.70) | 1 (-0.58) | 2.8 / 4.5 / 4.4 | 0 |
| | impact_local_ccd | **stands** | — | 0 (-3.70) | 1 (-0.58) | 2.6 / 6.6 / 8.5 | 0 |
| plate_idle_a10 (standing, 0 m/s) | reference | stands | — | 0 | 1 | 4.0 / 4.1 / 4.3 | |
| | threshold | stands | — | 0 (+0.00) | 1 (+0.00) | 2.0 / 2.8 / 2.9 | 100 |
| | threshold_instep | stands | — | 0 (+0.00) | 1 (+0.00) | 2.8 / 3.6 / 3.8 | 100 |
| | load_path | stands | — | 0 (+0.00) | 1 (+0.00) | 2.0 / 4.5 / 5.1 | 100 |
| | load_path_eof | stands | — | 0 (+0.00) | 1 (+0.00) | 1.7 / 3.4 / 3.1 | 100 |
| | load_path_eof_analytic | stands | — | 0 (+0.00) | 1 (+0.00) | 2.4 / 3.7 / 3.9 | 100 |
| | load_path_eof_analytic_static | stands | — | 0 (+0.00) | 1 (+0.00) | 3.4 / 4.8 / 8.2 | 100 |
| | load_path_eof_analytic_dynamic | stands | — | 0 (+0.00) | 1 (+0.00) | 2.3 / 3.5 / 3.5 | 100 |
| | load_path_instep_dynamic | stands | — | 0 (+0.00) | 1 (+0.00) | 3.8 / 4.4 / 5.0 | 100 |
| | impact_local | stands | — | 0 (+0.00) | 1 (+0.00) | 2.7 / 2.9 / 2.9 | 100 |
| | blast_gpu | stands | — | 0 (+0.00) | 1 (+0.00) | 3.2 / 4.0 / 4.2 | 100 |
| | blast_gpu_section | stands | — | 0 (+0.00) | 1 (+0.00) | 4.9 / 7.5 / 22.1 | 100 |
| | threshold_ccd | stands | — | 0 (+0.00) | 1 (+0.00) | 2.2 / 3.8 / 4.8 | 100 |
| | impact_local_ccd | stands | — | 0 (+0.00) | 1 (+0.00) | 3.9 / 9.7 / 15.1 | 100 |
| plate_idle_a05 (standing, 0 m/s) | reference | stands | — | 0 | 1 | 43.5 / 44.6 / 44.9 | |
| | threshold | stands | — | 0 (+0.00) | 1 (+0.00) | 2.2 / 3.1 / 3.4 | 100 |
| | threshold_instep | stands | — | 0 (+0.00) | 1 (+0.00) | 3.0 / 3.6 / 3.7 | 100 |
| | load_path | stands | — | 0 (+0.00) | 1 (+0.00) | 2.8 / 4.1 / 4.1 | 100 |
| | load_path_eof | stands | — | 0 (+0.00) | 1 (+0.00) | 1.7 / 3.9 / 3.9 | 100 |
| | load_path_eof_analytic | stands | — | 0 (+0.00) | 1 (+0.00) | 3.5 / 7.6 / 9.8 | 100 |
| | load_path_eof_analytic_static | stands | — | 0 (+0.00) | 1 (+0.00) | 2.5 / 3.5 / 3.6 | 100 |
| | load_path_eof_analytic_dynamic | stands | — | 0 (+0.00) | 1 (+0.00) | 2.5 / 3.8 / 4.4 | 100 |
| | load_path_instep_dynamic | stands | — | 0 (+0.00) | 1 (+0.00) | 3.5 / 4.3 / 4.7 | 100 |
| | impact_local | stands | — | 0 (+0.00) | 1 (+0.00) | 2.6 / 3.0 / 3.1 | 100 |
| | blast_gpu | stands | — | 0 (+0.00) | 1 (+0.00) | 3.2 / 5.0 / 5.1 | 100 |
| | blast_gpu_section | stands | — | 0 (+0.00) | 1 (+0.00) | 3.7 / 6.5 / 7.4 | 100 |
| | threshold_ccd | stands | — | 0 (+0.00) | 1 (+0.00) | 2.4 / 3.5 / 4.0 | 100 |
| | impact_local_ccd | stands | — | 0 (+0.00) | 1 (+0.00) | 4.1 / 10.0 / 14.2 | 100 |
| overhang_thin (standing, 0 m/s) | reference | stands | — | 0 | 1 | 2.3 / 2.3 / 2.4 | |
| | threshold | stands | — | 0 (+0.00) | 1 (+0.00) | 2.2 / 3.1 / 3.2 | 100 |
| | threshold_instep | stands | — | 0 (+0.00) | 1 (+0.00) | 3.1 / 3.5 / 3.5 | 100 |
| | load_path | stands | — | 0 (+0.00) | 1 (+0.00) | 2.8 / 4.0 / 4.3 | 100 |
| | load_path_eof | stands | — | 0 (+0.00) | 1 (+0.00) | 1.6 / 3.4 / 3.9 | 100 |
| | load_path_eof_analytic | stands | — | 0 (+0.00) | 1 (+0.00) | 3.3 / 4.7 / 6.0 | 100 |
| | load_path_eof_analytic_static | stands | — | 0 (+0.00) | 1 (+0.00) | 2.7 / 3.2 / 3.3 | 100 |
| | load_path_eof_analytic_dynamic | stands | — | 0 (+0.00) | 1 (+0.00) | 2.4 / 3.6 / 4.7 | 100 |
| | load_path_instep_dynamic | stands | — | 0 (+0.00) | 1 (+0.00) | 3.7 / 4.1 / 4.4 | 100 |
| | impact_local | stands | — | 0 (+0.00) | 1 (+0.00) | 2.7 / 2.9 / 3.0 | 100 |
| | blast_gpu | stands | — | 0 (+0.00) | 1 (+0.00) | 3.3 / 4.6 / 4.8 | 100 |
| | blast_gpu_section | stands | — | 0 (+0.00) | 1 (+0.00) | 3.4 / 11.2 / 19.9 | 100 |
| | threshold_ccd | stands | — | 0 (+0.00) | 1 (+0.00) | 3.1 / 7.5 / 15.7 | 100 |
| | impact_local_ccd | stands | — | 0 (+0.00) | 1 (+0.00) | 3.9 / 10.7 / 18.1 | 100 |
| overhang_thick (standing, 0 m/s) | reference | stands | — | 0 | 1 | 2.7 / 2.9 / 4.7 | |
| | threshold | stands | — | 0 (+0.00) | 1 (+0.00) | 2.0 / 3.1 / 3.2 | 100 |
| | threshold_instep | stands | — | 0 (+0.00) | 1 (+0.00) | 3.3 / 3.6 / 3.8 | 100 |
| | load_path | stands | — | 0 (+0.00) | 1 (+0.00) | 4.3 / 10.1 / 12.8 | 100 |
| | load_path_eof | stands | — | 0 (+0.00) | 1 (+0.00) | 1.7 / 3.5 / 3.5 | 100 |
| | load_path_eof_analytic | stands | — | 0 (+0.00) | 1 (+0.00) | 2.5 / 3.8 / 4.5 | 100 |
| | load_path_eof_analytic_static | stands | — | 0 (+0.00) | 1 (+0.00) | 2.5 / 3.3 / 3.3 | 100 |
| | load_path_eof_analytic_dynamic | stands | — | 0 (+0.00) | 1 (+0.00) | 2.5 / 3.7 / 4.2 | 100 |
| | load_path_instep_dynamic | stands | — | 0 (+0.00) | 1 (+0.00) | 3.7 / 4.0 / 4.3 | 100 |
| | impact_local | stands | — | 0 (+0.00) | 1 (+0.00) | 2.6 / 2.9 / 2.9 | 100 |
| | blast_gpu | stands | — | 0 (+0.00) | 1 (+0.00) | 3.1 / 4.6 / 5.1 | 100 |
| | blast_gpu_section | stands | — | 0 (+0.00) | 1 (+0.00) | 4.5 / 13.5 / 22.2 | 100 |
| | threshold_ccd | stands | — | 0 (+0.00) | 1 (+0.00) | 4.2 / 11.4 / 17.5 | 100 |
| | impact_local_ccd | stands | — | 0 (+0.00) | 1 (+0.00) | 3.0 / 7.5 / 10.6 | 100 |
| arch (standing, 0 m/s, 1 ms frames) | reference | stands | — | 0 | 1 | 0.0 / 0.0 / 0.1 | |
| | threshold | stands | — | 0 (+0.00) | 1 (+0.00) | 2.0 / 2.6 / 3.6 | 100 |
| | threshold_instep | stands | — | 0 (+0.00) | 1 (+0.00) | 2.7 / 3.3 / 4.2 | 100 |
| | load_path | stands | — | 0 (+0.00) | 1 (+0.00) | 3.0 / 4.0 / 5.6 | 100 |
| | load_path_eof | stands | — | 0 (+0.00) | 1 (+0.00) | 2.6 / 5.9 / 27.4 | 100 |
| | load_path_eof_analytic | stands | — | 0 (+0.00) | 1 (+0.00) | 2.4 / 3.9 / 14.1 | 100 |
| | load_path_eof_analytic_static | stands | — | 0 (+0.00) | 1 (+0.00) | 3.2 / 6.6 / 60.6 | 100 |
| | load_path_eof_analytic_dynamic | stands | — | 0 (+0.00) | 1 (+0.00) | 2.2 / 2.9 / 5.9 | 100 |
| | load_path_instep_dynamic | stands | — | 0 (+0.00) | 1 (+0.00) | 3.1 / 3.8 / 5.0 | 100 |
| | impact_local | stands | — | 0 (+0.00) | 1 (+0.00) | 2.2 / 2.8 / 3.8 | 100 |
| | blast_gpu | stands | — | 0 (+0.00) | 1 (+0.00) | 2.7 / 3.5 / 6.5 | 100 |
| | blast_gpu_section | stands | — | 0 (+0.00) | 1 (+0.00) | 3.2 / 7.6 / 34.4 | 100 |
| | threshold_ccd | stands | — | 0 (+0.00) | 1 (+0.00) | 2.7 / 6.7 / 29.0 | 100 |
| | impact_local_ccd | stands | — | 0 (+0.00) | 1 (+0.00) | 2.1 / 5.3 / 18.8 | 100 |
| floor_drop_1m (standing, 0 m/s, 1 ms frames) | reference | breaks | — | 100 | 35 | 20.7 / 50.6 / 61.6 | |
| | threshold | **stands** | — | 0 (-6.66) | 2 (-3.58) | 5.5 / 5.9 / 6.1 | 0 |
| | threshold_instep | **stands** | — | 0 (-6.66) | 2 (-3.58) | 5.8 / 6.1 / 11.1 | 0 |
| | load_path | breaks | — | 359 (+1.83) | 199 (+2.47) | 2.9 / 3.4 / 10.6 | 69 |
| | load_path_eof | breaks | — | 359 (+1.83) | 199 (+2.47) | 2.7 / 5.9 / 15.8 | 69 |
| | load_path_eof_analytic | breaks | — | 359 (+1.83) | 199 (+2.47) | 2.7 / 6.2 / 16.9 | 69 |
| | load_path_eof_analytic_static | breaks | — | 359 (+1.83) | 199 (+2.47) | 3.1 / 7.1 / 19.9 | 69 |
| | load_path_eof_analytic_dynamic | breaks | — | 359 (+1.83) | 199 (+2.47) | 2.5 / 2.9 / 9.7 | 69 |
| | load_path_instep_dynamic | breaks | — | 359 (+1.83) | 199 (+2.47) | 3.0 / 4.3 / 12.2 | 69 |
| | impact_local | **stands** | — | 0 (-6.66) | 2 (-3.58) | 5.5 / 5.8 / 10.7 | 0 |
| | blast_gpu | breaks | — | 16 (-2.57) | 6 (-2.36) | 3.3 / 9.2 / 13.5 | 57 |
| | blast_gpu_section | breaks | — | 348 (+1.79) | 188 (+2.39) | 4.3 / 9.3 / 35.4 | 70 |
| | threshold_ccd | **stands** | — | 0 (-6.66) | 2 (-3.58) | 6.2 / 8.4 / 23.0 | 0 |
| | impact_local_ccd | **stands** | — | 0 (-6.66) | 2 (-3.58) | 6.0 / 8.2 / 20.6 | 0 |
| wall_ball_ram (impact, 40 m/s) | reference | through, toppled | 32.3 | 391 | 137 | 407.4 / 1000.9 / 682.5 | |
| | threshold | through, toppled | 37.1 (+4.8) | 414 (+0.08) | 157 (+0.20) | 3.0 / 10.5 / 3.5 | 96 |
| | threshold_instep | through, toppled | 36.6 (+4.3) | 414 (+0.08) | 157 (+0.20) | 3.5 / 8.7 / 5.1 | 97 |
| | load_path | through, toppled | 35.5 (+3.2) | 483 (+0.30) | 195 (+0.51) | 3.3 / 6.2 / 4.9 | 95 |
| | load_path_eof | through, toppled | 37.1 (+4.8) | 414 (+0.08) | 157 (+0.20) | 3.3 / 11.9 / 4.5 | 96 |
| | load_path_eof_analytic | **through, holed** | 14.1 (-18.3) | 36 (-3.41) | 2 (-5.52) | 3.2 / 6.6 / 4.6 | 14 |
| | load_path_eof_analytic_static | **through, holed** | 14.3 (-18.0) | 133 (-1.55) | 7 (-4.11) | 2.7 / 3.8 / 3.2 | 26 |
| | load_path_eof_analytic_dynamic | **through, holed** | 14.3 (-18.0) | 138 (-1.50) | 7 (-4.11) | 2.6 / 4.2 / 3.6 | 26 |
| | load_path_instep_dynamic | through, toppled | 35.5 (+3.1) | 507 (+0.37) | 219 (+0.67) | 3.5 / 10.8 / 13.3 | 95 |
| | impact_local | **through, holed** | 14.1 (-18.3) | 36 (-3.41) | 2 (-5.52) | 2.6 / 6.2 / 4.1 | 14 |
| | blast_gpu | through, toppled | 37.1 (+4.8) | 414 (+0.08) | 157 (+0.20) | 5.1 / 7.1 / 6.0 | 96 |
| | blast_gpu_section | through, toppled | 37.1 (+4.8) | 424 (+0.12) | 162 (+0.24) | 5.7 / 9.3 / 15.1 | 96 |
| | threshold_ccd | through, toppled | 35.8 (+3.5) | 414 (+0.08) | 157 (+0.20) | 3.5 / 10.8 / 4.7 | 97 |
| | impact_local_ccd | **through, holed** | 13.3 (-19.1) | 44 (-3.12) | 5 (-4.52) | 3.1 / 6.9 / 4.7 | 13 |
| wall_row2_ball (impact, 40 m/s) | reference | through, toppled+toppled | 20.5 | 824 | 307 | 1014.1 / 2353.3 / 1519.5 | |
| | threshold | through, toppled+toppled | 37.1 (+16.7) | 828 (+0.01) | 314 (+0.03) | 3.2 / 11.0 / 3.7 | 90 |
| | threshold_instep | through, toppled+toppled | 29.9 (+9.4) | 794 (-0.05) | 298 (-0.04) | 3.4 / 9.6 / 5.7 | 94 |
| | load_path | through, toppled+toppled | 30.4 (+9.9) | 966 (+0.23) | 390 (+0.34) | 3.6 / 12.8 / 7.1 | 92 |
| | load_path_eof | through, toppled+toppled | 37.1 (+16.7) | 828 (+0.01) | 314 (+0.03) | 3.2 / 12.1 / 4.7 | 90 |
| | load_path_eof_analytic | **through, holed+holed** | 9.4 (-11.1) | 374 (-1.14) | 102 (-1.58) | 6.2 / 19.7 / 10.4 | 34 |
| | load_path_eof_analytic_static | **through, holed+holed** | 9.4 (-11.1) | 387 (-1.09) | 76 (-2.00) | 5.8 / 16.9 / 10.2 | 34 |
| | load_path_eof_analytic_dynamic | **through, holed+holed** | 9.4 (-11.1) | 392 (-1.07) | 76 (-2.00) | 5.8 / 14.1 / 10.5 | 34 |
| | load_path_instep_dynamic | through, toppled+toppled | 30.5 (+10.1) | 1012 (+0.30) | 436 (+0.50) | 6.0 / 12.9 / 11.7 | 91 |
| | impact_local | **through, holed+holed** | 9.5 (-11.0) | 149 (-2.46) | 47 (-2.68) | 5.5 / 19.4 / 10.0 | 23 |
| | blast_gpu | through, toppled+toppled | 37.1 (+16.7) | 828 (+0.01) | 314 (+0.03) | 4.9 / 6.8 / 6.4 | 90 |
| | blast_gpu_section | through, toppled+toppled | 37.1 (+16.7) | 838 (+0.02) | 319 (+0.06) | 6.0 / 8.2 / 7.5 | 89 |
| | threshold_ccd | through, toppled+toppled | 32.3 (+11.8) | 828 (+0.01) | 314 (+0.03) | 5.4 / 15.2 / 7.7 | 93 |
| | impact_local_ccd | **through, holed+holed** | 9.5 (-11.0) | 154 (-2.41) | 48 (-2.65) | 6.0 / 11.6 / 11.6 | 23 |
| b5_ball_v10 (impact, 10 m/s) | reference | through, toppled | 9.5 | 423 | 85 | 2723.8 / 3350.1 / 3077.5 | |
| | threshold | **through, holed** | 10.6 (+1.1) | 297 (-0.51) | 101 (+0.25) | 3.2 / 6.9 / 4.2 | 43 |
| | threshold_instep | **through, holed** | 10.5 (+1.0) | 291 (-0.54) | 99 (+0.22) | 3.2 / 7.3 / 6.8 | 43 |
| | load_path | through, toppled | 10.6 (+1.0) | 1741 (+2.04) | 587 (+2.77) | 4.6 / 14.4 / 5.2 | 80 |
| | load_path_eof | **through, holed** | 10.6 (+1.1) | 297 (-0.51) | 101 (+0.25) | 3.3 / 8.0 / 5.5 | 43 |
| | load_path_eof_analytic | **stops, held** | 4.6 (-5.0) | 0 (-8.73) | 1 (-5.43) | 6.3 / 11.5 / 11.5 | 13 |
| | load_path_eof_analytic_static | **stops, toppled** | 4.6 (-5.0) | 1675 (+1.98) | 544 (+2.66) | 4.4 / 32.9 / 6.0 | 21 |
| | load_path_eof_analytic_dynamic | **stops, toppled** | 4.6 (-5.0) | 1448 (+1.77) | 387 (+2.17) | 4.9 / 30.2 / 5.3 | 23 |
| | load_path_instep_dynamic | through, toppled | 10.6 (+1.0) | 1500 (+1.82) | 421 (+2.29) | 7.9 / 29.2 / 13.9 | 82 |
| | impact_local | **stops, held** | 4.6 (-5.0) | 0 (-8.73) | 1 (-5.43) | 2.9 / 4.4 / 4.1 | 13 |
| | blast_gpu | **through, holed** | 10.6 (+1.1) | 297 (-0.51) | 101 (+0.25) | 4.6 / 11.3 / 7.1 | 43 |
| | blast_gpu_section | **through, holed** | 10.6 (+1.1) | 297 (-0.51) | 101 (+0.25) | 6.0 / 6.8 / 7.9 | 43 |
| | threshold_ccd | **through, holed** | 10.4 (+0.9) | 297 (-0.51) | 101 (+0.25) | 3.4 / 10.3 / 5.6 | 44 |
| | impact_local_ccd | **stops, held** | 4.6 (-5.0) | 0 (-8.73) | 1 (-5.43) | 3.2 / 5.5 / 5.5 | 13 |
| b5_ball_v15 (impact, 15 m/s) | reference | through, toppled | 14.1 | 602 | 153 | 2689.6 / 3633.5 / 3208.5 | |
| | threshold | **through, holed** | 15.4 (+1.3) | 497 (-0.28) | 169 (+0.14) | 3.2 / 9.7 / 4.4 | 46 |
| | threshold_instep | **through, holed** | 15.0 (+0.9) | 489 (-0.30) | 169 (+0.14) | 3.7 / 8.6 / 7.1 | 46 |
| | load_path | through, toppled | 15.0 (+0.9) | 1873 (+1.64) | 714 (+2.22) | 4.4 / 12.0 / 5.2 | 85 |
| | load_path_eof | **through, holed** | 15.4 (+1.3) | 497 (-0.28) | 169 (+0.14) | 5.0 / 16.7 / 16.7 | 46 |
| | load_path_eof_analytic | **stops, held** | 4.6 (-9.5) | 0 (-9.24) | 1 (-6.27) | 6.3 / 12.2 / 12.2 | 9 |
| | load_path_eof_analytic_static | **stops, toppled** | 4.6 (-9.5) | 1672 (+1.47) | 544 (+1.82) | 4.4 / 35.0 / 4.7 | 22 |
| | load_path_eof_analytic_dynamic | **stops, toppled** | 4.6 (-9.5) | 1662 (+1.46) | 537 (+1.80) | 4.2 / 30.8 / 4.6 | 22 |
| | load_path_instep_dynamic | through, toppled | 15.0 (+0.9) | 1730 (+1.52) | 578 (+1.91) | 6.3 / 27.6 / 13.0 | 86 |
| | impact_local | **stops, held** | 4.6 (-9.5) | 0 (-9.24) | 1 (-6.27) | 2.6 / 4.4 / 3.9 | 9 |
| | blast_gpu | **through, holed** | 15.4 (+1.3) | 497 (-0.28) | 169 (+0.14) | 4.5 / 10.8 / 7.1 | 46 |
| | blast_gpu_section | **through, holed** | 15.4 (+1.3) | 497 (-0.28) | 169 (+0.14) | 5.7 / 6.9 / 7.0 | 46 |
| | threshold_ccd | **through, holed** | 15.0 (+0.9) | 497 (-0.28) | 169 (+0.14) | 3.7 / 9.8 / 5.6 | 46 |
| | impact_local_ccd | **stops, held** | 4.6 (-9.5) | 0 (-9.24) | 1 (-6.27) | 3.5 / 7.7 / 10.6 | 9 |
| b5_ball_v20 (impact, 20 m/s) | reference | through, toppled | 18.5 | 625 | 154 | 3264.4 / 4132.4 / 3484.8 | |
| | threshold | **through, holed** | 20.4 (+1.9) | 706 (+0.18) | 243 (+0.65) | 3.3 / 9.8 / 3.6 | 46 |
| | threshold_instep | **through, holed** | 20.2 (+1.7) | 700 (+0.16) | 243 (+0.65) | 3.6 / 8.0 / 5.4 | 47 |
| | load_path | through, toppled | 20.2 (+1.7) | 1907 (+1.61) | 748 (+2.27) | 4.1 / 15.7 / 4.7 | 85 |
| | load_path_eof | **through, holed** | 20.4 (+1.9) | 706 (+0.18) | 243 (+0.65) | 3.4 / 9.4 / 5.4 | 46 |
| | load_path_eof_analytic | **through, holed** | 8.4 (-10.1) | 62 (-3.31) | 2 (-5.69) | 3.5 / 11.0 / 12.7 | 12 |
| | load_path_eof_analytic_static | **through, holed** | 8.4 (-10.1) | 645 (+0.05) | 27 (-2.47) | 2.7 / 7.4 / 11.9 | 37 |
| | load_path_eof_analytic_dynamic | through, toppled | 8.4 (-10.1) | 1065 (+0.77) | 206 (+0.42) | 4.4 / 6.6 / 5.6 | 81 |
| | load_path_instep_dynamic | through, toppled | 20.1 (+1.7) | 1844 (+1.56) | 685 (+2.15) | 5.6 / 33.7 / 12.7 | 85 |
| | impact_local | **through, holed** | 8.4 (-10.1) | 62 (-3.31) | 2 (-5.69) | 2.3 / 6.2 / 4.0 | 12 |
| | blast_gpu | **through, holed** | 20.4 (+1.9) | 706 (+0.18) | 243 (+0.65) | 4.6 / 11.6 / 6.2 | 46 |
| | blast_gpu_section | **through, holed** | 20.4 (+1.9) | 706 (+0.18) | 243 (+0.65) | 5.9 / 7.0 / 7.3 | 46 |
| | threshold_ccd | **through, holed** | 20.0 (+1.5) | 706 (+0.18) | 243 (+0.65) | 4.2 / 5.5 / 5.5 | 47 |
| | impact_local_ccd | **through, holed** | 8.1 (-10.4) | 64 (-3.27) | 3 (-5.28) | 3.5 / 7.6 / 6.1 | 12 |
| b5_ball_v30 (impact, 30 m/s) | reference | through, toppled | 27.4 | 717 | 195 | 2875.6 / 3763.4 / 3331.6 | |
| | threshold | **through, holed** | 29.1 (+1.8) | 1159 (+0.69) | 417 (+1.09) | 3.4 / 10.0 / 3.6 | 43 |
| | threshold_instep | **through, holed** | 29.0 (+1.7) | 1155 (+0.69) | 417 (+1.09) | 3.8 / 9.4 / 5.6 | 43 |
| | load_path | through, toppled | 29.0 (+1.6) | 1929 (+1.43) | 770 (+1.98) | 4.1 / 22.1 / 5.1 | 87 |
| | load_path_eof | **through, holed** | 29.1 (+1.8) | 1159 (+0.69) | 417 (+1.09) | 4.0 / 10.8 / 9.0 | 43 |
| | load_path_eof_analytic | **through, holed** | 21.5 (-5.9) | 62 (-3.51) | 2 (-6.03) | 3.7 / 9.9 / 12.9 | 20 |
| | load_path_eof_analytic_static | **through, holed** | 21.4 (-5.9) | 629 (-0.19) | 26 (-2.86) | 4.0 / 7.9 / 9.6 | 43 |
| | load_path_eof_analytic_dynamic | through, toppled | 21.5 (-5.9) | 998 (+0.48) | 167 (-0.22) | 4.7 / 6.5 / 5.8 | 91 |
| | load_path_instep_dynamic | through, toppled | 29.1 (+1.7) | 1934 (+1.43) | 775 (+1.99) | 4.0 / 34.9 / 4.4 | 87 |
| | impact_local | **through, holed** | 21.5 (-5.9) | 62 (-3.51) | 2 (-6.03) | 2.6 / 6.2 / 3.3 | 20 |
| | blast_gpu | **through, holed** | 29.1 (+1.8) | 1159 (+0.69) | 417 (+1.09) | 4.4 / 12.0 / 6.2 | 43 |
| | blast_gpu_section | **through, holed** | 29.1 (+1.8) | 1159 (+0.69) | 417 (+1.09) | 5.6 / 6.9 / 6.9 | 43 |
| | threshold_ccd | **through, holed** | 28.5 (+1.1) | 1159 (+0.69) | 417 (+1.09) | 4.5 / 16.6 / 17.4 | 43 |
| | impact_local_ccd | **stops, holed** | 0.6 (-26.8) | 87 (-3.03) | 12 (-3.91) | 3.2 / 9.1 / 10.8 | 3 |
| b5_ball_v40 (impact, 40 m/s) | reference | through, toppled | 36.4 | 833 | 231 | 3096.3 / 4624.4 / 4225.9 | |
| | threshold | through, toppled | 37.8 (+1.4) | 1614 (+0.95) | 619 (+1.42) | 3.3 / 10.4 / 5.5 | 91 |
| | threshold_instep | through, toppled | 37.3 (+0.9) | 1608 (+0.95) | 615 (+1.41) | 3.8 / 10.3 / 8.2 | 92 |
| | load_path | through, toppled | 37.5 (+1.1) | 1938 (+1.22) | 779 (+1.75) | 4.0 / 16.4 / 4.5 | 89 |
| | load_path_eof | through, toppled | 37.8 (+1.4) | 1614 (+0.95) | 619 (+1.42) | 3.4 / 10.6 / 5.2 | 91 |
| | load_path_eof_analytic | **through, holed** | 31.8 (-4.6) | 62 (-3.73) | 2 (-6.27) | 3.7 / 6.1 / 6.1 | 22 |
| | load_path_eof_analytic_static | **through, holed** | 31.7 (-4.7) | 626 (-0.41) | 25 (-3.16) | 2.6 / 10.2 / 11.8 | 44 |
| | load_path_eof_analytic_dynamic | through, toppled | 31.8 (-4.6) | 853 (+0.03) | 94 (-1.29) | 4.8 / 6.8 / 6.2 | 97 |
| | load_path_instep_dynamic | through, toppled | 37.5 (+1.1) | 1948 (+1.22) | 789 (+1.77) | 3.8 / 35.3 / 4.1 | 89 |
| | impact_local | **through, holed** | 31.8 (-4.6) | 62 (-3.73) | 2 (-6.27) | 2.6 / 5.6 / 3.7 | 22 |
| | blast_gpu | through, toppled | 37.8 (+1.4) | 1614 (+0.95) | 619 (+1.42) | 4.6 / 14.7 / 6.5 | 91 |
| | blast_gpu_section | through, toppled | 37.8 (+1.4) | 1614 (+0.95) | 619 (+1.42) | 7.0 / 8.6 / 9.4 | 91 |
| | threshold_ccd | through, toppled | 37.0 (+0.6) | 1614 (+0.95) | 619 (+1.42) | 4.7 / 11.4 / 9.3 | 92 |
| | impact_local_ccd | **through, holed** | 2.9 (-33.5) | 72 (-3.51) | 6 (-5.05) | 5.9 / 10.7 / 16.7 | 4 |
| house_ball_ram (impact, 12 m/s) | reference | stops, holed | 6.4 | 215 | 51 | 9142.9 / 9643.1 / 9706.2 | |
| | threshold | **stops, held** | 4.4 (-2.0) | 18 (-3.51) | 1 (-4.70) | 3.8 / 8.4 / 8.7 | 21 |
| | threshold_instep | **stops, held** | 4.0 (-2.4) | 20 (-3.36) | 1 (-4.70) | 2.9 / 5.8 / 5.4 | 20 |
| | load_path | stops, holed | 6.7 (+0.3) | 669 (+1.63) | 171 (+1.73) | 3.8 / 12.1 / 10.0 | 86 |
| | load_path_eof | stops, holed | 4.4 (-2.0) | 95 (-1.17) | 18 (-1.45) | 3.9 / 6.9 / 7.0 | 86 |
| | load_path_eof_analytic | **stops, held** | 4.2 (-2.2) | 0 (-7.75) | 1 (-4.70) | 5.3 / 11.4 / 11.6 | 20 |
| | load_path_eof_analytic_static | **stops, held** | 4.2 (-2.2) | 12 (-4.05) | 1 (-4.70) | 2.3 / 20.5 / 2.9 | 20 |
| | load_path_eof_analytic_dynamic | **stops, held** | 4.2 (-2.2) | 31 (-2.75) | 1 (-4.70) | 2.2 / 22.3 / 3.0 | 22 |
| | load_path_instep_dynamic | stops, holed | 6.4 (-0.1) | 393 (+0.87) | 84 (+0.71) | 3.5 / 20.5 / 12.7 | 93 |
| | impact_local | **stops, held** | 4.2 (-2.2) | 0 (-7.75) | 1 (-4.70) | 3.0 / 4.6 / 4.1 | 20 |
| | blast_gpu | stops, holed | 4.4 (-2.0) | 152 (-0.50) | 24 (-1.06) | 4.3 / 7.9 / 8.7 | 92 |
| | blast_gpu_section | stops, holed | 4.4 (-2.0) | 514 (+1.25) | 104 (+1.01) | 7.1 / 9.5 / 10.1 | 85 |
| | threshold_ccd | **stops, held** | 4.2 (-2.3) | 20 (-3.36) | 1 (-4.70) | 3.0 / 5.4 / 4.6 | 20 |
| | impact_local_ccd | **stops, held** | 4.2 (-2.2) | 0 (-7.75) | 1 (-4.70) | 2.9 / 5.4 / 4.2 | 20 |
| house_ball_v60 (impact, 60 m/s) | reference | stops, holed | 4.7 | 213 | 49 | 12745.0 / 13296.6 / 13343.7 | |
| | threshold | **through, held** | 18.6 (+14.0) | 38 (-2.46) | 1 (-4.64) | 3.0 / 4.3 / 4.1 | 24 |
| | threshold_instep | stops, holed | 4.6 (-0.1) | 25 (-3.04) | 2 (-4.06) | 3.6 / 6.0 / 5.4 | 75 |
| | load_path | stops, holed | 4.4 (-0.3) | 601 (+1.49) | 146 (+1.56) | 3.9 / 12.0 / 4.9 | 87 |
| | load_path_eof | **through, holed** | 18.6 (+14.0) | 109 (-0.96) | 20 (-1.25) | 4.2 / 6.8 / 7.7 | 36 |
| | load_path_eof_analytic | **stops, held** | 4.6 (-0.1) | 0 (-7.74) | 1 (-4.64) | 6.4 / 10.3 / 10.3 | 25 |
| | load_path_eof_analytic_static | **stops, held** | 4.6 (-0.1) | 24 (-3.10) | 1 (-4.64) | 2.4 / 20.0 / 6.0 | 25 |
| | load_path_eof_analytic_dynamic | **stops, held** | 4.6 (-0.1) | 36 (-2.53) | 2 (-4.06) | 2.4 / 21.1 / 14.5 | 29 |
| | load_path_instep_dynamic | stops, holed | 4.3 (-0.4) | 51 (-2.04) | 2 (-4.06) | 2.7 / 21.5 / 3.0 | 83 |
| | impact_local | **stops, held** | 4.6 (-0.1) | 0 (-7.74) | 1 (-4.64) | 2.9 / 4.5 / 5.0 | 25 |
| | blast_gpu | **through, holed** | 18.6 (+14.0) | 258 (+0.28) | 49 (+0.00) | 4.7 / 7.9 / 9.2 | 42 |
| | blast_gpu_section | **through, toppled** | 18.6 (+14.0) | 627 (+1.55) | 151 (+1.60) | 5.5 / 7.5 / 7.8 | 31 |
| | threshold_ccd | **stops, held** | 4.3 (-0.4) | 18 (-3.49) | 1 (-4.64) | 2.7 / 6.1 / 3.8 | 25 |
| | impact_local_ccd | **stops, held** | 4.4 (-0.2) | 0 (-7.74) | 1 (-4.64) | 3.0 / 6.3 / 4.6 | 25 |
| house_heavy_ram_v5 (impact, 5 m/s) | reference | stops, holed | 4.1 | 225 | 51 | 12037.1 / 12621.7 / 12654.8 | |
| | threshold | **stops, held** | 4.7 (+0.6) | 26 (-3.07) | 1 (-4.70) | 3.2 / 4.1 / 4.1 | 22 |
| | threshold_instep | **stops, held** | 4.4 (+0.3) | 20 (-3.43) | 1 (-4.70) | 3.7 / 5.5 / 5.5 | 23 |
| | load_path | stops, holed | 3.5 (-0.6) | 525 (+1.22) | 119 (+1.21) | 4.0 / 7.8 / 13.5 | 87 |
| | load_path_eof | stops, holed | 4.6 (+0.4) | 133 (-0.75) | 28 (-0.84) | 4.3 / 6.9 / 11.2 | 91 |
| | load_path_eof_analytic | **stops, held** | 3.4 (-0.7) | 0 (-7.82) | 1 (-4.70) | 3.8 / 5.7 / 5.4 | 22 |
| | load_path_eof_analytic_static | stops, holed | 3.4 (-0.7) | 494 (+1.13) | 100 (+0.96) | 4.5 / 23.6 / 23.8 | 87 |
| | load_path_eof_analytic_dynamic | stops, holed | 3.4 (-0.7) | 488 (+1.11) | 105 (+1.03) | 4.3 / 20.5 / 20.6 | 87 |
| | load_path_instep_dynamic | stops, holed | 1.7 (-2.4) | 566 (+1.33) | 134 (+1.38) | 3.6 / 14.5 / 17.9 | 77 |
| | impact_local | **stops, held** | 3.4 (-0.7) | 0 (-7.82) | 1 (-4.70) | 2.8 / 4.0 / 3.9 | 22 |
| | blast_gpu | stops, holed | 4.5 (+0.4) | 165 (-0.45) | 30 (-0.75) | 4.6 / 7.2 / 7.7 | 94 |
| | blast_gpu_section | **stops, toppled** | 4.7 (+0.6) | 612 (+1.44) | 135 (+1.39) | 5.7 / 7.3 / 7.3 | 35 |
| | threshold_ccd | **stops, held** | 4.9 (+0.8) | 26 (-3.07) | 1 (-4.70) | 2.7 / 5.2 / 3.5 | 21 |
| | impact_local_ccd | **stops, held** | 3.4 (-0.7) | 0 (-7.82) | 1 (-4.70) | 3.1 / 5.8 / 5.4 | 22 |
| tall_wall_ball_v25 (impact, 25 m/s) | reference | through, toppled | 4.2 | 482 | 55 | 11284.8 / 11857.1 / 12012.0 | |
| | threshold | **through, holed** | 20.4 (+16.2) | 79 (-2.59) | 21 (-1.35) | 3.2 / 8.5 / 3.7 | 12 |
| | threshold_instep | **through, holed** | 6.1 (+1.9) | 79 (-2.59) | 21 (-1.35) | 3.1 / 8.7 / 4.7 | 26 |
| | load_path | **stops, holed** | 3.5 (-0.7) | 1332 (+1.46) | 67 (+0.28) | 3.7 / 34.8 / 4.1 | 37 |
| | load_path_eof | **through, holed** | 20.4 (+16.2) | 79 (-2.59) | 21 (-1.35) | 4.1 / 10.6 / 11.5 | 12 |
| | load_path_eof_analytic | **stops, held** | 4.7 (+0.5) | 0 (-8.92) | 1 (-4.81) | 6.2 / 7.2 / 6.8 | 24 |
| | load_path_eof_analytic_static | **stops, toppled** | 4.7 (+0.5) | 1505 (+1.64) | 111 (+1.00) | 5.4 / 12.0 / 12.0 | 36 |
| | load_path_eof_analytic_dynamic | **stops, held** | 4.7 (+0.5) | 355 (-0.44) | 1 (-4.81) | 2.3 / 3.3 / 3.6 | 46 |
| | load_path_instep_dynamic | through, toppled | 11.5 (+7.3) | 1520 (+1.65) | 375 (+2.75) | 5.5 / 89.0 / 6.7 | 79 |
| | impact_local | **stops, held** | 4.7 (+0.5) | 0 (-8.92) | 1 (-4.81) | 3.0 / 4.5 / 4.4 | 24 |
| | blast_gpu | **through, holed** | 20.4 (+16.2) | 79 (-2.59) | 21 (-1.35) | 6.2 / 10.0 / 7.8 | 12 |
| | blast_gpu_section | **through, holed** | 20.4 (+16.2) | 79 (-2.59) | 21 (-1.35) | 6.6 / 10.5 / 7.7 | 12 |
| | threshold_ccd | **through, holed** | 11.8 (+7.6) | 80 (-2.58) | 22 (-1.28) | 3.5 / 12.9 / 7.1 | 21 |
| | impact_local_ccd | **stops, held** | 4.7 (+0.5) | 0 (-8.92) | 1 (-4.81) | 2.9 / 5.3 / 5.3 | 24 |
| tall_wall_ball_v75 (impact, 75 m/s) | reference | through, toppled | 23.2 | 695 | 140 | 9094.8 / 9990.6 / 10642.4 | |
| | threshold | **through, holed** | 75.2 (+51.9) | 364 (-0.93) | 113 (-0.31) | 3.3 / 8.2 / 4.6 | 25 |
| | threshold_instep | **through, holed** | 40.8 (+17.6) | 364 (-0.93) | 113 (-0.31) | 3.7 / 7.6 / 5.1 | 36 |
| | load_path | through, toppled | 41.7 (+18.4) | 3328 (+2.26) | 1018 (+2.85) | 7.2 / 34.3 / 8.6 | 75 |
| | load_path_eof | **through, holed** | 75.2 (+51.9) | 364 (-0.93) | 113 (-0.31) | 4.3 / 9.9 / 7.9 | 25 |
| | load_path_eof_analytic | **stops, holed** | 4.7 (-18.5) | 68 (-3.33) | 6 (-4.33) | 5.8 / 9.6 / 8.7 | 19 |
| | load_path_eof_analytic_static | **stops, toppled** | 4.7 (-18.5) | 1516 (+1.12) | 106 (-0.40) | 4.8 / 6.8 / 5.9 | 34 |
| | load_path_eof_analytic_dynamic | **stops, holed** | 4.7 (-18.5) | 972 (+0.48) | 26 (-2.38) | 4.1 / 5.0 / 5.2 | 40 |
| | load_path_instep_dynamic | through, toppled | 27.1 (+3.9) | 2868 (+2.04) | 659 (+2.23) | 6.9 / 89.3 / 7.8 | 82 |
| | impact_local | **stops, holed** | 4.7 (-18.5) | 68 (-3.33) | 6 (-4.33) | 3.1 / 8.1 / 4.2 | 19 |
| | blast_gpu | **through, holed** | 75.2 (+51.9) | 364 (-0.93) | 113 (-0.31) | 6.5 / 9.7 / 8.0 | 25 |
| | blast_gpu_section | **through, holed** | 75.2 (+51.9) | 364 (-0.93) | 113 (-0.31) | 6.5 / 15.9 / 17.1 | 25 |
| | threshold_ccd | **through, holed** | 55.6 (+32.4) | 364 (-0.93) | 113 (-0.31) | 3.8 / 11.1 / 8.1 | 31 |
| | impact_local_ccd | **stops, holed** | 4.7 (-18.5) | 68 (-3.33) | 6 (-4.33) | 3.8 / 10.5 / 10.5 | 19 |
| wall_glance45_v60 (impact, 60 m/s) | reference | through, toppled | 27.0 | 626 | 140 | 3667.7 / 4593.3 / 4421.0 | |
| | threshold | **through, holed** | 60.2 (+33.2) | 260 (-1.26) | 82 (-0.76) | 3.2 / 8.6 / 3.9 | 26 |
| | threshold_instep | **stops, holed** | 1.8 (-25.3) | 169 (-1.88) | 51 (-1.44) | 3.3 / 7.9 / 5.9 | 24 |
| | load_path | through, toppled | 23.2 (-3.9) | 1808 (+1.53) | 652 (+2.21) | 5.0 / 18.3 / 6.1 | 86 |
| | load_path_eof | **through, holed** | 60.2 (+33.2) | 260 (-1.26) | 82 (-0.76) | 6.2 / 14.1 / 15.0 | 26 |
| | load_path_eof_analytic | **stops, holed** | 4.6 (-22.4) | 66 (-3.23) | 2 (-5.55) | 3.9 / 8.2 / 5.6 | 16 |
| | load_path_eof_analytic_static | **stops, toppled** | 4.6 (-22.4) | 691 (+0.14) | 62 (-1.16) | 4.7 / 35.5 / 5.3 | 39 |
| | load_path_eof_analytic_dynamic | **stops, holed** | 4.6 (-22.4) | 384 (-0.70) | 5 (-4.55) | 3.7 / 28.9 / 5.4 | 35 |
| | load_path_instep_dynamic | **stops, holed** | 4.2 (-22.8) | 339 (-0.88) | 3 (-5.14) | 2.6 / 30.6 / 2.9 | 33 |
| | impact_local | **stops, holed** | 4.6 (-22.4) | 66 (-3.23) | 2 (-5.55) | 3.0 / 7.2 / 3.7 | 16 |
| | blast_gpu | **through, holed** | 60.2 (+33.2) | 260 (-1.26) | 82 (-0.76) | 7.8 / 20.0 / 20.0 | 26 |
| | blast_gpu_section | **through, holed** | 60.2 (+33.2) | 260 (-1.26) | 82 (-0.76) | 5.2 / 15.5 / 15.5 | 26 |
| | threshold_ccd | **through, holed** | 21.4 (-5.6) | 357 (-0.81) | 114 (-0.29) | 4.3 / 11.4 / 14.0 | 41 |
| | impact_local_ccd | **stops, holed** | 4.6 (-22.4) | 66 (-3.23) | 2 (-5.55) | 3.4 / 4.9 / 4.9 | 16 |

## What changed since the second edition

- Impact scenes: the nine box rams (b5 at 10 to 40 m/s, wall_ram, wall_ram_late,
  wall_row2_late, house_ram) left the score (appendix); 13 sphere scenes came in (the
  impacts set). The 3 ball shots stay.
- The impact class is passage and damage where both lines carry a damage class; the shots
  set's references were rerun to carry it (same digests). The three ball shots' scores
  changed with it: e.g. `load_path` on wall_shot_spall goes from 73 to 23, its 356 bonds
  toppling the wall where the reference holes it.
- Standing: unchanged (same digests, same references).
- Frame time: not comparable (top of the page).

## Reading it

- **Standing loads** (unchanged): the load path (every `load_path*` row) gets all 10
  standing classes; the threshold rule, `impact_local` and the TOI CCD rows break nothing
  (6 of 10); `blast_gpu` misses both weighted plates; `blast_gpu_section` breaks the plates
  but also 13 mortar joints of the idle house, which the reference and the load path's own
  twin hold (`findings/blast-gpu-standing-loads.md`, addendum: the section-bending option
  moves the solver's wrench from the chunk-centre midpoint to the bond's centroid, and on the
  house's large chunks with small off-centre joints that transfer alone exceeds mortar's
  tension; its fix is the solver's, not taken here).
- **Impacts, which strike handling to pair with the load path.** What the 16 scenes support:
  - **In-step contact fracture** (`load_path`, the profile's default; and
    `load_path_instep_dynamic`) is the only pairing that gets the damage right on the rams and
    the city-scale hits: 12 of 16 classes each, all 8 like-for-like rams (b5 toppled at
    every speed as the reference and b5's own `failure_mode` say, both free walls, the house
    holed) and 4 of 5 city hits (both house hits holed, the tall wall at 75 m/s toppled, the
    glancing hit through and toppled for `load_path`; the tall wall at 25 m/s for
    `load_path_instep_dynamic`). Impact scores 73 and 74, the highest; their exit speeds are
    within 2.5 m/s of the reference's on b5 and the houses.
  - Its cost in accuracy: it breaks 2 to 5 times the reference's bonds (b5 1741 to 1938
    against 423 to 833; the house 393 to 669 against 215; the tall wall 1332 to 3328 against
    482 to 695), and on the three fast ball shots it topples the 0.2 m walls (356 to 473
    bonds) where the reference holes them (74 to 291), so it gets none of the three ball
    shots' damage right.
  - The dynamic impact response on top of the in-step fracture changes little (74 against
    73: it misses the glancing hit instead of the slow tall-wall hit, and breaks 51 bonds in
    house_ball_v60 against the reference's 213 where `load_path` breaks 601).
  - **End-of-frame prediction with the Hertz rule** (`load_path_eof`): with the start rule
    the strike is now seen (no ram passes untouched), and passage is right on 15 of 16, but
    damage on only 7: it holes b5 at 10 to 30 m/s and both tall walls where the reference
    topples them, and a fast ball keeps its full speed after the strike (100 and 250 m/s
    shots, the 75 m/s tall wall, the 60 m/s glancing ball, 18.6 m/s out of the house where the
    reference's ball stops). Impact 52. It is close to the reference on bonds where it holes
    (b5 at 10 m/s: 297 against 423).
  - **The analytic strike** (`load_path_eof_analytic*`, `impact_local*`): the lowest impact
    scores (20 to 51). It stops balls and rams the reference passes, breaks nothing at all on
    b5 at 10 and 15 m/s (0 bonds against 423 and 602), and gets 0 of 8 like-for-like classes
    without the structural response. The dynamic structural response lifts it to 51 (b5 at
    20 to 40 m/s toppled, as the reference), still with the wrong passage on 7 scenes. It is
    the best of all rows on the 250 m/s perforation (through, holed, 28 to 69 bonds against
    89), where the in-step rows topple the wall.
  - The threshold rule (end of frame, in-step, or with TOI CCD shots) and both `blast_gpu`
    rows score 43 to 53; their damage is right on 4 to 7 of 16.
  - So the data supports pairing the load path with the **in-step contact fracture**, with
    or without the dynamic impact response, over end-of-frame Hertz prediction and over the
    analytic strike, for the class of damage a city cares about (holed, toppled or held), on
    walls and on the one house tested. It does not support it on bond counts (2 to 5 times
    high) or on small fast projectiles through thin walls (it topples them).
- **What it still does not support:**
  - Most reference outcomes have no oracle outside stress-ref: only b5's push-over (with a
    box ram at 10 m/s) agrees with OpenCourant. Open in the reference: b5 at 40 m/s
    (OpenCourant pushes over, the explicit reference punches a hole; the reference here says
    toppled, and every row but the analytic ones agrees with it) and at 2 m/s (not in this
    set); the 100 m/s ball passing wall_shot_spall against stress-ref's own analytic
    ballistic limit of about 151 m/s (every in-step row and the end-of-frame rows agree with
    the passage, the analytic rows follow the limit and stop it). The rows that depend on
    those two disagreements are b5_ball_v40 and wall_shot_spall.
  - Sphere strikers only. A car, a box ram or a falling slab as a striker needs the fracture
    world's strike prediction and shot bodies to take other shapes (not done).
  - One house pack, one wall material (the oracle's concrete), 0.5 s per impact: what
    happens after (a toppled wall landing, a holed house settling) is not scored.
  - Bond counts can be 4 times off where the class matches; fragments are not scored.
  - Frame time: not measured cleanly in this edition, and nothing was run at the 10,000-body
    scale.
  - Lost supports and scene loads (b4, b8, the arch without its keystone, supports one by
    one, the house's settlement and roof load) are still not scored; what it would take is in
    `engine/stress-oracle/findings/lost-support-in-the-fracture-world.md`.

## The second edition's `load_path_eof` frame time (11.3 to 11.9 ms on the ball shots)

The second edition reported `load_path_eof`'s steady frame on the three ball shots at 11.3 to
11.9 ms where the first edition measured 3.7 to 4.4 ms with the same digests. It does not
reproduce, and the committed frames point to interference, not a code change:

- In the second edition's run (commit `85ec35333`, `runs/load_path_eof.jsonl`) the slow frames
  are isolated single frames of 8 to 15 ms among frames of 2.7 to 4.5 ms, at different frame
  numbers in each repeat (wall_shot_spall: frames 4 and 12 of repeat 0, none in repeat 1,
  frames 5 and 10 of repeat 2), on runs whose digests are identical. Deterministic work that
  is identical in every repeat does not produce spikes that move between repeats.
- The same calls at this branch's `01cf3132e`-based build, `--set shots --repeats 3`, run twice
  on 2026-11-28 with the GPU lock free and no other `stress_bench` running: the same digests,
  and worst frames after the first 5 of 2.9 to 4.8 ms on the three ball shots (6 repeats each).
- So it is not the `--set`/`--repeats` path (the same flags), not a regression that is still
  in the code (it does not reproduce at a later commit with every merged change), and most
  likely another GPU or CPU job during that one call (the lock does not keep unlocked users,
  such as a browser's GPU process, off the GPU). The second edition's binary
  (`14823f16d`) was not rebuilt to rule out a regression that a later commit undid; nothing
  suggests one.

```bash
python3 engine/scripts/with-gpu-lock.py --limit 240 -- env RUBBLE_GPU_LOCK=0 \
  engine/stress-oracle/target/release/examples/stress_bench --solver fracture-gpu \
  --config load_path --contact-fracture off --set shots --repeats 3      # twice
```

## What the harness cannot set or did not measure

- **Scheduled events and scene loads** (support and chunk removal, line, floor and roof
  loads): `ThresholdWorld` applies neither, and `stress_bench` refuses such a scene for
  fracture-gpu. The design note `findings/lost-support-in-the-fracture-world.md` lists what
  the reference does, what exists (host bond breaks, crushing's parking, vibe-land's solver's
  per-frame chunk loads) and the three host APIs a faithful removal needs.
- **Strikers other than spheres** (above).
- **Clean frame times** (top of the page).
- `blast_gpu`'s 16 bonds on the floor drop and its bonds on the houses were not looked at.
- The first edition's caveats still hold: `STRESS_FRACTURE_STRIKE=analytic` with
  `--config load_path` alone is the same as `load_path`; crushing (`--crush on`) fails on these
  scenes' concrete (no crush parameters); the World API's options (`StrengthModel`,
  `DestructibleDef::support_loss`, `StrikeRule`) are not reachable from this bench.
- stress-rubble's `tests/contact_fracture.rs` does not compile on this branch (pre-existing,
  not touched).

## Appendix: the second edition's box-ram rows (confounded, not scored)

Measured on 2026-11-28 at commit `14823f16d` (the second edition; runs in
`destruction-scorecard/runs/`, references `reference/accuracy__*.json`). **Confounded**: the
fracture world launched each box ram as a sphere of its smallest half extent while the
reference used the box, and each ram started within a frame's travel of its wall, so an
end-of-frame prediction could not see the strike (0 bonds on `wall_ram` for every
end-of-frame row). Passage only (these lines carry no damage class). Kept as measured.

| Scene | Model | Outcome | Exit m/s (error) | Bonds (log2) | Fragments (log2) | Frame ms median / p95 / worst after 5 | Score |
|---|---|---|---|---|---|---|---|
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

## B2 CPU addendum · compressed joints after a breach

This 2026-12-18 investigation concerns the explicit `stress-ref` CPU reference.
It does not change the historical GPU scores above. **B2 remains open.**

The held-out wall is 2.76 m tall, with a tied lintel above two lanes. A 1,000 kg
ram strikes the left lane at 24 m/s. The player tries to cross at 400–800 ms
and again at 2,600–3,000 ms. A separate geometry check reconstructs the support
graph and tests independent loose blocks at recorded poses from 400 ms onward.
The largest translation needed to separate two blocks and the deepest centre
inside a neighbour can occur on different pairs. The reader samples every
millisecond during each attempt and every 50 ms between attempts.

| Historical contact method at `9775bd62c` | Player attempts | Peak box overlap | Deepest centre intrusion | Contact dissipation through 3 s |
|---|---|---|---|---|
| Default | Clear, then blocked by 33 at 2,940 ms | 207.76 mm, 15 and 33 at 637 ms | 69.04 mm, 31 into 26 at 2,915 ms | 300.08 kJ |
| Finite crush on fresh pairs only | Both clear | 213.70 mm, 22 and 28 at 2,300 ms | 90.26 mm, 22 into 28 at 2,300 ms | 297.25 kJ |

The fresh-pair change reduced the overlap of 15 and 33 at 637 ms to 1.69 mm.
It left a failure in a different pair. The joint between 22 and 28 was broken
by 10 ms. Their recorded overlap reached 22.57 mm at 400 ms and 111.04 mm at
2,000 ms. Their first recorded separation was at 2,919 ms. An exemption
lasting until separation can therefore leave the entire crossing unprotected.
The lintel stayed supported in both runs. The work totals include the fall
under gravity after the initial 288 kJ strike.

### Component checks for the revised opt-in method

The finite crush law now carries the joint's permanent indentation into
contact. A rocking edge can close on a wedge. Use the original joint area
times the material's crush travel as a limit on the volume of overlap during
surface collapse. When that limit is reached, further compression loads the
elastic bulk. A smaller patch cannot reset an exhausted surface during the
same contact. This is a model for the compressed layer. It does not resolve
individual concrete chips or track wear across separation and a fresh strike.

- In the [press test](../../stress-oracle/crates/stress-ref/tests/crushed_contact.rs),
  two 200 mm concrete cubes start bonded. The bottom is fixed. Normal loading
  breaks the joint at 1.335 mm travel. The predicted fracture travel is
  `2 Gc / fc = 1.333 mm` and the joint dissipates `Gc A = 800 J`.
  The old exemption allowed more than 4 mm travel by 1.2952 ms.
- With the revised method, 45 and 7.5 MPa holds give 1.632 and 1.385 mm total
  closure. Both the support reaction and an independent integral of the
  compressed square sections match the applied force within 0.1% over the
  final 0.5 ms of each hold. At 45 MPa again, the original 1.632 mm
  closure returns and the joint's fracture work stays at 800 J. The damped
  contact reports 1,482.08 J of dissipation over the 12 ms press cycle.
  Set `RUBBLE_LAB_OUT` to a fresh absolute directory on the first command
  below to save a self-contained replay in `index.html` and the force,
  travel and energy samples in `press.json`.
- A triangular wedge of width `L`, depth `h` and slope `s` has volume
  `L h² / (2s)`. The [rocking test](../../stress-oracle/crates/stress-ref/src/world.rs)
  checks the onset of bulk resistance within one depth increment and reloads
  the same edge. Simply limiting the deepest corner to the axial travel
  failed the high-pressure panel calibration. Its fragment speed was
  2.052 m/s. The area-aware method gave 2.653 m/s against 3.453 m/s in
  OpenCourant, within the existing 30% band.

Run the short checks from `engine/`.

```sh
export CARGO_PROFILE_TEST_DEBUG=0 CARGO_INCREMENTAL=0
cargo test --locked --offline --manifest-path stress-oracle/Cargo.toml -p stress-ref --test crushed_contact -- --nocapture
cargo test --locked --offline --manifest-path stress-oracle/Cargo.toml -p stress-ref --lib a_rocking_edge_has_one_finite_crush_budget
STRESS_METHODS=finite_surface_crush cargo test --locked --offline --manifest-path stress-oracle/Cargo.toml -p stress-ref --test goldens pressure_panel_matches_opencourant -- --nocapture
```

To reproduce the historical table use revision `9775bd62c` and the
[single-lane trace command](../v1-acceptance.md#compressed-joints-after-failure)
in separate output directories with `STRESS_METHODS` unset and with
`STRESS_METHODS=finite_surface_crush`. Use the reader's `--json` option for
the deepest centre. Repeat on the new revision to assess the revised method.
The full wall and the complete B2 controls have yet to qualify this change.

### B2 · the first crossing with finite-volume bearing

A rotating block can rock back onto a larger part of an already crushed
joint. A single indentation depth remembered from the corner can then let
the whole face sink. Both 3 s shots with `finite_surface_crush` cleared both
crossings, but the worst broken joints ended at about 4.9 mm and 4.8 mm
of overlap volume divided by original area. The concrete has only
1.333 mm of permanent crush travel. Any additional compression needs
elastic work. The opt-in [volume bearing law](../../stress-oracle/crates/stress-ref/src/world_crush.rs)
adds resistance when the existing contact field cannot supply that work.
It preserves the closure already present at fracture and takes the greater
of the two stored energies to avoid double counting.

**Run the short mechanical check first.** The [loaded wall test](../../stress-oracle/crates/stress-ref/tests/wall_lanes.rs)
uses the actual 2.76 m wall and both 24 m/s strikes. It follows blocks
21 and 27 on the left shot and 20 and 26 on the mirror. It checks 81–100 ms,
when the missing resistance already shows up. The [reader](../../stress-oracle/crates/stress-ref/tests/wall_lanes/volume.rs)
uses the stronger of two lower bounds on volume when the forces were
evaluated. The first shrinks each isolated box by the maximum substep
motion. The second accounts for translation exactly and bounds the error
of estimating the start orientation from the final spin. This avoids
mistaking motion of both blocks together for a gap at their joint.
The transported-box test checks every corner against a known starting
pose under constant angular momentum. Given overlap volume V, original
area A, travel d, block diagonal L and plane-strain modulus E′, uniform
compression requires at least
`½ (E′ A / L) max(V/A − d, 0)²` joules. A single joint cannot require
more than the elastic energy stored by **all** contacts combined.

Surface-only bearing exceeded the available energy by up to 1,907 J on
the left and 3,550 J on the right. The earlier bound alone detected
1,838 and 3,469 J. Volume bearing passed all 40 samples
and exercised the bulk on both sides. This necessary condition catches
gross sinking. The isolated [loaded and freely rotating cases](../../stress-oracle/crates/stress-ref/src/world_crush_settlement.rs)
check reaction and recovery more directly. The unchanged OpenCourant pressure
panel calibration passed all eight low and high load checks. High-load
fragment speed was 2.843 m/s versus 3.453 m/s, a 17.67% difference.
The previous volume method at `cc69e5ff5` gave 2.663 m/s. Peak centre
displacement error increased from 7.80% to 14.22% on that same high load.

| CPU method and lane | Mean closure of tracked joint at 800 ms | Peak loose box overlap, 400–800 ms | Contact dissipation through 800 ms |
|---|---:|---:|---:|
| Surface · left | 2.898 mm | 10.540 mm | 277.28 kJ |
| Volume at `cc69e5ff5` · left | 1.334 mm | 7.603 mm | 272.52 kJ |
| Surface · right | 3.629 mm | 7.574 mm | 273.49 kJ |
| Volume at `cc69e5ff5` · right | 1.336 mm | 5.270 mm | 269.93 kJ |
| Volume with rocking coupling · left | 1.334 mm | 12.721 mm | 267.37 kJ |
| Volume with rocking coupling · right | 1.339 mm | 10.744 mm | 267.38 kJ |

In all six runs through 800 ms, the player cleared all 400 movement intervals, the
adjacent lane stayed blocked and the lintel stayed supported. No sampled
loose centre entered another loose component. Peak overlap is the shortest
translation separating a pair, including compressed corners. Its worst
pair can differ from the tracked bed joint.

Both corrected shots had a minimum separating-axis margin of 20 mm. Corner overlap
**increased**. At the left peak (24 and 30, 648 ms), overlap volume divided
by original area was 1.190 mm. At the right peak (29 and 35, 647 ms) it
was 1.339 mm. The revised left shot retained eleven supported wall blocks
above ground. The right retained just the six lintel blocks. A
blocked adjacent lane can consist of loose debris. At 800 ms the two
corrected runs still had 21.83 and 21.38 kJ of kinetic energy. **Settlement and the
second crossing remain unverified for this method.** The other wall
heights, weak and overload controls, and production backends still need
the same checks before adopting a default.

Run from `engine/`. The first command after setup compares both methods
in one run. The trace commands record only the first crossing. Repeat
with `finite_surface_crush` and a fresh directory to compare. For existing
3 s traces the same reader accepts `lintel.json` and `lintel-right.json`.

```sh
export CARGO_INCREMENTAL=0
cargo test --release --locked --offline --manifest-path stress-oracle/Cargo.toml -p stress-ref --test wall_lanes loaded_bearing_early -- --ignored --nocapture
STRESS_METHODS=finite_volume_crush cargo test --release --locked --offline --manifest-path stress-oracle/Cargo.toml -p stress-ref --test goldens pressure_panel_matches_opencourant -- --nocapture
mkdir -p out
export RUBBLE_LAB_OUT="$(mktemp -d "$PWD/out/b2-bearing-XXXXXXXX")"
STRESS_METHODS=finite_volume_crush cargo test --release --locked --offline --manifest-path stress-oracle/Cargo.toml -p stress-ref --test wall_lanes first_bearing_ -- --ignored --test-threads=2 --nocapture
cargo test --release --locked --offline --manifest-path stress-oracle/Cargo.toml -p stress-ref --test wall_lanes measure_first_crossings -- --ignored --nocapture
for trace in "$RUBBLE_LAB_OUT"/first-*.json; do
  python3 -B tools/acceptance/debris.py "$trace" --json
done
```

### B2 · rocking and late motion

The [tilted release](../../stress-oracle/crates/stress-ref/src/world_crush_settlement.rs)
starts with a broken, inclined joint under its own weight. At `a6662982e`
the gravity work bound held for all 300,000 steps. During 2.6–3.0 s, the
centre moved at most 0.01790 mm from its first position in the window.
The relative vertical reaction error was at most 1.97 × 10⁻⁷. The
block still rolled. Peak centre speed was
0.0600 mm/s against the 0.001477 mm/s guard used for this block
(0.1% of its elastic displacement times natural angular frequency).
**The late speed check failed.** The run dissipated 2.208 J in contact.
The three-second test is explicit and writes `rocking.json` before the
settlement assertions when given a fresh `RUBBLE_LAB_OUT` directory.

One independent defect emerged from this investigation. The overlap in a
tipped joint is wedge-shaped. Its volume centre lies one third of the
way along the wedge, but the centre of the rectangular pressure patch
lies halfway along. A uniform normal dashpot load must therefore also
apply a torque. Integrating velocity over the patch requires the same
offset in the net force from rotation. At `a4da96428` failed joints in
`finite_volume_crush` use both terms. The default method is unchanged.

The [wedge test](../../stress-oracle/crates/stress-ref/src/world_crush_wedge.rs)
integrates force, moment and dissipated work analytically. At 0.2 m/s
closing speed with a 300 × 200 mm patch, the previously missing moment
is 33.378 N·m. Mirroring the wedge reverses the sign and a symmetric
footprint gives zero. Pure rotation, mixed motion and release are controls.
At 100 ms the tilted release gave 1.333704 mm average closure with the
correction, against 1.333889 mm previously. The three-second result below still fails the speed check.

Run the fast geometry and force checks first, then the separate long
settlement diagnostic from `engine/`.

```sh
cargo test --release --locked --offline --manifest-path stress-oracle/Cargo.toml -p stress-ref --test wall_lanes transported_core
cargo test --release --locked --offline --manifest-path stress-oracle/Cargo.toml -p stress-ref --lib world::crush -- --nocapture
mkdir -p out
RUBBLE_LAB_OUT="$(mktemp -d "$PWD/out/b2-late-XXXXXXXX")" cargo test --release --locked --offline --manifest-path stress-oracle/Cargo.toml -p stress-ref --lib falling_corner_late_settlement -- --ignored --nocapture
```

### B2 · Free rocking after the bearing takes load

The revised distributed law and a test-only alternative ran the same
three-second tilted release. The checks cover every 10 µs step from 2.6 to
3.0 s. The weight is 866.4192 N. The final column is the solver's cumulative
contact dissipation over the whole run.

| Pressure damping | Max drift (mm) | Max relative load error | Max speed (mm/s) | Contact (J) |
|---|---:|---:|---:|---:|
| Limits | 1 | 0.001 | 0.001477 | — |
| Distributed with centroid terms | 0.001741 | 3.03e−9 | 0.006929 | 2.213 |
| Uniform, volume rate only | 11.445 | 0.422 | 116.54 | 1.248 |

**The distributed bearing still fails on speed.** At 2.6 s nearly all
the motion is horizontal. Its speed divided by its spin is 0.229 m,
close to the half-height of 0.230 m expected for rolling without slip.
[B2-17](../../stress-oracle/crates/stress-ref/src/world_crush_wedge.rs)
isolates that moment on the centred 400 × 200 mm footprint. The distributed
law passes the 4:1 torque ratio, absolute torque, weight and power checks
under pure and combined rotations, including a rotated footprint. The
next question is how the real contact patch changes as the block rolls.
The centred calculation cannot determine that transient.

The scalar alternative asks whether uniform compression alone can stop
rocking. Elastic bulk energy scales with squared excess volume, so a
dashpot in that same coordinate has no resistance to rotation at constant
volume. Mirrored wedges verify the analytical pressure, torque, work and
release without tension. The resulting free block fails all three settling
limits. This alternative is available only in tests. To reproduce it, use
the long command above with `bulk_pressure_late_settlement` in place of
`falling_corner_late_settlement`. It writes `pressure-rate.json`.

The [release test](../../stress-oracle/crates/stress-ref/src/world_crush_settlement.rs)
also checks that translation, rotation and minimum elastic bulk energy
together never exceed the gravitational work since release. Both methods
passed at every step through 100 ms. The bound held for all 3,000 saved
millisecond samples in each long run and every step of the scalar run.
This necessary bound omits stored shear and irreversible losses, so it
cannot certify a complete energy balance or a stable wall.

### B2 · Why adjusting rolling damping is insufficient

The [tilted release](../../stress-oracle/crates/stress-ref/src/world_crush_settlement.rs)
now separates pressure, friction and rolling resistance. At 100 ms, projected
onto the actual roll axis, the distributed model gives +69.080 N·m from
pressure, −0.017 from normal drag, −2.480 from friction and −67.271 from
rolling drag. Integrating the pressure over the opposite body's faces and
subtracting the two force moments from the measured torque recovers the
predicted rolling resistance within 0.000001 N·m.

A [moving-edge control](../../stress-oracle/crates/stress-ref/src/world_crush_wedge.rs)
uses a shallow wedge of width w, length L and slope s. At constant compressed
volume w s L²/2, the pressure centre moves by L/(4s) per unit slope in
magnitude. A load F therefore gives a geometric tangent F L/(4s). For the
390 mm patch at slope 0.007 and 0.00003 rad/s, distributing the reduced
mass over that patch predicts 0.002248 N·m damping. Using the uncrushed
normal stiffness gave 0.143901 N·m. The test-only experiment applies the
wedge approximation to the zero-mean rocking component and includes the
block's inertia about the instantaneous support point in the free release.
From 2.6 to 3.0 seconds it drifts 0.938 mm. Peak speed is 2.678 mm/s
against the 0.001477 mm/s limit, despite worst relative load error of
0.00000694. The contact ledger records 2.220 J dissipated by 3 s.
This result came from the free run before adding the independent torque
audit, which was then checked at 100 ms. Keep the alternative test-only.

**A separate static counterexample isolates the pressure law.** A 400 × 200 ×
460 mm block rests on a wider fixed pedestal. For a fully engaged footprint,
half-height h, mean overlap d and tilt θ, the centre height is (h−d)cos θ.
The uniform upward reaction F acts at a horizontal offset −(h−d)sin θ.
At ±0.002 rad the computed torque is ±0.396242509 N·m, in the direction
of tilt. At zero tilt it vanishes. Every velocity is zero, so no choice
of damping can reverse that torque. The test verifies this limitation of
the volume potential. A replacement must check the **restoring** moment of
a flat, uniformly seated bearing separately from the free tilted trial.

Run the fast `world::crush` command above for these controls. To reproduce
the test-only free release, substitute `geometric_late_settlement` in the
long command. The next model should retain where the joint actually crushed,
so the newly loaded part of the footprint carries its own pressure.

### B2 · spatial pressure on a broken joint

The experimental CPU switch `spatial_bearing` keeps the original volume
limit and tracks which edge of a box carries compression. It applies to
fractured joints while the blocks remain in contact. Compound shapes and
convex hulls retain the scalar model. Defaults are unchanged.

**Prediction.** Each block supplies four nonnegative weights 1 ± u and
1 ± v, where u and v are normalized transverse coordinates. Integrating
one weight over the overlap and dividing by the original area gives a
weighted depth. Each depth has a floor given by the greatest of the nominal
stroke, inherited mean closure and inherited weighted closure. If x is the
positive excess and k the axial stiffness, sum k x²/16 over the eight
weights. Uniform compression recovers k x²/2. Keep the largest of this
energy, the volume bound and the resolved contact energy to avoid counting
one deformation twice. This approximation retains first moments of overlap.
It does not resolve a local fracture field or calibrate a concrete mix.

**Static and dynamic controls.** At ±0.002 rad the [pedestal
integral](../../stress-oracle/crates/stress-ref/src/world_crush_pedestal.rs)
predicts 7,277.112591 N·m opposing the tilt. The large moment comes from
compressing a stiff, seated edge at fixed centre height. It is a test of
the chosen material law. Differentiating its stored energy numerically
recovers all six force and moment components. Swapping the bodies or moving
the frame preserves the result. The inherited pressure field adds zero
energy at handover. With flat reloading, 200 mm cubes peak at 1.667 and
2.000 mm. The 160 mm variation peaks at 1.833 mm. The original work
quadrature and step refinement checks still apply.

The [moving-away case in Jolt](https://github.com/jrouwe/JoltPhysics/blob/master/UnitTests/Physics/PhysicsTests.cpp#L1122)
suggested an unloaded control. B2-26 starts at half the spent stroke. The
opening pair must separate without doing work. The stationary pair retains
contact history without loading. For closing speed v, the first loaded step
is ceil(gap / (v Δt)) + 1 because force is evaluated before integration.
Check the spring impulse, stored energy and both velocities again under a
common translation. No external engine supplies reference values.

**Free tilted release.** A trial requiring the mean closure to exceed
1.333333 mm in 100 ms failed. The mean reached only 0.815160 mm, while
the maximum edge-weighted depth reached 1.336936 mm. The spatial model
supports the edge first. Require that early local engagement and reduction
in tilt, plus whole-face engagement in the complete run. Preserve the
original uniform-pressure controls. A trial with a scalar rate damper
drifted 1.849 mm in the late window, exceeding the 1 mm limit. It was
discarded.

With distributed damping the block carried 866.419 N at 1.333556 mm
after 3 s. Across 300,000 steps kinetic plus reconstructed compression
energy stayed within gravity work. This is a necessary energy bound.
Contact dissipated 2.23754 J of 2.23835 J gravity work. From 2.6 to 3 s,
centre drift was below 10⁻¹² mm, relative load error below 3 × 10⁻¹² and
the point speed bound below 4 × 10⁻¹⁰ mm/s. The replay displays 1 ms
samples. The audit includes every step. The run reached 52,437 shear
cohorts in one contact, a scaling risk for the reference model.

**Full wall.** At 81–100 ms both strikes passed all 20 sampled energy
bounds on the actual broken joint (21–27 left, 20–26 right). Using only
that joint's normal strain energy prevents an unrelated contact from masking
a deficit. The older surface law misses by up to 1,909 and 3,553 J under
this stricter check. At 400 ms the rigid wall strikes had dissipated
244.69 and 241.08 kJ in contact out of 288 kJ incident. This is a large
loss requiring separate review. The component result cannot qualify
player passage, settled debris or production performance.

From `engine/`, run the registered controls and inspect the two recordings
in the printed directory.

```sh
python3 -B tools/acceptance/cpu.py B2 --only B2-9 B2-21 B2-22 B2-23 B2-24 B2-25 B2-26
```

Open `B2-9/index.html` for the two pressure laws and `B2-24/index.html`
for the free tilted release.

### B2 · Spatial pressure in the 2.76 m breach

Both reinforced lanes ran for 3 s at 1 ms per step. The same grader as B2-4
checked all loose pieces and the player at 2 m/s. The recording tests
succeeded. The route requirement failed in three windows.

| Shot | Player at 400–800 ms | Player at 2,600–3,000 ms | Greatest sampled overlap between loose pieces | Cumulative contact dissipation at 3 s |
|---|---|---|---|---|
| Left | Block 8 at 728 ms | Block 8 at 2,929 ms | 7.70 mm at 710 ms | 295.44 kJ |
| Right | Clear, but the ram occupies the route through 469 ms | Clear, route open | 6.10 mm at 730 ms | 291.81 kJ |

No loose centre entered another independent loose piece in 837 sampled
frames per shot. This leaves shallow overlaps and intervals between
samples unqualified. Final maximum compressed volume per original area
was 1.315 and 1.322 mm against a nominal 1.333 mm stroke. Left kinetic
energy was still 3.395 J at 3 s. The dissipation totals include the falling
wall. Comparing them with only the 288 kJ launch cannot establish the
energy balance. Keep this law experimental.

Reproduce with the [long diagnostic](../v1-acceptance.md#compressed-joints-after-failure)
using `STRESS_METHODS=spatial_bearing`. The grade includes the whole
corridor and the moving player. A loose block on a route can be a physical
obstruction even with correct contact. Trace block 8's initial release,
collisions and final support before changing any joint strengths.

#### B2 · First divergence between mirrored spatial bearings

Before running both three-second crossings again, compare the first ten
frames of the same 24 m/s, 2.76 m tied wall from `engine/`.

```sh
cargo test --release --locked --manifest-path stress-oracle/Cargo.toml -p stress-ref --test wall_lanes mirrored_release -- --ignored --nocapture
```

The diagnostic checks the reflected initial centres, dimensions,
anchorage and 93 joint pairs. It maps the right shot into left-shot
chunk numbers before comparing positions and broken joints. The printout
uses body.chunk, with body 0 for the wall and 1 for the ram.

The largest centre difference grew from 0.23 nm at 2 ms to 10.49 µm
at 3 ms on chunk 27. Both shots still had the same 35 broken joints.
At 5 ms the right shot had four extra breaks along a column boundary
(12–13, 18–19, 24–25 and 30–31). The left caught up at 6 ms.
At 7 ms joint 12–18 broke on the left only and remained the sole
difference through 10 ms. In the longer recordings the left block 8
and its mirror 9 reached 0.713 and 1.402 m along the strike axis at
728 ms. Only the first blocked the player then.

This localizes the next investigation to contact and joint loads in
the third millisecond. The diagnostic checks the input symmetry and
reports the subsequent differences. It does not establish which
trajectory is correct, or that any specific early difference causes
the late obstruction. Keep the B2-4 route and intrusion checks.

#### B2 · Force at recession and onset

The experimental CPU switch `bearing_onset` clears the local force field
when recession exactly consumes its deepest point. Re-clipping a nominally
empty field could leave enough residual area to apply damping over the
original patch. For a closing bulk gap the switch integrates damping only
over the predicted loaded fraction. The rate comes from the moving faces
of the intersection at the current pose, including rotation. This is a
first-order rate prediction. The default methods remain unchanged.

From `engine/`, run the small rotated tip and flat plate controls with
`cargo test --release --locked --manifest-path stress-oracle/Cargo.toml -p stress-ref --lib`.
The tests include a zero-load tip, loaded controls, fractional engagement,
and bounds on mechanical energy during a tilted release. Also run

```sh
cargo test --release --locked --manifest-path stress-oracle/Cargo.toml -p stress-ref --lib spatial_corner_onset_work -- --ignored --nocapture
STRESS_METHODS=spatial_bearing,bearing_onset cargo test --release --locked --manifest-path stress-oracle/Cargo.toml -p stress-ref --test wall_lanes mirrored_release -- --ignored --nocapture
cargo test --release --locked --manifest-path stress-oracle/Cargo.toml -p stress-ref --test wall_lanes bearing_onset_early -- --ignored --nocapture
```

The spatial corner first loads locally, then seats by 3 s. At 10 ms the
mirrored shots had 54 matching breaks and a largest reflected centre
difference of 0.283 µm. **The last command fails.** The monitored joint on
the left never reaches bulk bearing in the 81–100 ms window. Zero recorded
deficit there gives no evidence of correct behaviour under load. Trace the
load path on the other joints and retain the original control and B2-4
route requirements before promoting this candidate.
