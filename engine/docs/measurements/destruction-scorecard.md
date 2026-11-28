# Destruction scorecard

Each real-time destruction model of the GPU fracture world (`stress_rubble::threshold::ThresholdWorld`,
`stress_bench --solver fracture-gpu`) scored against the CPU reference solver (`stress-ref`,
f64, `stress_bench --solver oracle` in its `realtime` configuration), scene by scene, on
`stress_bench`'s `shots` set. This page measures; nothing in it was tuned or fitted.

- Date: 2026-11-28.
- Real-time rows: M3 Max, wgpu on Metal, release build of `stress_bench` at commit
  `5db20d68e` (branch `claude/doc-scorecard`), one row at a time under the GPU lock.
- Reference: `stress_bench_oracle` (the same scenes and oracle run as
  `stress_bench --solver oracle`, built without GPU crates) on Modal CPU containers, 2 cores
  each, key `bench-1b37e9dc5631af1d`. The plate's digest matches between the Mac (both
  binaries) and Modal (`7420ad318bf88e05`). The shots set's reference exit speeds, bonds and
  bodies match the oracle column of `engine/docs/stress-threshold-gpu.md` (2026-10-24).
- Every row is deterministic here: each row's 3 repeats, and a second run of every row, gave
  the same digests on every regime.
- Inputs and output are committed beside this page: `destruction-scorecard/reference/`
  (the reference records), `destruction-scorecard/runs/` (each row's JSON lines) and
  `destruction-scorecard/score.json`.

## Commands

From the repo root.

```bash
# Reference, on Modal's CPUs (one regime a container, cached by content):
engine/tools/modal/modal.sh deploy engine/tools/modal/cpu_run.py
engine/tools/modal/modal.sh run engine/tools/modal/cpu_run.py::submit --bench shots
engine/tools/modal/modal.sh run engine/tools/modal/cpu_run.py::collect
# -> engine/stress-oracle/reference/modal/bench-<key>/shots__<regime>__default.json

# Real-time rows on the Mac GPU, and the score:
(cd engine/stress-oracle && cargo build --release -p stress-rubble --example stress_bench)
engine/stress-oracle/scripts/destruction_scorecard.sh \
    engine/stress-oracle/reference/modal/bench-1b37e9dc5631af1d out/scorecard
```

On 2026-11-28 this machine's port-53 DNS was down, so the Modal commands above ran through
an equivalent of `modal.sh` that resolved `api.modal.com` and `input-plane.us-east.modal.com`
over DNS-over-HTTPS (`docker run --add-host`); the commands and results are otherwise the same.

`destruction_scorecard.sh` runs each row as
`stress_bench --solver fracture-gpu --set shots --repeats 3 <row's flags>` (0.25 s simulated
at 60 Hz, the same as the reference) and then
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
| threshold_ccd | `--config threshold --toi-ccd on` | threshold, end of frame, shots as TOI CCD bodies (a measurement row) |
| impact_local_ccd | `--config impact_local --toi-ccd on` | impact_local with TOI CCD shots (a measurement row) |

## How it is scored

`destruction_score.py`'s docstring is the definition; in short:

- Outcome class. Impact scenes (shot starting at 1 m/s or more): **through** when the shot's
  centre ended past every structure's far side along its initial direction (`shot_depth` > 0;
  each chunk bounded by its sphere where it started), else **stops**. Standing scenes:
  **breaks** when at least one bond broke, else **stands**. A mismatch is in bold.
- Exit speed: the shot's speed at 0.25 s, and its difference from the reference's.
- Bonds and fragments: the count, and log2((x + 1) / (x_ref + 1)).
- Frame time: median, p95 and worst after the first 5 frames, over all 45 frames (3 repeats
  of 15). With 15 frames a run, p95 is a first frame's (pipeline creation); the worst after 5
  is the steady figure. The reference's frame times are the CPU solver's on Modal, shown only
  for scale.
- Scene score, 0 to 100. Impact: 50 for the class, 25 x max(0, 1 - |exit-speed error| /
  initial speed), 25 x max(0, 1 - |log2 bonds| / 3). Standing: 50 for the class, 50 x
  max(0, 1 - |log2 bonds| / 3). A model's standing-load and impact scores are the means over
  the scenes of that kind.

## Scorecard (shots set, 2026-11-28)

| Scene | Model | Outcome | Exit m/s (error) | Bonds (log2) | Fragments (log2) | Frame ms median / p95 / worst after 5 | Score |
|---|---|---|---|---|---|---|---|
| wall_shot_spall (impact, 100 m/s) | reference | through | 9.4 | 74 | 15 | 737.1 / 793.9 / 793.9 | |
| | threshold | through | 100.0 (+90.7) | 119 (+0.68) | 35 (+1.17) | 3.5 / 48.9 / 4.5 | 72 |
| | threshold_instep | through | 46.3 (+37.0) | 119 (+0.68) | 35 (+1.17) | 4.8 / 89.1 / 6.4 | 85 |
| | load_path | through | 44.2 (+34.8) | 356 (+2.25) | 112 (+2.82) | 3.9 / 83.7 / 4.1 | 73 |
| | load_path_eof | through | 100.0 (+90.7) | 119 (+0.68) | 35 (+1.17) | 3.0 / 48.8 / 4.4 | 72 |
| | load_path_eof_analytic | **stops** | 2.3 (-7.1) | 45 (-0.71) | 3 (-2.00) | 2.9 / 53.8 / 3.5 | 42 |
| | load_path_eof_analytic_static | **stops** | 2.3 (-7.1) | 100 (+0.43) | 3 (-2.00) | 2.8 / 61.8 / 2.9 | 45 |
| | load_path_eof_analytic_dynamic | **stops** | 2.3 (-7.1) | 90 (+0.28) | 3 (-2.00) | 2.6 / 60.7 / 2.8 | 46 |
| | load_path_instep_dynamic | through | 18.8 (+9.5) | 110 (+0.57) | 11 (-0.42) | 4.3 / 87.4 / 5.1 | 93 |
| | impact_local | **stops** | 2.3 (-7.1) | 45 (-0.71) | 3 (-2.00) | 4.5 / 65.2 / 11.6 | 42 |
| | blast_gpu | through | 100.0 (+90.7) | 119 (+0.68) | 35 (+1.17) | 8.7 / 59.3 / 20.7 | 72 |
| | threshold_ccd | through | 20.7 (+11.3) | 119 (+0.68) | 35 (+1.17) | 3.2 / 88.6 / 4.1 | 92 |
| | impact_local_ccd | **stops** | 2.3 (-7.1) | 45 (-0.71) | 3 (-2.00) | 2.6 / 84.3 / 2.9 | 42 |
| wall_shot_perforate (impact, 250 m/s) | reference | through | 49.7 | 89 | 18 | 710.9 / 882.3 / 724.3 | |
| | threshold | through | 250.0 (+200.3) | 388 (+2.11) | 140 (+2.89) | 3.4 / 47.0 / 4.1 | 62 |
| | threshold_instep | through | 104.2 (+54.5) | 387 (+2.11) | 139 (+2.88) | 6.7 / 88.0 / 7.7 | 77 |
| | load_path | through | 104.4 (+54.7) | 464 (+2.37) | 185 (+3.29) | 3.6 / 83.3 / 3.8 | 75 |
| | load_path_eof | through | 250.0 (+200.3) | 388 (+2.11) | 140 (+2.89) | 3.1 / 48.5 / 3.8 | 62 |
| | load_path_eof_analytic | through | 25.0 (-24.7) | 28 (-1.63) | 2 (-2.66) | 3.1 / 50.9 / 4.1 | 84 |
| | load_path_eof_analytic_static | through | 25.0 (-24.7) | 69 (-0.36) | 2 (-2.66) | 2.4 / 60.7 / 2.5 | 95 |
| | load_path_eof_analytic_dynamic | through | 25.0 (-24.7) | 64 (-0.47) | 2 (-2.66) | 2.3 / 60.6 / 2.5 | 94 |
| | load_path_instep_dynamic | through | 51.0 (+1.3) | 305 (+1.77) | 70 (+1.90) | 4.0 / 88.1 / 4.5 | 85 |
| | impact_local | through | 25.0 (-24.7) | 28 (-1.63) | 2 (-2.66) | 3.7 / 54.4 / 5.4 | 84 |
| | blast_gpu | through | 250.0 (+200.3) | 388 (+2.11) | 140 (+2.89) | 5.6 / 56.6 / 5.9 | 62 |
| | threshold_ccd | through | 76.9 (+27.2) | 388 (+2.11) | 140 (+2.89) | 3.3 / 85.8 / 3.5 | 80 |
| | impact_local_ccd | **stops** | 0.2 (-49.5) | 28 (-1.63) | 2 (-2.66) | 2.1 / 83.9 / 3.2 | 31 |
| wall_row_shot (impact, 250 m/s) | reference | through | 8.2 | 291 | 71 | 1373.1 / 1862.6 / 1436.2 | |
| | threshold | through | 250.0 (+241.8) | 776 (+1.41) | 280 (+1.96) | 3.9 / 49.4 / 4.8 | 64 |
| | threshold_instep | **stops** | 1.8 (-6.4) | 387 (+0.41) | 140 (+0.97) | 6.5 / 94.7 / 8.0 | 46 |
| | load_path | **stops** | 1.8 (-6.4) | 473 (+0.70) | 187 (+1.38) | 3.9 / 86.1 / 4.4 | 44 |
| | load_path_eof | through | 250.0 (+241.8) | 776 (+1.41) | 280 (+1.96) | 3.5 / 49.5 / 3.7 | 64 |
| | load_path_eof_analytic | **stops** | 1.1 (-7.1) | 255 (-0.19) | 56 (-0.34) | 3.5 / 54.3 / 4.1 | 48 |
| | load_path_eof_analytic_static | **stops** | 1.1 (-7.1) | 296 (+0.02) | 56 (-0.34) | 3.5 / 55.3 / 3.8 | 49 |
| | load_path_eof_analytic_dynamic | **stops** | 1.1 (-7.1) | 291 (+0.00) | 56 (-0.34) | 3.4 / 60.8 / 3.8 | 49 |
| | load_path_instep_dynamic | **stops** | 2.0 (-6.2) | 223 (-0.38) | 50 (-0.50) | 3.9 / 87.4 / 5.0 | 46 |
| | impact_local | through | 8.5 (+0.4) | 108 (-1.42) | 34 (-1.04) | 4.2 / 54.6 / 5.6 | 88 |
| | blast_gpu | through | 250.0 (+241.8) | 776 (+1.41) | 280 (+1.96) | 6.8 / 57.1 / 7.9 | 64 |
| | threshold_ccd | through | 12.8 (+4.6) | 778 (+1.42) | 282 (+1.97) | 3.6 / 85.7 / 3.9 | 88 |
| | impact_local_ccd | **stops** | 0.5 (-7.6) | 108 (-1.42) | 34 (-1.04) | 3.1 / 84.5 / 3.2 | 37 |
| plate_weight (standing, 0 m/s) | reference | breaks | — | 3 | 2 | 46.3 / 47.9 / 47.8 | |
| | threshold | **stands** | — | 0 (-2.00) | 1 (-0.58) | 3.2 / 48.5 / 3.4 | 17 |
| | threshold_instep | **stands** | — | 0 (-2.00) | 1 (-0.58) | 4.0 / 89.1 / 4.9 | 17 |
| | load_path | breaks | — | 6 (+0.81) | 3 (+0.42) | 2.6 / 83.3 / 4.1 | 87 |
| | load_path_eof | breaks | — | 6 (+0.81) | 3 (+0.42) | 2.4 / 46.7 / 2.8 | 87 |
| | load_path_eof_analytic | breaks | — | 6 (+0.81) | 3 (+0.42) | 4.5 / 54.8 / 20.0 | 87 |
| | load_path_eof_analytic_static | breaks | — | 6 (+0.81) | 3 (+0.42) | 3.4 / 50.6 / 4.2 | 87 |
| | load_path_eof_analytic_dynamic | breaks | — | 6 (+0.81) | 3 (+0.42) | 3.2 / 50.8 / 4.3 | 87 |
| | load_path_instep_dynamic | breaks | — | 6 (+0.81) | 3 (+0.42) | 4.2 / 86.0 / 5.0 | 87 |
| | impact_local | **stands** | — | 0 (-2.00) | 1 (-0.58) | 3.7 / 52.6 / 5.2 | 17 |
| | blast_gpu | **stands** | — | 0 (-2.00) | 1 (-0.58) | 4.5 / 55.0 / 4.7 | 17 |
| | threshold_ccd | **stands** | — | 0 (-2.00) | 1 (-0.58) | 2.9 / 84.2 / 3.9 | 17 |
| | impact_local_ccd | **stands** | — | 0 (-2.00) | 1 (-0.58) | 3.1 / 84.6 / 3.7 | 17 |
| house_idle (standing, 0 m/s) | reference | stands | — | 0 | 1 | 240.6 / 267.0 / 246.9 | |
| | threshold | stands | — | 0 (+0.00) | 1 (+0.00) | 3.2 / 83.8 / 4.8 | 100 |
| | threshold_instep | stands | — | 0 (+0.00) | 1 (+0.00) | 3.7 / 116.2 / 3.9 | 100 |
| | load_path | stands | — | 0 (+0.00) | 1 (+0.00) | 2.4 / 110.6 / 2.9 | 100 |
| | load_path_eof | stands | — | 0 (+0.00) | 1 (+0.00) | 2.0 / 76.3 / 2.8 | 100 |
| | load_path_eof_analytic | stands | — | 0 (+0.00) | 1 (+0.00) | 3.3 / 79.3 / 4.3 | 100 |
| | load_path_eof_analytic_static | stands | — | 0 (+0.00) | 1 (+0.00) | 3.4 / 79.9 / 4.3 | 100 |
| | load_path_eof_analytic_dynamic | stands | — | 0 (+0.00) | 1 (+0.00) | 3.1 / 79.1 / 4.4 | 100 |
| | load_path_instep_dynamic | stands | — | 0 (+0.00) | 1 (+0.00) | 6.6 / 122.2 / 13.3 | 100 |
| | impact_local | stands | — | 0 (+0.00) | 1 (+0.00) | 4.5 / 128.7 / 17.9 | 100 |
| | blast_gpu | stands | — | 0 (+0.00) | 1 (+0.00) | 4.7 / 81.5 / 5.2 | 100 |
| | threshold_ccd | stands | — | 0 (+0.00) | 1 (+0.00) | 1.8 / 111.4 / 3.6 | 100 |
| | impact_local_ccd | stands | — | 0 (+0.00) | 1 (+0.00) | 1.8 / 110.8 / 3.3 | 100 |

| Model | Standing-load score | Impact score |
|---|---|---|
| threshold | 58 (1/2 outcomes) | 66 (3/3 outcomes) |
| threshold_instep | 58 (1/2 outcomes) | 69 (2/3 outcomes) |
| load_path | 93 (2/2 outcomes) | 64 (2/3 outcomes) |
| load_path_eof | 93 (2/2 outcomes) | 66 (3/3 outcomes) |
| load_path_eof_analytic | 93 (2/2 outcomes) | 58 (1/3 outcomes) |
| load_path_eof_analytic_static | 93 (2/2 outcomes) | 63 (1/3 outcomes) |
| load_path_eof_analytic_dynamic | 93 (2/2 outcomes) | 63 (1/3 outcomes) |
| load_path_instep_dynamic | 93 (2/2 outcomes) | 75 (2/3 outcomes) |
| impact_local | 58 (1/2 outcomes) | 71 (2/3 outcomes) |
| blast_gpu | 58 (1/2 outcomes) | 66 (3/3 outcomes) |
| threshold_ccd | 58 (1/2 outcomes) | 86 (3/3 outcomes) |
| impact_local_ccd | 58 (1/2 outcomes) | 37 (0/3 outcomes) |

## Reading it

- Only five scenes. The standing-load score rests on two (the cantilever plate with a
  250 kg weight on its tip, and the idle house), the impact score on three shots of a 4.1 kg
  steel ball. A score is a summary of these scenes, nothing wider.
- The class "through" does not say how: `threshold`, `load_path_eof` and `blast_gpu` let the
  ball pass the walls at its full speed (it has no contact in the step), and still get the
  class point. The exit-speed term is what separates them.
- Standing: every load-path row breaks the plate at its root, as the reference does, with 6
  bonds where the reference breaks 3. The threshold rule, `impact_local` and `blast_gpu`
  break nothing on the plate. No model breaks the idle house.
- Impact, against the reference (through at 9.4, 49.7 and 8.2 m/s with 74, 89 and 291 bonds):
  - `impact_local` (and the load path with the analytic strike) stops the 100 m/s ball at the
    face and gets the 250 m/s ball through at 25.0 m/s with 28 bonds.
  - The structural response (`--impact-response`) on the analytic strike brings the bonds
    nearest the reference: 69 and 64 at 250 m/s, 296 and 291 on the two walls, against 89
    and 291. The exit speeds and classes are those of the analytic strike alone.
  - `load_path_instep_dynamic` comes nearest on exit speed for the single wall (18.8 and 51.0
    against 9.4 and 49.7), and stops the ball in the two-wall row.
  - `threshold_ccd` gets every class right, with 1.6 to 4.4 times the reference's bonds.
- Frame time: every row's steady frame (worst after 5) is 2.5 to 8 ms, except single frames
  of 11.6 to 20.7 ms in `impact_local`, `blast_gpu`, `load_path_eof_analytic` and
  `load_path_instep_dynamic` on some scenes (not investigated).

## What the harness cannot set or did not measure

- `STRESS_FRACTURE_STRIKE=analytic` with `--config load_path` alone (the brief's "load_path
  with the analytic strike") gives the same digests as `load_path` on every regime: the
  profile's in-step contact fracture is on, it turns strike prediction off, and the in-step
  pass uses the load path's verdict, not the analytic strike's (stress-gpu `fracture.rs`,
  `analytic: !load_path && ...`). The analytic strike on the load path needs
  `--contact-fracture off --strike-prediction on` (the `load_path_eof_analytic` rows; the
  combination `tests/fracture_models.rs` uses).
- `blast_gpu` gives the same digests as `threshold` on every regime here: its strikes are
  predicted by the threshold rule, and its solve broke nothing on the plate. Not investigated.
- Crushing (`--crush on`) fails on these scenes with a clear error: their concrete has no
  crush parameters. The reference has no crush row either.
- Support loss and the World API's options (`StrengthModel`, `DestructibleDef::support_loss`,
  `StrikeRule`): the fracture world takes the scene's first impactor as its one shot and has
  no support-loss switch; it does not apply a scene's scheduled events, so support-loss
  scenes (`b4_support_loss_*`, `s_supports_one_by_one`) cannot be scored with this bench.
  `engine/crates/engine-world/src/play/compare.rs` runs approaches through the World, without
  a reference; joining it to this scorer is not done.
- The reference has only its `realtime` configuration here; the `accuracy` set's reference is
  also computed (`cpu_run.py::submit --bench accuracy`, same key), but its real-time rows were
  not run.
- Earlier numbers this differs from (`engine/docs/stress-threshold-gpu.md`, 2026-10-24, the
  shots TOI CCD in every column): threshold at the end of a frame then exited at 43.7 m/s at
  250 m/s, now `threshold_ccd` 76.9 m/s (388 bonds both); impact_local then 21.7 m/s with 31
  bonds, now `impact_local_ccd` stops the ball (0.2 m/s, 28 bonds), while `impact_local`
  without TOI CCD gives 25.0 m/s and 28 bonds as that page's shots-set table does. The
  in-step rows agree within 1 m/s with that page (threshold 104.2 against 103.5, load_path
  104.4 against 103.7; 387 and 464 bonds both). Why the TOI CCD rows moved was not looked into.
