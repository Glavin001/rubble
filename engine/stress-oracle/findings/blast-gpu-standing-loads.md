# Why `blast_gpu` breaks nothing on the plate (2026-11-28)

The destruction scorecard (`engine/docs/measurements/destruction-scorecard.md`) found that
`blast_gpu` (vibe-land's GPU stress solver deciding the bonds) gives the same digests as
`threshold` on every shots-set scene. On `plate_weight` it breaks nothing, while the reference
and every `load_path` row break the plate's root. This page says why, with measurements.

- Date: 2026-11-28. Machine: Apple M3 Max, macOS 14.4, wgpu on Metal, release builds.
- Code: branch `claude/doc-solvercheck`. The diagnostic and test are in commit `845b5b2ec`,
  on top of `eabbf4722`. No solver behaviour, shader, limit or default was changed.
- Instruments:
  - `stress-rubble examples/blast_standing_loads.rs`:
    - `cpu`: the f64 reference `stress_ref::blast_bond`, solving the same graph that
      `ThresholdWorld` builds (through `apply_profile`). It also runs the load path's f64
      twin `stress_ref::load_path` and beam theory.
    - `gpu`: the fracture world, frame by frame. Each frame is waited for and read back:
      the solver's islands, reports and inputs, the root bonds' wrench and stress, and that
      frame's breaks split by cause.
  - `tests/blast_standing_loads.rs` pins the result on the CPU.
- Raw outputs: `blast-gpu-standing-loads/*.txt`, beside this page.

```bash
cd engine/stress-oracle
cargo build --offline --release -p stress-rubble --features gpu --example blast_standing_loads
B=target/release/examples/blast_standing_loads
$B cpu 15 ; $B cpu 600                                  # CPU reference, no GPU
cd ../.. ; L="python3 engine/scripts/with-gpu-lock.py --limit 240 -- env RUBBLE_GPU_LOCK=0"
$L engine/stress-oracle/target/release/examples/blast_standing_loads gpu plate_weight 15
$L ... gpu plate_weight 600                             # 10 s simulated
$L ... gpu plate_weight 15 load_path                    # the load path, same instrument
$L env BLAST_DIAG_BALL_MASS=6000 ... gpu plate_weight 15  # wiring check (a measurement scene)
$L ... gpu wall_shot_spall 15   # and wall_shot_perforate, wall_row_shot, house_idle
cd engine/stress-oracle && cargo test --offline --release -p stress-rubble --features gpu --test blast_standing_loads
```

## Conclusion

The result comes from the solver's bond model, not from a wiring defect, the time scale or
the inputs. Under `blast_gpu`, a bond's bending stress is `|M|/A x min(6/sqrt(A), 3)`. The
section gain is capped at 3 (`bend_gain_max`, vibe-land's `BLAST_BEND_MAX_GAIN`). For a bond
smaller than 2 m on a side, the cap underestimates bending by `2/a`:

| Bond side `a` | Underestimate |
|---|---|
| 0.1 m (this plate) | 20x |
| 0.5 m | 4x |
| 1 m | 2x |

The plate's root carries the right moment. The solver reports it as 6 % of the tensile
limit; the bond's own section puts it at 118 %.

- Everything upstream of the stress formula checks out:
  - the loads are right: gravity on every node, and the ball's full weight on the tip chunk
    every frame it rests there;
  - the solve converges to the statics' root moment;
  - the limits are rubble's own concrete strengths (3 MPa tension).
- Remove the cap, as a measurement on the same wrench, and all three root bonds break, as
  in the reference.
- On the three ball shots the solver adds no break. Every break is the predicted strike's,
  decided by the threshold rule at the end of frame 0.
- So `blast_gpu` equals `threshold` here because:
  - the threshold rule makes all the strike breaks;
  - the solver's capped bending keeps every standing and settling load far below its limits.

## 1. `plate_weight` under `blast_gpu`: what the solver sees and computes

**The graph.** Measured with `cpu 15`; `ThresholdWorld` builds it the same way (through
`apply_profile`).
- 24 nodes: 8 x 3 chunks of 0.1 m (2.4 kg each; the 3 root chunks are supports, mass 0).
- 37 bonds.
- Settings: vibe-land's native settings (16 iterations, tolerance 1e-3, warm start, native
  weighting, `bend_gain_max` 3, fibres, damage rate 2/s).
- The plate is not a pack, so it has no authoring (`scene.blast` is `None`). The graph is
  `blast_graph_derived`.
- One material: every limit is rubble's resolved concrete strength, elastic equal to fatal.

| Limit | Value |
|---|---|
| Tension | 3.0 MPa |
| Compression | 30 MPa |
| Shear | 4.5 MPa |

**Is the solver running?** Yes, every frame (`gpu plate_weight 15` and `600`):
- 1 island, always.
- Frame 0 (gravity only): 16 iterations, not converged.
- Frames 1–7, while the ball lands: 16 iterations each.
- Then it converges (frame 14: 12 iterations, converged). Settled frames converge with 0
  iterations.
- It skips an island only when the island's input is bit-identical to its last converged
  solve. On the plate that is from frame 239, after the ball has rolled off.

The scorecard's records name the profile `blast_gpu` on all 15 runs. Its frame times differ
from `threshold`'s: on wall_shot_spall the frame median is 8.7 ms against 3.5 ms.

**The loads.** Read from the device's `accel` buffer and the fracture's `loads` buffer.
- Every node takes gravity, (0, 0, -9.81).
- The tip node (15, at x = 0.75 m) takes the ball's contact force over its mass.

| Frame | Tip input | Contact force | What it is |
|---|---|---|---|
| 1 | -1067.8 m/s² | 2539 N | the drop's Hertz peak (2 loaded chunks, 4858 N in all) |
| 2 | -647.3 m/s² | 1530 N | still landing |
| 14 | -1031.67 m/s² | 2452.5 N | resting: `-9.81 - 2452.5/2.4`, the ball's whole weight |
| 59, 119 | the same | 2452.5 N | resting |

- The input is there every frame the ball rests on the plate, not only on impact frames.
- The ball rolls slowly to the tip (x 0.720 → 0.788 m by frame 119; about 0.035 m/s) and
  leaves the plate at frame 167 (2.8 s). From then on the input is gravity alone.

**The root bonds' stresses.** Bonds 0, 15 and 30, each 0.1 x 0.1 m (A = 0.01 m²), against a
support. Their wrench acts at the bond centroid, x = 0.1. Converged f64 solve, gravity plus
the ball:

| | Shear force | Moment | Shear stress | Bending (capped gain 3) | Tension / 3 MPa |
|---|---|---|---|---|---|
| Edge bonds 0 and 30 | 982.0 N | 589.04 N m | 98.2 kPa | 176.7 kPa | **0.0589** |
| Middle bond 15 | 983.0 N | 589.09 N m | 98.3 kPa | 176.7 kPa | **0.0589** |
| Sum of the three | 2946.9 N | 1767.2 N m | | | |

- **GPU:** at frame 14 the device gives the same, 0.0590 (f32, a ball still rolling).
- **Under gravity alone:** each root bond carries 164.8 N and 57.68 N m, a ratio of 0.0058,
  on both the CPU and the GPU.

**The independent numbers.**
- **Statics.** The root moment is the free part's weight about x = 0.1 (173.0 N m) plus the
  ball's. The ball's arm is 0.62 m from its contact (x = 0.72): 1520.6 N m, so 1693.6 N m
  in all. The solver's 1767.2 N m is the ball's force taken at the tip chunk's centre
  (arm 0.65 m): `1693.6 + 2452.5 x 0.03 = 1767.2`. By design, a contact's moment is not an
  input to the solver (`blast_fracture.slang` `blast_loads`). The test pins the root moment
  to 1e-6.
- **Beam theory.** The section is 0.3 x 0.1 m, so `S = b h²/6 = 5.0e-4 m³` and
  `M/S = 1693.6 / 5e-4 = 3.39 MPa`: **1.13 x** the tensile strength.
- **The load path's f64 twin.** Same loads, on the `load_path` profile's scene (the bonds'
  geometric sections and stiffnesses):
  - each root bond carries 982 N and 564.5 N m;
  - fibre tension `N/A + |M1|/S1 + |M2|/S2` is 3.387 MPa, **1.129 x** the strength;
  - under gravity alone it is 0.346 MPa, 0.115 x.
- **The load path on the GPU** (`gpu plate_weight 15 load_path`):
  - peak utilisation is 0.1154 at frame 0 (gravity alone, matching the twin's 0.115);
  - it rises over the warm relaxation's frames: 0.36, 0.55, then 1.12 at frame 3, where
    3 bonds break;
  - by frame 12: 6 bonds broken, 2 pieces (the scorecard's 6 bonds and 3 fragments are
    the same run over its 15 frames).

## 2. Which explanation holds

**(b) The solver's bond model: yes, the whole cause.** Measured on the root bonds' converged
wrench (`cpu 15`):

| Bending per N m | Value |
|---|---|
| The solver, `min(6/sqrt(A), 3)/A` | 300 m⁻³ |
| The bond's square section, `6/a³ = 1/S` | 6000 m⁻³ |

- The ratio is exactly **20**, so the profile doc's claim holds.
- Under `blast_model` the scene's own bond geometry carries that capped section as
  `s_t1 = A/3 = 3.33e-3 m³`. The geometric value, from the `load_path` scene, is
  `1.67e-4 m³` (`structure.rs`, `blast_model`).
- The same wrench over the uncapped square-patch section gives tension 3.534 MPa
  (edge bonds) and 3.535 MPa (middle bond): **1.178 x** the limit.
- Under that section all three root bonds would break, with multiplier 5.3e5 (elastic
  equal to fatal makes any excess fatal). That is the reference's 3 bonds and 2 bodies.
- The uncapped formula `6 M/a³` is the one the solver's own opt-in section-bending path
  takes for a bond with no authored section (`bond_stress_section`, square patch). It was
  not run here as a solver setting, only as the formula on the same wrench.
- vibe-land's native configuration has section bending off (`blast-gpu-port.md`).

**(a) The limits for a non-pack scene: not the cause.**
- `blast_graph_derived` gives the solver rubble's resolved strengths (tension 3 MPa,
  compression 30 MPa, shear 4.5 MPa), elastic equal to fatal. These are the same strengths
  the threshold rule and the load path use. They are neither absurd nor zero.
- With elastic equal to fatal, `bond_damage` divides an excess by 1 Pa, so any stress over
  the limit breaks the bond outright.
- vibe-land's fallback concrete would not change the verdict either (`BlastMaterial::CONCRETE`:
  tension elastic 1.2 MPa, fatal 3 MPa). The capped 0.177 MPa is 0.15 x even that elastic
  limit.

**(c) The contact force not reaching the solver: no.** Section 1: the ball's 2452.5 N is in
the tip node's input every frame it rests there. Its moment is not (by design), which lowers
the root moment by nothing: the solver's arm is 3 cm longer, so its moment is 4 % above the
statics'.

**(d) The damage law needing time: no.**
- With elastic equal to fatal there is no gradual damage at all: a bond under its limit
  takes none, one over it breaks.
- `cpu 600` (10 s at the per-frame budget) shows 0 damage commands on every frame.
- `gpu plate_weight 600`:
  - 0 breaks over the 2.75 s the ball rests on the plate, and the 7.2 s after;
  - the largest stress over its limit is 0.0588–0.0590 while the ball rests, 0.1199 on the
    landing frame's Hertz peak, and 0.0058 once it has rolled off.

**(e) Settled-island skipping or warm start hiding the load: no.**
- The skip needs a bit-identical input. While the ball rests, its contact force changes in
  the last bits every frame, so the plate's island is solved, not skipped.
- The GPU's loaded frames reach the converged f64 answer (0.0589–0.0590).
- The warm start reaches the converged forces within 0.01 % by frame 14 on the CPU at the
  same budget (589.00 against 589.04 N m).

**(f) A wiring defect: none found.**
- The bench selects the profile (records `"profile":"blast_gpu"`).
- The solver's islands, iterations and inputs are live (section 1).
- Its breaks reach the fracture's split: with the ball's mass set to 6000 kg (a measurement
  scene, `BLAST_DIAG_BALL_MASS=6000`), the landing frame's load breaks 16 bonds, all by the
  solver (health 0 in the solver before any fracture break that frame). The split makes
  5 pieces, and the solver then has 5 islands.

## 3. The ball shots: does the solver add any break?

**No.** Measured with `gpu SCENE 15`. Each frame's breaks are split by cause, comparing the
fracture's intact bonds before and after the frame with the solver's health after it:
- a bond whose solver health is 0 was broken by the solver;
- one still above 0 was broken by the fracture (a predicted strike), since the solver's sync
  of fracture breaks runs at the start of the next frame.

| Scene | Breaks (all at frame 0) | By the solver | Largest stress / limit, frames 1–14 |
|---|---|---|---|
| wall_shot_spall | 119 | 0 | 0.0025–0.0036 |
| wall_shot_perforate | 388 | 0 | 0.0060–0.0139 |
| wall_row_shot | 776 | 0 | 0.0063–0.0143 |
| house_idle | 0 | 0 | 0.1774 (gravity alone) |

**Why:**
- The strike is predicted at the end of frame 0 by the threshold rule's Hertz-force test
  (`fracture_models` gives `blast_gpu` the Hertz strike, `predicts_strikes` is true). The
  pieces split before the engine steps.
- The ball then passes the hole at its full speed (100 and 250 m/s): without TOI CCD there
  is no contact in the step. So no strike load ever reaches the solver.
- What does reach it is debris and settling: contact loads of up to 75 kN on the
  perforated wall and 121 kN on the two-wall row, summed over up to 358 chunks. These stay
  at 1.4 % or less of the capped limits.
- The threshold rule's own contact test does not run under `blast_gpu` (the solver replaces
  `fr_breaks`). The scorecard's `threshold` rows have the same bond counts and digests, so
  under `threshold` that test adds no break after the strike either. That was not measured
  frame by frame.

## 4. What this means for a destructible city

The equality with `threshold` is a **property of the solver's model** as `blast_gpu` runs it,
with vibe-land's settings. It is not a property of the scene's material data, not of the time
scale, and not a defect.

**What follows:**
- **Standing loads.** With the bending gain capped at 3, the solver reports a bond's bending
  `2/a` times below its section's for any bond under 2 m. That is 20x at 0.1 m, 4x at
  0.5 m and 2x at 1 m.
  - A cantilever, a balcony or a beam carrying a load fails in bending at its root. With
    fine chunks the solver will report it far from failure.
  - Members that carry their load axially are not affected by the cap: columns, walls in
    compression, hanging ties.
  - The villa's two gravity breaks (`blast-gpu-port.md`) were compression, bending
    included, at 6.3 MPa.
- **As the city's standing-load model, as configured,** the solver under-predicts bending
  failures by a factor set by chunk size, not by the material. Finer fracture makes the
  structure stronger.
  - The load path (geometric sections) does not have this: here it breaks the root under
    the reference's load, and stands under gravity alone at 0.115.
- **Options:**
  - The model's own opt-in section bending (`BlastSettings::section_bending`) takes
    `|M|/S` on each bond's section: the square patch `6/a³` without authored moduli, or
    the pack's.
  - Authored sections from Shardwright would set S per bond at the source.
  - Either is a model change that needs the user's decision and its own measurement.
    Neither was run as a solver setting here.
- **Impacts.** Under `blast_gpu` the strike's breaks are the threshold rule's. The solver's
  share of a shot is what the debris and settling loads do afterwards, which on these
  scenes is nothing.

## Not checked

- **Section bending as a solver setting.** The solver was not run with
  `BlastSettings::section_bending` on (in `blast_gpu` no environment switch sets it). Only
  the uncapped formula was applied, on the CPU, to the converged wrench. Whether the native
  solve's frames with that flag reproduce the reference's 3 bonds and 2 bodies on the GPU
  is not measured.
- **A pack with authoring.** `scene.blast`, vibe-land's limits with elastic below fatal and
  gradual damage at 2/s were not measured. The plate and the walls take the derived graph.
  `house_idle` imports without the profile's `blast_authoring` in this bench (not
  verified).
- **The host CGLS path** (`STRESS_BLAST_SOLVER=host`) and the force tolerance were not run.
  The verdict rests on the stress formula, so it should not depend on them.
- **The rolling ball.** Why the 250 kg ball rolls on a level plate (about 0.035 m/s from
  the landing) was not investigated. It does not change the verdict: at the tip edge the
  arm grows by 13 % at most.
- **The ball's stop in the reference** (9.4 m/s exit on wall_shot_spall) against
  `blast_gpu`'s 100 m/s is the strike model's (threshold, no TOI CCD), not this solver's.
  Not investigated here.

## Next

1. On the GPU, run `plate_weight` with the solver's section bending on (a measurement switch,
   off by default) and score it against the reference.
2. Compute the cap's effect on the city's real chunk sizes: the distribution of `2/a` over
   skyline-stable's bonds, and which of its bonds carry bending.
3. Score a pack with authored limits (elastic below fatal) on a standing-load scene. That
   measures the gradual damage path, which this plate does not exercise.
