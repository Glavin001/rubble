# Rubble v1 · Destruction at scale

**🟡 CPU reference** · 8 of 17 physical capabilities have passed a limited scene test. **🔴 Release** · 0 of 3 full demonstrations qualify.

[Current task](#start-here) · [Scorecard](#cpu-scorecard) · [Full scenes](#scale-targets) · [Pick a task](#contribute) · [Test inventory](engine/docs/v1-evidence.md#automated-coverage) · [Release requirements](engine/docs/v1-release.md)

## Start here

**V8 · P0** 🚨 [CPU handoff and merge checklist](engine/docs/handoff/physics-integration.md). Start with the ordinary two-car opening. Trace the first changed impulse before the Kit’s step 33 work spike. Verify powered withdrawal after any fix.

The ranks below cover the product. V8 comes first on this branch because the short opening reproduces a regression against production without running the pileup. Run from the checkout root on committed revisions.

```sh
git fetch origin main
python3 -B engine/tools/acceptance/production_wall.py --velocity-only
python3 -B engine/tools/acceptance/production_wall.py --reverse-only
```

**Legend** · 🔴 Failing · 🟢 Passed at the stated scope · ⚪ Unverified · 🧪 Opt-in

🔴 **Regression** · Stock Kit peak positive work at 50 km/h per car rose from 4.00 to 4.80 J. All four longer runs separated but each worsened at least one energy metric. 🟢 **Local controls** · V8-12 and V8-13 passed after the refined pressure fix. ⚪ **Unverified** · Independent contact loss prediction. [Evidence and next proof](engine/docs/v1-evidence.md#v8).

🧪 **Strict CPU contact** · [V8-26 and V8-31](engine/docs/v1-acceptance.md#localize-work-before-changing-the-solver) ran without rigid projection. 🟢 The 50 and 100 km/h openings passed all 143 steps at each speed per car. 🟢 The legacy sedan's 12.79 J gain is fixed. 🔴 Six of eight cars exchanged impulses by 300 ms. 🟢 The strict Kits [back apart](engine/docs/v1-evidence.md#v8) after 100 and 60 km/h impacts. The ordinary solver still permits rigid projection.

## Release board

**Legend** · 🟢 Accepted in production · 🟡 Partial evidence · 🔴 Failing check · ⚪ Unverified · ⏸️ Deferred

CPU counts cover limited scenes. Release counts cover the full requirement. [CPU work can merge ahead of GPU qualification](engine/docs/v1-release.md#merge-and-release-decisions).

| Track | CPU scenes passed | 🟢 Accepted | 🟡 Partial | 🔴 Failing | ⚪ Unverified |
|---|---:|---:|---:|---:|---:|
| Vehicles | 2 / 8 | 0 | 3 | 4 | 1 |
| Buildings | 6 / 8 | 0 | 6 | 2 | 0 |
| Crossover | 0 / 1 | 0 | 0 | 1 | 0 |
| GPU and timing | ⏸️ Later | 0 | 0 | 0 | 2 |
| **Total** | **8 / 17** | **0** | **9** | **7** | **3** |

## Above the line

All 19 outcomes have [executable grading rules](engine/docs/v1-evidence.md#automated-coverage), and 7 still need an independent prediction of contact work.

### CPU scorecard

**Test results** · 🟢 Passed at the named scope · 🔴 Failed · ⚪ Unverified · ⏸️ Later phase

**Release** · 🟢 Accepted · 🟡 Partial · 🔴 Failing · ⚪ Unverified

**Priority** · 🚨 P0 blocks core behavior · 🟠 P1 visible defect · 🔵 P2 close inspection · ⏸️ Later

🚗 V vehicles · 🏢 B buildings · 💥 X crossover · ⚙️ G GPU and timing. Select a next step for evidence and stock settings.

| Rank · ID | Capability | CPU test | Assembly | Release | Next step |
|---|---|---|---|---|---|
| 1 · V1 | **Separation** | 🔴 Fail · press | 🔴 Fail · offset | 🔴 Failing | 🚨 P0 [Isolate binding](engine/docs/v1-evidence.md#v1) |
| 2 · B1 | **Supports** | 🟢 Pass · support | 🟢 Pass · bay | 🟡 Partial | 🚨 P0 [Keep adjacent bay standing](engine/docs/v1-evidence.md#b1) |
| 3 · V2 | **Crush** | 🟢 Pass · rails | 🔴 Fail · pair | 🔴 Failing | 🟠 P1 [Match wall and pair](engine/docs/v1-evidence.md#v2) |
| 4 · B2 | **Breach** | 🟢 Pass · short wall | 🔴 Fail · tall wall | 🔴 Failing | 🚨 P0 [Trace loose blocks](engine/docs/v1-evidence.md#b2) |
| 5 · V3 | **Fasteners** | 🟢 Pass · clips | 🟢 Pass · corner | 🟡 Partial | 🟠 P1 [Verify full-car scrape](engine/docs/v1-evidence.md#v3) |
| 6 · B3 | **Landing** | 🟢 Pass · impulse | 🟢 Pass · seats | 🟡 Partial | 🚨 P0 [Balance tower reactions](engine/docs/v1-evidence.md#b3) |
| 7 · B7 | **Collapse** | 🟢 Pass · release | 🟢 Pass · 3 floors | 🟡 Partial | 🟠 P1 [Repeat in 5 storeys](engine/docs/v1-evidence.md#b7) |
| 8 · B8 | **Cross-building hit** | 🟢 Pass · split | 🔴 Fail · street | 🔴 Failing | 🚨 P0 [Resolve masonry loss](engine/docs/v1-evidence.md#b8) |
| 9 · V8 | **Pileup** | 🔴 Fail · work | 🔴 Fail · chain | 🔴 Failing | 🚨 P0 [Trace first difference](engine/docs/v1-evidence.md#v8) |
| 10 · V4 | **Body skin** | 🟢 Pass · skin | 🟢 Pass · panels | 🟡 Partial | 🟠 P1 [Check wreck bindings](engine/docs/v1-evidence.md#v4) |
| 11 · V5 | **Wheels and drive** | 🟢 Pass · axle | ⚪ Unverified · car | 🟡 Partial | 🟠 P1 [Verify surviving torque](engine/docs/v1-evidence.md#v5) |
| 12 · B4 | **Materials** | 🟢 Pass · strength | 🟢 Pass · facade | 🟡 Partial | 🟠 P1 [Load assembled wall](engine/docs/v1-evidence.md#b4) |
| 13 · V6 | **Glazing** | 🟢 Pass · taps | ⚪ Unverified | ⚪ Unverified | 🟠 P1 [Bound pane work](engine/docs/v1-evidence.md#v6) |
| 14 · B5 | **Debris** | 🟢 Pass · wake | 🟢 Pass · path | 🟡 Partial | 🟠 P1 [Retest after collapse](engine/docs/v1-evidence.md#b5) |
| 15 · V7 | **Tearing** | 🔴 Fail · tear site | ⚪ Unverified | 🔴 Failing | 🟠 P1 [Localize first break](engine/docs/v1-evidence.md#v7) |
| 16 · B6 | **Fracture cues** | 🟢 Pass · timing | 🟢 Pass · effects | 🟡 Partial | 🔵 P2 [Check play view](engine/docs/v1-evidence.md#b6) |
| 17 · X1 | **Car into bay** | 🔴 Fail · impulse | 🔴 Fail · work and roof clearance | 🔴 Failing | 🚨 P0 [Trace the return strike](engine/docs/v1-evidence.md#x1) |
| 18 · G1 | **Parity** | ⏸️ Later | ⏸️ Later | ⚪ Unverified | ⏸️ [Verify three targets](engine/docs/v1-evidence.md#g1) |
| 19 · G2 | **Real time** | ⏸️ Later | ⏸️ Later | ⚪ Unverified | ⏸️ [Repeat at 1×](engine/docs/v1-evidence.md#g2) |

**Stock Kit** · `kit_midsize` has through-cut headlamps and folding, breakaway mirrors (481 nodes, 388 faces). [Rebuild the current films](engine/docs/integration-baselines.md#inspect-the-paint-and-live-faces-together). The earlier 469-node films predate these defaults.

### Scale targets

**Full scenes** · 🔴 Failed a required check · 🟢 Qualified · ⚪ Unverified

| Required demonstration | Minimum for v1 | Last evidence |
|---|---|---|
| 🔴 **V8 · Vehicles** | Eight fully deformable Vehicle Kit midsize sedans in one pileup. Keep two-car contact detail, self-contact and fresh damage from later hits. | Strict Kit ran 600 steps without rigid projection. Only 6 of 8 cars exchanged impulses. Ordinary opening work regresses. |
| 🔴 **B7–B8 · Buildings** | Two buildings of at least five storeys each. Collapse propagates through three storeys, damages the other building and changes a route. At least 10,000 simultaneously active rigid bodies. | Three decks fell in B. With both walls faced, 271 bodies were active. The finer step failed its energy check. |
| 🔴 **X1 · Crossover** | A sedan takes out a support in a multi-storey building. A falling floor strikes the car. A stronger support holds under the same load. | Weak brackets release and the canopy strikes the car. Strong brackets hold. Contact work and painted roof clearance fail. Multi-storey proof pending. |

Aim for BeamNG vehicle damage and THE FINALS building destruction. For release, [prove each scene separately](engine/docs/v1-release.md#proving-scale) at 1× with **≤8 ms peak GPU physics per simulated 1/60 s** in Chrome WebGPU. Verify the same physical contract on Apple Metal and Linux CUDA.

**✂️ V1 CUT LINE** · All 19 outcomes above require evidence. A passing control or installed feature alone earns no release credit.

## Below the line

⏸️ **Deferred** · City blocks, larger pileups, arbitrary subcell cracks, per-grade material calibration, exhaustive refinement, exact crash-film replicas and detailed dust. [Reopen the smallest relevant item](engine/docs/v1-release.md#below-the-line) when a promised outcome depends on it.

## Contribute

For this branch, follow [Start here](#start-here). For parallel product work, **V1, B1, V2, B2, V3 and B3** can start independently. Rank breaks ties within a [priority](engine/docs/destruction-validation.md#cpu-workflow).

From the checkout root, substitute your ID for `V3`. Freeze the inputs, independent prediction, justified error bound, negative control and stop condition before editing.

```sh
python3 -B engine/tools/acceptance/assignment.py V3
python3 -B engine/tools/acceptance/roadmap.py V3
```

Inspect `results.json` and the replay. Reproduce the smallest failure, then rerun the original scene against main. [Build a work queue](engine/docs/v1-acceptance.md#parallel-cpu-checks) from separate runs.

Update the scorecard, totals and [dated evidence](engine/docs/v1-evidence.md#evidence-ledger-and-maintenance) together. Keep recordings out of Git. Run `python3 -B -m unittest discover -s engine/tools/acceptance`.

### Parallel work and dependencies

<details>
<summary>Show the integration prerequisites for all 19 outcomes</summary>

🚗 V vehicles · 🏢 B buildings · 💥 X crossover · ⚙️ G GPU and timing

Arrows gate integration approval. Independent fixtures and regression diagnosis can start earlier.

```mermaid
flowchart TD
  V1["1 · V1 Contact"] --> V8["9 · V8 Eight cars"]
  V2["3 · V2 Crush"] --> V8
  V3["5 · V3 Attachments"] --> V4["10 · V4 Surface fidelity"]
  V6["13 · V6 Glazing"] --> V4
  V7["15 · V7 Sheet rupture"] --> V4
  V4 --> V8
  V5["11 · V5 Wheels and drive"] --> V8
  B1["2 · B1 Support loss"] --> B7["7 · B7 Three storeys"]
  B3["6 · B3 Landing"] --> B7
  B7 --> B8["8 · B8 Two buildings"]
  B2["4 · B2 Breach"] --> B8
  B4["12 · B4 Materials"] --> B8
  B5["14 · B5 Rest and wake"] --> B8
  B2 --> B6["16 · B6 Visible fracture"]
  B1 & B3 & V1 & V2 --> X1["17 · X1 Car and building"]
  B6 & B8 & X1 & V8 --> G1["18 · G1 Same quality at scale"]
  G1 --> G2["19 · G2 Live Chrome peak"]
```

</details>

[Acceptance guide](engine/docs/v1-acceptance.md) · [Reference comparisons](engine/docs/v1-release.md#what-we-use-as-a-reference) · [Lab checklist](engine/docs/physics-lab-checklist.md) · [Building evidence](engine/docs/measurements/destruction-scorecard.md)
