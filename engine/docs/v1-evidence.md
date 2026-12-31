# Rubble v1 · Acceptance evidence

[Live scorecard](../../ROADMAP.md#cpu-scorecard) · [Automated coverage](#automated-coverage) · [Scale targets](v1-release.md#scale-targets) · [Reference comparisons](v1-release.md#what-we-use-as-a-reference) · [Scene controls](v1-release.md#how-to-decide-a-row) · [Historical runs](#evidence-ledger-and-maintenance) · [Slack legend](v1-release.md#release-legend)

Use the [CPU workflow](destruction-validation.md#cpu-workflow) and [acceptance guide](v1-acceptance.md) from the repository root. Replace `V1` with any row ID.

```sh
python3 -B engine/tools/acceptance/assignment.py V1
python3 -B engine/tools/acceptance/roadmap.py V1
```

- **🚗 Vehicles** · [V1 Separation](#v1) · [V2 Crush](#v2) · [V3 Fasteners](#v3) · [V4 Body skin](#v4) · [V5 Wheels and drive](#v5) · [V6 Glazing](#v6) · [V7 Tearing](#v7) · [V8 Pileup](#v8)
- **🏢 Buildings** · [B1 Supports](#b1) · [B2 Breach](#b2) · [B3 Landing](#b3) · [B4 Materials](#b4) · [B5 Debris](#b5) · [B6 Fracture cues](#b6) · [B7 Collapse](#b7) · [B8 Cross-building hit](#b8)
- **💥 Crossover** · [X1 Car into bay](#x1)
- **⚙️ GPU and timing** · [G1 Parity](#g1) · [G2 Real time](#g2)

## Result legend

Read `results.json` and the replay together. Each result applies only to the selected test.

| Result | Interpretation and action |
|---|---|
| 🟢 `PASS` | The named checks passed. Confirm their scope before crediting an assembly. |
| 🔴 `FAIL` | A measured result failed a check. Isolate the first divergence. |
| ⚪ `UNVERIFIED` | Supply an independent physical prediction. |
| 🧩 `MISSING` | Supply the missing scene or measurement. |
| 🛠️ `ERROR` | Repair the run before grading the physics. |
| ⏳ `UNRUN` | The queue has no recording for this row. |
| 🔁 `RERUN` | The recording does not cover the current checks. Run them again. |

## Outcome criteria

**Independent check** · 📐 Named prediction or control · ⚪ Work gap means contact loss needs a prediction.

**Stock settings** · 🟢 Enabled · 🟡 Partial · 🧪 Fixture or trial only · ⚪ Unverified. An enabled feature can still fail a test.

These are the last observations through 2026-12-19. The whole-car recordings predate the current mirrors and through-cut lamps. Retain unresolved failures until the current stock export is regraded. The [roadmap](../../ROADMAP.md) owns release status. Each section lists the required behavior, then evidence that may cover only part of it.

### V1

**Separation** · ⚪ Work gap · 🟡 Partial · [Legend](#outcome-criteria)

**Cars can pull apart.** A bumper passing through a door or panels swapping sides mid-fold spoils the entire crash.

**Acceptance.** Test self-contact, car pairs and rigid obstacles at every physics step. Zero crossings of intact surfaces or artificial trapping. Start a survivable withdrawal still touching, drive both clear under wheel power and orbit each wreck.

**Evidence.** Stock [withdrawal](integration-baselines.md) fails after the 60 km/h offset crash. The head-on 100 km/h pair backs apart. Contact loss reaches 14.85% and 21.84% respectively in the earlier export. The press from rest also fails its settling check. Separate trapping from drive damage.

[Scorecard](../../ROADMAP.md#cpu-scorecard) · [Tests](#automated-coverage) · `python3 -B engine/tools/acceptance/assignment.py V1`

### B1

**Supports** · 📐 Reactions · 🧪 Fixture only · [Legend](#outcome-criteria)

**Support loss changes the building.** Floating storeys and instant total collapse both destroy credibility.

**Acceptance.** An intact bay holds. Infill loss leaves the supported floor standing. Losing the critical connection produces measurable sag or lean before release. The neighboring supported bay stays up. Check support paths, fallen mass and event order.

**Evidence.** [CPU bays](v1-acceptance.md#floor-bays) release the loaded floor after sag and keep the neighboring bay supported. [Reference and GPU runs](measurements/destruction-scorecard.md) distinguish load paths. The historical load-path model matched 8/8 support-loss classes, with errors in fallen mass and timing.

[Floor support](v1-acceptance.md#floor-bays) passes both sizes and mirrored removals. The live building check remains open.

[Scorecard](../../ROADMAP.md#cpu-scorecard) · [Tests](#automated-coverage) · `python3 -B engine/tools/acceptance/assignment.py B1`

### V2

**Crush** · ⚪ Work gap · 🟡 Partial · [Legend](#outcome-criteria)

**Crush starts at the hit and stays there.** A rubber nose or a hood that folds while the rails stay pristine ruins the silhouette.

**Acceptance.** Light load recovers, heavier load leaves local set. Measure bumper, rail, wheel and cabin motion separately through peak and release. Match the symmetric wall control for crush, set and rebound. An offset hit loads the near side first.

**Evidence.** [Dent, crush-box and twist controls](lab-sections.md) pass on CPU. [Twin rails](v1-acceptance.md#axial-crush) pass the elastic and plastic controls. The car pair misses the wall envelope.

Stock [axial crush](v1-acceptance.md#axial-crush) at 50 km/h reaches 270 mm at the wall and 281 / 308 mm in the pair. Rebound, residual set and reflected launch need work. Both split-wall impulse controls and the loaded fascia probe pass.

[Scorecard](../../ROADMAP.md#cpu-scorecard) · [Tests](#automated-coverage) · `python3 -B engine/tools/acceptance/assignment.py V2`

### B2

**Breach** · 📐 Clearance · 🧪 Fixture only · [Legend](#outcome-criteria)

**A hit opens a believable hole.** A stopped projectile, a breach and a collapsing wall are different outcomes.

**Acceptance.** Predict stop versus through **and** held versus holed versus collapsed for weak and strong hits. Move the hit to a second bay. Damage follows it. Sweep a player-sized probe through the visible opening and verify the adjacent wall still blocks it.

**Evidence.** The [older threshold model](measurements/destruction-scorecard.md) got passage right 15/16 times, both passage and damage only 4/16. The load-path model got both 12/16. In the [CPU wall replay](v1-acceptance.md#full-height-wall), 24 m/s opens only the struck lane at 400 ms. Tying the lintel clears both lanes in separate strikes on the 2.64 m wall. Loose debris still blocks a 2.76 m trial.

[The taller wall](v1-acceptance.md#full-height-wall) blocks a late crossing at 2.94 s. In six of eight runs a loose block’s centre enters a second block, even on clear routes. Preserve the blocked control and test [broken joints under continued compression](v1-acceptance.md#compressed-joints-after-failure).

[Scorecard](../../ROADMAP.md#cpu-scorecard) · [Tests](#automated-coverage) · `python3 -B engine/tools/acceptance/assignment.py B2`

### V3

**Fasteners** · 📐 Pull load · 🟢 Mirrors enabled · [Legend](#outcome-criteria)

**Attachments change the wreck.** A cover peels off one end, a hood pivots on hinges, a mirror folds or breaks under a scrape.

**Acceptance.** Export a corner with cover, reinforcement, lamp and mounts. Retain on a tap, release the loaded clips first on a peel, transfer load to backups, then detach under overload. Check mirror and latch separately. Fastener release alone loses zero sheet area.

**Evidence.** [Clip, backing and latch fixtures](lab-assemblies.md) work. [Kit cover](v1-acceptance.md#cover-release) clips peel in stages. Check local sheet failure separately from mount release. [Kit trials](handoff/vehicle-kit.md) and [bumper experiments](handoff/offset-7371-trials.md) cover selected assemblies.

[Front corner](v1-acceptance.md#cover-release) passes the exported kit pulls, scrape, latch and mirrored miss controls. Transfer to the shipping car remains open.

[Scorecard](../../ROADMAP.md#cpu-scorecard) · [Tests](#automated-coverage) · `python3 -B engine/tools/acceptance/assignment.py V3`

### B3

**Landing** · 📐 Impulse · 🧪 Fixture only · [Legend](#outcome-criteria)

**A slab carries weight into its next hit.** Instant confetti and a whole tower bouncing as one brick both miss the payoff.

**Acceptance.** Track one connected span through fall, contact and a new break on landing. A weak floor below fails where struck, a stronger control holds. Two simultaneous impacts at separate sites must both register. Account for mass and impulse.

**Evidence.** [Skybridge and tower takes](demo-scenarios.md) show hanging and leaning. The tower landed in one long piece. [The two-seat CPU test](v1-acceptance.md#landing) measures the impulse on each side.

[Landing](v1-acceptance.md#landing) passes two heights, both seats and the strong-floor control. Full building evidence remains open.

[Scorecard](../../ROADMAP.md#cpu-scorecard) · [Tests](#automated-coverage) · `python3 -B engine/tools/acceptance/assignment.py B3`

### B7

**Collapse** · 📐 Event order · 🧪 Fixture only · [Legend](#outcome-criteria)

**Collapse progresses storey by storey.** A hanging floor can pull the next one down. A building can lean and fall as its supports fail.

**Acceptance.** At 60 Hz, compare infill loss, partial support loss and loss of critical supports on the same building. Show localized survival, progressive failure across ≥3 storeys and complete collapse in the respective runs. Mirror the weakened side and verify the lean follows the support loss.

**Evidence.** [Frame, tower and apartment takes](demo-scenarios.md) show partial collapse and toppling. The [small bay](v1-acceptance.md#three-floors) passes the load sequence. One apartment outcome changed with timestep.

[Three floors](v1-acceptance.md#three-floors) pass single-cut propagation and mirrored lean in a small bay. Full-scale collapse remains open.

[Scorecard](../../ROADMAP.md#cpu-scorecard) · [Tests](#automated-coverage) · `python3 -B engine/tools/acceptance/assignment.py B7`

### B8

**Cross-building hit** · 📐 Miss control · ⚪ Unverified · [Legend](#outcome-criteria)

**One building damages another.** A falling section crosses the street, breaks into the next building and changes a route.

**Acceptance.** Strike only A. Trace one of its falling sections into B, then a new structural failure in B. Move B outside the fall path and it must hold. Verify usable routes, unaffected supports and the [active-body count](v1-release.md#proving-scale).

**Evidence.** The [street strike](integration-baselines.md) triggers three deck failures in B. Reinforcement prevents the cascade. The 79-body run passes the rebound check only at 10 µs.

[Masonry street](integration-baselines.md) reaches 271 active bodies with both walls faced. With immediate brittle release the 20 µs trial passes. At 10 µs the sequence passes but contact loses 578.74 J against 548.8 J allowed. The light control holds. The isolated 10,000-piece split passes.

[Scorecard](../../ROADMAP.md#cpu-scorecard) · [Tests](#automated-coverage) · `python3 -B engine/tools/acceptance/assignment.py B8`

### V8

**Pileup** · ⚪ Work gap · 🧪 Velocity trial · [Legend](#outcome-criteria)

**A pileup preserves individual damage.** A car already crumpled by the first impact takes a second hit from another direction.

**Acceptance.** All eight cars exchange physical contact in one connected sequence. Compare the opening pair with their isolated control until the next car arrives. Trace later permanent damage to a new contact. Check every vehicle for intact crossings and artificial binding.

**🔴 Merge hold · CPU velocity contact** · `bd9c1366f` against `d5d1e62ab` on 2026-12-19.
The [143-step comparison](https://github.com/Glavin001/rubble/actions/runs/50479259619/job/155757539991) catches excess positive work on both designs. The stock Kit adds 4.80 J at step 33 after the rows remove 70.03 J and rigid projection adds 74.83 J. This measures signed contact work. It does not demonstrate runaway total energy.

**🔎 CPU localization · 2026-12-21.** The [one-round anchored tray](v1-acceptance.md#distinguish-a-force-kick-from-a-contact-impulse) lost 7,588 J before the fix and 358.72725 J after it, against 358.72727 J predicted. The spring reversal, stationary reaction and disconnected rod controls pass. These are component results.

**🧪 Strict velocity mode · stock Kit, 50 km/h each.** 🟢 V8-26 completed 143 steps with zero rigid projections and a peak positive step of 0.00000115 J. 🔴 V8-31 completed 600 steps with the same peak, no reported structural crossings, unresolved hits or rigid projections, but only six cars exchanged impulses. The first follower struck on step 161. Cars 6 and 7 still had 356 and 354 mm of longitudinal clearance at 300 ms. ⚪ Signed work changed from −51.24 kJ at `c5b2e931d` to −51.55 kJ. The independent ledger agreed within 1 nJ, but there is no independent loss prediction.

**🟢 Local crossing proof** · The work trace first changed at step 355. In a local instrumented V8-31 run, log world node positions at steps 354 and 355 before pose decimation. Use car 1 triangle (352, 359, 355) and car 3 node 326. Interpolate all four positions over the step. At `c8c0d4233` the oriented volume changed sign at fraction 0.36491 with barycentric weights (0.00139, 0.59762, 0.40100). The point finished outside the triangle footprint. In the revised run all four cubic Bernstein coefficients of the scalar triple product were positive (3.34, 3.40, 3.31, 3.07 × 10⁻⁵ m³), excluding a crossing for this pair throughout the drift. This is a local proof only.

**🟢 [100 km/h strict opening](v1-acceptance.md#localize-work-before-changing-the-solver)** · 143 steps completed, previously 126. No rigid projection, ground position correction, detected crossing, unresolved contact or measured positive work step. ⚪ The −143.13 kJ net has no independent loss prediction.

**🟢 Independent fixed surfaces** · `cargo test --locked --profile fast -p engine-softbody --lib an_independent_bare_hit` from `engine/`. A second, unrelated flat hit previously changed the tilted face response from a surface-normal impulse to a vertical stop. The 2 kg slider now receives 14.4 N·s and records −23.04 J of centred work on reversal, plus −0.5 J for the separate probe. Both contact orders and tangential escape are covered. This proof assumes stationary faces.

**🟢 Return inside a clearance · 2026-12-22** · Strict contact stopped a pair that was already parting, which added ½ × 27.862 N·s × 1.640 m/s = 22.85 J at step 66 of the legacy opening. A parting pair may now return to the gap it held one step ago and no closer. Its work is then zero by construction. [Derivation and controls](v1-acceptance.md#localize-work-before-changing-the-solver).

| 143-step opening, 50 km/h each, second car offset 0 to 0.5 mm sideways in 0.1 mm steps | Peak positive step | Contact energy removed |
|---|---:|---:|
| Kit · production `d5d1e62ab` | 0.005–4.00 J | 42.2–57.7 kJ |
| Kit · PR ordinary | 0.04–4.80 J | 37.3–50.0 kJ |
| Kit · PR strict | **0 J in all six** | 21.1–22.7 kJ |
| Legacy · production | 4.05–84.76 J | 23.1–39.7 kJ |
| Legacy · PR ordinary | 2.31–26.92 J | 20.6–30.3 kJ |
| Legacy · PR strict | **0 J in all six** | 20.2–22.1 kJ |

The legacy rows use the reverse-test launch, so their unshifted run differs from the production comparison's fixture. ⚪ One run per side cannot rank the two ordinary builds on peak work. The spread within production exceeds the difference between them. The gate and its bounds are unchanged.

**🟢 Strict withdrawal · 2026-12-22** · The cars back apart under strict contact, which cannot fall back to rigid zones. They used to stay hooked because contact itself held them, with no crossing reported. Two paths led there:

- A legacy bumper bar node left through its own car's cover. Contact points off the skin were swept against other cars but never against their own skin. Behind the other car's panel, the node then held it.
- The Kit's rail node `b23r` reaches through openings in its front. The other car's radiator support panel swept its edge through that node's beams, which were not solid to panel edges, and the node ended up behind the panel.

Strict's laws now keep such points inside their own skin and make the beams between them solid to other bodies' panel edges. The crossing audit sees those beams too. `dat_inner_tests` holds both reductions with momentum's answer (2 and 2.5 m/s) and controls. `strict_offset` drives the legacy cars.

| After 1 s of full reverse, bar 6 m | Before | Strict |
|---|---:|---:|
| Kit, 100 km/h each, second car 0, 1, 2, 3, 5 mm over | 5.10 m, hooked (0 mm) | 🟢 5 of 5, 11.05–11.56 m |
| Kit, 60 km/h each, offset 0.9 m plus 0, 1, 2, 3, 5 mm | 4.48 m, hooked (0 mm) | 🟢 5 of 5, 7.48–9.45 m |
| Legacy, 60 km/h each, offset 0.9 m plus 0, 1, 2, 3, 5 mm | 2 of 5 separate (strict's laws) | 🟢 5 of 5, 14.99–16.36 m |

Contact removes 147 to 151 kJ of the Kits' 1,124 kJ at 100 km/h each, and 29 to 33 kJ of the legacy cars' 402 kJ. 🔴 Neither has an independent loss prediction. One dense cluster needed 2,119 rows, so the limit is now 4,096. With 2,048 the legacy opening stopped, or fell back to rigid zones and gained up to 33 J.

**🟢 Edges that turned through each other · 2026-12-22** · The 10.76 m first reported here for the Kit was one run. With strict's laws and the second car 1, 2 or 3 mm over, all three stayed hooked (4.06–4.90 m), with 3 to 7 edges through the other car's hood. Two causes:

- Two hood edges lay 0.00008 mm outside their 0.5 mm gap and were parting when the step began. The sweep's first touch was discarded because the pair was parting, and the rest of the step was only checked for pairs that started inside the gap. The edges then turned through each other. Now the exact sweep checks the rest. `turn_through_tests` holds the closed form.
- Strict's laws in velocity contact (then the trial `DAT_STRICT_LAWS=1`) did not run the exact sweep that strict mode runs on every pair. Now it does.

The withdrawal tests now fail on any edge left through the other car. They did not check that before. Strict mode itself caught these crossings but stopped at 1 mm, where one pair of near-parallel edges needs more than 16 rounds to settle. The limit is now 64 rounds and only steps that used to stop reach it. `strict_kit_one_millimetre_over` drives that crash. Ordinary contact gives the same distances and rigid zones as before at 0 and 1 mm.

**🟢 Turning on return · 2026-12-22** · A pair pulled back after parting is returned to the gap it had a step ago. The points used were the ones closest a step ago, so after an 8 mm slide the impulse was that far off its line: 3.5 N·m·s in one step of the 100 km/h head-on. The return now uses the same shifted points as other hits (see held loads below). `a_return_after_a_slide_does_not_turn_the_pair` fails without it by 8.5 mm, which is the slide speed times the step.

**🟢 Walls and pairs solved together · 2026-12-22** · Strict's laws solved panel pairs and the wall or road in turn, and each turn only added impulses. A push between two panels stayed after the wall had moved them apart. In the legacy sedan's 25% half wall at 108 km/h, two such pushes (74 and 33 N·s) put in 161 J and the step gained 32.4 J. Each turn now starts from the motion without contact plus the other's latest reaction. In the reduced case (`dat_joint`), a node that the wall alone turns to 4 m/s left at 7 m/s before and at 4 m/s now.

**🔴 Kit strength against real sedans** · The stock Kit is already too stiff, so a stronger Kit is not the fix for the strict withdrawal. Medians of eight S11 runs into the rigid wall at 56 km/h on `7ac2ee5d0`. Fleet ranges and their sources are in [S11](../crates/engine-softbody/src/crash_reference/s11_ncap_frontal_56.rs).

| S11, 56 km/h | Real sedans | Kit, default contact | Kit, velocity contact |
|---|---:|---:|---:|
| Dynamic crush (m) | 0.617–0.753 | 0.581 | 0.587 |
| Length lost (m) | 0.311–0.602 | 0.290 | 0.321 |
| Time to stop (ms) | 62.7–76.3 | 60.7 | 60.2 |
| Mean deceleration (g) | 21.0–25.4 | 26.0 | 26.2 |
| Peak deceleration (g) | 31.9–44.5 | 50.1 | 49.5 |
| Restitution | 0.057–0.194 (bar 0.25) | 0.283 | 0.270 |

The Kit carries no occupants or ballast, and added mass would increase its crush. Contact takes about 20 of the 174 kJ, so removing all of that loss would add roughly a tenth to the energy its beams absorb. Reproduce from `engine/` with an export as in [the springback trace](crash-reference.md#trace-springback-in-the-kit-midsize), `DAT_RESPONSE=vel`, `continuous` contact, 8 runs and height `-20`.

**🟢 Strict contact against a flat wall** · S11 with strict contact used to stop at first impact. The surface pass stops an approach by velocity in a 2–2.5 cm band, then also pushed panels away from the wall by position. That push moved single nodes up to 1.9 mm with no velocity, which used up the 2 mm gap to the panel behind. Strict contact now leaves that push out at any fixed box, whose faces the node guard holds and whose edges it sweeps. Curved shapes keep it.

All 16 stock Kit runs finish with zero rigid projections, no energy gain and no colliding node inside the wall. Medians of eight, `rebound_probe … 56 strict 8 -20` and the same at 100:

| Kit into a rigid wall | 56 km/h, velocity | 56 km/h, strict | 100 km/h, velocity | 100 km/h, strict |
|---|---:|---:|---:|---:|
| Dynamic crush (m) | 0.587 | 0.596 | 0.971 | 1.060 |
| Length lost (m) | 0.321 | 0.333 | 0.647 | 0.691 |
| Peak deceleration (g) | 49.5 | 50.0 | 92.4 | 78.4 |
| Restitution | 0.270 | 0.283 | 0.194 | 0.193 |
| Centre-of-mass travel (m) | 0.515 | 0.512 | 0.733 | 0.775 |

Two Kits meeting head-on should each travel as far as one Kit into a wall at the same speed. Under strict contact each travels about 0.56 m at 56 km/h and 0.87 m at 100 km/h (±0.02 m), 9% and 12% too far. The Kit is still stiffer than real sedans at 56 km/h. The remaining excess is in how two fronts engage, not in wall contact. A non-colliding bracket node (`bpbeam_frg1`) reaches 30 mm into the wall in one strict run and up to 96 mm under ordinary velocity contact.

🔴 Cars without the wall guard are not covered. The legacy sedan without it still stops at 56 km/h. Poles are untested in strict mode.

**🟢 Half wall on the CPU** · The wall guard stopped motion toward the face nearest a node's end point. Beside the wall's edge that is the side, so nodes went through the front. It also ignored the World's fixed bodies, which is how the lab page has its wall. The guard now uses the face the node enters by, tests the whole move rather than only its end, and covers fixed World bodies, which take the reaction. Contact is rechecked against the wall after every response.

Deepest colliding node inside the wall, checked every step, 108 km/h, wall as a fixed World body:

| Car, overlap | Position contact | Velocity contact |
|---|---:|---:|
| Kit, 50% | 18.6 → **0 mm** | 121.1 → **0 mm** |
| Kit, 75% | 38.2 → **0 mm** | 165.9 → **0 mm** |
| Legacy sedan, 50% | 20.9 → **0 mm** | 94.7 → **0 mm** |

With position contact, 16 crashes (both cars, 56 and 108 km/h, 25–75% overlap) let nodes in 12 times before and never now. The 24 flat-wall S11 runs are bit for bit as before.

Contact work grows because parts that used to pass through the wall now stop at it. For the Kit with velocity contact it goes from −48 to −72 kJ at 50% and −51 to −69 kJ at 75%, about 11% of the kinetic energy. The flat wall takes the same share (20 of 174 kJ). The largest gain in one step falls from 2.0 to 1.0 J, and from 23.5 to 13.6 J at 75%. That 13.6 J is still open.

Run `half_wall_entry` in `engine-softbody-authoring`, or `wall_crash_probe` with `PROBE_WALL=1 PROBE_PROXY=1 PROBE_KMH=108 PROBE_OVERLAP=0.5 DAT_ENERGY=1` and `PROBE_CONTACT=vel`.

Brackets such as `bpbeam_frg2l` still enter, by up to 46 mm. They are the Kit's deliberate stiffening nodes, which collide with nothing. Count colliding nodes when judging wall entry.

**🟢 Wall edges in strict contact** · Keeping nodes out is not enough. The wall's edge still cut panels whose corners were all outside, in every contact mode. Strict contact now also sweeps each fixed box's edges and corners against the car's panels, and the wall takes the reaction. The position push that used up the gap behind a panel is no longer needed at a box, so strict contact runs through half walls instead of stopping at first touch.

Deepest point of any colliding panel in the wall, 108 km/h, and contact's work as a share of the kinetic energy:

| Kit, overlap | Position contact | Velocity contact | Strict |
|---|---:|---:|---:|
| 25% | 36 mm | 91 mm | **0 mm**, 1.7% |
| 50% | 58 mm | 65 mm | **0 mm**, 5.1% |
| 75% | 11 mm | 29 mm | **0 mm**, 4.6% |

All 16 strict crashes (Kit and legacy sedan, 56 and 108 km/h, 25, 40, 50 and 75% overlap) finish with no panel or node over 0.001 mm inside. The largest energy gain in one step is under 1 mJ in all of them. The legacy sedan at 56 km/h and 50% gained 0.42 J at step 179, because the node guard stopped a node that was leaving the wall dead where it was. Since 2026-12-30 it lets the node go and the gain is 0.0002 J. Reproduce with `PROBE_CONTACT=strict` in the probe above.

🔴 In the same Kit crashes contact still adds energy in single steps: up to 37.6 J with position contact (50% overlap, step 124) and 13.6 J with velocity contact (75%, step 220). Both were there before this change.

🔴 Position and velocity contact still let the edge cut panels. Sweeping the edge there too stops it, but their rigid fallback then freezes parts against the wall and contact absorbs 131 kJ instead of 72 kJ. They are unchanged. Fixed hulls and cylinders have no edge sweep yet. 🔴 The kernels have none of this, so the browser still shows the entry. That work is deferred.

**🟢 Velocity contact solves by strict's laws · 2026-12-30** · Velocity contact is still off by default, and default contact is unchanged. Where velocity contact is on, it used to add energy for two reasons:

- **Rigid blocks.** A step it could not settle was finished by freezing parts into rigid blocks. That changed speeds but kept the impulses already applied, which then belonged to other speeds. Up to 98 J in one step.
- **Parting pairs stopped dead.** A pair moving apart and kicked back by its beams was held where it was, which adds ½ × impulse × parting speed.

It now solves by strict contact's laws and keeps its rigid blocks only for a step they leave unresolved. The trial variable `DAT_STRICT_LAWS` is gone. `Dat::velocity_laws = false` gives the replaced contact, as a control for tests.

The trial still gained up to 0.043 J and used rigid blocks in some crashes a few millimetres away. Twelve causes, each with a small test that failed before its fix (`ccd_slid_past_tests`, `dat_inner_tests`, `dat_ground`, `dat_static`):

| Cause | Answer by hand |
|---|---|
| Two edges that slide past one another were refused and refitted until the rounds ran out | Settles in one solve |
| A contact point moved to where the hit began was allowed 2% of the clearance, not of the held gap | Keeps the held gap |
| The wall guard stopped a node that was leaving the wall | 0 J (was 0.42 J in a half-wall crash) |
| Two fits of one pair alternated for ever | Keeps the fit that passed |
| The road's last reaction counted a pair that had kept its gap as unresolved | Resolved |
| A parting pair that also turned was refused the speed it left with | 2 N·s, 0 J (was 1.5 J) |
| Road friction opposed the slide after the step's kick, so a node turned round was pushed the way it had been going | 0 J (was 3 and 15 J) |
| A push on a pair that slid in the step acted up to 15 mm off its line and turned the cars | 0 N·m·s (148 of 18,067 pairs turned; the legacy head-on's worst step was 6.3 N·m·s and is 0.6) |
| A support, which only pushes two parts apart when they press together, was swept as a solid bar. A hood edge hooked on one and held two cars together | Passes at its full 5 m/s (was stopped to 2.5) |
| A node leaving over a panel's side was sent between two contact directions for ever | Settles (4,732 of 20,000 did not) |
| Two nearly parallel edges swung between two closest points. Halving the way between fits settles only points that move less than three times as far back | Settles (1,000 of 1,000 did not) |
| A fit was read off the far side of a motion that took two edges through each other. It found a gap and carried nothing | Held where they met (458 of 1,000 were unresolved) |

**The production check** · All four velocity-opening measurements and all nine reverse measurements against `bd524cf5e` pass, with the check, its limits and its crashes as they were.

| Design · km/h each, main → now | Peak gain (J) | Positive sum (J) | Net removal (kJ) | After reverse (m) |
|---|---:|---:|---:|---:|
| Kit · 50 opening | 4.00 → 0 | 19.12 → 0 | 42.1 → 19.9 | |
| Legacy · 50 opening | 4.38 → 0 | 6.27 → 0 | 38.1 → 10.0 | |
| Kit · 100 head-on | 0.063 → 0 | 0.203 → 0 | 289.0 → 147.6 | 14.23 → 11.61 |
| Kit · 60 offset | 0.168 → 0 | 0.725 → 0 | 42.4 → 29.8 | 15.76 → 7.02 |
| Legacy · 100 head-on | 24.03 → 0 | 50.32 → 0 | 125.1 → 108.1 | 18.85 → 18.96 |
| Legacy · 60 offset | 75.97 → 0 | 329.53 → 0 | 37.8 → 33.7 | 13.55 → 14.71 |

**Twenty crashes a few millimetres apart** (`velocity_contact_shifts`) · Lowest to highest over the second car 0 to 4 mm further over, before (#210) → now. No crossings, unresolved contacts or rigid blocks in any.

| | Largest gain in a step (J) | Crash energy removed | Rigid blocks | After reverse (m) |
|---|---:|---:|---:|---:|
| Kit head-on | 0.11–2.24 → 0 | 22.4–25.8 → 13.1–13.4 % | 10,957–29,265 → 0 | 6.40–12.15 → 11.02–11.61 |
| Kit offset | 0.46–37.66 → 0.00002 | 9.9–15.0 → 7.4–7.6 % | 5,559–15,499 → 0 | 11.41–15.96 → 6.62–8.91 |
| Legacy head-on | 7.88–33.89 → 0 | 11.5–15.0 → 9.4–9.9 % | 8,908–63,533 → 0 | 3.71–18.38 → 18.96–20.00 |
| Legacy offset | 12.73–57.41 → 0.00006 | 7.7–10.9 → 7.6–8.9 % | 5,565–13,406 → 0 | 11.79–14.18 → 14.09–15.73 |

The energy removed has no independent prediction, so that loss is ⚪ UNVERIFIED.

**🟢 Thirty more, outside the test** · The Kit 5 to 14 mm over and the legacy sedan 5 to 9 mm are as clean: at most 0.00008 J, no crossings, unresolved contacts or rigid blocks. 🟡 Five Kit offsets (5, 11, 12, 13 and 14 mm) are only 4.2 to 5.4 m apart after 1 s of reverse. They are slow, not stuck. No contact force acts between the cars at any time in the reverse and they keep speeding up. The slowest, 13 mm, is 19.0 m apart after 2.6 s. Default position contact leaves three of the 15 Kit offsets (0, 2 and 8 mm) hooked at 3.4 m.

**CPU cost** · Over the 0 mm crash of each kind (1.6 s simulated), `step` takes 1.7 times what the replaced velocity contact does (94 and 55 s), with the same bit-identical speedups on both sides: offsets 1.0 and 1.2 times, Kit head-on 2.2, legacy head-on 2.5. The replaced contact gave up early and froze the parts instead. The rest is spread over many functions, and the first is a triangular solve whose order fixes its last bit. 🔴 On a GPU the exact cluster solve is the hard part: up to 4,000 rows, one pivot at a time.

**Known limits**

- Random pairs of one node and one panel, placed and moved at random with 1 kg nodes, still gain energy in about 1% of cases, nearly all with the node on the panel's other side a step earlier.
- Edge pairs at 1 to 30 µm and panels 3 mm wide are left unresolved in up to 0.3% of cases. Nearly parallel edges with random velocities within 3 m/s of a crash's own are in up to 1.5%, and in up to 37% close to the worst state found. No crash here shows any of these.
- 🔴 The legacy sedan's skin is moved out from its nodes, and those skins overlap in every contact mode. In its 50 km/h opening they overlap more with the laws: summed over 200 steps, 6,281 cuts against 2,375 with the replaced velocity contact and 781 with default contact. The metal has no crossings in any of them. The Kit's skin is on its nodes, so it has none of this.

**Results of the earlier trial, 2026-12-22**

| Check, velocity contact | Bar | Default | Strict laws |
|---|---:|---:|---:|
| Kit opening, peak step, 6 runs | production 0.005–4.00 J | 0.04–4.80 J | 🟢 0 J |
| Legacy opening, peak step, 6 runs | production 4.05–84.76 J | 2.31–26.92 J | 🟢 0 J |
| Kit half wall 108 km/h, 50%: panel depth, contact work | 0 mm | 65 mm, 72 kJ | 🟢 0 mm, 34 kJ |
| `velocity_ball_100`: paint overlap | 70 mm | 58 mm | 🟢 62 mm (74 before the fix below) |
| `velocity_head_100`: angular momentum error in a step | 2.0 N·m·s | 0.4 | 🟢 1.0 (2.8 before the fixes) |
| `velocity_side_60`: unresolved steps | 0 | 0 | 🟢 0 (41 before the fix below) |
| `backs_apart_velocity_contact`: Kits 100 km/h, after reverse | 6 m | 10.53 m | 🟢 11.56 m |
| `backs_apart_offset_velocity_contact`: Kits 60 km/h, offset | 6 m | 🔴 ignored, fails | 🟢 7.48 m |
| Legacy sedans 60 km/h offset, after reverse, 5 shifts of 0–5 mm | 6 m | 🟢 5 of 5 separate | 🟢 5 of 5 separate |

The return rule alone is not enough: without the rest of strict's laws the Kit opening peaked at 28.6 J. 

**🟢 Angular momentum in a sliding hit** · Each step moves nodes from their start positions, so an impulse acts there. A row fitted where the pair ends up turned it by impulse × slide: 1.5 N·m·s from one node that slid 17 mm over a panel. Strict's laws now move the contact point to the one under the node at the start, along the same direction (`shift_weights`), when that point is inside the feature, has the same gap at the fit and does not move more than ten times the arm it removes. Moving it without those limits sent 95 to 555 pairs to the rigid zones. `ccd_lever_tests` holds the closed form: under 0.0001 N·m·s, against 0.05 for ordinary contact. In the strict S11 runs medians move by under 1% (56 km/h) and 3% of crush (100 km/h), with no projection or energy gain.

**🟡 Held loads** · The side impact's 41 unresolved steps were one node squeezed between the road and the other car. A bare-sheet version of that squeeze (`dat_squeeze_tests`) showed three causes, now fixed under strict's laws only:

- Pairs without paint thickness were listed without the 0.5 mm that contact holds them at, so a sheet fell through most of that gap.
- The solver's 1% closing slack was spent again every step and wore a held gap to 0.03 mm, where strict contact stopped. The slack is now 0.1%.
- Any nonzero last road reaction counted as unresolved. It is now accepted when it takes no more gap than that slack.

Of 72 squeezes held for 1 s, 28 stopped strict contact with only the first fix and 5 do with all three. 🔴 What remains is mostly loads of 4 to 1 or more: the road and the pair take turns, and need more turns than the budget. The [joint solve](#v8) makes their answer exact but not faster. Such steps are still charged as unresolved, and the test's control checks that.

**⚪ Tried and not kept: jumping to the limit · 2026-12-22** · With a load r times the squeezed node, each road and pair turn leaves r / (1 + r) of the error. A second sweep of 72 squeezes (0.1:1 to 64:1, held 1 s) has no stops up to 4:1 and 11 of 27 from 8:1. Extrapolating each node's reaction once its ratio repeated cleared 2:1 and all five stops at 8:1, but 16:1 and up went from 6 to 7. It also stopped the legacy sedan's 25% wall crash at 108 km/h, which passes without it, although 12 runs at overlaps of 23% to 27% were clean. A jumped start can be one the pair solve cannot settle, and strict stops before a plain turn corrects it. Next: solve the road as rows in the pair solve, with its friction, so no turns are needed.

The side impact now passes, with 0 mm of paint overlap.

**🟢 Three stops and overlaps removed · 2026-12-22**

- **Edges that align.** Two mirrored bumper edges 122 mm apart became exactly parallel during a step. Their normal flips there, and the sweep read that as a crossing. It could not be solved, so strict contact stopped in the 100 km/h head-on and strict's laws used 6 rigid zones. The sweep now also needs the edges to meet. `mirrored_edges_do_not_meet_when_they_align` has real crossings as its control. Both head-on runs now use no zones.
- **Rounding read as lost gap.** The Kit 60 km/h offset crash with the second car 2 mm over stopped on a headlamp folded to a 0.010 mm gap. The step took 0.2% of that gap, but 32-bit dot products of world coordinates read 2.4%. Strict's laws now measure it in 64-bit and allow only the end position's own last place. A 5% loss and a crossing still fail.
- **A ball met the metal, not the paint.** Contact between cars keeps each car's paint thickness, but a sphere kept only its radius. The door's paint is 46 to 55 mm outside its nodes. Strict's laws now count it. Ordinary contact keeps the old rule, because its rigid zones then remove 12 kJ instead of 7 kJ from the ball. Under strict's laws the removal goes from 4.8 to 5.6 kJ.

**🟡 What is still open** · The pileup below and the held squeezes above are also open.

Against the flat wall, keeping internal parts inside raises the Kit's restitution from 0.210 to 0.237 at 56 km/h (bar 0.25) and lowers the length lost from 0.333 to 0.315 m (real sedans 0.311–0.602 m). The Kit was already stiffer than real sedans. Medians of 8 strict runs, no energy gain or rigid projection.

**🟢 Pressed paint: strict is right, the old test is not** · Two legacy sedans pushed together gently, measured between their paint surfaces after 6 s:

| | Ordinary | Strict laws |
|---|---:|---:|
| Noses overlap | 🔴 44 mm | 🟢 1.7 mm |
| Energy contact removed | 51 J | 6 J |
| Rigid zones | 485 | 0 |

`generated_powered_vs_coast` required the metal nodes within 1 mm, which only happens after ordinary contact lets the paint sink in. It also required rest within 1.25 s. Strict removes less energy, so the cars rebound first and rest by 1.5 s. With the owner's agreement (2026-12-30), `pressed_paint_holds_and_releases` replaces it, and `strict_pressed_paint_holds_and_releases` does the same for strict contact. Both measure the surfaces (bar 5 mm, at rest within 3 s, reverse must beat coasting), and keep the old test's checks that the metal never meets, no panel dies and the motors do the work. Both rest 1.8 mm in. The contact that was replaced rests 43 mm in and fails. The Kit rests under strict's laws by 2 s.

**🔴 Strict pileup past the deadline** · A diagnostic continuation past 600 steps connected all eight cars. Second, third and fourth transfers came at 80.5, 202.5 and 343 ms. It gained no energy. Strict then stopped at step 709. In a 589-row cluster, car 2 face (267, 279, 272) against car 0 node 18 under 85 N·s pushes 0.0000114 m/s past its bound, against a rounding limit of 0.0000105 m/s. Eight refinement sweeps instead of one did not settle it. The limit is unchanged. Reaching car 6 by 300 ms needs the car ahead to lose 0.5 m in 94 ms after its own contact at 206 ms, a mean 11.5 g at its tail. The measured transfer took 137 ms, or 5.4 g.

**🟢 X1 with strict contact, trial only** · The +8.82 J step disappears in both runs. The largest gain is 0.00028 J, against a 0.0001 J limit. Weak brackets release at 88.5 and 89 ms, the canopy lands at 380.5 ms and strong brackets hold. The audit reports up to 8.50 N·s unpaired because it omits the road. That matches the reported road reaction within 0.0003 N·s on the steps checked.

**🔴 Other controls** · All six ordinary velocity work traces matched `c5b2e931d` byte for byte. The thirteen metrics that were worse than production pass since velocity contact took strict's laws (2026-12-30, above).

**🔴 Stock V8 remains open.** At step 33 the [work audit](v1-acceptance.md#localize-work-before-changing-the-solver) records 39 failed row conditions across passes (3 excess closing, 36 excess push). The largest 32-node rigid projection loses 311.68 J kinetic energy. Its force-kick term adds 370.86 J to the work calculation, leaving +59.18 J before other contributions. Twenty-four failed rows share nodes with this group. Next isolate the coupled normal residuals on that group. Preserve unilateral bounds, momentum, drift and work checks. Do not apply the fixed-support result to freely moving cars.

**Longer controls, before strict's laws** · The 2026-12-30 table above replaces these. Local fast profile, identical launch helper and stock export. Each cell gives main → PR. All final distances exceeded 6 m and nine work comparisons regressed. Reproduce with `python3 -B engine/tools/acceptance/production_wall.py --reverse-only`.

| Design · km/h each | Peak gain (J) | Positive sum (J) | Net removal (kJ) | After reverse (m) |
|---|---:|---:|---:|---:|
| Kit · 100 head-on | 0.063 → 2.026 | 0.203 → 3.264 | 289.0 → 258.0 | 14.23 → 10.53 |
| Kit · 60 offset | 0.168 → 1.009 | 0.725 → 3.464 | 42.4 → 60.5 | 15.76 → 15.96 |
| Legacy · 100 head-on | 24.03 → 33.89 | 50.32 → 99.73 | 125.1 → 128.3 | 18.85 → 18.38 |
| Legacy · 60 offset | 75.97 → 57.41 | 329.53 → 331.58 | 37.8 → 31.1 | 13.55 → 12.06 |

A trial checked both endpoint normals for bare features and required extra clearance for offset surfaces. Both short openings passed. The offset Kit finished only 3.23 m apart in the longer test. Discarded. Start with the Kit's first changed relist at step 5 in the opening. An additional row replaced a loaded edge's 0.249 N·s warm start with a near-zero increment. Accumulating the impulses alone failed the production comparison. Test the coupled response before changing how it groups contacts.

**🟢 V8-12 and V8-13 controls · ⚪ loss unverified** · These opt-in tests use new APIs absent on main. Run from the repository root.

```sh
python3 -B engine/tools/acceptance/cpu.py V8 --only V8-12 V8-13
```

The [earlier failure](https://github.com/Glavin001/rubble/actions/runs/50479259623/job/155757630359) added 0.000890 J at step 10 and left three structural crossings on the final 150 mm right-hand sample. A small incremental impulse can still add work after an earlier impulse. Refined pressure now checks complementarity to velocity precision on loaded relists. All four follow-ups passed locally with a maximum positive step of 0.00001155 J and zero sampled structural crossings, offset crossings or unresolved contacts. The 0.0001 J step guard now extends through the rear hit. A component result cannot qualify the default chain.

**Eight Kit cars** · Two local recordings matched byte for byte. All eight joined by 263.5 ms. The work guard first failed at 4 ms and peaked at 4.80 J at 16.5 ms.

**Earlier kit.** The [kit chain](integration-baselines.md) matches its isolated opening. All eight participate by 261.5 ms. No sampled crossings. Contact removes 7.23% by 300 ms and adds energy on 25 steps above tolerance.

Six untouched followers already change rest lengths. [V8-24 and V8-25](v1-acceptance.md#stock-vehicle-triage) isolate suspension loading and contact work. Step gain peaks at +3.416 J at 54.5 ms. Loss reached the historical 5% marker at 137.5 ms.

[Scorecard](../../ROADMAP.md#cpu-scorecard) · [Tests](#automated-coverage) · `python3 -B engine/tools/acceptance/assignment.py V8`

### V4

**Body skin** · 📐 Ownership · 🟢 Cutouts enabled · [Legend](#outcome-criteria)

**The surface follows the structure.** A shiny rigid grille ahead of the crushed nose reads as a miss even if the beams are correct.

**Acceptance.** Fail export for a required collider with zero faces, uncovered exposed members or wrong fragment binding. Overlay live faces, part IDs and paint on the same frames. No floating trim, stretched bridges, flicker or disappearing intact panels. Enforce the paint limits below.

**Evidence.** [Checked panel export](lab-sections.md#checked-detachable-panel-export) rejects 18 invalid mutations. Coverage of all generated assemblies and production skin remains open.

[Two-panel export](v1-acceptance.md#paint-after-release) preserves the paint through a partial and a complete release. Glazing, tears and the full sedan remain open.

[Scorecard](../../ROADMAP.md#cpu-scorecard) · [Tests](#automated-coverage) · `python3 -B engine/tools/acceptance/assignment.py V4`

### V5

**Wheels and drive** · ⚪ Work gap · 🧪 Fixture only · [Legend](#outcome-criteria)

**The stance and steering tell the story.** A wheel inside a door or a car still steering through a broken link gives the game away.

**Acceptance.** Compare a curb tap with an offset wheel strike. Track hub travel, tyre contact, ground clearance and surviving torque paths. A disabled corner must have a recorded mechanical cause. Verify remaining drive and braking on a recoverable hit.

**Evidence.** [Wheel and suspension controls](physics-lab-checklist.md) cover rolling, tread and shocks. [CPU shaft breaks](v1-acceptance.md#drive-paths) disable the affected motor. Damaged corners need integration.

[Split axle](v1-acceptance.md#drive-paths) breaks only the struck drive path on a hard curb hit. The kit midsize sedan still needs verified bindings.

[Scorecard](../../ROADMAP.md#cpu-scorecard) · [Tests](#automated-coverage) · `python3 -B engine/tools/acceptance/assignment.py V5`

### B4

**Materials** · 📐 Strength · 🧪 Fixture only · [Legend](#outcome-criteria)

**Material and connections matter.** Glass, infill and reinforced framing should leave different silhouettes under the same hit.

**Acceptance.** Check mass, bonds, anchors and collision after import. A calibrated hit breaks glazing before infill and leaves the frame. A local blast near a connection changes support there. Move the source and repeat. A distant control stays intact.

**Evidence.** [Fracture assets and bond tests](../crates/engine-fracture/tests/host/) and [blast and support reactions](destruction-reactions.md) exist. [Imported CPU sections](v1-acceptance.md#materials-and-secondary-damage) match predicted failure steps.

[Material response](v1-acceptance.md#materials-and-secondary-damage) matches the predicted failure order. Pressure damage follows the source. An assembled building remains open.

[Scorecard](../../ROADMAP.md#cpu-scorecard) · [Tests](#automated-coverage) · `python3 -B engine/tools/acceptance/assignment.py B4`

### V6

**Glazing** · ⚪ Work gap · 🟡 Partial · [Legend](#outcome-criteria)

**Glass cracks locally and behaves differently by construction.** An intact-looking pane must still obstruct a second hit.

**Acceptance.** Compare retained windscreen and releasing side pane under matched strikes. Verify local whitening, clear undamaged regions and a second probe blocked or admitted by the surviving geometry.

**Evidence.** V6-34 passes all 12 intact trials. At 100 km/h, V6-41 opens both side panes after 3.5–4 ms and keeps the windscreen in contact. V6-42 previously failed energy checks. Loss is unverified. The stock CPU kit passes all six V6-10 elastic point taps and V6-22 paired recoil. [Mounted glass](lab-rupture.md#mounted-glazing-and-a-second-strike) passes both probe masses. An independent point gets through the bare opening and rebounds from the retained fragment.

[Stock glazing](v1-acceptance.md#exported-glazing) passes nine second-strike trials. All six side strikes lose 19.59–31.30% through contact. The old percentage verdicts are retired. Rerun the gain check and verify work independently.

[Scorecard](../../ROADMAP.md#cpu-scorecard) · [Tests](#automated-coverage) · `python3 -B engine/tools/acceptance/assignment.py V6`

### B5

**Debris** · 📐 Rest load · 🧪 Fixture only · [Legend](#outcome-criteria)

**Rubble comes to rest and stays usable.** Sliding foundations, jittering floors or invisible walls spoil the aftermath.

**Acceptance.** After settling, track supported fragments for 5 s. No unforced wake-ups, new breaks or visible drift. Sweep the route, stand a load on a surviving slab and hit a resting fragment again. It must wake and collide.

**Evidence.** [Recorded collapses](demo-scenarios.md) reach the ground. A [small CPU scene](v1-acceptance.md#rest-and-renewed-motion) verifies rest, renewed motion, clearance and load. Repeat across the full collapse.

[Rest and renewed motion](v1-acceptance.md#rest-and-renewed-motion) pass a shifted ram control and a service load. Real-time sleeping remains open.

[Scorecard](../../ROADMAP.md#cpu-scorecard) · [Tests](#automated-coverage) · `python3 -B engine/tools/acceptance/assignment.py B5`

### V7

**Tearing** · ⚪ Work gap · 🧪 Fixture only · [Legend](#outcome-criteria)

**The load selects where ordinary panels tear.** A dent can persist without tearing. A local overload can open a tear and leave hittable edges.

**Acceptance.** Keep stock independent of the hit. Require light, overload, moved and withheld strikes. Retain ≥99% of rest and collision area, no bridges or crossings, both lips hittable and actual openings passable. Repeat on an exported panel with unchanged physics across visual densities. A seam, plug or clip release cannot substitute.

**Evidence.** [Uniform stock](lab-rupture.md#uniform-sheet) retains 100% of the material in the CPU lab. Both hard shots initiate 115 mm from the strike against a 100 mm limit. In V7-19 the elastic trial moves the first break to 30 mm from the strike. Recheck V7-21 through the next contact with a work prediction.

Preserve torn material and collision coverage on initially uniform sheets. An [isolated moving probe](v1-acceptance.md#moving-torn-edges) hits both lips in separate trials. The lab retains all sheet area. The moving punch hits retained material twice. Check step 55 and the off-lane tear. Loss needs an oracle.

[Scorecard](../../ROADMAP.md#cpu-scorecard) · [Tests](#automated-coverage) · `python3 -B engine/tools/acceptance/assignment.py V7`

### B6

**Fracture cues** · 📐 Timing · 🧪 Fixture only · [Legend](#outcome-criteria)

**Fracture is legible from play distance.** Fresh interior surfaces, shadows and a short burst of chips reveal depth and contact.

**Acceptance.** In Chrome, inspect the breach from both sides. No see-through cut faces or detached shadows. Chips and dust start at recorded impacts. With effects off the same debris, surviving supports and route remain, with identical physics.

**Evidence.** [Lab takes](demo-scenarios.md) have impact effects. The historical destruction page had flatter shading and fewer cues.

[Fracture effects](v1-acceptance.md#fracture-effects) follow both shear failures. The tap and miss emit nothing. Verify cut faces, shadows and the production emitter separately.

[Scorecard](../../ROADMAP.md#cpu-scorecard) · [Tests](#automated-coverage) · `python3 -B engine/tools/acceptance/assignment.py B6`

### X1

**Car into bay** · ⚪ Work gap · ⚪ Unverified · [Legend](#outcome-criteria)

**Vehicles can trigger structural failure.** A damaged support gives way and a falling floor strikes the car.

**Acceptance.** Choose a vulnerable bay with a documented load path. Record car crush, loss of support, collapse above and a second dent from falling material. Repeat with a stronger support. No scripted breaks, tunnelling or double-counted impulse.

**🔴 Stock Kit · `c7d5415fa`** · The weak brackets release at 109 and 109.5 ms. The canopy hits the car at 515.5 ms. The stronger brackets hold. Both runs show +8.82 J of contact work at step 103. The stronger control still has late beam changes.

**🔴 Visible clearance** · [Reproduce the roof test](integration-baselines.md#inspect-the-paint-and-live-faces-together). The weak case has at least 0.49 mm of node clearance across 521 poses, yet the weighted roof reaches 29.90 mm through the canopy at 557.5 ms. The strong control has over 300 mm of roof clearance across 416 poses. Check the authored roof crown against the collision surface before changing contact response.

**📚 Historical** · The earlier [kit strike](integration-baselines.md) reached 11.04 kN and neither bracket released. Keep this result separate from current stock.

[Scorecard](../../ROADMAP.md#cpu-scorecard) · [Tests](#automated-coverage) · `python3 -B engine/tools/acceptance/assignment.py X1`

### G1

**Parity** · 📐 Same inputs · ⚪ Unverified · [Legend](#outcome-criteria)

**Quality holds at scale.** Players can follow the same deformation and breakage in a crowd or across a street.

**Acceptance.** Apply the same physical limits, strict parity where required and [reference review](v1-release.md#what-we-use-as-a-reference) to isolated and large scenes. Check normal Chrome settings and inspect each disputed impact in slow motion.

**Evidence.** [CPU checks](physics-lab-checklist.md) and [GPU fracture replay](../tools/destruction-matrix/run.sh) cover parts of the problem.

[Scorecard](../../ROADMAP.md#cpu-scorecard) · [Tests](#automated-coverage) · `python3 -B engine/tools/acceptance/assignment.py G1`

### G2

**Real time** · 📐 Live timing · ⚪ Unverified · [Legend](#outcome-criteria)

**Every collision plays in real time.** A pause at peak destruction hides the most important moment.

**Acceptance.** For every [release scene](v1-release.md#scale-targets), sustain 1× with ≤8 ms peak GPU physics per simulated 1/60 s across repeated runs. Verify the required load during impact and report drawing separately.

**Evidence.** The [Chrome gate](../tools/webgpu-profile/peak-gate.sh) has derby rows. It lacks a qualifying multi-building collapse.

[Scorecard](../../ROADMAP.md#cpu-scorecard) · [Tests](#automated-coverage) · `python3 -B engine/tools/acceptance/assignment.py G2`

## Automated coverage

All 19 requirements have grading rules. See the [scorecard](../../ROADMAP.md#cpu-scorecard) for results.

**Coverage** · 🧪 CPU test count · 🎞️ Registered reader (— means none) · ✅ Valid / ❌ rejected synthetic examples. These counts measure test coverage only.

| ID | 🧪 CPU tests | 🎞️ Replay | ✅ / ❌ | Next proof needed before accepting the row |
|---|---:|---|---:|---|
| V1 | 28 | Edges | 2 / 6 | The default CPU solver retains [redirected contacts](v1-acceptance.md#redirected-contacts) in the three-body test. The [loaded bumper test](v1-acceptance.md#loaded-bumpers) passes on the offset skin with pressure. Prevent [bumper crossings](v1-acceptance.md#bumper-surfaces) and resolve contact work in withdrawal and coast. Check each intact surface throughout the impact, including self-contact. |
| V2 | 31 | Wall | 2 / 5 | V2-30 checks the kit fascia against a hit and miss. The following rotating-surface regressions use legacy geometry. Extend [reload beyond 6.5 ms](v1-acceptance.md#second-bumper-contact) through peak crush, permanent set and rebound. Repeat the measured light recovery and reflected controls. |
| V3 | 8 | Corner Mounts | 2 / 8 | [Kit mirrors](v1-acceptance.md#cover-release) fold and detach under separate controls. Repeat the opt-in corner, loaded scrape and latch controls in the production assembly. |
| V4 | 4 | V4 Panel | 2 / 9 | Repeat the [two-panel check](v1-acceptance.md#paint-after-release) on the damaged sedan, including glass and torn surfaces. |
| V5 | 4 | Curb | 2 / 7 | Repeat the [curb strike](v1-acceptance.md#drive-paths) with verified drive paths and damaged suspension on the kit midsize sedan. |
| V6 | 46 + range + phases + second | Glazing | 2 / 8 | V6-33 keeps point contact with another spring present. In the V6-34 replay, compare the spring tip and point at 16 ms, then check the 90 ms gap. Run V6-40 through V6-42 for [two strikes](lab-rupture.md#mounted-glazing-and-a-second-strike) and the independent work check. V6-37 to V6-39 check the opening, exact step boundary and shared diagonal. Check localized cracks, retained material and clear openings. Preserve [intact tap timing and recoil](v1-acceptance.md#exported-glazing) under reversed insertion and obstacle order. |
| V7 | 25 + range + sheet | Seam | 2 / 9 | [Move the strike across unchanged stock](lab-rupture.md#uniform-sheet). Check contact before failure, local tearing and retained material. Repeat on the exported part. The plug isolates recontact only. |
| V8 | 32 | — | 2 / 7 | [Opening](v1-acceptance.md#opening-pair), rear strikes, impulse and geometry controls. Run V8-12 and V8-13 separately from the production comparison. Older nonzero-offset cases are regression diagnostics. [V8-18](integration-baselines.md) audits the stock 300 ms chain, isolated prefix and work every step. [V8-26](v1-acceptance.md#localize-work-before-changing-the-solver) stops before rigid projection. V8-27 through V8-30 isolate the normal loads. V8-31 checks the strict full chain. Fix early yielding, work, subsequent damage and withdrawal. |
| B1 | 4 | Bays | 2 / 6 | [CPU bays pass](v1-acceptance.md#floor-bays). Repeat with the exported building and verify the same load paths at scale. |
| B2 | 33 | — | 2 / 6 | The [spatial pressure trial](measurements/destruction-scorecard.md#b2--spatial-pressure-in-the-276-m-breach) stops deep debris intrusion at sampled frames. B2-27 through B2-32 verify local seating and recontact. With this trial the moving player clears both 800 ms traces, but the tipped ram occupies the full-lane envelope through 486 ms. Keep the [moving player](v1-acceptance.md#full-height-wall) clear through the held-out breach and prove settlement. Keep the adjacent lane blocked and detached blocks from passing through one another. |
| B3 | 3 | Landing | 2 / 6 | Repeat the two-seat landing inside a building and reconcile energy accounting in the live solver. |
| B4 | 5 | Facade | 2 / 8 | Repeat the imported section and local pressure checks on the assembled facade. |
| B5 | 5 | Aftermath | 2 / 7 | Repeat [the block and walkway test](v1-acceptance.md#rest-and-renewed-motion) in the building with production sleep enabled. |
| B6 | 3 | Fracture Fx | 2 / 7 | Verify [chip timing and state parity](v1-acceptance.md#fracture-effects) on the production path. Inspect cut faces and shadows on both sides. |
| B7 | 3 | Storeys | 2 / 7 | Repeat the three-level cascade at building scale. Verify lean at play distance, survival and complete collapse. |
| B8 | 19 | — | 2 / 12 | Scale the [coupled cascade and player route](integration-baselines.md) from 271 active bodies to 10,000 simultaneously active bodies during collapse. |
| X1 | 10 | — | 2 / 6 | X1-4 checks for canopy return and records the support reaction. X1-2 checks a centred return strike. X1-3 checks mirrored dents, impact time and angular momentum in isolated CPU surface impacts. Extend the [centred elastic hit](v1-acceptance.md#rail-and-support) to the production coupling. Trace the car, support, falling slab and additional dent through both impulse ledgers. Repeat with the stronger support. |
| G1 | 1 | — | 2 / 6 | Match complete strict histories and normal-mode behavior across qualified backends. Inspect the same impacts at both scales. |
| G2 | 0 | — | 2 / 8 | Link live Chrome timing to the qualifying load and settings throughout each demonstration, including its worst step. |

**Named CPU tests** counts distinct component tests in [cpu.py](../tools/acceptance/cpu.py). Additional configurations do not increase this count. V1 repeats both tray relisting tests with the experimental motion envelope. V2 repeats the fascia coverage and folding tests with [experimental edge splits](v1-acceptance.md#second-bumper-contact). These repeats can reject a candidate even when its isolated test passes. A range run adds a known failing load case. The phases run repeats the heavier glazing probe across eight rotations and launch times. The terminal runs isolate the experimental brittle impulse and elastic contact law at 5 g and 10 g. The sheet run adds four impacts on unweakened stock. Zero means the runner has no selected control for the row. **Replay** names an independent measurement in [replay.py](../tools/acceptance/replay.py) or a registered [scene](../tools/acceptance/roadmap.py). A dash leaves that registration open. Some controls have their own replay, including [B2](v1-acceptance.md#full-height-wall). **Valid / rejected** counts the named primary examples and counterexamples for the [grader](../tools/acceptance/contracts.py). CI checks the counts and replay names against the test inventory. These examples carry no release credit.

Run `python3 -B -m unittest discover -s engine/tools/acceptance` to challenge the graders. The [fastener example](v1-acceptance.md#what-a-passing-test-proves) shows why one behavior needs several tests.

**Generate a brief** with `python3 -B engine/tools/acceptance/assignment.py V3`. Each row requires a second comparison to catch a misleading primary result. [Companion rules and examples](v1-acceptance.md#generate-a-contributor-brief) are tracked separately from the primary counts above.

**Acceptance requires all applicable checks together.** Use the [ranked criteria](../../ROADMAP.md#above-the-line), [scene controls and limits](v1-release.md#how-to-decide-a-row) and [independent review](v1-acceptance.md#review-an-implementation-independently). Link the actual run and the held-out variation. An absent measurement, unexplained deviation or outstanding visual check keeps the row open. A missing test calls for a test author first.

## Evidence ledger and maintenance

**Historical results** · 🟢 Passed at the recorded scope · 🔴 Failed the check in force at the time.

**2026-12-17 · local CPU and tooling** · Fracture and take checker at `1eef5ed20`, structural suites at `52a85ac0d`, Physics Lab and [row controls](v1-acceptance.md) at `ffbf6a72f`.

| Verified slice | Result | Limit of the claim |
|---|---|---|
| [Fracture host tests](../crates/engine-fracture/tests/host/) | 🟢 44 passed with real Git LFS assets | Import, geometry, bonds and fixture checks |
| [Structural reference](../stress-oracle/crates/stress-ref/tests/) | 🟢 45 passed across analytic benchmarks, conservation, principles, failure laws, skybridge, topple and transfer | CPU reference behavior |
| [Take checker](../crates/engine-webgpu/takes/check.test.mjs) | 🟢 6 passed | Recording checks using test data |
| [Physics Lab audit](../tools/physics-lab/audit.py) | 🟢 211 standard tests passed, 5 ignored. Replay repeated 60 experiments with 558 checks | CPU fixtures. Count the replay once |
| [Range diagnostics](lab-rupture.md) | 🔴 Original glazing −0.48005 J. See the updated result below. Left and right later intervals −2.03421 J and −2.92191 J against the historical −0.3125 J marker | Punch alone measured 0 J over that interval. Identify the contributing contact pairs |

**2026-12-18 · CPU updates.** Glazing work at 10 g is now −0.10865 J with the scoped elastic response. The other 58 standard recordings match the earlier run. The [recoil](v1-acceptance.md#compressed-joints-after-failure) and [two-building](v1-acceptance.md#materials-and-secondary-damage) controls pass at component scale.

Reproduce from the repository root with the [development prerequisites](../../CONTRIBUTING.md), hydrated fracture assets and the pinned Node version. The historical run of the final command exited nonzero for rim recontact and the separate [uniform sheet diagnostic](lab-rupture.md#uniform-sheet).

```sh
nvm use
node --test engine/crates/engine-webgpu/takes/check.test.mjs
(cd engine && cargo test --locked --profile fast -p engine-fracture --test host)
(cd engine && cargo test --manifest-path stress-oracle/Cargo.toml -p stress-ref --test skybridge --test topple --test failure_laws --test conservation --test principles --test analytic_benchmarks --test transfer)
python3 engine/tools/physics-lab/audit.py --limits
```

**Update in the same PR as the evidence.** Keep row IDs stable. Under each ID record the revision, fixture, expected value and justification, measured result, first divergent step if known, control, held-out variation and replay command. Mark missing observations explicitly. Update the current task in the roadmap’s Start here section when it changes. The queue and brief read its opening **ID · priority** and first shell block. Preserve that format, and leave the full scene prerequisites in the graph. Change the mark, link the test or dated result, record the revision and remaining gap, then recount the board. Reopen a row when its relevant asset, solver or control changes. Keep generated captures local. For full lab detail use [the 21 capability checks](physics-lab-checklist.md).

🚗 V vehicles · ⚙️ G GPU and timing · ⏸️ D deferred

| Roadmap | Lab IDs |
|---|---|
| V1, V5 · contact and mobility | 14–16, 18 |
| V2 · deformation and recovery | 01–07, 16 |
| V3 · connections | 03, 08–10 |
| V4, V6, V7 · surfaces and fragments | 11, 13, 17, 19–20 |
| V8 · vehicle checks applied at scale | 01–11, 13–20 |
| G1 · production equivalence | 21 |
| D1 · general fracture | 12 |
