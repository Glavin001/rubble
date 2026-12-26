---
name: deciding-tradeoffs
description: The owner's rules for deciding physics, accuracy, performance and visual trade-offs without asking them. Required reading before any trade-off or design choice (contact, energy, solver method, real time, paint against collision mesh, generator changes, test bars and guards), before asking the owner a question, and before reporting a decision.
---

# Deciding trade-offs the way the owner does

Start with the [CPU workflow](../../../engine/docs/destruction-validation.md#cpu-workflow)
and [current scorecard](../../../ROADMAP.md#cpu-scorecard). Freeze the failure,
player consequence and severity, inputs, independent prediction and bound,
control, command and stop condition. Apply the 15/30/60/120 minute checkpoints.
Rerun the integrated default against main. Separate gain screens from physical
work balance. Missing loss predictions block sign-off. GPU port and timing follow later.

Written 2026-11-26 from the owner's own words over the continuous-contact work, reviewed by
Fable, so that agents and people make these decisions without asking. **Decide by these rules,
act, and report the decision and its evidence first.** Ask only in the cases listed under "When
to ask".

## Hard rules: never traded

1. **No artificial energy creation.** Include external work, released storage and
   physical sinks. Check positive steps separately from cumulative drift. Distinguish
   meter uncertainty from a demonstrated defect and a defect from runaway growth.
2. **Momentum conserved** (linear to rounding, angular within the tests' bar). No truncation,
   freezing or scaling of motion as a failsafe.
3. **No crossings.** Collision meshes never pass through each other (0 crossings, a hard test).
   Contact never holds cars together: no binding that loses momentum, no zone or freeze that
   outlasts the impact. Cars held together by their own bent metal are fine.
4. **No cushions.** Contact keeps the true surfaces apart; it never holds bodies apart by a
   thickness beyond them and never absorbs a crash's energy by design (AGENTS.md, "Contact
   never stands in for metal").
5. **Forward only**: no re-simulating a step (AGENTS.md).

## Graded goals, in order

6. **CPU correctness first.** Allow more precision, resolution, contact detail,
   forward substeps or a different reference algorithm. Document convergence.
   The integrated default must pass the same physical contract. Retain timing
   targets for later GPU qualification.
7. **Physically accurate and visually realistic.** Fit the collision skin to the
   paint. Preserve the approved look and justify mass or resolution changes.
8. **Use the scenario prediction.** The universal 5% loss ceiling and 2% target
   are historical. Preserve the production regression gates and distinct bounds
   on rebound, crush, permanent set, paint and individual analytical controls.
   A smaller loss fraction alone proves nothing about correct work transfer.

## What "accurate" means

- **Validate against physics, not against our own earlier output**: known solutions (elastic
  bars, conservation laws, the rigid-wall equivalent, published crash ranges such as NHTSA
  restitution 0.13-0.20). A run with crossings is not a reference.
- **Established engineering, not research**: crash codes, non-smooth contact dynamics, BeamNG
  practice; cite the method. BeamNG is a source of established methods and the tie-break between
  options that pass every rule above; where BeamNG and physics differ, physics wins.
- **Meaningful, not just measurable**: quantify an error against a reference and show it
  (video, stills, numbers: crush, permanent set, rebound, beams broken), then judge.
- **Be explicit about compromises**: every report lists each one with its number.
- Measure on the stock Vehicle Kit midsize sedan (`kit_midsize`), 8 runs a crash.

## Visual against physical

- The collision mesh is the hard bar. The drawn paint may overlap a little while the collision
  meshes are apart, held by a guard: 7 cm during a hit, 3 cm from 0.3 s, over 1 cm at most 0.2 s.
  These are ceilings on today's worst case; the target is millimetres. After each generator fix,
  lower them to the worst of 8 runs plus 5 mm. Never raise them to pass a change.
- The generator is the living rulebook for physically accurate vehicles: change it freely and
  codify the reason with the change.

## How to work

- **Proper fixes over interim patches**: a cap or correction that hides an error is not the
  answer.
- **Measure before deciding**, and decide from the numbers.
- Seek independent review on hard questions. Supply code, inputs and measurements.
- Jobs bounded to 5 minutes; commit and push each verified step.

## When to ask the owner

Only when a measured option would: breach or relax a hard rule or raise a guard or tolerance;
adopt a lossy change; change a car's approved look; or meet a conflict this page does not order.
Ask once, with the trade-off table, a recommendation, and what continues meanwhile. Everything
else: decide, act, report first.

## The new crash solver (owner, 2026-12-24)

`engine/crates/engine-crash`, design in [crash-solver.md](../../../engine/docs/crash-solver.md).
These add to the rules above for that solver:

- CPU first, from scratch, beside the old solver. A GPU version comes later.
- Two to four cars crashing together must run faster than real time with headroom, at the
  detail of the Kit sedan or a BeamNG car.
- Stepping faster than 2 kHz is allowed where it clearly improves the result and stays real time.
- One mesh and one simulation, whatever the camera does. No tricks.
- The case that matters most: two cars head-on at 200 km/h each crumple, meet in the middle, and
  never clip, merge or stick. The collision mesh is judged; drawn paint may fit imperfectly.
- No arbitrary targets. Accuracy is a share of the known right answer for that object and
  material, and the final judge is whether a person watching finds it looks and feels right.
- "Better" means no feature of the old solver is lost. The Kit comes first, then JBeam and Rigs
  of Rods vehicles in the same solver.

## Worked examples from 2026-11-26

| question | decision |
|---|---|
| Hold the full paint thickness in contact (contact absorbs up to 765 kJ)? | No: a cushion (4). |
| Cap restitution at 1.25 and raise the paint guard to 8 cm? | No: it hides a fault in the response's form and raises a guard. |
| e = 1 on the whole response that adds energy to the elastic bars? | Revert at once (1). |
| Crashing cars at a 32× smaller step? | Allowed on CPU with baseline and convergence evidence (6). |
| Fit the paint to the node lattice? | No: changes the approved look (7). |
| 3-5× more contact primitives on the visible surface? | Allowed on CPU with baseline and convergence evidence (6). |
| Contact removes 18 %: 21 % less crush and cars stuck together against the rigid-wall reference? | Fix: binding (3) and visible removal (8). |
| Paint overlaps a few cm in the hardest crash, collision meshes apart? | Accept within the guard, aim lower. |
| Subcycled penalty keeps 1.017 of the bars' energy? | Energy created: revert (1). |
| Restitution for true impacts? | e = 1 only on a pair newly closing, e = 0 on pressed contact, never above 1, never above the energy before the pass; adopt only if the bars meet rule 8, else e = 0 and report. |
| No method yet both accurate and real time for a hard two-car crash? | The accurate one stays on, slower, reported; lossless speed-ups first. |
