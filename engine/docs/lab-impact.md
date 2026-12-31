# Elastic impact in the CPU Physics Lab

Run `bash engine/tools/physics-lab/check.sh` from the repository root. The last two selections run the [same tests](../crates/engine-softbody-authoring/tests/contact_known_solutions.rs) with default contact and `DAT_RESPONSE=vel`. Both include the full continuous sweep and self-contact. Measurements below use the 2 kHz reference solver.

## What changed

A conservative distance bound can stop a sweep early even when a separating axis stays clear. For linear trajectories, positive clearance between every opposing pair projected onto one fixed axis at both endpoints proves clearance throughout the step. The CPU sweep now uses that proof before stopping a clear pair.

For two ideal elastic skins, the discrete contact pass could dissipate energy before the elastic collision. The [lossless limit](../crates/engine-softbody/src/explicit_contact/elastic_contact.rs) handles independent, coincident vertex hits once per pair. It requires continuous contact, plain undamped elastic members, unbounded yield and break limits, zero offsets and no paint or penalty response. Ambiguous pairings stay with the general solver. The full face, edge and self-contact sweep still runs. This path does not give a yielding vehicle elastic restitution.

Let u₀ be the relative normal speed before the force kick, u the free speed after it and w the sum of inverse masses. For two closing speeds and w positive, J = −(u₀ + u)/w gives final speed −u₀. Equal and opposite impulses conserve momentum and their discrete work J(u₀ + u + wJ)/2 vanishes. The tests also cover unequal masses, a fixed endpoint, tangential motion and duplicate witnesses.

## Two different predictions

| Specimen | Prediction and gate | Observed in both modes |
|---|---|---|
| [Axial rods](../crates/engine-softbody-authoring/tests/impact/rods.rs) | Length 1 m, wave speed 20 m/s, hence return at 100 ± 10 ms. Relative rebound within 5% of perfectly elastic. Impulse work below 0.1% of arrival energy. | 98.5–99 ms between first and last impulse including one step. Rebound 97.09–97.30%. Energy retained 99.987–99.999%. Positive end gap throughout. |
| [Diagonally braced bars](../crates/engine-softbody-authoring/tests/contact_known_solutions.rs) | Keep the original <10% rebound error against ideal and 99% < retained energy < 100.1%. Additionally require ≤5% relative rebound error against the independently integrated lattice. | 91.2% rebound, 99.72% energy retained, 40 elastic impulses, signed impulse work below 0.001 J out of 550 J incident, no unresolved CCD events. |

The rod matrix uses 20 and 40 intervals, two axes, 2 and 5 m/s per rod, and 1:1 and 1:2 mass ratios. The continuum prediction applies directly here. Bracing in the second specimen couples width to shortening. Its [independent reference](../crates/engine-softbody-authoring/tests/impact/lattice.rs) reduces each slice to two coordinates by symmetry and integrates in double precision with velocity Verlet. At 5 and 2.5 μs the predicted rebound is 93.3783% and 93.2801%. The CPU result differs by about 2.2% from the finer solution and **8.8% from an ideal rod**. Only the axial rods pass a 5% ideal-rod comparison. The braced fixture's printed 22.5 ms is a centre-speed threshold interval, unsuitable for timing physical separation.

**Reading the ledger.** Retention uses the change in the integrator's energy estimate divided by incident kinetic energy, added to one. Kick and drift stagger velocity and position. The half-step power term corrects the quadratic case exactly and approximates rotating springs. Raw mechanical energy divided by its initial value gives 1.0050 in the braced example. The speculative kinetic change (−94 J) and contact-pass mechanical change (+164.1 J) sample different parts of the step. Do not add them or substitute either for signed impulse work. Neither a green bar test nor a small net work certifies general multi-contact energy behavior.

## Open limits

These changes have CPU evidence only. Independently check grazing, coupled rows, friction, rotation, unstable short members and folded sheets before applying these conclusions to production. The [mounted glazing sensitivity](lab-rupture.md#contact-mass-and-clearance) now passes with scoped glass ties and certified surface returns. An exploratory isolated point reflection reduced nominal loss but depended on unrelated simultaneous hits and left one of six ties intact at two shifted launches with a 10 g tip. It was discarded. No relaxation of the contact budget or scripted failure was introduced.
