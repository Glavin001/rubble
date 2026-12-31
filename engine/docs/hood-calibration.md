# Hood tensile calibration

From `engine/`, use an audited generated midsize with the experimental rupture law.
Choose a fresh output directory for each command.

```sh
bash tools/vehicle-kit/hood-trial.sh out/hood
python3 -I tools/vehicle-kit/hood_calibration.py out/hood/rig out/cal
python3 -I tools/vehicle-kit/front_check.py out/cal/minimum --out out/check-minimum
python3 -I tools/vehicle-kit/front_check.py out/cal/localized --out out/check-localized
```

The tool runs the existing `generated_hood_pull` CPU test on each hypothesis.
It writes a trace and log per pull plus a combined `summary.json` with the
source hood digest, sheet thicknesses, limits, equivalent extensions, first
failure, separation time, break counts and collision coverage on each side.
The output directories contain only physics files for `front_check.py`.
Keep the full input rig for rendering. A failed separation assertion stops
the comparison and preserves the test log.

## Evidence and assumptions

The kit carries yield, flow stress, thickness and density. These cannot
uniquely determine ductile fracture. The experimental hood uses HC220B as
a proxy. The [voestalpine sheet specification, p. 3](https://www.voestalpine.com/stahl/content/download/4679/file/Data-sheet-bake-hardening-steels-voestalpine-EN-171022.pdf?inLanguage=eng-GB#page=3)
gives a transverse yield range of 220–270 MPa and minimum hardening exponent
of 0.16. The [Usiminas HC220B table, p. 12](https://www.usiminas.com/wp-content/uploads/2019/11/LAMINADOSFRIO-ING.pdf#page=12)
reports minimum elongation over 80 mm of 30% for 0.60–0.70 mm stock and
32% above 0.70 mm. A minimum is a product specification. The actual grade,
forming history, bake treatment, loading direction and strain rate of a
given hood require independent evidence. In particular, the mechanical
reference has no usable hood tensile failure strain.

| Case | What changes |
| --- | --- |
| `export` | Uses the input JBeam unchanged. |
| `minimum` | Sets each internal link's plastic expansion limit to its sheet's thickness-dependent transverse minimum. |
| `localized` | Keeps that 80 mm anchor, then varies the strain limit with initial link length using the model below. |
| `coupon` | Optional fit using the supplied measurements for each sheet. |

Following the generator's proxy, two contact endpoints designate the outer sheet.
Any internal link with a brace endpoint uses the inner frame. Both are effective
assignments. Cross-panel support links, hinges and latches retain their input
settings. These variants replace the internal rupture limits, so use them to
compare **alternative** length rules. Do not stack them on a second
regularization. They never modify the original export.

[Barba's relation](https://www.govinfo.gov/content/pkg/GOVPUB-C13-8620f9e60cbfd1c3ac9e0bf55ba3770c/pdf/GOVPUB-C13-8620f9e60cbfd1c3ac9e0bf55ba3770c.pdf#page=313)
splits extension at fixed cross-section into uniform strain `u` and a
localized neck extension `d`. The engineering strain limit at gauge length
`L` is `u + d/L`. For the sensitivity case only, assume a
[constant exponent power law](https://ahssinsights.org/forming/formability-evaluations-ahss/).
With incompressible plastic flow, nominal stress scales as
`true_strain^n × exp(−true_strain)`, which peaks at true strain `n`.
Ignoring elastic unloading gives `u = exp(0.16) − 1` and
`d = (A80 − u) × 80 mm`. This choice illustrates sensitivity to
localization. An 80 mm test alone cannot identify both parameters.

The beam fails when its **plastic rest length** would exceed its expansion
bound in tension. Mapping coupon elongation to that bound assumes a link
represents a fixed-width strip. Elastic stretch, non-axial deformation,
unequal effective widths, pre-strain, rate effects and fracture energy
are uncalibrated. The tool reports how many links lie outside the measured
gauge range. A larger gap between gauge length and beam length makes the
localization assumption more consequential.

## Fitting independent measurements

Supply `--coupons FILE.json` with two keys, `panel` and `frame`.
Each value must contain a `source` string identifying material,
orientation, width, thickness, treatment, strain rate and test ID, and a
`fracture_mm` array of pairs `[initial_gauge_mm, permanent_extension_mm]`.
Use the **increase** in length after fracture. Keep specimen cross-section
and test conditions fixed within each series. Use at least two distinct
gauge lengths, ideally with repeats and a separate held-out gauge.
The fit minimizes squared engineering-strain residuals with equal weights
per observation. Review `uniform`, `local_mm` and `residual_rms`.
A two-point fit has no independent residual check. Test the fitted relation
on held-out samples, then on multiple physical layouts and crash controls.

## Decision

On the first generated layout the unchanged, minimum and localized variants
all separated under the same extreme pull. Only one interior contact face
survived on the smaller side under every variant. All three passed the
ordinary wall, offset and side-pole assertion suites, yet the separation
timing changed markedly. Neither a rapid split nor a passing crash suite
establishes the correct rupture threshold. Keep these variants in the
measurement tool until independent coupon and component evidence is available.
