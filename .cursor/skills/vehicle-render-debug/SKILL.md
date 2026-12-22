---
name: vehicle-render-debug
description: Diagnose speckles, flicker, holes, stretching or odd shading on Rubble vehicles in Chrome WebGPU. Freeze Vehicle Lab, compare shader variants over the same camera and physical pose, and make a zoomable visual report. Use when a user reports a rendering artifact or needs proof that a drawing change preserves damage.
---

# Isolate a vehicle rendering artifact

Start with the user's screenshot, lab URL and actual served export. Record the checkout, vehicle, scenario, time origin, speed, camera, surface, wall contact, continuous contact, folds, fracture and debris settings. Compare the current served rig against the expected build. A stock kit and a front trial can share a name. If the attachment is missing, reproduce from the scene and say which symptom you could verify.

## Get evidence on one pose

Use the repository GPU safety rules. Run `nvm use` at the root, then work from `engine/`. The recorder needs Chrome, the built Vehicle Lab and a registered car in `__mods/designs.json`. The reviewer needs NumPy and Pillow. See [build and capture prerequisites](../../../engine/tools/vehicle-kit/impact/README.md#play-the-kit-car-locally-in-chrome). Use a Python environment with those imports, e.g. `PY=out/impact-tools/bin/python`.

The example uses the experimental rig from [the crash validation workflow](../vehicle-crash-validation/SKILL.md). Change the rig, query, views and times to match the report. The rig directory contains `files.json`. Omit `--kitRig` to examine the installed model. Use a fresh output directory. For a first check try `--secs 0,0.03` before the long fall.

With a [frozen front trial](../../../engine/tools/vehicle-kit/impact/README.md#freeze-the-front-assembly-baseline), start from `index.html`, the scene's `.trace.json` query and `results.json` video size. Use the bundle's `rig/` for both shader passes. Check the sample at the same time and camera, including the opposite side and neighboring frames. A packed liner can pierce the fender even with zero sampled collision-face crossings. Use the [arch comparison](../vehicle-contact-debug/SKILL.md#inspect-both-wheel-arches) for that geometry. A report beyond 0.8 seconds needs a longer recording.

```bash
rig=out/front/rig
run=out/paint-check
query='mode=mountain&car=kit_midsize&visual=full&cam=orbit&material=steel&kmh=144&overlap=0.5&offset=0.82&surface=1&wallContact=1&seriesBar=1&edge=1&cars=2&debris=0&panelDetail=folds&sheetFracture=1&play=1'
python3 scripts/with-gpu-lock.py --limit 300 -- node crates/engine-webgpu/vehicle-lab-speckle.mjs \
  --locked --kitRig "$rig" --out "$run" --query "$query" --size 1400x900 \
  --secs 0,12.75 --views '2.36,0.355,5.4;2.78,0.5,6;-2.63,0.24,4.7' \
  --variants page,before,closedBacks,noScratch
"$PY" -I tools/vehicle-lab/paint_review.py "$run" --check-backs
```

- `--locked` steps one recording, then redraws with no physics step and with the environment clock held. Each camera is yaw and pitch in radians plus distance in metres. It sets free orbit and review mode. Those change some lab defaults. Keep relevant options explicit. Do not append duplicate keys or combine with real-time capture.
- `stats.json` records effective query, times from simulation start, actual eye and target, viewport, first-car sample and screenshot hashes. The served rig digest is present with `--kitRig`. The sample includes the first car's node data and available face and damage records. It cannot prove full-world identity across separate runs.
- Open `paint.html` in the capture directory. Click the suspect feature to zoom both images. Keep the PNGs beside the page. `paint.json` contains changed-pixel counts by view. Check both the intact control and a visibly affected angle. Small changes elsewhere on a car can pass the nonzero test without reproducing the reported symptom.

## A headlamp disappears behind body colour

Inspect the actual exported front cover. A working optical mesh, a closed lamp
collision hull and passing lamp stretch checks can all coexist with paint
spanning the lens. On the midsize, check `kit/coachwork/ends.rs` and run
`cargo test --locked --profile fast -p engine-vehiclegen --lib front_cover_has_two_closed_through_openings`
from `engine/`. At `a444d6cf2` this test explicitly requested the cut,
while the stock path skipped it. Check that the test reaches the stock path.

For a drawing-only comparison use the [same recorded pair](../../../engine/docs/v1-acceptance.md#compare-velocity-contact-and-painted-damage)
and one camera. Compare every file in the two exports. Only the GLB and
rskin should differ. Render the same node poses and beam IDs through each
matched GLB and rskin pair. Inspect before launch, at 36 ms and at 71.5 ms,
then orbit to the other side. Compare the housing, bumper lip and fender
separately. A surviving aperture allows a displaced lamp to remain visible
through the fascia. It cannot keep a crushed or rotated lamp in view.

## Choose a control that could disprove the diagnosis

| Symptom | Compare to `page` | What to check |
| --- | --- | --- |
| Black flecks over a fold | `before,closedBacks,noScratch` | `before` disables just the sealed-paint discard. Pink shows exactly those suppressed back faces. `noScratch` isolates paint wear on the current renderer. |
| Disappearing panel | `faces,material,tear,noCut` | Separate a back-facing triangle, an unexpected material and a tear discard. Check unsupported faces against live beam failures. |
| Dark rings, exposed trim or spikes | `noInside,cullBack,faces,material` | Identify the visible surface. Inspect packed bindings, owner and the second angle before changing shading. Culling every back face is diagnostic only. |

Include `page` in each set. Omit `--check-backs` for general comparisons. That optional check requires a visible change in at least one image and fails if any changed pixel lies outside the marker footprint. It compares the marker to `before`, including anti-aliased edges. A marker match explains visibility only. It cannot rule out intersecting physical panels.

These variants instrument the opaque car draw. For a windshield or shadow complaint, use the [lab optics and lighting controls](../../../engine/docs/vehicle-lab.md#compare-automotive-rendering). Inspect glass coverage, the near and far pane order, light reception and the depth caster separately. Change one option per recording. Verify pose hashes and camera before comparing across recordings. A clean Blender view does not test browser transparency, depth or material IDs.

Follow `beamng-mod.mjs` and `visual-worker.mjs` through `closed-paint.mjs` to `showcase-car-render.mjs`. Preserve real undersides on open sheets and at tears. Check tagged and mixed meshes, all detail levels and hard-normal seams. For changes in shape, follow the packed visual offsets, compare raw node motion and use [contact debugging](../vehicle-contact-debug/SKILL.md). For time-dependent flicker, follow up in live playback. This instrumented capture cannot measure frame cost.

After a fix, rerun the same controls and inspect the images. For shader changes, `before` means the one rule above, never an arbitrary earlier commit. Test the actual earlier implementation when making a revision comparison. Run `node --test crates/engine-webgpu/tests/*.test.mjs` and `"$PY" -I tools/vehicle-lab/test_paint_review.py`. Share a matched close-up and context view, precise cause, remaining uncertainty and whether the physics changed.
