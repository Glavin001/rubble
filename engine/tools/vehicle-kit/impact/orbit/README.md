# Orbit the recorded flexbodies

Inspect the actual geometry recorded by `fe_bind_check --continuous --every-ms 4 --film DIR`
from any angle in a WebGL 2 browser. This viewer plays a recording. It doesn't run the
physics engine or measure the engine's frame budget.

## Open locally

Open [index.html](index.html), choose **Open folder**, and select one recording's
`film` directory. Keep the HTML, JavaScript and CSS files together. The browser reads
local files without uploading them. The directory needs `scene.json`, `mesh.bin`,
`nodes.bin` for recordings with wheel spin, and all `frame_0000.bin` … `frame_NNNN.bin`
samples. A capture of the mid-size kit at 4 ms intervals can occupy over 700 MB. The
viewer keeps up to five raw samples in memory at once.

## Switch between recordings

Run from the repository root with Python 3. Both folder arguments also accept the
directory immediately above `film`. You can omit either test.

```sh
python3 engine/tools/vehicle-kit/impact/orbit/serve.py \
  --pole engine/out/cine/polesync/film \
  --wall engine/out/cine/frontal/film \
  --port 8098
```

Open [the replay](http://127.0.0.1:8098/) or
[the wall impact at 100 ms](http://127.0.0.1:8098/?case=wall&t=100).
The server listens on loopback and exposes only the viewer and requested film files.
Stop it with Ctrl+C.

## Controls

- Drag to orbit. Shift-drag or right-drag to pan. Scroll or pinch to zoom.
- Select a component, an assembly or a set of parts to reframe and isolate them.
  The camera tracks the selection. Double-click or press **R** to reset the camera.
- Toggle **Barrier** and **Ground** for a clear view. **Clay** removes material color.
- Click **0 ms** to jump to nominal impact. Use Space to play or pause and ← / → to step.
  Playback preserves every recorded sample and can run slower than the requested rate.

## Reading the geometry

The viewer reads the full triangle list and the deformed vertex positions in metres
for each sample. Normals are area-weighted across shared vertices. As in the Blender
renderer, wheel spin comes from integrated angular velocities about the recorded hub
axes. The material palette follows `../render.py`. Reflections and floor shadows are
approximate. The barrier uses the recorded box extents and yaw. Tempered panes
disappear at their recorded trigger times. A cloudy finish marks damaged laminated
glass. A recorded lamp trigger hides its lens and darkens the projector, leaving
the bezel and housing attached to their own nodes. Freshly generated material
tables distinguish emitters from chrome inside the housing. Old films without
these tables can show only the separate projector and lens changes precisely.
Visual trim uses its host's binding and has no independent failure law.

Run this optional CPU-only integrity check with the repository's pinned Node version.

```sh
nvm use
node --test engine/tools/vehicle-kit/impact/orbit/damage.test.cjs
node engine/tools/vehicle-kit/impact/orbit/check.cjs engine/out/cine/{polesync,frontal}/film
```

The check decodes every frame, verifies triangle ranges, checks positions and normals
for finite values, and samples the wheel radius before and after applying spin.

## Share selected 3D poses without a server

From `engine/` run the following command on two finished recordings.

```sh
python3 tools/vehicle-kit/impact/orbit/keyframes.py out/cine/deliver/3D.html \
    out/cine/polesync out/cine/frontal
```

Open the single HTML file in a WebGL 2 browser that supports DecompressionStream.
The viewer includes the first sample, nominal impact, highest estimated force,
deepest vertex overlap, most bent beams and last sample. Events at the same time
share a pose. The file embeds the original triangles and full-precision positions
of those poses. Playback moves between them without inventing intermediate states.
Wheel angles are still integrated from the complete set of recorded samples.

**Cutaway** under the part picker hides exterior panels, glass and door liners to
show the structure, simplified powertrain, cabin trim and wheels. Color identifies
component families from the generated mesh names. It does not measure stress.
**Clay** overrides the diagnostic colors. Use **Open folder** for full playback of a
local recording. When serving, `?case=wall&t=52&view=cutaway` opens the wall
impact at +52 ms with the barrier hidden.
