# Scenes from crash videos, on the Kit's cars (2027-01-01)

These films are of the node-beam solver, the faster one. The same kinds of crash with the rally cars in the crash
solver, which looks far more like metal and is far from real time, are in [rally crashes](rally-crashes.md).

**One Kit car against anything that stands still keeps to real time as the pages run it: 6.3 ms at worst for each
1/60 s on an NVIDIA L4, within the 8 ms target. Two bodies in contact do not: 12 to 17 ms. With surface contact on,
as the films have it, only the landing keeps to it, and the axe costs 39 ms at worst.** Not in Chrome: the target's
verdict is Chrome's, and is not measured here.

The scenes are staged after three videos and a channel that the owner named. They were staged from the pictures
YouTube shows for them, not from the videos: YouTube refused the download ("Sign in to confirm you're not a bot").
**Speeds, weights and sizes are therefore guesses**, each written down in `Scene::guess`, and no crash here is matched
against a video in time. What follows compares looks, not measurements.

| Scene | Video | In its picture | Here |
|---|---|---|---|
| `lamp_post` | `AihJvYpVMJY` | A yellow saloon round a steel post on a slab | 64 km/h, 32 cm post, 20 cm off the middle |
| `head_on` | the same | A small white car and a red pick-up, nose to nose | 56 km/h each, 80 % overlap; the Kit has no pick-up, so the sedan stands in |
| `nose_dive` | the same | A red car in the air, nose down | Lands on its nose at 50 km/h |
| `giant_hammer` | the same | Named in the description only | 5 t at 43 km/h on the cabin |
| `steel_column` | `hSwxMK4ozII` | A blue saloon stopped by a square column | 50 km/h, 36 cm column, 30 cm off the middle |
| `torn_apart` | the same | A red muscle car all but in two | 160 km/h sideways into a 36 cm column |
| `axe` | `VNXE0mly2tg` | A limousine split by a giant axe head | 72 km/h into a fixed blade 1.1 m high |
| `fast_wall` | the same | A car burning at a wall | 130 km/h; no fire |
| `sweeper` | `Sb6L84yj99w` | A white estate beside a turning red cross | 8 t, 4 m arms, 2.6 rad/s |

## Real time

GPU ms for each 1/60 s: middle / worst over 1.2 s, self-collision on, discrete contact, 2 kHz, stock `kit_midsize`
(534 nodes, 4,504 beams) and `kit_rally` (482 and 3,622). Three counted runs, which agree within 0.1 ms.

| Scene | Surface contact off, as the pages ship | On, as filmed |
|---|---|---|
| `lamp_post` | 3.2 / **4.0** | 6.9 / **12.1** |
| `steel_column` | 3.3 / **3.9** | 6.7 / **17.5** |
| `nose_dive` | 3.3 / **3.5** | 5.8 / **6.2** |
| `torn_apart` | 3.6 / **4.5** | 18.6 / **20.8** |
| `axe` | 3.3 / **4.1** | 7.1 / **39.4** |
| `fast_wall` | 3.5 / **6.3** | 7.2 / **10.8** |
| `head_on` (two cars) | 11.2 / **16.9** | 13.3 / **19.0** |
| `giant_hammer` (car and block) | 10.8 / **11.8** | 13.0 / **14.2** |
| `sweeper` (car and cross) | 9.9 / **12.2** | 12.1 / **14.6** |
| For comparison, S11: one car, wall, 56 km/h | 3.3 / **5.0** | 6.6 / **9.6** |
| For comparison, S08: two cars, half head-on | 11.9 / **15.5** | 13.9 / **17.9** |

- In the seven scenes of Kit cars alone the GPU's nodes are where the CPU reference's are in each of the 72 frames, to
  the micrometre. With the block or the cross they are not: see the traps.
- The block and the cross have 8 and 16 nodes, and cost about what a second car does. The price is the route for bodies
  that touch: over 40 % of it is the car's own step (`explicit_beams_selfsplit_member_vv_wide`), as with two cars.
- The axe with surface contact on: two thirds of the time is the surface's search and answer for triangles and
  segments (`explicit_surface_find_tri_x`, `_apply_tri_x`, `_apply_seg_x`, `_find_seg_x`).
- One core of the cloud machine that filmed them takes 2 to 3 s for a second of one car, 6.3 for two.

## How it compares with the videos' pictures

Good:

- The blue saloon at its column is the closest match: the bonnet buckles up and over, the lamps are pushed aside.
- The car against the post folds round it, with the bonnet torn open and glass gone. 130 km/h takes off 2 m.
- Sideways at 160 km/h the car parts in two at the post, which no rule here tells it to.
- The hammer drives the cabin in to the sills and forces the doors out.

Not as good:

- **The axe does not cleave.** In the video's picture the blade is through the grille to the windscreen and the car has
  ridden up on it. Here the nose crumples round the edge, 1.3 m deep, and the car comes off it again. Links break and triangles die,
  but sheet is not cut along a line.
- **Cars come off posts and walls too fast.** The one at the post rolls back at 1.6 m/s. The video's picture has its car
  against the post, but one picture does not tell whether it rolled back. (A known fault of the Kit's cars at a wall.)
- **Two bodies stand through each other.** In `head_on` up to 103 edges of one car are through the other's skin at
  once, and 14 still are after 1.2 s. Contact that lets none through is far from real time.
- **A car torn in two is still drawn as one.** In `torn_apart` its panels are drawn as ribbons between the halves, 12 m
  long by the end, and the page would draw them too. `Pieces::of` (`explicit_debris.rs`), whose pieces tell the page
  where to cut, counts links that cannot pull: air-drag records (`JbeamAeroTri`, no spring) and supports
  (`JbeamSupport`, which push only and part at some 60 to 200 times their length). It finds 2 pieces; without those
  links there are 13. An undamaged sedan is one piece by either count. Not changed here.
- The torn sheet is clean-edged panels. The videos have ragged strips, sparks, dust and fire; here are none of these.
- Coarser metal: the first video claims 16,000 beams a car at 1,440 steps a second; these cars have 4,504 and take
  2,000. That figure is the video's own and was not checked.
- Surface contact changes the crash as well as its price. With it off, the axe takes 0.70 m from the car instead of
  1.33 and the post 0.51 instead of 0.86. **So the films show more damage than the pages do in real time.**

## Two traps

- **A body without `fixed_contact` and `anti_clip` beside one with them.** The block and the cross were first built
  without, and the GPU parted from the CPU reference at the first touch, by 1.3 m after 0.3 s, with no error.
  Nothing under `engine-exec` or the kernels reads `fixed_contact`, so the GPU cannot know that a body lacks it. The
  solid now has the cars' whole contact profile. Car and block then end as long as the CPU's to 1 cm and as fast to
  2 cm/s; the cross does too to 1 cm, but the parts it knocks off the car land up to half a metre elsewhere.
  **Open:** they still part by 1.5 mm in the first frame after the touch, and a loose node by far more later. Two Kit
  cars do not, so something about the plain solid is still unlike a car. Not looked into.
- **Drawing a film without the page's rules.** The film leaves out, as `showcase-car-render.mjs` does, triangles whose
  tear passes one half and those whose corners are in different pieces. Without both, it shows faults the page has not.

## To repeat

From `engine/`:

```bash
for d in kit_midsize kit_rally; do
  cargo run --locked --release -p engine-softbody-lab --example vehicle_gen_rig -- $d --out "$PWD/out/gen/${d}_new"
done
KIT_EXPORTS=$PWD/out/gen cargo run --release -p engine-softbody-lab --example footage -- out/footage --jobs 4
(cd out && npm pack three@0.180.0 && mkdir -p three && tar xzf three-0.180.0.tgz -C three --strip-components 1)
node tools/crash-footage/render.mjs out/footage out/three out/films
```

The films take about 30 GB of frames. They are drawn by software from saved states, an eighth of real speed and then
half: they say nothing about pace. Broken glass is drawn, not simulated. For the pace, build
`engine-cuda`'s `crash_pace_cuda` with the modules that its `--footage all --modules` lists, and run it with
`--footage all --surface 0 --seconds 1.2 --each` on the GPU, `RUBBLE_LOCAL_MODS` being the folder of the two exports.
