# Rally cars in the crash solver, after crash videos (2027-01-01)

**The rally hatch and three cars made of it crash in `engine-crash` with nothing passing through anything and energy
kept to 0.3 % at worst. It is far from real time: 30 to 150 s of one CPU core for each simulated second
of one car, and 70 to 130 s of two.** No rally car has been
crashed in a laboratory for us, so nothing here says how close they are to a real one. The sedan's distance is in
[the cars' measurements](crash-solver-cars.md).

The crashes are of the kinds in the videos that the owner named ([the same scenes in the node-beam solver](footage-scenes.md),
which is the one that can run in real time). The videos themselves were not seen, only the pictures that YouTube shows for
them, so speeds and weights are chosen and nothing was matched against a video in time.

| Car | Crash | Crushed (m) | Energy off by | Time for it (s), one core |
|---|---|---|---|---|
| `kit_rally` | `post` at 64 km/h, 2.2 s | 0.74 | 0.03 % | 65 |
| `kit_rally` | `hammer` at 54 km/h, 2.0 s | | 0.01 % | 76 |
| `kit_rally`, two | `headon` at 100 km/h each, 3.0 s | 0.88 | 0.06 % | 204 |
| `kit_rally` | `wall` at 64 km/h, 0.25 s | 0.59 | 0.26 % | 10 on two cores |
| `kit_rally_coupe` | `wall` at 90 km/h, 1.9 s | 0.83 | 0.02 % | 149 |
| `kit_rally_estate` | `rigid` (40 % of its front) at 72 km/h, 2.0 s | 1.11 | 0.22 % | 150 |
| `kit_rally_raid`, two | `half` at 80 km/h each, 2.0 s | | 0.01 % | 264 |
| `kit_rally` | `broadside` at 160 km/h, 1.5 s | | 0.02 % | 222 |

In each, the independent checker looked at every 320th step and at each recorded moment, and found no pair that
crossed. Cells of 25 cm, 16,000 steps a second, 1,231 to 1,249 kg with two people's weight in the floor and nothing else
aboard (`empty=1`). Four runs shared four cores, so the times are rough.

## What they look like

- The pole goes into the nose between the rails up to the engine, and the nose folds round it. The bonnet folds up
  beside it, the fenders come off the doors, the screen cracks. The cabin keeps its shape, as a cage should make it.
- The hammer drives the roof in to the belt, folds the cage and bursts the glass. The door's window frame stays up.
- Half head-on, a wheel and a fender go and the cars turn round each other.
- Sideways at 160 km/h the car is wrecked round the pole and sheds 573 kg. **Open: its windscreen is stretched over the pole like
  film and does not tear.** That is the solver's own strain, not the drawing. Whether laminated glass would hold
  so far is not checked.
- **Open: in the same crash ten triangles of the boot lid and the front bumper's cover are drawn out without end**, from 10 or 20 cm
  to as much as 37 m, and stand out of the wreck as spikes and threads. They are in the solver's metal, not only in its paint. Metal parts
  only between triangles (`tear.rs`), so one that is held at its corners while its neighbours have gone may have nowhere to part;
  that is a reading of the code and not yet shown. `python3 tools/crash-replay/stretched.py REC.json` counts such triangles: none in the other six.
- Missing: sparks, smoke and fire, and torn edges that are ragged. People are drawn and not simulated. `less=_crew`
  of the `paint` example leaves them out, as the hammer's film does.

## Found on the way

- **A mesh lost a fastener's place.** Two triangles that lie on each other went together with a side that they
  share, and the corner opposite, which a fastener held, was left in none: `car` stopped on the coupe. `Net::joined` now
  keeps such a corner. The hatch's and the sedan's models are the same to the byte.
- **`pole` is aimed for the sedan**, whose front axle is at z = 0. The hatch is written about the middle between its axles, so that pole
  meets its rear wheel. `post` and `hammer` go by the car's own nose and roof.
- **The node-beam converter takes none of the three yet**, so they are crash solver cars until then. What it says: too few
  nodes round the wing's bolts (coupe), two points of a headlamp's frame too near for a link (raid), and a door with two nodes whose
  beams lie too flat, rule B3 (estate).

## To repeat

The crashes are a list, `crates/engine-webgpu/crash-tests.json`. From `engine/`, all of them and the page that shows them:

```bash
cargo build --locked --release -p engine-crash-lab --examples
cargo build --locked --release -p engine-softbody-lab --example vehicle_gen_rig
python3 tools/crash-replay/tests.py run out/crash-tests
NODE_PATH=$(npm root -g) python3 tools/crash-replay/tests.py page out/crash-tests out/crash-tests-page
```

Serve that folder; each crash has its own address, such as `#pole-side`. The website's `crash-tests.html` reads the same list and opens
those with `live` in the Vehicle Lab, where the node-beam solver runs them with the hatch. It has no hammer and no two moving cars half
head-on. The recordings are not on the website, since they stay out of Git.

One car by hand:

```bash
cargo build --locked --release -p engine-crash-lab --examples
cargo build --locked --release -p engine-softbody-lab --example vehicle_gen_rig
R=target/release/examples; K=kit_rally_raid; O=out/crash/$K
$R/car 0.25 $O kit=$K
$R/vehicle_gen_rig $K --drawing --out $PWD/$O
$R/paint $O/kit.model.json $O/visual/$K.glb $O/car.json whole=1
$R/crash $O/kit.model.json half speed=80 ms=2000 rest=1 empty=1 check=320 out=$O
NODE_PATH=$(npm root -g) python3 tools/crash-replay/film.py $O/half-80.json $O/half.mp4 car=$O/car.json own=1
```
