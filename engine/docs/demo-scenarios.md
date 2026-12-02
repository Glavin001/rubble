# Demo scenarios: what viewers rewatch, and how our takes score

The source is a review of 51 popular YouTube destruction clips, collected 2026-10-23:
- 27 vehicle clips: BeamNG, Wreckfest, FlatOut, MotorStorm;
- 24 structural clips: Red Faction: Guerrilla, The Finals, Teardown, Instruments of
  Destruction, Battlefield 4.

They were picked by replay-heatmap peaks and view counts. This page is the brief for
every demo take (`engine/crates/engine-webgpu/takes/`); the full plan was approved in
session.

## What viewers rewatch

Replay peaks sit on three beats:

1. **Anticipation.** You can see it coming: the load, the lean, the sag, the vehicle's
   approach.
2. **Big pieces first.** A storey, a span or a slab moves as one recognizable mass before
   it breaks up. Instant dust and confetti lose the moment.
3. **A secondary impact.** The falling mass hits the ground, a car or another building,
   and breaks again. Most of the rewatching happens here.

Patterns, strongest first:

| Id | Pattern | Strongest clips |
|---|---|---|
| S1 | A coherent mass leans, then falls (topple) | BF4 skyscraper (2.0M views); The Finals street topple; Teardown high-rise |
| S2 | A bridge or span fails at a joint and drops, with vehicles on it | 8 of 51 clips across both collections; RFG spans, The Finals skybridges, BeamNG bridge pileup |
| S3 | A huge impactor (an aircraft) cuts a building; the upper block tilts away | Teardown aircraft ×3 |
| S4 | A heavy ball or sphere pulps a structure | Teardown red sphere; Instruments of Destruction ball (753k) |
| S5 | Progressive collapse climbs; a core survives | Teardown concrete frame |
| S6 | "Still hanging on": a slab or skybridge sags before it lets go | The Finals official update demo (1.0M) |
| S7 | Debris density and dust that hides the transition | almost every structural clip |
| V1 | Parts come off: doors, wheels, panels | BeamNG, MotorStorm, FlatOut |
| V2 | Visible crumple | BeamNG front crush, wall fold |
| V3 | Pileup and chain reaction | every vehicle compilation |
| V4 | Heavy versus light | MotorStorm cab crush, Wreckfest RV, BeamNG bus |
| V5 | Vehicle into a structure | MotorStorm nose-first wall; BeamNG bridge |

**Where Rubble can beat them:** vehicles and structures in one solver (no reference game
breaks both), the stress X-ray (why it fell), scale (10k+ bodies), and live, repeatable
runs in a browser.

## Our takes, scored on those beats

18 lab takes and 2 destruction-page takes, recorded in headless Chrome with `record-takes.mjs
--page lab --check --repeat` (and `--page destruction`). Every stress-mode take passes the
checks and repeats frame for frame. Bond counts (in brackets) are from the recording of
2026-12-01 at `9b791fc7e`, after main's merge: all 20 takes passed and match that morning's run
exactly (videos in `rubble-artifacts/destruction-takes/2026-12-01-9b791fc7e/`, with an 86 s
highlight reel). `ft_apartment_airliner_stuck`, `_through` and `lab_house_threshold` were recorded
(again) on 2026-12-02 at `65cca1efb`, `--check --repeat`, all passing (`.../2026-12-02-65cca1efb/`).

| Take | Patterns | Works | Gaps |
|---|---|---|---|
| `wy_frame10_ball` | S4 S5 S7 | 50 t ball into the corner columns: the collapse climbs, the core and upper storeys stand (766 bonds) | — |
| `wy_frame10_xray` | S4 + X-ray | The bond graph drops out as bonds fail; one colour per body | — |
| `wy_round_tower_sphere` | S4 | 15 m sphere: the floors drop, the core stands (648) | — |
| `bo_viaduct_pier` | S2 S1 | Both drop-in spans hinge down whole and break on the road (471) | Stress solver only (threshold breaks a few bonds at the pier) |
| `bo_viaduct_traffic` | S2 V3 V4 | The spans carry 5 cars and a bus down onto a queue of 2 cars and a bus (1,257) | The traffic's weight breaks the spans up sooner |
| `topple_detonate` | S1 | The charges fire; it leans out as one mass for about 4 s and lands across the street, in Chrome as natively (429) | It lands as one long piece, not storey-sized slabs. No cars on the street yet |
| `sb_skybridge` | S2 S6 | One charge: the walkway hangs from its west ledge, tears out and lands on the plaza in big sections; the towers stand (150) | Threshold needs both charges |
| `rr_storefront_car_bus` | V5 V1 V2 | A bonded car through the shop window crumples inside; the bus drives into the next shop with the fascia on its roof (390) | — |
| `rr_apartment_car_bus` | V5 | Both hit the apartment block's ground floor | Neither gets through: the brick infill is two 1.15 t panels a bay |
| `rr_storefront_car` | V5 | Ball stand-in: a local break | Superseded by `rr_storefront_car_bus` |
| `rr_drive_storefront` | V5 V4 | Driven, not launched: rubble's raycast sedan and six-wheel truck, in the world API (`World`, the `Threshold` model), accelerate on their own wheels from 30 m out. The sedan breaks the window at about 50 km/h and drives into the shop; the truck's front wheels meet the brick stallriser under the fourth shop's window and it breaks through slewed about 40° (136) | The vehicles are rigid: no crumple yet (soft bodies, plan Phase D). A raycast wheel cannot climb the stallriser |
| `bo_drive_viaduct` | S2 V3 V5 | Driven traffic on the viaduct: four sedans, two six-wheel trucks and two on the road below, cruising. The hinge pier's charge cuts the drop-in spans loose; they swing down about their seats with four vehicles on them, support loss breaks what their fall overloads, the traffic behind drives into the gap, and a span lands on the lower road's truck (308, 292 before support loss) | Under the threshold model the ball alone cannot drop the spans (a span bonded at one end hangs there, support loss too): the charge cuts what the stress solver would break |
| `sc_ram_raid`, `sc_bridge_out` (destruction page) | as above | The same two scenarios on the destruction page (`destruction/`: engine-world-wasm steps the world, the lab's renderer draws it, chunks in their materials' colours); the same breaks, frame for frame | Flat shading, no shadows or dust yet (the lab's stress renderer has them) |
| `ft_apartment_airliner` | S3 | A bonded 35 t jet at 70 m/s punches through five storeys of the middle bays; engines and nose fly off; it falls back out (1,095) | — |
| `ft_apartment_airliner_stuck` | S3 S5 | Between two column lines, 240 Hz: the jet wedges in the block with the wings in the bays (2,060 by 2.5 s natively); the storeys above lose their columns and the block comes down on it (2,880 of 2,920 by 7.1 s) | The collapse leans on the threshold rule's step dependence: the same throw breaks about 1,100 bonds at 60 Hz (open issues D4) |
| `ft_apartment_airliner_through` | S3 S1 | The same at 140 m/s: through the block, wings and all; the floors above the hole go and the block comes down on the wreck (2,889) | As above |
| `ft_glass_tower_airliner` | S3 | The nose breaks up in the curtain wall and floors (578) | It stops in the first bays and slides down the facade; no upper block fails (threshold has no stress solve) |
| `vh_car_barrier_crash`, `vh_bus_barrier_crash` | V1 V2 | Into a rigid barrier: the front comes apart, wheels come off, the cabin holds (45, 39) | Wheels do not roll: the vehicles slide on them |
| `lab_house_*` | S4 S7 | The veneer house in threshold and stress modes. `lab_house_threshold` (recorded again 2026-12-02 with CCD balls): the wall stops the 2.3 t ball, the front wall falls out in large pieces, the roof holds (649) | — |
| `lab_cuboid_grid_ball` (retired 2026-12-01) | S4 S7 | Scale: about 11k awake bodies | Main's lab now runs its own modes on World with a three.js renderer, which the takes' director does not drive yet: the take is gone until it does |

**Look:** true material colours (brick, tinted glass, concrete, a red body shell), sun
shadows, a filmic tone curve, and dust and chips from real impacts only. The dust repeats
exactly; vehicles, glass and metal shed chips, not dust.

## Known engine limits the demos hit

Open issues, to-dos and how to reproduce each: [handoff/destruction-demos-open-issues.md](handoff/destruction-demos-open-issues.md)
(one strike per struck body, after-step contact loads, the threshold rule's step
dependence, the late TOI catch, takes still to record).


- **Strike loads in blast_parity.** A strike loads the whole anchored structure, so heavy
  hits break bonds in every storey instead of along their path (the apartment block, the
  glass tower).
- **Static friction at the threshold profile's 4 rigid iterations.** Heavy bodies creep
  where they should hold: the topple tower's base, the landed tower sliding. The topple
  scene works around it with a kerb.
- **No stress solve in threshold.** Loads only reach chunks in contact, so nothing fails
  across a cut (the glass tower's upper block) and a landing tower does not break into
  storeys.
- **Rubble's own mode repeats on a house but not at the 7 × 7 grid's scale.**

## Main's reactions in the demos (measured natively, 2026-10-31)

Crushing, blast loading and support loss (`docs/destruction-reactions.md`) arrived from main.
What each does to the demo scenes, in the world API (`rubble::scenario`), with nothing
weakened to make a beat happen:

- **A truck into the viaduct's hinge pier.** The 5.5 t six-wheel truck (the heaviest preset)
  from 60 m out reaches about 61 km/h and breaks one bond of the 1.8 m reinforced-concrete
  column; with support loss and crushing on, the same. That is the right answer: a column
  that size is designed for a heavier truck's strike. A strike beat needs a loaded truck
  (about 25-36 t) as a new vehicle preset, not a weaker pier.
- **Support loss instead of the drop-in cut.** With only the pier blown (48 of the charge's
  72 bonds), the spans stay up with or without support loss: it is a load flow without
  bending or tension, so a span left as a cantilever off its far seat holds. The charge's
  cut of the drop-in spans stays; it stands in for the bending failure.
- **Support loss with the charge** (now on in `bo_drive_viaduct`, the pack's
  `defaults.reactions`): it breaks 12 more bonds as the spans fall (302 in all natively,
  against about 290 without).
- **Crushing** on the viaduct's concrete crushes one chunk in a run. It is not carried by
  the scenario hosts yet: a crushed chunk's body is gone and its fragments are new bodies
  neither page draws (a pack asking for it is an error).
- **TNT at the topple tower's street-side columns** (blast loading, 0.4-0.6 m from the
  0.5 m columns' faces): one charge of 30, 60 or 120 kg breaks 4 bonds and the column stays
  bonded; three of 120 kg free only the middle column. The tower stands, so support loss
  has nothing to tip. The topple stays on its charges' cuts. (`Scenario` also misses a
  blast's breaks in its count: `World` changes `bonds_intact`, but no `BondsBroken` reaches
  the polled frames.)

## Next, in order of impact

1. **Parked cars under the topple tower and on the skybridge plaza** (S1 + V4): the
   vehicles module is ready.
2. **The airliner through the glass tower** (S3): a lighter curtain wall, or the stress
   profile once its strikes stay local, so the upper block tilts away.
3. **Driven vehicles: done for the storefront and the viaduct** (`rr_drive_storefront`,
   `bo_drive_viaduct`). Threshold fracture runs in `World` (D1b); a chassis's boxes strike
   exactly; wheels load what they stand on (W5); charges cut bonds between steps. One host,
   `rubble::scenario`, runs them for the lab (stress-web), the destruction page
   (engine-world-wasm) and the native tests. Next:
   - drives for the apartment block;
   - a vehicle you steer from the page;
   - the destruction page's look: the lab's shadows and dust, and Safari (an Asyncify build);
   - soft-body hero cars that crumple (plan Phase D).
4. **A reel per pattern**, for sharing: the strongest takes cut together at the beats
   viewers replay.
