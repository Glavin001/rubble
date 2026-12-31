# Known bugs and open issues: soft-body vehicles in the World

As of 2026-11-07, branch `feat/soft-rigid-world` (PR #105). Each entry says how sure we are:
- **Confirmed:** reproduced or measured.
- **Reported:** seen by the user, not yet reproduced.
- **Suspected:** a hypothesis with a reason.

Context is in [soft-rigid-world.md](soft-rigid-world.md).

## Behaviour bugs (wrong physics or wrong results)

### B1. Car and bricks interpenetrate on a slow push (Reported, high severity)
- **Where:** `brick-ring-drive.html`, deployed preview, authored sedan. Pushing slowly into the wall, bricks end up inside the car body, under its floor and through its wheels. Solids must never overlap. The user's screenshots are in the PR #105 thread.
- **Root causes: Confirmed and reproduced** (branch `diag/ring-phase-through` 1a302062; probe `engine-world/examples/ring_phase_probe.rs`; batch `engine/tools/ring-phase/gpu-batch.sh`; logs in `~/Development/rubble-artifacts/ring-phase-through/`). There are two independent mechanisms.
  1. **No penetration correction against moving rigid bodies** (the main one). `node_contact_with` (CPU `explicit_rigid.rs`, GPU `explicit_beams_rigid.slang`, bit-identical) calls the contact force with penetration 0 and the plain BOX surface. The only push is `−0.8·vn` while a node approaches, and nothing pushes a node back out once it's inside. A brick's proxy moves as a free body inside the coupling window (no gravity, ground or neighbours); then the World's rigid step moves it differently, and each mismatch becomes penetration that's never undone.
     - **Measured** (sedan, GPU World, wall of 25 kg bricks): nodes reach 0.25 m deep (a brick's centre), bricks 0.64 m inside the car's hull, the same at 2, 5 and 10 km/h, with sleep on or off. The bricks are then carried inside the car: 5–6 bricks still inside at z = 57 m.
     - **Static-brick control:** 0.003–0.009 m. A 1,300 kg rigid box pushed into the same wall overlaps at most 3 cm, so the rigid side is fine.
     - **Partial evidence about the window:** at a 240 Hz World, depth falls only from 0.21 to 0.13 m.
  2. **Node-only contact.** The ring drive never turns on surface contact (`ExplicitBeams::surface_contact` defaults to false). A 45°-turned static brick pushed into the nose ends 21 cm inside the car with surface contact off, 0.000 with it on (CPU). Against dynamic bricks surface contact helps but isn't enough (hull 0.64 → 0.15–0.22 m), because mechanism 1 remains.
  - **Wheels:** F7 (raycast wheels didn't see rigid bodies; fixed 2026-11-18). Bricks reached up to 11 cm inside the wheel cylinders; only hub nodes collide (the wheel is still a ray, not a cylinder).
- **Fixes, ranked; each changes physics and needs the user's decision:**
  1. Turn on surface contact in the ring drive (exists and is tested; cost unmeasured here).
  2. Give proxy node contact the penetration response ground and soft↔soft contact already have (the §37 position step or `0.2·p/h`), CPU and Slang. This is the root fix for mechanism 1, and ties in with F1.
  3. Make the proxy's motion inside a window match the World's (ground and contact-connected neighbours in the window, or the World adopting the window's prediction). This is a larger design change.
  4. F7: wheels that see the bodies (done 2026-11-18: per step against the car's proxies, not once a window).

### B2. Authored sedan: about 41 km/h top speed and "dragging" (Confirmed, root cause found)
- **Cause:** the deployed `?car=sedan` (the two-tier showcase sedan) isn't in the BeamNG profile. Its truck text has no `rubble_beamng_profile` or `rubble_drag_coef`, so it runs Rigs of Rods' per-node air drag: F = −0.05·|v|·v **on every node**. 987 nodes give 49.4·v² N in total, against a physical ½ρC_dAv² = 0.39·v² (C_d 0.30, A 2.16 m²): **127× too much**.
  - At 40 km/h that's 6.1 kN against 48 N, a 0.43 g deceleration.
  - Coast-down on the CPU confirms it: 5.63 kN measured against 5.64 kN from the formula.
  - Top speed is where the traction limit (about 6.9 kN) meets this drag: √(6.9 kN / 49.4) = 42.6 km/h, and 41.1 km/h was measured. With drag off it reaches 229 km/h.
- **Not the cause:** per-triangle drag (`dragCoef` 100). That path applies only to the one-tier sedan.
- **Fix:** at the source (authoring), not at load time. Give the two-tier sedan the BeamNG-profile triangle aero, or C_d·A-calibrated drag. This changes the car's physics, so it's the user's decision. `?drag=0` is the workaround.
- **No break-through at 40 km/h** follows from this: the drag caps impact speed, and bricks absorbed by B1 never load the front.

### B3. Driving looks jittery (partly measured)
- **Measured: no physical shake.** On flat ground the car's vertical rms is 0.15–0.25 mm.
- **Proven, small:** the solver steps 33 or 34 times per 1/60 s frame, carrying the remainder. That gives a ±3–6 mm, 20 Hz sawtooth in position per drawn frame at 41 km/h. It's probably too small to be what the user sees.
- **Hypothesis** (not measured in Chrome): the page's camera follows the car from an asynchronous node readback, not extrapolated by the readback's age, while the car is drawn at the current step. Skipped readbacks make the car move unevenly against the camera, and so do frames under 60 World steps/s (the ring settling, slower GPUs).
  - **Next:** measure rAF dt, World steps per rAF and readback age in Chrome.
  - **The fix would be lossless and render-only:** extrapolate the camera target by the readback's age, or interpolate by simulated time.
- **Wheel model:** the soft car does **not** use `main`'s rigid raycast vehicle (`engine-vehicle`, `vehicle_step.slang`; implicit wheel rows inside the AVBD solve of a rigid chassis, with rays against the World broadphase including dynamic bodies). It uses the explicit solver's own raycast wheels on hub nodes, in direct drive (`explicit_drive.rs`, `explicit_beams_drive.slang`).
  - **Minimal path to `main`'s behaviour:** cast wheel rays once per World window against the World broadphase, and use the hits as moving contact planes for that window's 33 steps.
  - **Full parity:** a fitted rigid frame carrying AVBD wheel rows. That's a larger design.

### F1. Coupling uses the wrong contact rule for BeamNG-profile cars (Confirmed, small effect)
- **The difference:** contact with World rigid bodies always uses the plain Rigs of Rods rule, `ContactSurface::BOX`. Static boxes and shapes use the vehicle's profile, which for JBeam cars is BeamNG's: exact friction, no positive work.
- **Code:** CPU `explicit_rigid.rs` `node_contact_with`; GPU `explicit_beams_rigid.slang` (around lines 384/397 and 441/454, against `surfaceV(boxSurface(), …)` around line 844).
- **Effect:** "an immovable proxy equals the static shape bit for bit" holds only for Rigs of Rods-profile cars. For the ETK at 50 km/h, momentum differs by about 5 %.
- **Decision:** the user's.

### G1. The lab's grab at its strongest setting blows the car up (Confirmed)
- **Where:** `crash-lab.html` crash lab grab tool, strength slider up to 3.16 MN/m (`crash-lab.mjs`).
- **Cause:** the grab spring is explicit; on a light skin node (the front bumper's 0.23 kg) h·√(k/m) = 1.86 before the node's beams, past the explicit step's stability. The car goes non-finite in the first frame (CPU, `showcase_skin_integrity grab_at_the_strongest_setting_keeps_the_car_finite`, ignored known failure).
- **Fix options (the user's decision):** an explicit limit of the grab's stiffness per node mass that fails with a clear error, or an implicit grab spring (a solver change).

### G2. Damper-only beams held torn-off pieces to the car (Fixed 2026-11-14 for the showcase sedans)
- **Seen:** torn-off pieces hover and circle near the car instead of flying off; the lab drew long blue-grey beams to them.
- **Cause.** 868 of the authored sedan's 7,706 beams are k = 0 body dashpots: each node damped against a node of its own part 1–2 m away (50 N·s/m), standing for the damping of the material between them. They broke only by force, above 5 kN (100 m/s of relative speed), so a fragment torn out of its part stayed dragged along by the rest of it: a 50 g node with every spring broken, 3 m out and leaving at 5 m/s, was at 0.01 m/s after 0.2 s (`engine-softbody/tests/damper_tear.rs`).
- **Fix.** The car's file says `rubble_damper_tear 0.8` (a `.truck` extension): a damper-only beam stretched more than 80 % of its length tears, with no force in that step (steel sheet parts at 20–40 % elongation, so nothing it damped is still there; the skin's `TEAR_HI`). Compression never tears it. CPU `beam_force`, the kernel's `damperTorn` (its own function behind an early return in `beamUpdate`). `DAMPER_TEAR=0` builds the car without the line.
- **Checked.** The GPU tears the same dashpots at the same steps as the CPU and the node keeps the same speed to the bit (`engine-webgpu showcase_car_gpu`); `explicit_beams_bitwise` 12 passed; `showcase_car`, `showcase_skin_integrity` and the T-bone test give the same passes and failures as before.
- **Not done.** The generated sedan (the vehicle lab's `car=gen`, JBeam) is rigged by other code and was not checked for the same pattern. `engine-metal` parity not run (cold compile). The lab still colours k = 0 beams by k·|ℓ − L|.

### F7. Raycast wheels don't see rigid bodies (Fixed 2026-11-18, `fix/wheels-see-bodies`)
- **Was:** `explicit_drive.rs` `ray_cast` saw the car's own ground plane, boxes and static shapes only. Cars could not drive up onto debris, rigid ramps or another car; a car resting on bricks or on another car's crushed nose had its wheels in the air (the Derby's "stopped moving").
- **Fix (the user's decision, "Yes, fix wheels"):** `DriveConfig::see_bodies`, the World's `ExplicitVehiclesDef::wheels_hit_bodies` (off by default since 2026-11-21 because of F8, live: `World::set_explicit_wheels_hit_bodies`, the lab's "wheels on bodies" checkbox). A wheel's ray also meets:
  - the car's rigid proxies (every World body the coupling plan gives the car: boxes, spheres, capsules, hulls, awake or asleep), at their poses this step; the plan's margin grows to the wheels' reach (`explicit_vehicles::wheel_reach`) so a body under a wheel is a proxy whenever the ray can reach it;
  - the other cars' live collision triangles (cars in one contact group), as they stand at the step's start.
  The nearest surface wins. On a body the tyre takes the two-body form (relative velocity at the contact point, reduced mass, the hub force's share; the body's inverse mass split among this car's wheels on it and the cars holding it), and the reaction goes back: onto the proxy shape at the contact point (force and moment, the node contact's path to the World's impulse), or onto the other car's triangle nodes by barycentric weight before the next step (vehicle contact's timing).
- **Checks:** off is the old frame bit for bit (fast-check `--ab-switch kernel` against the committed kernels, the suites); GPU == CPU: bit for bit on another car (`engine-webgpu/tests/wheels_hit_bodies_gpu.rs`, group on one workgroup and across workgroups), to float noise on a body (the coupling's own tolerance); CPU tests `engine-softbody/tests/wheels_hit_bodies.rs`, World test `engine-world/tests/wheels_hit_bodies_world.rs`.
- **Still true:** only hub nodes collide with a brick through a wheel's tyre volume (the wheel is a ray, not a cylinder: S2 item 3); a wheel on a light body uses node contact's scalar effective mass along the normal (the same convention, exact for the normal load).
- **A design can close it** (2026-12-29): `kit::loose::Breakaway::tyres` gives each wheel twelve points round its tread, faces that look out of the car, and stops against the sill behind it. `kit_rally` has it; the shipped sedan does not. `docs/vehicle-kit.md`, "What comes off, and solid wheels".

### F8. Wheels on bodies: cars in a pile go non-finite in Chrome (Confirmed 2026-11-21, setting off by default)
- **Seen:** `vehicle-lab.html?mode=mountain&cars=8&terrain=ledges&wheelsHitBodies=1` in headless Chrome (`tools/vehicle-lab/run.sh --probe`): at the first collisions (t = 3.2 s) every car's position, velocity and energy are non-finite and the page stops with its engine error. Both with `bitExact=1` and without it.
- **Not seen:** with `wheelsHitBodies=0` (the same page, to t = 8.3 s, finite); natively in the scenario matrix's pile8 and pile32 rows (wheels on, bit-exact, through the same collisions).
- **Suspects:** the reaction onto another car's triangle nodes (−F·w by barycentric weight) or the two-body tyre's reduced mass with a partner of zero or non-finite inverse mass. The browser's path differs from the native one in the wheels' split module and the group launch layout.
- **Next:** a CPU-reference run of the same 8-car scene with the setting on; then save the last finite Chrome state as a fixture (`--abSaveAll`), and replay it natively with `fast-check.sh`.
- **Meanwhile:** `ExplicitVehiclesDef::wheels_hit_bodies` and the lab's checkbox are off by default (F7's fix is still available, one setting away).

### F10. Chrome lost the GPU device at the start of a cold load (Fixed 2026-11-21)
- **Seen:** #145's preview, `vehicle-lab.html?mode=derby&car=gen&cam=chase&surface=0`, in a windowed Chrome: "device lost (Unknown): A valid external Instance reference no longer exists" on the first steps, then "no WebGPU adapter" on every reload until Chrome was restarted. Headless Chrome (the probes) never showed it: it arms no GPU watchdog.
- **Cause:** the contact, solo and larger groups' frame pipelines (about 1 MB of WGSL each) were created synchronously at start-up while the page compiled them in the background; Chrome compiled them cold on its GPU process's main thread past the watchdog. The default path never dispatches them.
- **Fix:** created at first use (`LazyPipe`). The longest kernel of the load (the groups' pass, 203–284 s cold) is now kernels of one dispatch kind each (49 s). `vehicle-perf-first-principles.md` §8.51.
- **To find another such creation:** `tools/vehicle-lab/run.sh --probe --preload tools/vehicle-lab/sync-pipelines.js` times every synchronous pipeline creation.

### F9. pile32 in bit-exact mode does not repeat between two GPU objects when wgpu's bounds checks and loop bound are both left out (Open 2026-11-21)
- **Seen** (PR #144 merged with #145, scenario matrix pile32 only, `BIT_EXACT=1`, two GPU objects from one snapshot; `RUBBLE_SHADER_CHECKS_OFF` from #144, bits 1 bounds, 2 loop bound, 4 integer division): checks off `3` or `7` on both sides is not bit for bit (5 of 5 runs). `0`, `1`, `2`, `4`, `5` and `6` on both sides are bit for bit. Before #145's merge, `7` on both sides was bit for bit. The other 11 matrix rows are bit for bit with `7`. Turning #134's kept candidates and #141's slot map off through `RUBBLE_PERF_FLAGS` changed nothing, but the replay may restore the fixture's own flags.
- **Reading:** bounds out alone repeats, so this is not a read past a buffer. It needs the two fastest builds, so it looks like an order dependence (a race) in the 32-car path that came with #145 and only shows when the kernels run faster. With the checks on, which is how the code ships natively today and always in Chrome, pile32 is bit for bit (#145's matrix: 12 of 12 rows).
- **Also** (#144, the same day): with the workgroup zeroing on everywhere (`RUBBLE_WIDE_ZERO=1 RUBBLE_GROUP_SPLIT_ZERO=1 RUBBLE_SELF_SPLIT_ZERO=1`; 54 ms a frame, the slowest build of all) `3` on both sides still differs (2 of 2). So speed alone does not explain it, and it is not workgroup memory read before it is written.
- **Meanwhile:** #144 ships mask `5` (the loop bound kept), which repeats (the whole matrix against the checked build: 12 rows bit for bit; pile32 `5` on both sides 2 of 2).
- **Repro:** on #144's branch, `tools/scenario-matrix/run.sh checks=3:3 pile32`. Next: bisect it with the perf switches applied after the fixture's flags are restored, then look for a missing barrier or a read of another workgroup's output in the pass that switch selects.

### F11. NaN accelerations in the derby with surface contact in Chrome; the vehicle-contact part of `surffast` then differs (Confirmed 2026-11-24)
- **Seen:** Chrome, the lab's derby with 8 generated sedans, surface contact on, bit-exact results, frame-locked (vehicle-perf-first-principles.md §8.64). At t 4.00 s, one step from the held state with `surffast_contact` on and off gives NaN accelerations (`acc`) for nodes 207 and 213 of the second car on both sides, with different NaN bit patterns. After four steps 1,605 node words differ, all finite. It is the same at every run.
- **Natively** the saved state (`out/fixtures-chrome/cars8_t4.00_derby_surffast.fx`, from `out/chrome-ab/`) replays bit for bit on Metal, with the bounds checks off and on. Whether the NaN happens natively too was not checked: the native A/B compares bits, and it does not report NaN.
- **Meanwhile:** the vehicle-contact part of `surffast` stays off in the browser, as it already is on native wgpu.
- **Next:** find what makes those two nodes' accelerations NaN (surface contact against the arena's shapes is the suspect, since it appears with surface contact on). Then find where the schedules take a NaN differently: a `min`, `max`, `clamp` or `select` on it.

### R1. AVBD rigid solver loses about 5.5 % of momentum in multi-body impacts (Confirmed, on `main` too)
- **Measured:** a rigid-only World, 1,453 kg block into floating bricks, no car: 20,197 → 19,080 N·s.
- **Coupling impact:** the soft car into floating bricks shows ±7 %, attributed to this.
- **Missing tests:** no AVBD momentum test across iteration count or step rate (verification plan T3.6/T3.1).

### N1. ETK goes NaN at house strength 0.5 (Confirmed earlier, `one-world.html`, not re-checked)

### N2. The converted ETK has no tyres (Confirmed)
The BeamNG mod's shared tyre content isn't converted. On pressure wheels it rides on its rims, so the ring drive uses raycast wheels.

### S1. Surface contact injects energy with light nodes as triangle corners (Confirmed, CPU)
- **Seen:** a generated sedan whose collision triangles had the 0.15 kg contact-only pole-lane nodes as corners diverged at the 32 km/h side pole with `SURFACE_CONTACT=1` (energy rise 3.7e29 J); without the lanes, or with surface contact off, the ledger closes. Sliver triangles lying across their neighbours did the same (police sedan, 1.97e12 J).
- **Authoring answer (in place):** generated cars have no lanes, and their collision skin drops sliver and off-skin triangles (`generated-vehicles.md`).
- **Engine question (the user's):** whether surface contact's force on a triangle should be limited by its corners' masses (as ground contact is, spec §28).
- **Engine answer for the wall (2026-12-01, off by default):** three faults of surface contact's response were traced on a converted car (a node's mass split equally over hits that barely weigh on it; nothing keeping a node out of a static shape; the position step moving a node once per hit) and fixed behind `weighted_split`, `static_guard` and `budgeted_shift` (spec §38.9, `fe-import-rules.md` 12.ap). Not yet run on the two cases above (the pole lanes, the sliver triangles).

### S2. Two generated sedans head on: the fronts overlap (Confirmed, CPU; authoring part fixed)
- **Seen:** `sedan-c2c.mp4` (50 + 50 km/h): the noses and front wheels occupy the same space.
- **Measured** (`examples/vehicle_c2c_overlap.rs`: per 4 ms, each car's contact points and render vertices inside the other's collision hull by winding number, depth to its nearest live triangle; head-on rays at 2 cm over the frontal area):
  - **Authoring (the root cause, fixed on `fix/c2c-interpenetration`):** the collision skin had no triangle within 0.6 m behind the first render surface over 32 % of the frontal area (no triangle at all over 23 %): the bumper face's middle, the 19 cm band between the cover and the hood (grille), the lamp corners, the wheels. 224 of 264 node entries came through holes, not through triangles. At the peak 147 / 130 nodes were inside the other car, 450 mm deep; 31k / 24k paint vertices (p99 405 mm); overlap volume 1,256 L; at 0.6 s still 134 / 126 nodes. After the rigger's fix (`generated-vehicles.md`): rays > 15 cm behind 8 %, peak nodes 29 / 34 (302 / 331 mm), paint vertices 2.8k (p99 220 / 196 mm), tyre vertices 2.0k / 1.0k (232 / 156 mm), volume 98 L; at 0.6 s 8 / 10 nodes (54 mm), paint p99 67 / 59 mm.
  - **Not the cause:** triangle death (none of the 491 died in the run); the pole lanes (side-facing edges only, `|n.x| > 0.55`; every node is a vehicle-contact point, 739 / 739).
  - **Engine, what remains (each the user's decision):**
    1. *Node-only vehicle contact* (hypothesis 1, confirmed): at the peak 136 / 158 of a car's collision-skin edges cross the other's live triangles, and 30 / 33 node entries came through a live triangle (edge-on or past `CLIP_DEPTH` 0.1 m in one sample). Proposal: §38.1's beam-edge and triangle-edge contact for vehicle–vehicle pairs (edge against triangle, behind the same opt-in switch), measured with this probe and the T-bone test.
    2. *A triangle takes one break group* (spec §18). The seam bridges join a moving part (bumper, fender, hood) to its neighbours; with the nearest main bolt's group, one bolt breaking at 40 ms killed 19 bridges while the cover stayed on, so they ship with none and a part that comes off whole would drag them. Proposal: a triangle that dies when all its listed groups are set off (the part has separated), or when stretched past a ratio.
    3. *Raycast wheels have no tyre*: the rigger's outer cone reaches the rim ring (0.25 m), the tyre is 0.33 m, so the tread's 8 cm overlap freely (tyre vertices up to 232 mm inside at the peak). Proposal: a wheel cylinder (hub axis, tyre radius and width) as a vehicle-contact shape against the other car's nodes and triangles, as surface contact does for rigid cylinders.
- **New with the fix, open (Confirmed):** both noses lift. The front hubs rise from 0.27 m to 0.93 / 0.91 m at 400 ms and fall back by 800 ms (before the fix 0.42 / 0.37 m); the clip shows both front wheels in the air. It comes with the seam bridges (without them 0.32 / 0.37 m; without the wheel cones 1.12 m; bridges without body nodes 0.90 m): the upper band (grille to hood, lamps, fender fronts, 0.6–0.8 m, above the 0.57 m centre of mass) now carries load. Real head-ons pitch nose down, so this is not accepted as physical; hypotheses, unmeasured: the buckled hoods climb each other's sloped band with friction, or the upper load path is now stiffer than the rails. `PITCH=1` in the probe prints the hubs' height.
- **Nose lift, measured and reduced, not gone (2026-11-12, `feat/sedan-stiff`; `vehicle_c2c_overlap` with `FORCES=1 PITCH=1 HEIGHTS=…`, logs in `~/Development/rubble-artifacts/sedan-stiffness/v3/`):**
  - *Not ramping:* the contact's vertical impulse on a car is under 0.6 kN·s of 20 kN·s along it.
  - *Height:* 65 % of the contact impulse entered above 0.6 m (the cover's top row, grille row, hood edge, lamp pockets, apron tips), its centroid at 0.66 m against the 0.57 m centre of mass; at a section 0.8 m behind the nose the hood and fenders carried about half the load (a hood beam yields at 9.9–10.9 kN, a rail beam at 2.8 kN).
  - *Mechanism:* the front structure turns nose up about the strut towers (rail tips +17 cm at 60 ms) and drives the toe board's floor and sill nodes onto the ground (10 cm clearance); the ground then throws the car up (1.2 m/s at 140 ms, every wheel in the air by 300 ms).
  - *Authoring changes (census lattice):* a cover row at the bumper beam's height on foam stops, no cover-to-hood push link, hood yield × 0.4, rails and cans × 4, the front's upper band × 0.7 and its edge ties × 0.35, the rails' floor anchorage and the apron behind the tower at the census yield. Front hubs peak at 0.46 m (was 0.93), cabin pitch −1.6° at 100 ms, +2.8° at 200 ms, −3.5° at 400–500 ms (rear hubs to 0.52 m); overlap 86 L, nodes 24 / 24.
  - *Still open:* the front hubs still leave the ground (+19 cm). Weaker upper structure trades against overlap (upper band × 0.2: 117 L); a stiffer cross-section lifts more (× 6: 0.96 m). What is left is the floor striking the ground and the contact's height, which the node-only vehicle contact (item 1 above) sets as much as the lattice does.
- **Not measured:** the ETK pair and the old sedan1 head on (hypothesis 5).

### S4. Two cars lock together after a hard hit and cannot back apart (Confirmed, CPU, 2026-11-24)
- **Fix (opt-in, 2026-11-24): edge contact** (`ExplicitBeams::edge_contact`; `vehicle_lab --edge 1`). Skin edges against the other car's edges and convex edges against its nodes, in the owner's turn, with the accumulated clamp in the residual pass. CPU reference; GPU bit for bit (every contact path) in kernels built with `RUBBLE_EDGE_KERNELS=1`, not shipped yet (cost and compile size; the lab page has no control yet). Head on 60 + 60 over six offsets: nodes inside 66 → 32, overlap 151 → 60 L; pushed apart the cars part as with contact off (6.00 m against 6.00 m); every energy guard passes. Off by default (4 cars piled: the frame 15 → 79 ms at p95 so far); what is left (about 30 nodes, 60 L at the worst moment) and the plan: `docs/contact-design.md`.
- **Seen (user, lab, Chrome):** `vehicle-lab.html?mode=drive&car=gen&cars=4&surface=1`. After high-speed hits one car's hood sits inside another's, and reversing does not pull them apart. `surface=1` does not help: surface contact is triangles against rigid shapes only (§38). Car-to-car and self contact stay node against triangle.
- **Measured** (`vehicle_c2c_overlap sedan 60 0.6` with `REVERSE=2.0`: the generated sedan, 60 + 60 km/h, then both drivers at full reverse for 2 s; `OFFSET=0.8` for 0.8 m offset; `UNCONTACT=1` switches vehicle contact off when the reverse starts; logs in `~/Development/rubble-artifacts/c2c-fuse/`):
  - *The lock is contact.* Head on, the cars' centres move 0.15 m apart in the 2 s of reverse and stop (0.00 m/s). With vehicle contact switched off at the same moment they back apart at 18 m/s. Offset: 0.00 m/s, although each car has only 1 of 4 wheels on the ground there.
  - *How nodes get in:* through gaps in the other car's collision skin far more than through its faces (head on 101 / 41 and 86 / 14 entries, offset 71 / 14 and 58 / 16). The skin has 222 open edges (79 m; at the nose: the bumper's top edge at 0.51 m (the grille band, 0.66 m long), its bottom edge, the hood–fender seams). Head-on rays: skin more than 15 cm behind the paint over 22 % of the front, none at all over 12 % (S2 measured 8 % after its fix: the generator has changed since).
  - *What holds them:* at the worst sample 10–13 of the inside nodes hold anti-clip memory that keeps them *inside* (`LOCK` columns: held inside / pushed out / free). A node inside the other car that moves back out crosses that car's skin from the inside, and anti-clip catches it as having come from the inside. Most of the rest (17–36) have no memory of the other car at all, and nothing pushes them out.
- **Tried: the outward side** (`ExplicitBeams::outward_skin`, CPU only, off by default; probe `OUTWARD=1`). Another car's node always belongs on a triangle's normal side; the generated sedan's 528 triangles all face out. Head on at 600 ms: inside nodes 28 / 41 → 6 / 8, held inside 0, overlap 94 → 68 L. **But not adopted:**
  - skin edges through the other car's triangles double (85 / 88 → 158 / 161): nodes stay out, the panels cross between them;
  - the cars still don't back apart (0.38 m in 2 s, then 0 m/s);
  - offset, the overlap grows (195 → 375 L);
  - contact turns into a standing fight: vehicle contact's position steps +867 kJ against the normal force's −640 kJ by 600 ms (baseline +79 / −87), still climbing at rest, against a crash of 413 kJ. Outer-skin triangles only (`OUTWARD=2`, 451 of 528) gives the same numbers, so the cars' internal faces are not the cause.
- **What it points to:** the root is node-only contact between two crushed skins. With nodes kept out, the panels interlock at their edges (S2 item 1), and memory or side rules alone can't fix that. The order now:
  1. **Edge-against-triangle contact between vehicles** (§38.1's beam-edge narrow phase against the partner's live triangles);
  2. **close the generated sedan's skin** (authoring);
  3. **the outward side again** once nothing hooks between nodes.
- **Tests (2026-11-24, `engine-softbody-authoring/tests/gen_sedan_contact.rs`, CPU, 14 s; on the expected-failure list until fixed):** cars not fused after the head-on (pushed apart from one state: 0.21 m with contact, 6.11 m without; the drivetrain does not enter); no node inside the other car (23 / 35); no skin edge through it (62 / 54); a car's own panels stay apart at a 64 km/h pole (52 new crossings, the front left door through the fender: the user's screenshots); the collision skin does not cross itself at rest (89 at spawn: rigger). Passing: pole crashes at 40 / 64 / 90 km/h stay finite and create no energy.
- **The lab's instability stop after the pole was the guard's false alarm (fixed 2026-11-24):** the user's car, parked at the start, was driven on at 66 km/h with a torn-off part left at the pole, 104 m across; the box check measured the energy's rise from its low since the start (0 kJ, parked), with no drive allowance. It now measures from the low of the last second, as the rebound check does (`stability.rs`, tests `a_part_left_behind_while_driving_on_does_not_trip`, `a_blow_up_while_driving_still_trips`).
- **Edge-against-edge vehicle contact (2026-11-24, CPU reference, `ExplicitBeams::edge_contact`, off by default; `explicit_contact/edge.rs`; tests and probe with `EDGE_CONTACT=1`):** the skins' edges kept apart as nodes are from triangles, the side from the skins' outward orientation, the node pass's law. Head on 60 + 60 km/h, worst during the crash: **not fused** (they rebound apart at 4.9 m/s, restitution 0.15; pushed apart they part as far as with contact off), nodes inside the other car 29 / 35 → 8 / 12, edges through it 78 / 88 → 46 / 48, overlap 183 → 74 L, paint vertices inside 9,226 / 5,911 → 3,362 / 1,922; pole energy tests unchanged. **Correction (2026-11-24):** read every step, the mechanical energy peaks 7.4 kJ over the start (60 + 60; bound 2.1 kJ): the edge pass creates energy (`docs/contact-design.md`, step 4).
  - *What is left* (the edge pass's counters, `ExplicitBeamsWorld::edge_stats`): more close pairs crossed past 10 cm (17,700) than caught (15,032), and 44 % of the caught ones are already crossed when first seen. Edges and nodes are overrun at the crash's peak, and nodes still enter through the skin's holes (gap 16 / 29 entries). Not thresholds: pushing crossed edges from 30 cm (`EDGE_DEPTH_M=0.3`) brings the fight back (134 / 123 edges, the cars no longer part); dropping the facing check (`EDGE_FACING=0`) trades fewer litres for more nodes.
  - *Why pairs get through (2026-11-24, `EDGE_TRACE=1`):* of 917 edge hits first seen already crossed, 625 were at an edge's end the step before (a node sliding past the other's edge), 231 turned away by the facing check, 40 deeper, 21 outside the band. Once caught a pair holds (18 overrun past 10 cm). A node-against-edge contact along the edge's outward bisector was tried and reverted: it fought the face contacts beside it (position steps +2,393 kJ against −1,965 kJ normal, the cars no longer parted). Gap entries pass near the other car's open skin edges (15 of 16, 25 of 29 within 20 cm): seams that open as the parts crush (`tools/c2c/rays_png.py` draws the front's coverage at rest; its middle is covered).
  - *The car-to-car contact band (`ExplicitBeamsWorld::vv_range`, `VV_RANGE=m`; self contact keeps each car's own 25 mm):* contact acts within the band of a surface, and a node or edge moving more than that relative to the other skin in a step is first seen through. Head on, worst during the crash, with edge contact: 25 mm 12 / 19 nodes inside (189 mm), 58 / 55 edges, 74 L; 50 mm 8 / 5 (109 mm), 43 / 42, 17 L; **80 mm 3 / 4 (74 mm), 0 / 0 edges, 15 L**; 120 mm 4 / 1 (44 mm), 6 / 6, 9 L. Energy only falls; they rebound at 5.9 m/s at 80 mm (restitution 0.18). The tests at 80 mm: not fused pass, no edge through pass, nodes 2 / 3 past 25 mm (67 mm) fail. The trade-off: touching cars stop up to the band apart (the paint sits about 30 mm outside the collision skin at the front, p50). The owner's decision, not adopted.
  - *Not yet:* the kernels (the lab runs on the GPU, so it does not see this until they carry it), self contact's edges (the pole test's door through the fender), the offset case.
- **Not yet measured:** panels into the car's own seats (self contact). Interior parts with collision faces should show up as own nodes inside own part hulls; seats skinned to nodes without faces would only overlap visually.

### L1. A small projectile passes through a car with node-only contact (Confirmed, CPU and GPU World)
- **Measured** (`vehicle_lab --measure spheres`, [vehicle-lab.md](../vehicle-lab.md)): a 0.1 m steel sphere (32.9 kg) into the authored sedan's side passes through at 20, 40 and 60 m/s with surface contact off, giving 5–45 % of its momentum. With surface contact on it is stopped or bounces at every speed, never inside the hull.
- **This is B1's second mechanism** (node-only contact) for projectiles. Not tunnelling: the result is the same at 20 m/s.
- **Decision (the user's):** surface contact as the default for cars that meet small or sharp bodies; it costs 2–5 ms of GPU per step while in contact (generated sedan, Chrome).

### L2. The World and the CPU reference disagree on a heavy projectile (Confirmed)
- **Measured:** a 188 kg steel cuboid at 30 m/s into the door, surface contact off: the CPU reference (the proxy carries on from where its window ended) gives the car 98 % of its momentum; the GPU World gives 70 % and the cuboid leaves at 9 m/s. Its corners end 0.44–0.58 m inside the car's hull either way.
- **Cause (hypothesis, from B1's first mechanism):** the World's rigid step moves the body from its own pose with the window's impulse applied a step later.

### L3. Kinematic plates do not sink into the car (Confirmed: not a bug)
- **Measured** (`vehicle_lab --measure plates`): at 0.02–0.5 m/s the deepest node inside a top or side plate is 0–15 mm, CPU reference and GPU World, with no growth with speed. B1's 25 cm needs a dynamic body. The slow press test (plan 2e) can use kinematic World plates as they are.
- **The explicit solver's own static shapes cannot be the plates:** they have no velocity and are fixed at upload on the GPU. Teleported each step on the CPU, nodes pass through (118–150 mm of a 150 mm half thickness).

### L4. A car comes to rest on a 42–46° rock slope (Confirmed: the contact surface's friction)
The static-shape rule's surface has static friction 1.2 (50°) and kinetic 0.75 (37°). The lab's mountain defaults to 50° and throws a boulder at a car at rest. Not a defect; recorded because it sets the mountain's design.

### L5. brick-ring-drive.html may pass the pacer its slow factor upside down (Suspected)
`FramePacer::advance(dt, slow, max)` takes how many times slower than real time (4 for ×¼). The ring page passes 0.25 for its slow motion. Seen while writing the lab's loop, which had the same mistake (live slow motion ran at ×1); not checked on the ring page.

### L6. The lab's wall crash drawn through the wall and in stop motion (Fixed 2026-11-27: drawing only)
- **Seen** (PR #163 preview, generated sedan, offset wall 56 km/h 40 %, ×1/16, surface, edge and continuous contact): the front stood inside the wall before the crush, the crash moved "like the nodes are teleporting", the node overlay showed a tent over the hood and paint far from its nodes.
- **Cause: the drawing, not the physics.** Between World steps (1/60 s, 33 solver steps; ×1/16 shows a step over ~16 frames) the page drew every node at `p + v · lead`, up to a whole step ahead. In a crash a node's end-of-step velocity says little about the next 16 ms (the metal rings), so the drawing ran ahead and snapped back at each step. Measured (`engine-softbody-lab --example wall_crash_probe`, CPU reference, the solver's static box): half a step ahead, the drawn paint was up to 248 mm from the true state (nodes 205 mm) and 216 mm inside the wall; the true state never has a node in the wall (0 mm; the GPU World's fixed-body wall, `vehicle_lab --mode gpu --crash offset`: 0 mm, peak 0) and the paint at most 50 mm in (within the 7 cm guard).
- **Fix** (`node-blend.mjs`, the lab page): nodes drawn between the last two stepped states (rigid bodies and the camera at the same time, one step back); paused shows the last step. Half a step: at most 87 mm from the truth (the ringing inside the step), 23 mm into the wall; nothing jumps.
- **Not bugs:** the rebound (restitution 0.30 CPU, 0.28 World; contact removes 0.13 % of the 175 kJ and creates none: the beams' own spring-back, 8.8 kJ still stored at 0.7 s) and paint far from nodes (paint to nearest node at rest p50 115 mm, max 413 mm: the lattice's spacing; grows by p99 70 mm in the crush). Restitution above NHTSA's full-wall 0.13-0.20 is a generator question (offset, not full, wall: not a like-for-like reference).
- **Open:** slow motion still shows a straight line per World step per node; showing the solver's own steps in between needs the World to keep intermediate states.

### S3. Centred damping adds energy to anything that spins (Fixed 2026-11-13: CPU and kernels, on by default)
- **Seen (2026-11-13):** the generated sedan in the crash lab's side pole (186 km/h, `at` 1.05, surface contact on, raycast wheels) warped, then flew apart (HUD 4,861 km/h, 373 broken / 2,017 bent of 4,228 beams) and the GPU device was lost. The CPU reference reproduces it (`examples/sidepole_sweep`, energy ledger on): not finite at 1.35 s, and in 11 of 24 runs of the sweep 32-250 km/h, `at` 0 / 1.05, surface contact on / off. The ETK (`kr6`) goes not finite in the same scene at 186 km/h, `at` 1.05, surface contact off.
- **Two causes.**
  1. *Authoring (fixed):* the rigger's 42 gapped stops (bumper covers on the impact beams, the front wheels on the sill and A-pillar) were BOUNDED beams with no base spring, a 2e6 N/m limit spring, a short bound at 60-70 % of their length and a long bound of 100 lengths. A bounded beam's limit spring acts on the whole extension once a bound is crossed (jbeam-semantics-spec.md section 5), so each was a force wall of about 1 MN over its 2 cm zone, and a tether: the front right wheel, torn off, reached 100 lengths (55 m) at 1.27 s and the limit spring pulled with 2e6 N/m x 55 m. The beams' work rose by 1.8e8 J in 20 ms. They are now push-only springs whose rest length is the length they engage at, inside the step's bound, and they let go when the parts separate (`Car::stops_in_bound`).
  2. *Solver (fixed, below):* the centred damping's correction (spec section 39, `ExplicitBeams::centred_correction`, on in the BeamNG profile) takes each beam's change of extension rate as (Δv_a − Δv_b)·d̂ along the beam's direction at the end of the step. For a beam that only turns, the true change is zero and this reads −ω²·L·h (the centripetal change of the relative velocity), so every damped beam of a spinning body is pushed outward by ½·c·ω²·L·h a step and the body gains energy. A free triangle (`examples/spin_probe`: 3 nodes of 0.1 kg, 9.5 cm apart, k 68,000 N/m, c 20 N·s/m: a hub cap; ω·h of its beams 0.71) spun at 5 m/s at the rim (0.046 rad a step) goes from 3.75 J to 1,800 J in 0.75 s and is not finite at 1.5 s; at 20 m/s it is at 5.6e12 J in 0.25 s. A door-sized triangle (1.2 kg, 0.6 m, c 80) at 10 m/s gains 7 % in 1.5 s, at 30 m/s 140 %. With centred damping off, or c = 0, the same bodies only lose energy. In the car it is the hub caps (3 nodes of 0.1 kg) once they leave their wheels: 25 m/s to 3,700 m/s in 1.4 s at 64 km/h.
- **Proposed fix (measured on the CPU reference, not applied):** take the change of the extension rate itself, each rate along its own direction: Δu = (v'_a − v'_b)·d̂' − (v_a − v_b)·d̂, with d̂ from the positions before the node update (x − h·v' on the CPU; one more float per beam record, or the start direction, on the GPU). With it the spinning triangles lose energy at every speed tried (5-50 m/s), and with the stops fixed the sedan's sweep stays finite and never above its starting energy to 320 km/h in all 28 runs, as does the ETK's (64, 186, 250 km/h). The patch is `~/Development/rubble-artifacts/vehicle-gen-physics/blowup/centred-damping-objective.experiment.diff`. It changes every BeamNG-profile result slightly (a correction that was wrong for any turning beam), so the kernels (WGSL, Metal, CUDA), the parity tests and the pinned crash numbers move with it.
- **Applied (2026-11-13):** the objective form is `ExplicitBeamsSettings::centred_objective`, on by default, on the CPU reference and in the kernels (`FLAG_CENTRED_OBJECTIVE`; spec §39.6 "The kernels"), bit for bit on wgpu and Metal. Off selects the old form.
- **Also authoring (fixed 2026-11-13):** the hub caps were near-mechanisms on their own clips (nine clip beams, two corners on one frame node), so they rocked at rest and were the first part to leave; they now have twelve.

### V1. RoR's contact rule flings light skin nodes: the showcase T-bone blew up (Fixed 2026-11-14 for the two-tier showcase sedan)
- **Seen (2026-11-14):** `crash-lab.html?car=showcase&xscene=tbone&speed=118&carSpeed=61`: the stability stop at t = 1.171 s, the struck car's kinetic energy past every bound, and single specks of skin hanging in the air. The CPU reference reproduces it at the same time (`engine-world-wasm --test explicit_scenes_cpu`): a 55 g skin node leaves one step 270 m/s faster, ends a frame at 2,810 m/s, and the cars' kinetic energy rises 285 kJ in one frame.
- **Cause.** The two-tier sedan (`style("sedan")`) has skin nodes of 50–150 g beside frame nodes of 1–14 kg and ran on Rigs of Rods' vehicle-contact rule (spec §10.2): a hit cancels the contacter's whole net force and puts the reaction on the struck triangle's three nodes by their barycentric weights, whatever they weigh. In a crash a frame node carries tens of kN from its beams; when it meets a skin triangle (three nodes, 180 g together) that force goes onto them: 12–28 kN on a 55 g node, measured, four to eight such hits on one triangle in a step. RoR's own content has no such mass ratios (its minimum node mass is tens of kg). The flung nodes break their beams (216 and 307 broken beams in the reported crash against 136 and 225 with the fix), and a node left with no live beams carries its patch of skin away: the specks (2 pieces, 65 triangles, 14 m from the car; 0 with the fix).
- **Fix.** The two-tier sedan's file now asks for the two-body rule (spec §10.3, the one-tier sedan's and JBeam content's rule): `rubble_two_body_contact`, a `.truck` extension that sets `two_body_contact` and nothing else (RoR's normal force and ground contact stay). Each hit then cancels the pair's relative force and approach with their reduced mass. Same crash: energy rise 0.0 kJ, fastest node at a frame's end 63 m/s. `TWO_BODY_CONTACT=0` builds the car without the line (a measurement switch). No kernel changed: the flag is the existing `FLAG_TWO_BODY`.
- **What moved.** The flag also governs self contact, so single-car runs of the two-tier sedan change wherever a part meets another. `showcase_car` suite: every test as before except `o_side_pole_matches_the_nhtsa_sedans` (table below).
- **Still open.** Any other `.truck` vehicle with light nodes on RoR's rule has the same exposure (S1 is the same mechanism in surface contact). The skin still has shards in this crash (200–350 triangles a car stretched past 3×, the coarse-lattice folds of `skin-shards.md`), with or without the fix.

## Capacity and performance

### C1. Coupling shape room: 1,024 shapes per car can be exceeded (Confirmed)
The sedan pressed into the brick pile once hit "explicit vehicles: more colliders than the shapes room (… shapes: 1024)" in a recording replay. Earlier sampling never saw more than 122. It fails loudly, which is correct per `AGENTS.md`. Raise `ExplicitVehiclesDef::capacity` or make it an explicit engine setting; the CCF also needs more than 1,024.

### C2. Two touching cars are not real time (Confirmed)
A contact group runs on one workgroup: two touching ETKs cost 21.3 ms a step in Chrome (26–57 steps/s), and natively 24–28 ms. The fix is lossless: split the group across workgroups and exchange contacts.

### C3. First 2–3 s of a fresh ring page aren't real time (Confirmed)
The 110k ring settles into sleep (110k → 30k awake, rigid 20–30 ms a step). This is the ring's own cost, not the vehicles'.

### C4. Native timing shows `cpl_share` at 3.86 ms (Suspected mis-attribution)
That pass does trivial work, so the timestamps are probably attributed to the wrong pass.
2026-11-18 (`docs/measurements/scenario-matrix.md`, "Findings on the way"): with
`--timing step` on Metal `cpl_share` reads 0.06 to 7.4 ms from one second to the next on one
car, and a step's span can read 70 ms (2,536 ms once) against an 8 to 11 ms wall time. Judge
the World step by wall clock (`run.sh --world`, `vehicle_lab --end-world`).

### C5. The coupling window spans pieces torn off the car (Confirmed, 2026-11-14)
`vehicle_coupling.slang` `cpl_bounds` takes one box over all of a vehicle's (unretired) nodes. On the lab's mountain the wheels and 30–45 kg parts that fall off keep 107–135 proxy bodies in the window from 23 s (lab-mountain-perf.md §6); the debris time to live only removes small pieces. Lossless fix: a window per piece (the pair list's piece labels already give them).

### P1. Metal and CUDA lack the 2 kHz speed-up and surface modules (Confirmed)
`engine_exec::explicit_plan::MODULES`, the table Metal and CUDA compile, is missing the `*_seg` and `explicit_surface_*` modules that the WebGPU build ships. Those paths don't run on Metal or CUDA yet. Test `engine-webgpu explicit_plan_modules` compares the table against the shipped list less those WebGPU-only tables (`EXPLICIT_BEAMS_NOCPL`, `EXPLICIT_BEAMS_SURF_SPLIT`) and passes.

## Tests and CI

| Item | Status |
|---|---|
| Metal `explicit_surface_proxy_parity` | 2026-11-13: 3 passed, 1 ignored (turned proxies, §38.3) in 313 s under a 600 s limit, after the `feature_query.slang` restructure and the objective damping form. It used to hit the 15-minute kill (`explicit-vehicles-in-world.md`) |
| `engine-softbody showcase_car contacts_do_no_positive_work` | Fails since the objective damping form became the default (2026-11-13), in the 80 km/h T-bone only: vehicle contact did +0.076 J in the tenth ending at 1.0 s (friction +0.090 J, normal −0.013 J; bound +0.01 J). The crash runs differently and in that tenth the two cars barely touch; in every other tenth vehicle contact does −6 to −49,000 J. With `CW_OBJECTIVE=0` (the old form) the same run passes (never above −38.6 J). The bound was not changed. Open: whether vehicle-contact friction can do positive work on a nearly idle contact (reproduce: `CW_SKIP_SWEEP=1 CW_TENTHS=1`) |
| `engine-softbody showcase_car o_side_pole_matches_the_nhtsa_sedans` | Fails since the two-tier sedan's contact became two-body (V1, 2026-11-14): the ensemble's mean residual crush is 295 mm against the band's 297–445 mm (hard 169–537). Before: 299 mm. One of the eight runs moved (304 → 272 mm), the other seven are identical; the eight span 145–424 mm (sd 80, standard error 28). The band was not changed |
| `engine-softbody showcase_skin_integrity` | 2026-11-14: 3 pass, 6 fail, 1 ignored. Five fail on shards as before (wall 90 km/h three times, random impacts, car into the rear door, grab rear and roof, the new T-bone 118 into 61: 200–350 shards a car). `grab_doors` passed before the speck measure existed and now fails on it alone: the rear right door pulled 10 m leaves 1 speck of 18 triangles. The contact rule (V1) changes none of these outcomes |
| `engine-softbody showcase_car`, 4 tests | `#[ignore = "known failure"]`: 120 km/h ledger 13.03 J, latch 78.1 kN, restitution 0.2018, T-bone 13 of 1,165 nodes. Numbers in `vehicle-authoring.md` |
| Cuboid house: the loose roof's landing nearly breaks the ridge beam | Scene finding, 2026-12-01 (`engine_fracture::cuboid`). The roof's loose timbers (10 rafters of 13.7 kg, 20 boards, the 48 kg ridge cap) start a free-fall frame above their supports (2.7 mm in frame 1) and land in frame 2: the contact force on the ridge beam (chunk 587) reaches 12,066 N in stress-rubble's `ThresholdWorld` and 11,650 N in `World`, against its two end bonds' 12 kN (mortar, 0.04 m²), about 3× the roof's static load on it. The lab breaks them (the ridge drops before any shot), the World holds; neither host is wrong, the bond sits within 3 % of its strength. `cuboid_house_breaks_and_splits_as_in_the_lab` now compares the strike from the first frame the shot can reach a chunk (both: 38 bonds at frame 95) and holds the settling to at most 1 % of the bonds. Fix, off by default: `CuboidOptions::seated_roof` (the lab's "Seat the roof", `seatedRoof=1`) starts every roof timber on its support; the ridge then peaks at 6,686 N (lab) and 5,654 N (World) in frame 2 and settles at 4.0 kN in both, nothing broken (`a_seated_roof_settles_unbroken_in_both_hosts`). The remaining peak is the roof sinking about 2 mm into its contacts' resting depth. The same in Chrome (`fracture/index.html?scene=cuboid&bonds=stress-threshold`, no shot, 1 s): 2 bonds broken unseated, 0 seated; World (`bonds=threshold&seatedRoof=1`) 0. Open: whether to make it the default (it changes the lab's house) |
| `engine-ffi soft_car_visual a_wall_crash_reports_strain_tears_and_break_points` | Fails on `main` too |
| `engine-viewer fracture_regression every_scene_menu_entry_runs_on_metal` | Fails on `main` too |
| `engine-viewer fracture_tower_ccd` (60 Hz tower) | Fails on `main` too |
| `engine-oracles convex_slang_cpu`, 3 tests | Fail on `main` too |
| `engine-world prewarm` | Flaky under load |
| `cargo check -p engine-world --no-default-features` | Broken: `showcase_scene` uses the stress-gated `explicit_scene`. Nothing in CI builds it |
| CI "Build, then test on Modal" (CUDA) | Runner lost about 18 min into the build. Suspected nvcc out of memory: the first CUDA build of the vehicle kernels, one nvcc per core on a 16 GB runner. `2eea1dea` sets `RUBBLE_BUILD_JOBS=2` and logs memory. **Unconfirmed until CI re-runs** |
| CI "C library (macos)" | GitHub dropped `macos-14`; moved to `macos-15` in `2eea1dea`. Unconfirmed |
| Stress-oracle workspace tests, CUDA GPU tests | Not run for PR #105 |

## Platforms

- **iPhone / Safari: untested.** Safari has WebGPU on iOS 26. Risks:
  - workgroup memory (the vehicle kernels use about 30 of 32 KB);
  - the 10-storage-buffer limit;
  - phone GPU throughput.
- **Determinism:** native wgpu and Chrome are not bit-reproducible run to run (sleep on, crash outcomes). Compare kernels on identical state; don't compare two live runs.

## Content and licensing

- **ETK screenshots are committed:** about 25 Rubble renders of the BeamNG ETK, in `engine/docs/media/brick-ring-drive/etk*.jpg`, `engine/docs/media/crash-orbit/crash-orbit-etk-*.jpg` and `engine/docs/media/gen3-r3`, `gen3-r4`, `gen3-r5` (`*etk*`). No mod files are committed, but the renders show the mod's design. Keeping them or replacing them is the user's decision.

## Paused or abandoned

- **AVBD vehicles** (`feat/avbd-vehicles`): rejected. They look like jello at affordable settings and cost 4–9× at good ones.
- **Generated gen3 showcase car:** paused by the user (`vehicle-gen3.md`, `engine/tools/vehicle-gen`).
