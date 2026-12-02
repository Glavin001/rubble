# Open issues and to-dos: destruction demos

As of 2026-12-02, branch `claude/destruction-demo-scenarios-96f695` (PR #171). The demos
and takes are in [demo-scenarios.md](../demo-scenarios.md); the lab's models in
[`fracture/README.md`](../../crates/engine-webgpu/fracture/README.md). Each entry says how sure
we are:
- **Confirmed:** reproduced or measured.
- **Suspected:** a hypothesis with a reason.
- **Open:** a decision or a job not done yet.

Shared setup for the repro steps:
- **Native traces** run from `engine/stress-oracle`. On this Mac's GPU, use
  `cargo test --release -p stress-rubble --features gpu --test <file> <test> -- --ignored --nocapture`.
  On Modal (CUDA box, Vulkan through wgpu), run from `engine/`:
  `RUBBLE_BUILD=modal tools/modal/gpu_run.sh --allow-cold-compile --timeout 1200 --variant default:VAR=value,... -- --manifest-path stress-oracle/Cargo.toml -p stress-rubble --features gpu --test <file> -- <test> --ignored --nocapture`.
  Add `--asset <path>` for an LFS file the test reads (the veneer house GLB).
- **In the browser:** the fracture lab at `fracture/`, served (never `file://`), either
  locally (`fracture/README.md`, "Run") or on the PR's Vercel preview. Every option is also
  a panel control; the URL only preselects it.

## Physics: the threshold model's strikes and contacts

### D1. One strike per struck body a frame: a second contact on the same structure gets none (Confirmed)
- **What:** a structure struck by several parts of one impactor breaks only where the
  first part strikes. The airliner's nose takes the apartment block's strike every frame
  from 0.6 s on. When the engines and wing roots reach the facade at 0.9 s, they get no
  strike, so nothing breaks in front of them before the step.
- **Where:**
  - Strike prediction: `fr_strike_find` (`stress-gpu/shaders/fracture.slang`). One thread
    per body records the first shot, in order, whose sphere reaches the body's bounds, then
    returns.
  - In-step contact fracture: `fr_cs_contacts`. It keeps one strike per struck structure a
    step, the one with the largest `m_eff · v`.
  - The block's intact part is one anchored body with bounds over the whole block, so the
    nose's sphere, inside it, wins every frame.
- **Reproduce:**
  - Natively: `TRACE_LOADS=0.58,1.0 TRACE_FRAMES=61 cargo test ... --test vehicles airliner_apartment_trace`
    (Modal: `--variant default:TRACE_LOADS=0.58,1.0,TRACE_FRAMES=61`). Each frame prints:
    - each jet part's largest contact force against its weakest intact bond;
    - each part's leading edge past the facade;
    - the block's chunks over 1 MN.
  - Browser: `fracture/?scene=ft_airliner_apartment&bonds=stress-threshold`, then
    **Launch vehicles** (take `ft_apartment_airliner`).
- **Findings (60 Hz, threshold, Modal, 2026-12-02):**
  - The fuselage spends 60 % of the jet's energy in the first 12 m (72 to 30 m/s).
  - The engines and wing roots reach the facade at 0.88-0.90 s, at 30 m/s.
  - The outer wings' leading edges end 0.5-2.8 m short of the facade and never touch.
  - The wing roots end 0.3 m past it at 0.62 MN, against 1.35 MN of capacity.
- **Fix (not built):**
  - A strike for every contact that closes on a structure faster than `strike_speed`, in
    both paths.
  - Each bond sums its Hertz shares, `F min(1, A / (2 pi d^2))`, over all strikes: linear
    superposition of point loads.
  - Steps:
    1. A per-(body, shot) strike list in place of the per-body slot (`strike_at(b)`, `a_cs(b)`).
    2. `fr_strike_entry`, `fr_strike_nearest` and `fr_strike_force` iterate over the list.
    3. `fr_strike_breaks` sums the shares per bond.
    4. The same in `fr_cs_*`.
  - Behind a default-off option until the stress-rubble suite, the takes' `--check
    --repeat` and the CUDA scenario matrix pass; then on.
  - Guard: the airliner trace's engines break the lintels before the step, and the jet
    keeps the momentum the freed pieces do not take.

### D2. After-step contact loads: an intact anchored structure stops the impactor, then breaks (Confirmed)
- **What:** the after-step rule (`fr_loads`, `chunk_engine_load` in `impact.slang`) loads
  every chunk in contact, but only after the step has solved that contact.
  - While it is intact, the anchored structure has infinite mass in that step. The
    impactor loses all its closing momentum to the ground.
  - Only after that do the overloaded bonds break.
- **Findings (same trace):**
  - At 0.90 s the engines read 41 and 23 MN and break off.
  - The lintels and beam in front of them read 26, 21 and 15 MN and break.
  - The jet still stops from 30 m/s in two frames (momentum 1,070 to 380 kN s).
  - A facade that breaks can only push back with about its strength for that time. Here it
    acts as a rigid wall for a step, then breaks anyway.
- **Fix:** D1, so that every contact's breaks are decided before or within the step
  (forward only; no re-simulation, AGENTS.md). Then add a momentum ledger to the crash
  tests: what the impactor loses, against what the freed pieces gain and what the anchors
  take.

### D3. The airliner's strike spheres are hand-placed; the outer wings have none (Confirmed)
- **Where:** `stress-ref/src/vehicles.rs`, the airliner's `v.strikes`. Five spheres: the
  nose (r 1.6 m), the wing roots at ±3 m (r 1.4) and the engines (r 1.0). The outer wings
  at ±9-11 m, the pylons and the tail have no sphere, so only the after-step rule (D2)
  can break anything in front of them. The cars and bus have one sphere each.
- **Fix:**
  - Take strikes from the contacts themselves: continuous detection already finds every
    pair that will touch within a step.
  - The in-step contact fracture does this, but keeps one strike per structure (D1).
  - With D1 fixed, the spheres can go, or be generated from each part's leading faces.

### D4. The threshold rule depends on the step size (Confirmed)
- **What:** a rigid contact's force is read as its impulse over the step, so a smaller step
  reads a larger force from the same closing.
- **Findings:** the airliner breaks about 1,095 bonds at 60 Hz, about 1,130 at 120 Hz and
  1,700-2,060 at 240 Hz, where the whole jet ends inside. It does not converge.
- **Reproduce:**
  - Natively: `TRACE_HZ=120` or `240` on `airliner_apartment_trace`.
  - Browser: the **Physics** control (`&hz=240`). The two staged takes depend on 240 Hz.
- **Fix (open):**
  - A step-independent rule, for example the contact's impulse against a capacity in
    impulse, or a Hertz pulse whose duration comes from the materials, not the step.
  - Proposed as its own session (card `task_4f2d8dfa`).
  - Measure before choosing.

### D5. TOI CCD catches the cuboid house's intact brick wall a step late (Confirmed, cause unknown)
- **What:** a 500 kg ball at 72 m/s gets its centre 0.2 m past the wall's chunk centres at
  full speed, then the next step stops it and it backs out at 1 m/s. Against the veneer
  house's wall the same pass catches it in the step it arrives.
- **Reproduce:** `BALL_SCENE=cuboid BALL_TOI=1 cargo test ... --test strike_through house_ball_trace`.
  Switches: `BALL_CONTACT`, `BALL_STRIKE`, `BALL_MASS_X`, `BALL_SPEED_X`, `BALL_Z`,
  `BALL_HZ`. Guard: `threshold_fast_ball_does_not_cross_the_wall_with_toi_ccd`, which
  checks only that the ball does not get through.
- **Suspected:** the engine's TOI pass, not the fracture: a broadphase or sweep bound on
  the brick wall's chunk sizes.
- **Next:** proposed as its own session (card `task_b4f961f4`).

### D6. Crushing "with presets" stops the airliner at the facade (Confirmed, unexplained)
- **What:** with crush mode 2 (every material's cited preset) the jet stops at the facade
  and 480 bonds break, against 898 in the same trace with crushing off.
- **Reproduce:**
  - Natively: `TRACE_CRUSH=2 ... airliner_apartment_trace`.
  - Browser: `&crush=2`.
- **Next:** trace which chunks are crushed and when. Check whether crushed chunks' mass
  or contacts stay behind as a wall.

### D7. Limits already listed in demo-scenarios.md
These are in [demo-scenarios.md](../demo-scenarios.md), "Known engine limits the demos hit":
- blast_parity strikes load the whole anchored structure;
- static friction at 4 rigid iterations;
- no stress solve in threshold (nothing fails across a cut).

## Demos: to-dos

### T1. Record the two staged airliner takes (Done 2026-12-02)
- Recorded at `65cca1efb`, `--check --repeat`, both passing; videos in
  `~/Development/rubble-artifacts/destruction-takes/2026-12-02-65cca1efb/`.
- The block comes down after the hit in both: 2,880 and 2,889 of 2,920 bonds by 7.1 s.
  The native traces stop at 2.5 s, before that (2,060 and 2,449). The captions now say so.
- The collapse leans on D4: the same throw breaks about 1,100 bonds at 60 Hz. When D1, D2
  or D4 change, record them again and rewrite the captions to what happens.
- To record: after the web build, from `engine/crates/engine-webgpu`, run
  `node --experimental-websocket record-takes.mjs ft_apartment_airliner_stuck ft_apartment_airliner_through --page lab --check --repeat --out DIR`
  (about 15 s each on this Mac; close the browser pane first).

### T2. Record `lab_house_threshold` again (Done 2026-12-02)
With CCD balls the wall stops the 2.3 t ball and it rebounds; the front wall falls out in
large pieces and the roof holds (649 bonds). The captions were changed to match.

### T3. Run `fracture/asset.test.mjs` after the web build (Done 2026-12-02)
`node --test engine/crates/engine-webgpu/fracture/asset.test.mjs`: 6 of 6 pass, after
rebuilding the stress and world parts (`RUBBLE_WEB_PARTS="stress world" bash engine/scripts/build-web.sh`).

### T4. Whether the cuboid houses seat their roofs by default (Open, owner's decision)
- `CuboidOptions::seated_roof` (the lab's **Seat the roof**, `seatedRoof=1`) starts the
  roof timbers on their supports.
- Off, the separate engine's threshold breaks the ridge's two bonds before any shot.
- It changes the lab's house, so it stays off until decided.
- Details: [known-bugs.md](known-bugs.md), "Cuboid house: the loose roof's landing".

### T6. Launches ran only on the separate engine; World's bond modes hid **Launch vehicles** (Done 2026-12-02)
- **Was:** a scene with launched vehicles (the airliners, the car and bus, the barrier
  crashes) showed **Launch vehicles** only under the two separate-engine Bonds entries;
  under World's (simple threshold, load path, local impact, blast_gpu, Rubble full) the
  vehicle sat still.
- **Now:**
  - World's lab reads the pack's `defaults.launches` (`LabPlan`).
  - `LabAction::Launch(name)` arms them; `{launch: name}` from the page.
  - `World::destructible_launch_island` sets each island's bodies moving and adds its strike
    spheres to strike prediction (`IslandStrike`).
  - The page shows the button for every stress entry (`lab-sim.mjs` `launchNames`,
    `launchVehicles`).
- **Guard:** `lab_api` `the_airliner_launches_under_world_stress_models`. The airliner flies
  at 70.0 m/s under the threshold model and blast_gpu, and breaks 997 and 2,822 of the
  block's 2,920 bonds in 2.85 s at 60 Hz.
- **Chrome check:** `fracture/?scene=ft_airliner_apartment_bay&bonds=blast&hz=240`, then
  **Launch vehicles**. 556 steps on: 2,686 bonds broken, 1,166 bodies.
- **Drawn frozen until 2026-12-02 (fixed):** the page drew World's stress modes at their
  start poses. `lab-world.mjs` turned pose readback off for every lab run (main's
  `2ae857748`, opt-in pose readbacks), but the stress models draw from `labPoses`, the
  host's poses: the jet, the balls and every broken piece moved on the GPU and stood still on
  screen (the bonds still broke, so a count of broken bonds missed it). Readback is now on
  when the lab draws from poses (`lab.drawsPoses`) and still off for the bond models. In
  Chrome, 240 Hz, the drawn tail covers 35 m in the first 0.5 s (70 m/s), enters the block
  at about 0.63 s and the block is down to rubble by 2.3 s under blast_gpu.
- **Still the separate engine's:** charges (**Detonate**) and the recorded takes.
- **D1-D3 apply here too:** one strike per struck body, contact loads after the step, and
  the hand-placed spheres.

### T7. **Crush: with presets** fails on the Rust-built packs under World (Confirmed error, cause suspected)
- **What:** `DestructibleDef::crush: no chunk can crush`. The packs' materials carry a
  per-chunk mass suffix (`concrete#mass1000`, `brick#mass133`, `aluminium#mass1355`).
- **Suspected cause:** `crush_for` (`engine-world/src/lab.rs`) strips the suffix to find a
  preset (`name.split(['#', '@'])`), then registers the preset under the bare name. The
  error lists the suffixed names, so the destructible seems to match exact names, and no
  chunk's material is the bare name.
- **Reproduce:** `fracture/?scene=ft_airliner_apartment_bay&bonds=blast&crush=2`. Seen in
  Chrome's console, 2026-12-02.
- **Next:** register each preset under every material name that has its base, or match
  chunks by base name. Check against the separate engine's crush mode 2, which loads the
  same packs (D6).

### T5. Demo gaps carried in demo-scenarios.md (Open)
Each take's row lists its gaps. The biggest:
- no stress solve in threshold for the glass tower's upper block;
- the topple tower lands as one piece;
- the apartment block's brick infill stops the car and bus;
- the destruction page has no shadows or dust;
- `lab_cuboid_grid_ball` is retired until the takes' director drives main's three.js lab.
