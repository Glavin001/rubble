# FE import: the rulebook for the converter

2026-11-28. The rules an automatic converter follows to turn a finite-element (FE) car model
(an LS-DYNA deck, [fe-import.md](fe-import.md)) into a node-beam car for Rubble's explicit
2 kHz solver. Every rule has a number or a testable condition, its source, its level and how
the converter meets it from the model's data. Nothing here is new research: it collects what
the repo's documents and code already say.

**Levels.** **H** hard: the conversion fails. **B** band: scored, printed beside its band.
"No number in the sources" marks a rule the sources state without a number.

**What the FE model gives** (`fe-import-spike.md` §3–4, `fe-import.md`): parts with shell
thickness and material (yield σ_y and the stress–strain curve, so the flow stress σ₀ as the
curve's mean over plastic strain 0–0.2), the shell mid-surface mesh, solids (engine,
transmission), joins (spot welds, nodal rigid bodies for bolts and clinches, revolute and
other joints, discrete springs and dampers), and masses (element mass, added part masses,
point masses, fuel). Units are tonne, mm, s, N.

**Source keys.** *Study* = `beamng-structure-study.md`. *Lessons* = `generated-vehicles-lessons.md`.
*GenV* = `generated-vehicles.md`. *Census* = `beamng-authoring-census.md`. *SecM* =
`section-matching.md`. *Yield* = `beam-yield-law.md`. *Spike* = `fe-import-spike.md`. Code
paths are under `engine/crates/engine-softbody-authoring/src/authoring/` unless they start
with a crate name: `lint.rs`, `lint_skin.rs`, `gen2/shell.rs`, `gen2/build.rs`,
`gen2/body2.rs`, `gen2/rig/zones.rs`, `gen2/parts_rig.rs`, `gen2/gen3.rs`;
`engine-softbody-authoring/src/flexskin.rs`; `engine-softbody/src/explicit_beams.rs`;
`engine-vehiclegen/src/mechanical.rs`. "Study rule n" is the study's §10.7 list.

**Rules of method that bind every section** (AGENTS.md, `deciding-tradeoffs`,
`physics-evidence-first`): explicit 2 kHz only; no lossy change on the converter's own
initiative; no energy created; momentum conserved; collision meshes never cross; strength
calibrated to the real car (Lessons §29). A limit is an explicit setting that fails with a
clear error, never a silent cut. Neither a model nor a car converted from one is committed.

## 1. Node budget and placement

| id | rule | level | source | from the FE model |
|---|---|---|---|---|
| N1 | Whole car (tyres excluded) 460–680 nodes; target about 550 | B | Study §2.1 (five cars); fe-import.md; the generated sedan 548 (Lessons §18) | count after reduction |
| N2 | Body shell 110–140 nodes (BeamNG 118–138) | B (see §11) | Study rule 1, §3.1; `Report::failures` (shell.rs:862) makes it hard | the spot-welded body-in-white is the shell; nodes from §1 placement |
| N3 | Closures, node counts: door 13–17, hood 21–30, boot lid 12–17, fender 10–13, bumper cover 19–28, bumper beam 10 | B | Study §10.6; lint bands differ (§11) | each FE closure part (and its inner panel) is one physics part |
| N4 | Mechanical lumps: engine 8 block corners + 2 at 18–22 kg; transmission 2 nodes (45 kg); differential 3 at 14 kg; front subframe 7 (46.5 kg), rear 6 at 7 kg; hub 4; wheel 2 axle + 3 frame; exhaust 12–15 at 1.4 kg; fuel tank 8 at 4.5–5.5 kg; radiator 4 at 1.4 kg; seat 6–8 at 2.5–3 kg; rack 2 at 5 kg | B | Study §10.5, §4.2; `mechanical.rs` | the FE solid's or part group's bounding box corners; masses from §9 |
| N5 | Node mass p50 by part (kg): body 2.4–4.0 (shell 3.0–4.0), door 1.2–1.9, hood 0.55–1.5, boot 0.6–1.6, fender 0.4–0.8, bumper 0.3–0.9 | B | `lint.rs:142-147`; Study §10.6 | follows from N2–N3 and the part's real mass |
| N6 | Shell nodes on their member's surface: ≥ 80 % within 2 cm, none over 5 cm unless a declared rigidifier; a skinned closure's (door, hood, lid, tailgate) nodes on the part's OUTER surface, its hinge, latch and bolt nodes at their FE joins | H | Study rule 2, §3.1; Census §5 (bonnet nodes 1.7-2.3 cm off the visible mesh, doors 2.7-4.4, boot 1.0-3.1, bumpers 0.8-3.7: on the face, 1-4 cm from its creases and edges) | distance to the FE part's mid-surface; the FE mesh is the member; for a closure the outer panel's (§1 "A skinned panel"; reported per part, `report::panel_face_rules`; not yet by construction: §12.u) |
| N7 | Panel nodes on creases, panel edges and shut lines (within 4 cm) and on the surface (within 4 cm) | B | Census "Authoring rules", §5 (a crease: faces over 30° apart) | creases from the FE surface's dihedral angles; edges from part boundaries |
| N8 | A boxed member's nodes on opposite faces (rail lower and upper, sill bottom and top), so the box has depth; floor four across plus the tunnel top | B | Study §10.3, §3.2 | section cuts through the FE rail and sill (Spike §4 method) give the box's faces |
| N9 | Spacing along members 0.25–0.50 m; nearest-neighbour p50 0.16–0.22 m | B | Study §10.3, §3.1 | station spacing chosen along each member's axis |
| N10 | Mount nodes (subframe, strut, engine, transmission mounts land on them) ≥ 1.3 × the shell median mass | H | Study rule 11, §3.3 | the FE nodal rigid bodies and joints at mounts mark those nodes |
| N11 | Shut-line edge nodes on both sides of every shut line, every 0.22 m; an edge node only where its ties span three directions (spread ≥ 0.05) | H (spread) / B | `zones.rs:58` `EDGE_SPACING`, `zones.rs:577` `EDGE_SPREAD`; Lessons §15 | shut lines = boundaries between FE parts not joined by spot welds |
| N12 | Hinge and latch nodes: hardware within 0.15 m of its marker; a hinge's body nodes within 0.6 m and spanning three directions | H | `lint.rs:53` `HARDWARE_REACH` (rule `hardware`); `zones.rs:254` `HINGE_REACH`, `spread_pick` | revolute joints give hinge axes; the converter must emit `hinge_*`, `latch_*`, `bolt_*`, `wheel_center_*` markers (`Expect::markers`) |
| N13 | Symmetry: a mount's beams chosen by a rule the same on every corner (never "nearest n" with ties); mirrored beams get the lower of their two springs; centre-plane nodes exactly on the plane | H | Lessons §15 (hub caps), §23 (`parts_rig::mirror_springs`, `signum(0.0)`) | the FE model is near but not exactly symmetric (Spike: CG y −1.6 mm); see §11 |
| N14 | No light contact-only lane nodes (0.15 kg nodes as triangle corners injected 3.7e29 J) | H | Lessons §4 (known-bugs S1) | do not add lanes; use surface contact |
| N15 | Paint binding: each vertex has ≥ 5 nodes in reach; the nodes span ≥ 0.04 m RMS in their thinnest direction; a sheet fit ignores spreads under 0.05 m | H | `flexskin.rs:45` `MIN_NODES`, `body2.rs:80` `THICK`, `flexskin.rs:54` `SHEET_SPREAD` | follows from N3 and N7 |
| N16 | Nodes per m² of panel 4.5–11; vertex-to-node reach p50 0.08–0.20 m; node to skin p50 0.01–0.04 m | B | `lint.rs:168-170` (`nodes_per_m2`, `vertex_reach_p50`, `node_to_skin_p50`) | FE panel area from the mesh |

**Placement, as built (`fe_import::members`, 2026-11-29; the default for the body and the
frame).** In priority order, each taking from the part's count (`budget.rs`) until it is spent:
(1) the hardware and suspension sites (the FE joins); (2) **members**: every closed cell of the
part's own welded steel of 30 kN or more (rails, sills, rockers, pillars, towers, cross members,
roof rails, a tunnel), found by cuts every 5 cm normal to each axis and chained cut to cut, gets
n = max(1, round(L/s), ⌈L/0.9⌉) bays of s = clamp(2 m_lo / λ, 0.25, 0.90) m (λ = 2(b+h)·t·ρ,
the member's steel per metre; m_lo N5's node-mass floor, body 2.4 kg: a light member gets fewer,
heavier nodes), as a Warren truss: lower nodes at the stations on the cell's low corner, upper
nodes at each bay's middle on the highest steel of the part above the cell within 0.5 m (an
upper rail, an apron, a tower, the tunnel's top) or else the member's own top wall, each on the
wall nearer the outer surface; strongest member first, inner stations of every member before
(3) the **members' ends** (both extremes); at most 0.6 of the count (an off-centre node and its
image count two); then (4) the **surface**: the weighted farthest-point sample (crease, junction,
steel, outer surface 2 ×) fills the count, the skin's share last (what it still needs, at most 0.2: §12.v, §12.af). A chord then
runs along each member between its stations (`connect`; `chord_members` adds any missing), and
the bays' diagonals give it the depth of its own section or of the steel above it. N9's spacing
yields on a light member (its bays are up to 0.9 m) and the count band yields as in §12: N5 holds.

**The side frame (`members::side_frame`, `connect::side_frame`, 2026-11-30, `fe/sideframe`;
built, OFF by default (`FE_SIDE_FRAME=1`); evidence and what it does not yet do in §12.ac and
§12.ad).** The cabin's side is a frame of
closed cells: the sill, the A-, B- and C-pillars and the roof rail. Each is found by rule from
the body's own steel: cuts every 5 cm between the firewall and the rear bound
(`strength_cabin::cabin_bounds`); along the car the outermost low closed cell (centre below 0.4
of the body's height, within 0.25 m of the median widest such cell) is the sill and the
outermost high one (above 0.7) the roof rail; upright, between the sill's top and the rail's
bottom, the outermost cells are the pillars, named by where they stand along the cabin (A in its
front 0.3, B to 0.65, C behind). A cut's cells within 4 cm of each other are one member's
chambers (a sill's inner and outer halves): the member's section is their box. A member whose
section is at least 8 cm deep across (`SIDE_DEEP`: the five models' sills are 14-16 x 16-35 cm,
their pillars 8-23 cm; the generated sedan's sill box 0.12 m) gets two node rows on its own
section, on the walls at both ends of its greatest depth, on the wall nearer the outer surface
across it (the outboard one on a tie): a Warren truss with its own depth, lower row at the
stations (N9's bays, at most 0.50 m), upper row at the bays' middles and at both ends. Each
member's nodes are beamed to the next two along it (both rows' chords and the diagonals); at each
joint (a pillar's end within 0.25 m of a sill's or roof rail's section) the two nodes of each
member nearest it are braced to each other and to the first node along each member (the
gusset). Beams are structure beams; their yields come from the sections (a holding member's
cell at 2 M_p / h for chords a depth h apart, §12.ab). Priority: after the mounts and the other
members (no member node gives way; a member seed within 4 cm of a side-frame member's section,
`members::on_side_frame`, is the side frame's and is left to its rows), before the surface fill,
which gives way; within the side
frame the sill first, then the B-pillar, the A-pillar, the roof rail, the C-pillar, at most 0.42
of the body's count (`SIDE_SHARE`). `FE_SIDE_FRAME=0` turns it off for measuring.

**A skinned panel (`nodes::panel_fps`, 2026-11-29, `fe/panels`; built and tested, OFF by
default: it created energy in S11, §12.u; `FE_PANEL_FACE=closures` to measure).** A closure (door,
hood, boot lid, tailgate) puts its structure nodes on its visible face, in this order, each from
the part's count until it is spent: (1) its sites at their FE joins (hinges, latch: the hardware
holds the nodes nearest them, wherever the FE joins them); (2) the **outline** of its outer
surface (the part's own outer samples, glass left out, whose neighbours within 6 cm lean to one
side: both edges of each strip, the leading and trailing edges, the corners, a window's frame)
until every outline point is within the skin's gap of a node (0.2 m); (3) the **crests and the
fill** on the outer face (the candidates' crease weight). The inner panel, the intrusion beam and
the brackets give the depth through the rigidifiers behind (B15), not through the main nodes. The
reason is the census's: a BeamNG bonnet's nodes sit 1.7-2.3 cm off its visible mesh and 2.3-4.0
cm from its creases (5x nearer than a random point on it), a door's 2.7-4.4 cm off it (Census
§5): the nodes are the panel's own face, which the collision triangles then span. A bumper
cover keeps the weighted sample (its few nodes are mostly its bolts', §12.u) with its count
exact (by default); its face is its skin's (share 0.5).

Detail belongs in the skinned mesh, not in the node count: more, lighter nodes made a car
softer, not more detailed (Lessons §3). Spacing sets how a car deforms, never what it touches
(Lessons §4).

## 2. Beams

| id | rule | level | source | from the FE model |
|---|---|---|---|---|
| B1 | No free mechanism: every node held in three directions by bilateral beams (no direction under 1 Hz), the beam graph one piece | H | `lint.rs:51` `MECHANISM_HZ`, rule `free_mechanism` | — |
| B2 | Every shell node a corner of a non-flat tetrahedron (volume > 0.2 % of its longest edge cubed) | H | Study rule 3, §3.1; shell.rs:865 | brace the flattest nodes first (Lessons §12) |
| B3 | Beam-direction spread ≥ 0.02 at every shell node | H | Study rule 5; shell.rs:883 | — |
| B4 | Shell beams per node 5.0–5.8; neighbours p50 9–11, min 5 | H | Study rule 4; shell.rs:871-877 | — |
| B5 | Skip beams 12–28 % of shell beams; cross-car beams 8–10 % | B | Study rule 6, §3.5 | skips along rails, sills, roof rails; cross beams at FE cross members |
| B6 | At most 6 braces over 0.9 m through the cabin (lengths scale with a cabin taller than 1.07 m) | H | Study rule 7; shell.rs:889; Lessons §18 | no formula for the scaling in the sources |
| B7 | No beam across an opening (door apertures, cabin, engine bay, boot) | H | GenV "What the rigger builds"; Study §1.2 [W-construct] | openings are holes in the FE surface between parts |
| B8 | No SUPPORT inside the shell; damping-only beams ≤ 1 % of the car | H | Study rule 8, §3.1, §8 | — |
| B9 | 10–20 four-node torsion bars along the floor rows (5–8e5 N·m/rad, deform 7,000–8,000 N) | B | Study §10.4, §3.5 | floor rows from the FE floor pan |
| B10 | Rest length ≥ 0.1 m on every JBeam beam (`MIN_REST`); hardware and mount beams ≥ 0.12 m; a crush chord ≥ 0.37 m to reach 73 % stroke, or the shortfall stated | H / H / B | `explicit_beams.rs:43`; `zones.rs:259`, `parts_rig.rs:50`; SecM §3–4 | stations chosen so chords meet it |
| B11 | Beams shorter than 0.4 m take the spring of a 0.4 m beam | — (builder rule) | `build.rs:38` `SPRING_LENGTH` | — |
| B12 | Kinds: NORMAL for structure (83–92 % of beams); SUPPORT 6–15 % (all between parts, 36–46 % precompressed at 0.5–0.95); BOUNDED 1.7–2.4 % for rubber mounts and dampers | B | Study §3.6, §11; lint `support_share` 10–17 % (§11) | SUPPORT at every shut line and engine stop (§5) |
| B13 | A stop is SUPPORT with rest length = the length it engages at; never a spring-less BOUNDED beam | H | Lessons §14; lint `bound_wall`, `tether` | — |
| B14 | A part's mount holds it in all three directions (not only in a plane) | H (via B1) | Lessons §23 | brackets fore and aft between stations |
| B15 | Each closure and fender has 1–3 rigidifier nodes 0.2–0.4 m behind its skin (the builder uses 0.22 m), non-colliding (in a design with a `Breakaway` they meet walls and other cars: 0.41 m into a wall at 200 km/h before), beamed to ≥ half its nodes with beams yielding below the surface beams | H | Study rule 20, §5.1; `zones.rs:278` | the inner panel's FE nodes or the door's intrusion beam give the depth |
| B16 | No body is held together by links that can neither yield nor break: engine, tank, wheels and loose parts give at what their own section holds | H | a slow press: `tests/kit_press.rs` | `kit_car::loose::gives`; judged for a design with a `Breakaway`, as every shipped one has |
| B17 | Every yielding link in sheet, bar and moulding tears at its own steel's elongation at fracture, scaled to its length (Barba); castings, solids and wheels are left out and counted | H | a low bar: `tests/kit_low_bar.rs` | `kit_car::tear`; judged for every shipped design |

## 3. Stiffness and damping at 2 kHz

The law (Lessons §2): at h = 0.5 ms an explicit step is stable only while ω·h ≲ 2, so a
member needs L ≥ c·h; real steel would need 2.5 m beams. Per node k ≲ m(2/h)²/n. Heavier
nodes allow stiffer beams; k·L ∝ m·L/n. Stiffness is bought with node mass and nothing else
(Study §7.1).

| id | rule | level | source | from the FE model |
|---|---|---|---|---|
| S1 | Σk/m ≤ 8.5e6 s⁻² at every structural node (all beams at the node, any part); p50 ≥ 6.5e6 | H / B | Study rule 9; `shell.rs:31`, `build.rs:268` `NODE_BUDGET`; shell.rs:895 | springs set from node masses, never from E·A |
| S2 | Whole-car ω·h by power iteration ≤ 1.85 at build; lint pass ≤ 1.92, fail > 2.0; under 1.5 is stiffness left unused | H | `build.rs:262`, `body2.rs:83`; `lint.rs:47-48` (`stability`); Study rule 10, §10.6 | power iteration on k + 2c/h |
| S3 | Per-beam spring ≤ 7e6 N/m in the shell | H (builder) | `shell.rs:653` `K_MAX` | — |
| S4 | k·L p50 by part (N): body 0.8–1.1e6, door 0.4–1.0e6, hood 2.2–4.7e5, boot 2.2–5.0e5, fender 1.5–4.3e5, bumper 0.4–1.3e5 | B | `lint.rs:148-153`; Census | follows from S1 and N5 |
| S5 | Damping ratio ζ = 0.04 per spring beam (census 0.03–0.05); bumper covers 0.16 (0.07–0.33); a defined damping is a floor, raised to ζ on the final spring | H (builder) / B | `build.rs:243` `ZETA`, `build.rs:252` `defined_damping`; `zones.rs:64`; `lint.rs:159-160` | — |
| S6 | Row cap: Σ(h²k + 2hc)(1/m + 1/√(m·m′)) ≤ `GEN2_ROW` (default 3.0) × 4.8 | H (builder) | `build.rs:29` `ROW_BOUND`, `build.rs:1188`; Lessons §12 | — |
| S7 | A latch is as stiff as its nodes are heavy (coupler k = 0.16·μ/h²): latch 2.5 kg (door), 1.0 (hood), 1.5 (lid); striker 2.5 kg taken from the member's nodes | H (builder) | Lessons §15; `zones.rs:218-224` | FE latch parts' mass when present |
| S8 | A heavy parts-only vehicle may ask Σk/m 2.0e7 and let the ω·h bound take back the excess | — (setting) | `parts_rig.rs:48` `HEAVY_BUDGET`; Lessons §23 | for trucks (§11) |
| S9 | Panel first modes with neighbours held (Hz): door 16–35, hood 11–19, lid 23–40, fender 17–55, bumper cover 9–24 | B | Study §7.2, §10.6 | measured by `sedan_stiffness` |

**What cannot be carried from real steel** (GenV "Real steel to 2 kHz"; Lessons §29; Yield
§9): elastic stiffness E·A (the lattice is 24–76 × softer), wave speed, the first peak of a
member's crush curve, and strain at yield (the lattice yields at 1–3 %, steel at 0.1–0.3 %).
So a beam at yield stores ½F²/k, 2–3 orders of magnitude more than the steel; the sedan's
shell holds 58.9 kJ with every beam at yield. Record the softening as one factor per part
(Lessons §2). Mass, yield force and break force can stay real.

## 4. Strength

| id | rule | level | source | from the FE model |
|---|---|---|---|---|
| Y1 | A crush member's axial yield = its section's mean crush force P_m = 13.06 σ₀ t² (C/t)^(1/3), C = (b + h)/2, × the crash character's multiple (1 in `real_crash`, the default); a holding member (the cabin's, Y4) at its collapse force instead (§12.ab) | H | Spike §4 (Abramowicz–Jones); GenV "Real steel to 2 kHz" (`Member::crush_n`); Lessons §29 | section cuts through the FE member: box b × h, equivalent gauge t, σ₀ from the part's curve |
| Y2 | Crash rate: × the deck's own Cowper–Symonds factor at 15.6 m/s (Camry deck 1.51–1.54) only with rule 6 `crush_from_section`, off by default | B (stated) | Lessons §25.6, §25.8; Spike §4 | the deck's rate constants (C, p) per material |
| Y3 | Share a member's P_m among its parallel beams: the longitudinal beams of a boxed member share it; in a closed cell the face diagonals carry at most 1/4 (estimate), braces across the bay at most 0.10 of the bay (estimate), end-face ties yield at no less than the bay | H (sum) / B (shares) | shell.rs header; front-load-path.md §3.1 rules 2–5; SecM §4 rule 1 | — |
| Y4 | By where the member is (§12.ab): crush members (ahead of the firewall, behind the rear bulkhead) at P_m; holding members between them (sills, pillars, roof rails, cross members, tunnel, floor, toe pan) at their collapse force: σ_y Σ b ρ(b) t over a cell's flat walls in compression (Winter), and where the chords sharing a cell lie a truss depth h apart 2 σ_y Z / h for their couple, never above σ_y A | H (§12.ab) | SecM §2 option 3, §4 rule 4 | Z and A from the FE section cut |
| Y5 | The cabin holds what the front passes on: every cabin station's collapse capacity (doors through their hinges and latch) ≥ 1.25 × the front's peak crush force × the share of the mass behind the station (§12.ab; was: the cabin ≥ 2 × the front's peak) | H | Study rule 12, §3.4; shell.rs:907-920 | follows from Y1 on real sections |
| Y6 | Front load path by height (beams ahead of s 0.2, all parts): ≥ 55 % below 0.45 m, ≤ 6 % above 0.75 m | H | Study rule 13; shell.rs:922-931 | band edges are fixed heights (§11) |
| Y7 | Station targets for a 1,450 kg car: bumper and crash boxes 120–180 kN, rails 200–300 kN, towers to firewall 400–570 kN, cabin ≥ 1.2 MN, rear rails 250–400 kN | B | Study §10.4 | a sanity band only; the FE sections are the rule (§11) |
| Y8 | `deformLimitExpansion` 1.2 in front, rear and tail zones, 1.1 in cabin, primaries and pillars | B | `shell.rs:64-72` zone table | zone from the member type (`crash::member_zone`) |
| Y9 | A crush member's chords: `deformLimit` 0.73 and `deformLimitStress` = their yield (a flat plateau, no 1/L hardening) | B (switch `crash_box_stroke`, off) | SecM §4 rule 2; Lessons §25.3; Yield §3 | — |
| Y10 | Shell beams with finite strength ≤ 3 % (glass triggers excepted); the main shape does not break | H | Study rule 15, §3.1 | spot-welded joins become unbreakable shell beams |
| Y11 | Stops and supports in a crush zone yield no harder than the strongest panel beam at their weaker end | B (switch `yielding_stops`, off) | SecM §4 rule 3; Lessons §25.4 | — |
| Y12 | Panels' yield strain p50: body 1.0–1.3 %, door 1.3–1.6 %, hood 1.5–5.5 %, boot 2–5 %, bumper 3–21 % (builder: body 1.15 %, doors 1.45 %, hood, lid, fenders 3 %, bumpers 8 %) | B | `lint.rs:154-158`; `build.rs:228` `sheet_eps` | panel gauge and σ_y let the converter use the buckling force instead (Y13) |
| Y13 | A panel's largest cut carries no more than Σ σ_y·t·b_e over its strips (b_e Winter's effective width, ≈ 1.9 t √(E/σ_y)) | B (switch `hood_fold_row`, off) | Lessons §25.5 | FE panel gauge and σ_y |
| Y14 | Yield strain by zone: front 0.35–0.7 %, cabin 1–2.4 % | B (report) | Study rule 14 | conflicts with the real-section mapping (§11) |
| Y15 | Stiffness against strength: report each crush member's elastic rotation to its collapse moment M_c/(k·h²) and shortening to its peak P/k (steel rail 0.02 rad, 0.6 mm) | B (no pass number in the sources) | Lessons §28; Yield §9 | — |

**The rail-buckling finding, for a converter** (Yield §9, Lessons §28). With chords at the
node budget's spring (1.3 MN/m on the sedan's rail, 69 × below E·A/4/L), a lattice rail
buckles elastically as a whole (Euler load 23–58 kN) long before its cells reach their crush
force. No cell yielded in S11 or S12. No content change measured (Camry sections, chord share,
compression-strong diagonals, no first peak) folds a rail bay. So: (1) carry each member's
mean crush force and absorbed energy, not its first peak; (2) do not expect section-matched
cells to fold axially; the front's crush comes from elastic buckling and the parts around it;
(3) judge the car on whole-car crash numbers against the model's own tests (crush, time of
maximum crush, restitution), not on member folding; (4) folding needs a solver or cost
decision (implicit cell modes, sub-stepping, heavier or more stations), which is the owner's.

**Hardware strengths** (N per beam). The FE model gives no joint strengths the sources use,
so these come from the generator's definitions: door hinge 40 kN, door latch 50 kN, hood
hinge 40 kN, hood latch 30 kN, trunk hinge 25 kN, trunk latch 45 kN, fender bolt 25 kN,
fender row bolt 16 kN, bumper bolt 20 kN, bumper side bolt 15 kN (GenV "The PHYSICS block").
A hinge beam yields at 0.4 × its strength (`build.rs:210` `HINGE_YIELD_SHARE`): hardware that
should bend needs a finite deform below its strength (Lessons §16). Seats to FMVSS 207/210:
frame 15 kN a beam, feet 12 kN yield, 45 kN break (GenV "Crash character"). Bumper beam to
crash box: three M10 10.9 bolts' proof load, 144 kN (estimate; front-load-path.md §3.1 rule 6).

## 5. Parts, slots, hardware

| id | rule | level | source | from the FE model |
|---|---|---|---|---|
| P1 | Separate parts, each with its own nodes, mesh and named break groups: each door, hood, boot lid, each fender, bumper covers and bumper beams, lamps, engine, transmission, front and rear subframes, hubs, wheels, exhaust, fuel tank, radiator, seats, instrument panel | H | Study §1.5 [D-split], §2.3; `mechanical.rs` | FE parts grouped by name and position (Spike §3 method); parts not joined by spot welds to the body-in-white |
| P2 | Every part that owns nodes (the shell excepted) has a mount with finite strength in a named break group; no group over 16 beams except subframe mounts | H | Study rule 18, §5.2 | FE nodal rigid bodies (bolts) and joints locate mounts |
| P3 | Break groups small and per joint: fender 4 groups of 5–6 beams at 12 kN; bumper cover 3 to the body and 2 to the fenders at 6–12 kN; lamps 1 group of 12–16 at 15–26 kN | B | Study §10.5, §5.2 | — |
| P4 | Door hinges: ≥ 2 break groups (upper, lower) of 4–14 beams; 3 × 3 beams so the door cannot swing on its latch | B | `lint.rs:830` (`hinges`); Census §3; Lessons §3 | revolute joint axis gives the two hinge points |
| P5 | Door latch: one coupler at 35–85 kN; hood two couplers at 30 kN; boot one at 40–50 kN | B | `lint.rs:852` (`latch`); Census "Authoring rules" | — |
| P6 | Seals: 4–30 SUPPORT stops per door to its opening, preloaded (150 N, 2 per edge node, reach 0.30 m) | B | `lint.rs:865` (`seals_support`); `zones.rs:88-90` | — |
| P7 | Bolt rows built before seals, so a seal never takes a bolt's node pair | H (builder) | Lessons §15 | — |
| P8 | Engine: two mounts of 3 BOUNDED beams (32,000 N/m, 600 N·s/m, 20 kN deform, 90 kN break) on the front subframe; 40–50 SUPPORT stops (1–3e6 N/m, 20–50 kN, precompression 0.85–0.95; builder 5 per block corner at 1e6, 35 kN, 0.90); stops engage where the block meets what they bear on (gap 0.03 m, rest ≥ 0.12 m) | B (≥ 36 stops: rule 19) | Study §10.5, rule 19; `body2.rs:59-61`; front-load-path.md §3.1 rule 10 | free distances engine–firewall from the FE geometry |
| P9 | No energy bombs: `bound_wall` ΔF·h²/(m·z) ≤ 1 for every BOUNDED beam; no `tether` (a beam between parts that holds nothing at rest, can pull, never breaks) | H | `lint.rs:1070` `BOUND_WALL_MAX`, `energy_bombs`; GenV "The lint" | — |
| P10 | Tear-off and fling: every part that can leave, torn off, flung at 15 m/s and spun at 5 and 20 m/s: the energy ledger rises ≤ 2 % of the part's kinetic energy | H | GenV "The lint" (`tests/sedan_energy.rs`) | — |
| P11 | Failure ladder: toe link bends (85 kN) < arm bends (155) < wheel leaves (168) < strut breaks (180) < toe link breaks (250) < arm breaks (300) < subframe leaves (400 per beam) | H | Study rule 17, §10.5; `engine-vehiclegen/tests/mechanical.rs` | — |
| P12 | Subframe mounts on the rail stations above its own corners, not on the crash box, radiator support or apron | B (switch `subframe_mounts_off_crash_box`, off) | Lessons §25.1; front-load-path.md §3.1 rule 7 | FE subframe bolt locations |
| P13 | Passive members (`breakGroupType` 1) for rests and straps that go with a part: 3–10 % of grouped beams | B | Study §5.2 | — |
| P15 | A mount node's own beams hold its parked load: Σ yield × \|cos\| to the vertical ≥ 1.5 × the static load its links bring (hub: the wheel's static load; lump: its weight) | H | EN 1990 6.4.3.2 (dead-load factor); §12 "Mounts" (2026-11-29) | the FE joins locate the mounts |
| P16 | A lump hangs on its mounts alone (its stops gapped, P8): its parked sag by static solve at the fitted springs ≤ 2.5 mm (half of P14's 5 mm), every stop open at rest. By construction: a mount's bracket (the lump's nearest nodes to three spanning carrier nodes) and its centre node tied to the carrier node most above or below it; a lump on fewer than three mount points also hangs on the lump it is joined to that stands on its own (a cradle) | H | §12 "Lumps on their mounts" (2026-11-29) | the FE joins locate the mounts |
| P17 | A light lump rides as mass: a lump under 25 kg with its trim, out of the front's stack-up (ahead of the engine's front face, overlapping it across and in height) and fastened to the body or frame, has no node cluster and no mount; its mass on the carrier nodes nearest its FE joins and its centre, mass and centre of mass exact (one fastened only to a lump that stays one is that lump's trim) | B (built, OFF by default: §12.ad) | §12.ad; study §2.3 (no battery, alternator, compressor or heater part with nodes in the study's cars) | the FE lumps' masses and joins (`classify_parts::ride_light`, `mass::ride`) |
| P14 | Parked 3 s on raycast wheels: drift ≤ 5 mm of design, 0 broken, 0 bent, lowest point within 30 mm of the ground | H | Lessons §18 (`every_design`) | — |

## 6. Collision skin

| id | rule | level | source | from the FE model |
|---|---|---|---|---|
| C1 | Coverage: p99 of outer render vertices within 0.127 m of a collision triangle (warn past 0.05 m); every face checked, front and rear included | H | `lint.rs:43-44` (`skin_coverage`); Lessons §4 | — |
| C2 | Outer edges walked oppositely by their two triangles (winding) | H | `lint_skin.rs` `skin_winding` | — |
| C3 | Outer triangles face out | H | `lint_skin.rs` `skin_facing` | — |
| C4 | No skin edge through the skin at rest | H | `lint_skin.rs` `skin_self_crossing` | — |
| C5 | A car's own primitives sharing no node ≥ 2 mm apart at rest | H | `lint_skin.rs:15` `SKIN_CLEARANCE` | — |
| C6 | No hole (loop of open edges) under 2.5 m round | H | `lint_skin.rs:9` `SKIN_HOLE_MAX` | — |
| C7 | No contacter node inside another part's closed solid deeper than 5 mm at rest; report contacter–triangle pairs within 2 cm, which never collide | H / B | `lint.rs:1198-1200`, `rest_penetration`; GenV "Parts collide" | — |
| C8 | Slivers (height < 0.1 × longest edge) 0; no edge on three or more triangles | B | `lint_skin.rs:12`, `skin_manifold`; `lint.rs` `sliver_tris` | — |
| C9 | Collision triangles 519–611; edge p50 0.36–0.54 m; one per 2–3 of a panel's nodes, on the part's own nodes | B | `lint.rs:887`, `lint.rs:900`; Census §4 | hard cap: no number in the sources |
| C10 | Skin from surface nodes only (\|sdf\| < 3 cm); a triangle judged by its cells' area-weighted normal; both triangles per quad; seam bridges owned by the moving part; a cone per wheel | H (builder) | GenV "What the rigger builds"; Lessons §4 | the FE outer surface is the sdf's surface |
| C11 | Interior solids (seats, panel, engine, tank, radiator) get faces on their own nodes (hulls), inner faces with `dragCoef` 0; the hull of an engine, tank or differential is closed: `contact_skin/solid.rs` fits it between its neighbours, and an open one fails the Kit's lint; sills, floor, tunnel, firewall faces on the shell | B | GenV "Parts collide inside one car"; Lessons §15 | the solids: H (`contact_skin::solid::rule`) |
| C12 | Contacters 85–90 % of nodes, engine and suspension nodes included | B | Census "Authoring rules" | — |
| C13 | Self-collision: a pair inside 2 cm at spawn never collides; real shut lines are 4–6 mm, so neighbouring panels' edge nodes never collide with each other | Fact (solver) | GenV "Parts collide"; Lessons §15 | BeamNG's 3 cm (3.5 cm flexible) spawn clearance is [Doc], unmeasured (Study §1.7, §12) |
| C14 | Triangle aero only (no per-node drag): `dragCoef` sized so the skin drags ½ρ·C_d·A·v² head on | H (builder) | GenV "What the rigger builds"; Lessons §9 | frontal area rasterised from the FE outer surface; C_d from the source car |

## 7. Wheels and suspension

| id | rule | level | source | from the FE model |
|---|---|---|---|---|
| W1 | Raycast wheels on real hubs: per wheel a 4-node hub tetrahedron (front 17 kg, rear 24 kg; nodes 4–6 kg), held by exactly six named links | H | Study rule 16, §4.5, §10.5; GenV "Body structure" | FE knuckle and hub mass |
| W2 | Wheel part: 2 axle nodes on the spin axis, 0.25–0.27 m apart, 4.0 kg each, plus 3 frame nodes at 0.5 kg; 8 beams to the hub in one break group, 168 kN | H | Study §10.5; `body2.rs:54-56` | — |
| W3 | Brake and torque reaction nodes ≥ 2 kg | H | Study §1.5 [D-wheels] | — |
| W4 | Raycast wheel mass = the defined wheel less the wheel part's own nodes (`raycastWheelMass`; the loader's default 20 kg) | B | GenV "Crash character" (Mass) | FE tyre and rim mass |
| W5 | Suspension springs sized per axle for its own static load (`suspension_by_load`) when axle loads differ | B | Lessons §23 | the FE model's axle split |
| W6 | Suspension and subframes 17–19 % of kerb mass (100–215 kg per axle) | B | Study §10.1; Census §6 | FE wheel-and-suspension parts |
| W7 | The strut is a rigid link (the raycast wheel owns the travel) | — (study choice) | Study §10.5 | costs kerb ripple at the towers (GenV "Jello") |

From the model the converter must take: track (`half_track`), wheel centre height (`wheel_y`),
axle positions (`zf`, `zr`), tyre and rim diameter and width, the nose and tail faces
(`mechanical::Gear`, Lessons §18), unsprung mass (FE hubs, knuckles, brake rotors 7.4 kg each,
tyres, rims: Spike §3) and the axle split. Spring and damper rates from the FE discrete springs
and tyre air volumes: no rule in the sources.

## 8. Visual mesh and binding

| id | rule | level | source | from the FE model |
|---|---|---|---|---|
| V1 | One mesh per physics part, bound to its own part's nodes only (shared hardware nodes listed) | H | Study rule 23, §6.1; etkk-audit.md "Design goals" | FE part = render part |
| V2 | Body paint binds only to nodes on the outer collision skin; 0 vertices weighted off it; every vertex within 1 mm of the art at rest | H | Lessons §21; `tests/paint_binds_skin.rs` | — |
| V3 | Glass binds so a pane interpolates its frame: amplification Σ\|A\| ≤ 3.0 | H | `gen3.rs:32` `GLASS_AMP_MAX`; Lessons §20 | **Met (2026-11-29, `fe_import::glass`)**: each pane bound over its opening's ring nodes within the bound (the pool grown 10 cm a step where the ring is planar); one smooth closed pane per opening, every laminate layer in it, on the outer layer's FE surface (fe-import.md "Glass panes") |
| V4 | Rigid pieces (lamps, mirrors, seats, wheels, wheel-well liners) ride one frame | B | GenV "What the rigger builds" | — |
| V5 | Glass is a deform group, visual only: ≥ 12 trigger beams per pane at ratio 0.005–0.05 (builder: screens 0.02, 12 and 8 kg) | H | Study rule 24, §5.4; `body2.rs:71` `SCREENS` | FE laminated glass parts give pane mass. **Converter (2026-11-29)**: each pane's ring beams (its part's nodes within 8-30 cm of it) carry its group at 0.02, its row names it; the windscreen laminated (cracks), the rest tempered (shatter). Short rings are reported, not filled with nodes: small rear-door quarter lights get 9-10 beams on the Camry (fe-import.md "Binding the visual mesh") |
| V6 | Parts are closed solids (outer, edges, inner); a closed solid's back face is not drawn (`_SURFACE` tag) | H | Lessons §1, §6, §17 | FE shells are mid-surfaces: extrude by the part's thickness (inner face on the skin's topology, edge walls: Lessons §6 method). **Met by the visual mesh (2026-11-28)**: every mesh of the six models closed (0 open, non-manifold, misoriented edges, no inside-out solid), FE gauge at least 2 mm inward, the paint on the FE surface at 0.2-1.4 mm p99 (most parts 0.5-0.9); the closing spent by what is seen (borders buried or hidden pinched with no rim, coarse inner faces where the back is unseen, closed pieces kept as they are); inner and rim faces poking over 0.5 mm in front of their outer face drawn thinner there (2026-11-29); open: 0.2-0.7 % of exterior samples still in front, up to 2-3 mm on window frames and 9.3 mm on the Silverado frame trim (fe-import.md "The visual mesh") |
| V7 | Rest fidelity: within 1 mm and 1° of the art, at spawn and parked | H | Lessons §10; `gen3_rig` | — |
| V8 | Third-nearest node of a vertex's part: median ≤ 0.40 m, worst ≤ 0.60 m | B | Study rule 22, §6.2 | — |
| V9 | After a 56 km/h wall: stretch p99 ≤ 1.6, fold p99 ≤ 31°; at the pole dihedral change p99 ≤ 15°, 0 seams opened past 5 cm, flipped triangles in the hundreds | B | GenV "Results"; etkk-audit.md "Design goals" | — |
| V10 | Triangle budget: the art spec's 600k total (structure 40k, mechanical 60k); the sedan 466k in 103 parts; the ETK 75k | B | GenV "Body structure"; etkk-audit.md finding 9 | FE models have 0.18–2.7 M shells (fe-import.md): see §11 |

## 9. Mass

| id | rule | level | source | from the FE model |
|---|---|---|---|---|
| M1 | Node mass total within ± 10 % of the design (pass ± 3 %) | H | `lint.rs:466-496` (`mass`) | design mass = the FE model's mass in the stated trim (Spike §3: elements + added + point, no fuel, matches the published 1,462 kg within 1.8 %) |
| M2 | Body shell 23–38 % of the total | B | `lint.rs:799` (`body_mass_share`); Census §6 | — |
| M3 | Class shares: closures and panels 9–11 %, glass 2–3 %, interior 6–8 %, suspension 17–19 %, wheels 5 %, engine 10–13 %, driveline 4–5 %, exhaust, tank and radiator 5 % | B | Study §10.1 | FE part groups (Spike §3 sections) |
| M4 | Part masses real: every part's mass from its own definition, never fitted to the kerb and never scaled by a factor | H | Lessons §22 | FE element mass plus `*ELEMENT_MASS_PART` spread over the part |
| M5 | Within a part: members' kg/m × length (half to each end), sheet area a third to each corner, a floor of half the mean share; named masses on the nodes within their radius by 1/(d + 0.15) | H (builder) | `build.rs:958` `assign_masses` | the FE part's own element masses at its nodes |
| M6 | Body nodes with no defined mass (strikers, hinge leaves) 0.6 kg each, edge nodes 0.15 kg, both taken from the shell's total | H (builder) | `body2.rs:86` `BODY_HARDWARE_KG`, `build.rs:33` `EDGE_MASS`, `body2.rs:635` `masses` | — |
| M7 | An occupant's mass where the belt takes it (the cushion node), not the seat back | B | Lessons §13; GenV "Crash character" | FE dummies are excluded from the kerb |
| M8 | Mass a part by its geometry (a 136 mm centre cap is 0.12 kg, not a full cover's 0.6 kg) | B | Lessons §13 | FE part mass |

Centre of mass: the sources compare it (Spike §3: within 11 mm and 8 mm of published) but give
no tolerance. No number in the sources.

## 10. The checklist as scorecard rows

"New" = no existing function checks it.

| id | quantity | pass band | level | checked by |
|---|---|---|---|---|
| N1 | nodes, tyres excluded | 460–680 | B | new check |
| N2 | shell nodes | 110–140 | B (§11) | `gen2::shell::Report::failures` (rule 1) |
| N3 | nodes per closure | §1 N3 | B | `lint::lint` `nodes` (other bands, §11) |
| N4 | mechanical part nodes, masses | §1 N4 | B | `engine-vehiclegen/tests/mechanical.rs` `node_counts_and_masses_follow_the_study` (definitions only); new for a converted car |
| N5 | node mass p50 per part | `lint.rs:142-147` | B | `lint::lint` `node_kg` |
| N6 | shell nodes within 2 cm / over 5 cm of member surface | ≥ 80 % / 0 | H | new check (study rule 2 not built) |
| N7 | panel nodes within 4 cm of a crease or edge | no pass share in the sources | B | new check |
| N8 | boxed members with nodes on two faces | all | B | new check |
| N9 | spacing along members; NN p50 | 0.25–0.50 m; 0.16–0.22 m | B | new check |
| N9 | longest run of a member with no node on it (nodes a design adds for this, `local_points`, are counted apart in N1 and N2) | 0.50 m on a bumper bar, 0.70 m on any other | B | `fe_import::member_gaps`, along each part's own steel; other members are judged for a design with a `Breakaway`, as every shipped one has |
| N10 | mount node mass / shell median | ≥ 1.3 | H | new check (study rule 11 not built) |
| N11 | edge node tie spread | ≥ 0.05 | H | builder (`EDGE_SPREAD`); new check on output |
| N12 | hardware within reach of markers | 0.15 m | H | `lint::lint` `hardware` |
| N13 | mirrored beams' springs differ | 0 | H | `parts_rig::mirror_springs` (parts rig only); new check |
| N14 | contact-only lane nodes | 0 | H | new check |
| N15 | nodes in reach, thin-direction spread | ≥ 5; ≥ 0.04 m | H | `flexskin::bind` (fails to fit) |
| N16 | nodes per m²; vertex reach p50; node to skin p50 | 4.5–11; 0.08–0.20 m; 0.01–0.04 m | B | `lint::lint` `nodes_per_m2`, `vertex_reach_p50`, `node_to_skin_p50` |
| B1 | free nodes; pieces | 0; 1 | H | `lint::mechanisms` (`free_mechanism`) |
| B2 | shell nodes in no tetrahedron | 0 | H | `Report::failures` (rule 3) |
| B3 | least beam-direction spread | ≥ 0.02 | H | `Report::failures` (rule 5) |
| B4 | beams per node; neighbours min | 5.0–5.8; ≥ 5 | H | `Report::failures` (rule 4) |
| B5 | skip share; cross-car share | 12–28 %; 8–10 % | B | `shell::report` (`skip_share`, `cross_share`) |
| B6 | braces > 0.9 m in the cabin | ≤ 6 | H | `Report::failures` (rule 7) |
| B7 | beams across an opening | 0 | H | new check |
| B8 | SUPPORT inside the shell; damping-only share | 0; ≤ 1 % | H | new check (study rule 8 not built) |
| B9 | floor torsion bars | 10–20 | B | new check |
| B10 | beams under 0.1 m; hardware under 0.12 m | 0; 0 | H | new check (builder rules `HINGE_MIN_LEN`, `MOUNT_MIN_LEN`) |
| B12 | SUPPORT share; share precompressed | 7–11 % (§11); 36–46 % | B | `lint::lint` `support_share` (band 10–17 %) |
| B13 | spring-less BOUNDED stops | 0 | H | `lint::energy_bombs` (`bound_wall`, `tether`) |
| B16 | bodies held by links that never give | 0 | H | `kit_car::loose::gives::rule` |
| B16 | the most a body of its own holds, whichever way it is pressed | 1,868 kN, a press that cracks bare engines | H | `kit_car::loose::gives::strongest` |
| B17 | links in sheet that stretch for ever | 0 | H | `kit_car::tear::rules` |
| B17 | faces of sheet that would bridge a tear (fewer than two sides linked) | reported | B | `kit_car::tear::rules` |
| B15 | rigidifiers per closure and fender | 1–3 at 0.2–0.4 m | H | new check (builder places them) |
| S1 | Σk/m max; p50 | ≤ 8.5e6; ≥ 6.5e6 | H / B | `Report::failures` (rule 9, shell only); new check for the whole car |
| S2 | whole-car ω·h | ≤ 1.92 pass, > 2.0 fail; target 1.85 | H | `lint::omega_h` (`stability`) |
| S4 | k·L p50 per part | `lint.rs:148-153` | B | `lint::lint` `kL_p50` |
| S5 | ζ p50 per part | body 0.03–0.04; bumper 0.07–0.33 | B | `lint::lint` `zeta` |
| S7 | latch and striker node mass | 2.5 / 1.0 / 1.5; 2.5 kg | H | `rig::zones::hardware_mass` (builder); new check |
| S9 | panel first modes | §3 S9 | B | `sedan_stiffness` example (not a lint) |
| Y1 | crush member yield / section P_m | 1.0 × character multiple | H | `examples/strength_map` (prints); new check |
| Y5 | least cabin station's capacity / (1.25 × front's peak × mass share behind it) | ≥ 1 | H | `strength_cabin::y5` (§12.ab) |
| Y6 | low-band share; hood-band share | ≥ 55 %; ≤ 6 % | H | `Report::failures` (rule 13) |
| Y7 | station Σ yield | §4 Y7 | B | `shell::report` (`crush`) |
| Y10 | shell beams with finite strength | ≤ 3 % | H | new check (study rule 15 not built) |
| Y12 | yield strain p50 per part | `lint.rs:154-158` | B | `lint::lint` `eps` |
| Y14 | yield strain by zone | 0.35–0.7 %; 1–2.4 % | B | new check |
| Y15 | M_c/(k·h²); P/k per crush member | no band in the sources | B | `front_fold` example (prints); new check |
| P1 | separate parts present | §5 P1 list | H | new check |
| P2 | parts with a breakable named mount; groups over 16 beams | all; 0 (subframes excepted) | H | new check (study rule 18 not built) |
| P3 | bolt-on groups and strengths | §5 P3 | B | new check |
| P3 | what one fastening of a bumper cover holds in all | 12 kN, judged for designs that say how they come apart (every shipped one), reported for the rest | B | `kit_car/loose.rs` `clip_rule` |
| P4 | door hinge groups | ≥ 2 of 4–14 beams | B | `lint::lint` `hinges` |
| P5 | latch couplers | door 35–85 kN | B | `lint::lint` `latch` (doors only); new for hood and lid |
| P6 | door seals | 4–30 | B | `lint::lint` `seals_support` |
| P8 | engine stops | ≥ 36 | B | new check (study rule 19 not built) |
| P9 | bound walls; tethers | ≤ 1 zone a step; 0 | H | `lint::energy_bombs` |
| P10 | ledger rise in tear-off and fling | ≤ 2 % | H | `tests/sedan_energy.rs` (sedan only); new for a converted car |
| P11 | failure ladder ordered | ordered | H | `engine-vehiclegen/tests/mechanical.rs` `each_hub_is_held_by_six_members_and_the_ladder_is_ordered` (definitions); new on the rigged car |
| P11 | what one joint of a wheel's knuckle holds in all | 168 kN (the ladder's "wheel leaves"), judged for designs that say how they come apart, reported for the rest | H | `kit_car/loose.rs` `clip_rule` |
| P14 | parked drift; broken; bent; lowest point | ≤ 5 mm; 0; 0; ≤ 30 mm | H | `tests/every_design.rs` (registry designs); new for a converted car |
| C1 | coverage p99 | ≤ 0.127 m | H | `lint::lint` `skin_coverage` |
| C2–C6 | winding, facing, crossing, clearance, holes | 0 each | H | `lint::collision_skin` (`skin_winding`, `skin_facing`, `skin_self_crossing`, `skin_clearance`, `skin_holes`) |
| C7 | rest penetration | 0 past 5 mm | H | `lint::rest_penetration` |
| C8 | slivers; non-manifold edges | 0; 0 | B | `lint::lint` `sliver_tris`; `skin_slivers`, `skin_manifold` |
| C9 | collision triangles; edge p50 | 519–611; 0.36–0.54 m | B | `lint::lint` `collision_tris`, `tri_edge_p50` |
| C12 | contacter share | 85–90 % | B | new check |
| C14 | triangle aero, no node drag | `dragCoef` from C_d·A | H | `lint::lint` `tri_aero` (reports only) |
| W1 | hub nodes; links | 4; 6 | H | `tests/mechanical.rs` (definitions); new on the rigged car |
| W2 | wheel group | 1 group of 8 at 168 kN | H | new check |
| W3 | brake and torque node mass | ≥ 2 kg | H | new check |
| W6 | suspension share | 17–19 % | B | new check |
| V1 | meshes bound off their part | 0 | H | new check (study rule 23) |
| V2 | paint vertices off the outer skin; rest error | 0; ≤ 1 mm | H | `tests/paint_binds_skin.rs` `every_body_paint_vertex_binds_to_the_collision_skin` |
| V3 | glass amplification | ≤ 3.0 | H | `flexskin::amplification`; `tests/every_design.rs` |
| V5 | pane trigger beams; ratio | ≥ 12; 0.005–0.05 | H | new check (study rule 24) |
| V6 | parts closed | all | H | `engine-vehiclegen/tests/registry.rs` (generator parts); new for FE parts |
| V7 | rest fidelity | ≤ 1 mm, ≤ 1° | H | `gen3_rig::rest_fidelity_at_spawn_and_parked` |
| V8 | third-nearest reach median; worst | ≤ 0.40 m; ≤ 0.60 m | B | new check (study rule 22) |
| V9 | wall and pole mesh metrics | §8 V9 | B | `etkk-audit` harness, `frontal_compare` |
| V10 | render triangles | ≤ 600k | B | `reference_sedan_is_pinned` (sedan only); new check |
| M1 | mass error | ± 10 % (pass ± 3 %) | H | `lint::lint` `mass` |
| M2 | body share | 23–38 % | B | `lint::lint` `body_mass_share` |
| M3 | class shares | §9 M3 | B | new check (study rule 21) |
| M4 | part mass against FE part mass | no tolerance in the sources | H | new check |

## 11. Open conflicts

**Rules derived for the hand-designed sedan that do not transfer** (and what to do):

1. **Exactly 110–140 shell nodes in 24 named groups** (Study §10.3, rule 1; hard in
   `Report::failures`). The 131 nodes and their groups (A1–E7, masses per group) are the
   sedan's body-in-white layout. Keep the count as a **band** (scored), drop the named groups
   and per-group masses: an FE model's members, sections and masses set placement and mass.
   The lint's own body band is 96–138 and the census's 100–140; the SUV's body plus frame is
   148 nodes (Study §3.1). Newest: the study (2026-11-12) over the census (2026-11-06).
2. **At most 12 distinct node masses on the shell** (Study §10.3). A hand-tuning rule. Drop:
   masses come from the FE parts (M4–M5).
3. **The zone table's springs and yields** (`shell.rs:64-72`, Study §10.4). Hand values
   from five cars. Drop the yields (the FE sections give them, Y1, Y4); keep the springs only
   as proportions, since the budget sets them (`budget`: "the budget, not the table, is the
   rule"). Keep `deformLimitExpansion` by zone as a band.
4. **The station force targets for a 1,450 kg car** (Y7, Study §10.4) were derived when the
   ETK's feel was the bar. Since 2026-11-27 the real car is the target (Lessons §29,
   `real_crash` default). Keep them as a sanity band only.
5. **Yield strain by zone** (Y14, rule 14) and the census panel strains (Y12) describe
   BeamNG's tuning. With real sections the lattice yields at 1.1–3.1 % (Lessons §29 table).
   Report only.
6. **Rule 13's fixed heights** (0.45 m, 0.75 m). The owner has not decided whether the band
   follows the car's own centre of mass (Lessons §12). For pickups and vans a fixed 0.45 m is
   not the rail height. Open; keep as hard on cars, band on others until decided.
7. **Rule 7's 0.9 m and six braces**: set for a 1.07 m cabin and already scaled for the 4x4
   (Lessons §18). No formula is stated. Band.
8. **The door's 17-node closed box** (Study §10.5 [+]) against the lint's 9–13
   (`lint.rs:162`, census) and the sedan's 19-node doors (GenV "Parts collide"). The lint band
   is older (2026-11-06). Use the study's 13–17 and flag the lint band as stale.

**Disagreements between sources** (newer named):

9. **SUPPORT share**: lint 10–17 % (`lint.rs:880`), study target 7–11 % (§10.5, rule 19),
   measured 6–15 % on the five cars (§3.6). The study is newer than the lint's census band.
10. **ω·h**: builder 1.85 (`build.rs:262`), lint pass 1.92 and fail 2.0 (`lint.rs:47`),
    shell report fail 1.95 (shell.rs:901), study band 1.6–1.95. Layered, not contradictory:
    build to 1.85, fail past 2.0.
11. **Engine mount strength**: 60 kN in the census rigger (`rig.rs` `ENGINE_MOUNT`, GenV
    PHYSICS `engine_mount`) against 90 kN in the study and the body definitions (§10.5;
    Lessons §22). The definitions (2026-11-13) are newer and are what the six designs use.
12. **Latches**: etkk-audit.md (2026-11-06) says latch lids with break-group beams, not
    couplers, because couplers were not simulated then. Couplers are simulated now and the
    lint requires them (`latch`, Lessons §15). Couplers win.
13. **Pole lanes**: vehicle-authoring.md (2026-11-05) and etkk-audit.md ask for shell
    spacing ≤ 0.24–0.254 m so a pole meets a node. The newer work drops lanes (light lane
    nodes blew up, S1) and relies on surface contact (Lessons §4; deformable-vehicles.md §4).
    Drop the spacing rule.
14. **Two-tier frame and skin** (vehicle-authoring.md "Mass and the explicit step: two tiers")
    against one tier (the study, the census, the generated cars). One tier is newer and is
    the rule.
15. **`jbeam.rs` header** (lines 18–21) says LBEAM, torsion bars, rails and slidenodes are
    skipped; the loader reads LBEAM (line 1477), torsion bars (2061), rails and slidenodes
    (2099, 2138) and couplers. The header is stale.
16. **The front rules are all off by default** (Lessons §25.8, §26.5, §27), while
    `real_crash` is the default (§29). So by default no crash-rate factor, no flat stroke and no
    yielding stops are applied. The converter must state which switches it uses.

**Gaps a converter meets**:

17. **Body-on-frame vehicles** (F-250, Silverados, Ram, Econoline, Explorer 2003 in the fleet):
    the car rigger cannot rig a ladder frame; `parts_rig` can, with convex hull skins per
    part (Lessons §23). The 4x4's ladder frame is mass only (Lessons §22).
18. **Joint geometry** (which nodes, which axis) is only counted by the reader (fe-import.md).
    Hinges, mounts and markers (N12, P2, P4) need it.
19. **No joint strengths from the model**: hardware strengths are the generator's literals
    (§4). Whether bolt and spot-weld failure data in a deck should replace them: no rule.
20. **Materials not understood** (honeycomb, foam, viscoelastic, Johnson–Cook, laminated
    glass; the EDAG Accords' materials unread) leave σ₀ undefined for those parts (fe-import.md).
21. **Visual budget**: FE shell meshes are 0.18–2.7 M elements against a 600k triangle
    budget, and they are mid-surfaces, not closed solids. Reducing the render mesh is a visual
    step, not a physics one, but no rule in the sources says how far or by what method. A
    decision for the owner if it changes the look.
22. **Symmetry**: the generator mirrors by construction; an FE model is not exactly
    symmetric. No rule says whether to symmetrize the geometry or only the springs (N13).
23. **No hard cap on collision triangles**, no tolerance on centre of mass, no pass share for
    nodes on creases, no band for Y15: no number in the sources.
24. **The crash box's stroke**: with `MIN_REST` 0.1 m a 0.18 m box crushes 44 % of its length,
    not 73 % (Lessons §26.4). A shorter FE crash zone meets the same limit; the options
    (a `MIN_REST` setting, longer physics members) are the owner's.
25. **Members fold only with a solver decision** (Yield §9.4): the converter can match
    strength and energy, not folding.

## 12. The converter: what is enforced, what is reported (2026-11-28)

The FE converter (`fe_import`) evaluates every row it can in `reduce_report.json`. **The
gate** (`fe_import::rule_gate`): every row with a pass band is met, or `fe_convert` writes the
folder for study and exits non-zero naming each rule, its value and its band. A model's hints
file may waive a named rule with a stated physical reason
(`{"waive": [{"rule": "C9", "quantity": "collision", "reason": "..."}]}`; a waiver without a
reason is refused); the waivers used are in the report (`waived`), the rules still failing in
`failed`. Rows with no band ("reported") are not judged.

**The node budget** (`fe_import::budget`), decided before any node is placed: each sheet part
(body, doors, hood, boot lid or tailgate, bumpers) gets one count, and the collision skin's
surface nodes are inside it (`skin_nodes::add` asks `Budget::room` and takes no more). Within
the part's count band (N2, N3) the count comes from its real outer surface:

```text
n_geom = A / (√3/2 · e²) + L / (2e)      e = 0.40 m (C9's skin edge, lower end; N16 ≈ 7.2 nodes/m²)
n_bind = 5 A / (π r²)                    r = 0.42 m (flexskin R_MIN; N15: 5 nodes in reach)
n      = clamp(max(n_geom, n_bind), max(lo, m/kg_hi), min(hi, m/kg_lo))   (one inside the band on a symmetric part)
```

A the part's outer area seen from outside the car (glass left out), L its character lines
(outer samples whose normal turns over 30° within 3 cm: N7's crease), m its real mass and
[kg_lo, kg_hi] N5's node mass. When the count band and the mass's counts do not meet: a part
too heavy keeps the count band and N5 yields (a heavier node costs no stability); a part too
light keeps N5's node mass and the count yields, never under its hardware's nodes (Lessons §3:
more, lighter nodes make a car softer). The budget records which rule yields and why. The
placement gives the structure n − s nodes, s what the skin still needs on that structure (at
most 0.2 of n: at half, the Yaris rear door kept a window-frame node held only by skin nodes and parked 115 mm off), iterated until s stops falling; candidates on the outer surface weigh 2 × (the
structure's nodes are the skin's where they can be: one tier).

**By construction** (`connect`, `hardware`): the body's bracing is the generated shell's own
rule (`gen2::shell_brace`, moved out of `shell::lattice_defined` unchanged: nearest neighbours
to 10 within 0.8 m, then a fourth corner along each flat node's weak axis with at most six long
braces), with no brace through an opening or glass (B7); beams per node topped up to 5.3 once
the skin's nodes are in (B4); every sheet node whose own part's beams spread under 0.03 takes a
brace along its weak axis (B3, judged at 0.02); a closure's rigidifiers sit deep enough that
their beams lean 30° out of the panel (0.22-0.40 m, B15; a bumper beam's four above and below its centreline, §12.w); seals two a closure node within 0.6 m
(at least 8, at most 30: P6), engine stops five a block node with the body (P8), then seals and
bumper stops until SUPPORT is 9 % of the beams (B12).

**Bands changed, with the evidence** (each from the five FE models: 2012 Camry, 2010 Yaris,
2001 Taurus, 2020 Rogue, 2007 Silverado):

| row | was | now | evidence |
|---|---|---|---|
| N1 | 460-680 | the sum of the parts' own bands (N2-N4) and the rigidifiers | the study's 460-680 counts seats, exhaust, radiator, tank, fenders and wheel nodes, which a converted car carries as mass on the part they are joined to (P1) |
| N2 | 110-140 | 130-166 | every model's front fenders are bolted to the body and classified into it (Camry `385/384_fenderfront`, Taurus `OB - fender`, Silverado `ob-fender`): the body carries N3's two fenders (10-13 each) |
| N5 | p50 in the census band | the mean, in [min(kg_lo, m/hi), max(kg_hi, m/lo)]; p50 reported | N5's own FE column: "follows from N2-N3 and the part's real mass". A node carries the FE mass nearest it (M4, M5), so the skin's nodes on an outer panel are lighter than the members' behind them (Camry body p50 2.1 kg, mean 4.1). Raising them to the census p50 (a floor taken from the heavier nodes, globally or locally) moved the five cars' CG 31-46 mm (from 3-15) and their inertia up to +21 %: mass accuracy wins |
| M2, M3, W6 | census 23-38 %, 9-11 %, 10-13 %, 17-19 % | the FE model's own share ± 0.5 points (census band in the row's text) | M4 (hard) makes each part's mass its FE parts' own, so the split is the real car's: bodies (with carried trim) 27-47 %, closures 7-11 %; the census describes hand-made BeamNG cars. W6 counts the tyres and rims too (half sit on the hub nodes); M3's engine row is the lump the FE model joins (engine and transmission) |
| P6 reach | 0.30 m | 0.6 m | the sedan's openings carry edge nodes 0.22 m apart; a converted body's are its members' (0.3-0.5 m): at 0.30 m no Camry door had a seal |
| B6 | 0.9 m | 0.9 m × the cabin's height over 1.07 m | the shell rule's own scaling (Lessons §18), the cabin's height taken as the car's less 0.3 m |
| Y1 (real side) | one cut at each station | one cut, the parts whose steel runs along the car (2026-11-29; was the least of three cuts 5 cm apart) | a cross member in the cut's plane has its walls cut along their length and counted as carrying load along the car (Camry 3.6-4.5 MN at the dash and seat cross members). Excluded now by direction, not by where the cut falls: each part's area-weighted principal axes; a member (variance ratio ≥ 4) counts when its axis is within 60° of the cut's normal, a panel unless its normal is within 45° of it (dash panels, bulkheads). The same filter on every member's own cut (`strength_wire::PartShape`) |
| Y3 (braces) | a brace 0.10 of the strongest member at its nodes, on top of the chords' share | out of the member's force: the chords' share counts the braces crossing the member's section (0.10 × their \|cos\|, at most half the force) | the station table's brace part was 10-35 % of the coarse sum (Camry 27-463 kN a station) |
| Y5 | cabin ≥ 2 × the front's peak | the FE model's own ratio from its real sections, × 0.75-1.25 (Y1's band); **reverted 2026-11-29, replaced by §12.ab** | the real sections' cabin least / front-lower peak: Camry 1.21 (1,433 / 1,183 kN), Yaris 0.59 (1,180 / 2,013), Taurus 0.52 (1,207 / 2,304), Rogue 0.28 (827 / 2,916), Silverado 0.51 (1,589 / 3,105). Quasi-static section estimates (Abramowicz-Jones, Winter strips): the study's ≥ 2 is a hand-made BeamNG car's, not these cars' steel |
| Y1 (reference, 2026-11-29, `fe/rules3`) | the whole real cut at the station | each real member at its WEAKEST section across the bay the crossing chords span | decision (the coordinator's, by the owner's trade-off rules): members in series fold at their weakest section, and a coarse beam of 0.3-0.5 m stands for its member over all of it. Measured on the Camry: a Σ over per-member minima with members tracked cut to cut by their walls' box fell to 0.1-0.6 of the least whole cut and dropped further with finer member splits (the sum of minima of noisy pieces), so member identity comes from the chords: each cut across the car (every 4 cm) is partitioned among the chords crossing it (a closed cell to the chords inside its box, else the nearest within 8 cm; a strip to the chords within 8 cm of it, else the nearest within 25 cm); a member's force over a chord's span is its median share there times the weakest whole cut over the span (stations 0.1-0.9) against the median one. The single-cut share swings ±30 % cut to cut with the cell finder (a cell in one cut, strips the next): reported (`real_single_n`), not judged |
| Y1 (coarse side) | each chord the nearest cell or strips at its own three stations; braces 0.10 of the strongest member at their nodes; beams with no steel on the placeholder (50-150 kN) | by construction: each chord along the car its member's share as above (so Σ yield·cos = the real members, no beam above the steel it is given); braces 0.10 of the strongest chord at their nodes × their span's weakest cut, at most 0.10 of each cut's steel together (Y3's own text), taken out of the chords at the chords' governing cut; a beam with no steel of its own: a brace of the strongest chord at its nodes, or of its group's p50 chord; no placeholder; only beams along the car (\|cos\| ≥ 0.5) and braces in the station sum, as the real side counts only steel along the car | the placeholder carried 1.3-1.4 MN of the Camry's 2.1-2.4 MN at the dash stations and 0.9 MN at the rear (100-150 kN on 135 body chords with no steel); the two rejected constructions scaled single beams 9-19 × their steel, this one gives no beam more than its share |
| Y1 (section steel) | every part of a group | the group's welded component only: components joined on by bolts or rivets (seat rails, exhaust and catalyst pipes, alternator mount, steering column, fenders) carry mass and geometry, not section force | a bolted part passes along the car at most what its joins hold, not its section's crush force; on the Taurus, Rogue and Camry these parts were 50-175 kN members no node could carry (`classify::Group::joined`) |
| Y1 (members' ends) | judged | a station whose crossing chords' weakest cut is under 0.25 of its median is reported, not judged | the Taurus nose (z 0.81): the body's chords there run from skin nodes at z 1.02 ahead of the rails' ends; the weakest cut over their spans is 0.07-0.08 of the median. No other station of the five is under 0.31 |
| C9 (count) | 519-611 | the census's triangles per node, n × [519/680, 611/457] | the census's 519-611 triangles sit on 457-680 nodes; ours carry 393-478 nodes (coordinator's decision; the skin agent's evidence above). Superseded 2026-11-29 by the skinned area (§12.w) |
| C12 | 85-90 % | unibody 88-92 % (the census table's measured range); body on a frame 88-95 % | every frame node collides (the frame tips lead into a wall), so only hubs and rigidifiers do not; the Silverado measures 93.7 % |

**Members without chords (Y1, 2026-11-29).** `strength_wire::chord_members` adds a chord along
a body or frame cell of 30 kN or more that no chord crosses within 8 cm at a cut, between the
group's nodes ahead and behind on its own steel. On the five models it found no node pair for
7-109 such cuts: the nodes are not on those members (placement, `nodes.rs`). Where Y1 still
fails: Rogue z -1.58 (0.55: the inner rockers `449_rockerinnerdriver`, `327_rockerinnerdriverR`,
`502_rockerfrontsuprt`, 84-93 kN each, no body node within 0.15 m of them over 1.4 m); Taurus z
-0.39 to -1.58 (0.54-0.65: `BIW - A pillar lower 2` L/R, 70 kN, and the rear floor
extensions, 45 kN, the same). Met only when the body's placement puts nodes on its members
(the shell placement the skin needs too).

| C9 (edge) | skin edge p50 over every collision triangle | the body's skin triangles' edge p50, 0.36-0.54 m | the census measures the band on the body only (§4 column "body: triangle edge p50": BX 0.43, ETK K 0.36, CCF 0.39, Vertex 0.45, fullsuv 0.54 m); a closure's and a bumper's triangles are smaller (a door's 0.7 m² carries 20-29 triangles on 9-13 nodes). The lint's `tri_edge_p50` takes every triangle too: the same mismatch |

**What surface C9's count describes, and two bands proposed, not applied** (the rows are in
`report.rs`; the band stays until its owner changes them). C9's 519-611 triangles are the
census cars' whole collidable skin (476-571 collidable) on 457-680 nodes: their shells are the
skin (study §3.1: 147-258 collision triangles on the shell's 118-148 nodes, 88-97 % of a
unibody shell's nodes on one; the ETK's 258 on 124 nodes is two a node, a closed surface:
floor, sills, inner arches and firewall faces, rulebook C11). The generated sedan's 944 at
0.29 m are its art's closed outer surface (`skin_hull`, |sdf| < 2 cm) and its interior faces
(`interior_skins`: sills, floor, tunnel, firewall). A converted car's skin is its outer surface
seen from the side and above, open underneath (`skin_voxels`), 10.5-14.8 m² on the five
models, on 393-477 nodes with each part's skin inside its node count (at most 0.2 of it). At
the census's own body triangle area (p50 0.045-0.079 m²) that area carries 133-329 triangles;
the five carry 189-268. Proposed: C9's count as the skinned area over the census's triangle
area, [A/0.079, A/0.045], until the floor and inner faces (C11) are built. C12: the census
table's contacter shares are 88-92 % (BX 90, ETK K 90, CCF 89, Vertex 92, fullsuv 88), not its
summary's 85-90 %; proposed 88-92 % (the five: 91.8-93.7 %, rigidifiers the only
non-contacters; more contacters cost contact work, not accuracy).

**The skin's surface nodes and placement (2026-11-28, `fe/skin3`).** Existing nodes first: a
skinned part's colliding node within 10 cm of its own outer surface moves onto it
(`skin_snap`; not a node that mounts a lump, hub or subframe; hinge, latch and bumper bolt
nodes move with their beams, every beam kept at 0.12 m): the Camry's front bumper nodes stood
5-9 cm behind its cover, the Rogue's rear door hinge nodes 4-6 cm inside its skin. Then a
part's allowance (`Budget::room`) goes to the car's ends (`skin_ends`: an end panel's own
paint ahead of the front axle or behind the rear one that leads the part's nodes within 0.2 m
across the car by over 3 cm, farthest ahead first), then the farthest gaps; a pair that does
not fit the room is passed over for a centre-plane place. Glass takes a node only on its
border (within 4 cm of steel or of another part). C8 by construction: a filled hole's sliver
is flipped, else its neighbour split at its apex, else the apex left out. The allowance is too
small for C1 on two models (the skin's need at 0.2 m gaps against 0.2 of the count): Rogue
front door 9 against 3; Silverado frame 69-71 against 16, doors 13 against 3, front bumper 36
against 6, hood 15-16 against 4, tailgate 15 against 2.

**The underside (C11) on the nodes the parts have (2026-11-28, `fe/skin4`).** The outer
surface has a second part, the underside: the FE surface seen only from below or facing down,
on a voxel grid with no ground, closed by a 0.2 m ball, every lattice line down included
(`skin_voxels::under_grid`). Only the patches read it (placement, budget and C1 read the side
and top as before); it takes no node, and `skin_snap` moves a part's own nodes within 10 cm of
it onto it (when `reduce.rs` hands `skin_nodes::add` the whole `Outer`). Measured, base / now
(underside off and the rear ends pass on / both changes): triangles Camry 258/283, Yaris
187/202, Taurus 209/222, Rogue 220/228, Silverado 276/312; C1 p99 0.109/0.081, 0.085/0.074,
0.120/0.107, 0.158/0.152, 0.787/0.239 m (the Silverado's bed floor now joins the frame's
patch); body nodes on a triangle 45→53 %, 40→45 %, 36→40 %, 37→41 %, 59→61 %. Underside found
2.1-3.1 m² on the unibody bodies (Silverado: body 1.0, frame 3.7); triangles facing down on it
only 1-13 a body: it is not closed. Why, on the Camry (FE_SKIN_DEBUG): of the body's 165
colliding nodes 19 lie within 3 cm of the underside after the snap; the floor-level nodes
that do not are lump, subframe and suspension mount nodes (gas tank, steering rack, front and
rear subframes: 12-20 cm above the pan, they stay where the joint is) and the rockers' and
seat cross members' lines 10-20 cm inside. So the census's skin, two triangles a shell node on
88-97 % of a unibody's nodes, needs nodes on the floor pan, the sills' lower faces and the
inner arches that our structure does not place: with every colliding node on a triangle the
Camry's 362 contacters carry about 450 (the census's ratio), still under 519. **C9's count
(evidence for the row):** it is the census's whole skin on 457-680 nodes; it scales with the
nodes on a surface, so for a converted car it is the census's triangles per skinned node
(about 2 on a closed shell) times the nodes the budget puts on the outer surface and the
underside, not a fixed 519-611. What the census skins have that ours lack: the floor pan
between the sills (Camry: no node on it between z -2.6 and -1.6 m but the tunnel's `b42c`),
the sills' lower faces, the inner wheel arches and firewall faces (C11, `dragCoef` 0: the
coarse format has no inner-face flag yet), the engine bay's underside (hidden by the
subframe and engine lumps, which take no skin). **C12 (evidence):** the converted cars' only
non-contacters are the rigidifiers (2 a closure or bumper) and the hubs' 16 nodes; the
Silverado's 93.7 % is its 82 frame nodes and 155 body nodes, all colliding as they must (the
frame tips are the first structure in S11, 55 mm of the paint at 60 ms is the frame's). A
body-on-frame census car (fullsuv) is 88 %, its non-colliding nodes internal ones our lattice
does not have. Making frame nodes non-colliding would let a barrier or another car's skin pass
through the rails: the upper end of the band is a contact cost, not accuracy.
**The ends pass at the front only:** on the Camry the rear end's two nodes took the rear
bumper's room from a low one that braced its side (`bpr3l`: B3 3 → 5, C1 0.081 → 0.091 m);
S11's wall meets the front. Surface nodes also brace a flat node of their part out of its
plane (`brace_flat`: the Yaris doors, B3 4 → 0).

Classification fixes found by W6: a small part in a wheel's box farther than 0.8 of the tyre
radius from its centre is not the hub's (a Camry rear seat bracket drew the rear seat's side
parts into the rear hubs), and the suspension walk does not cross a part joined to a heavy part
that is neither body nor running gear (the drive shaft led it into the Camry's engine: 39 kg of
null shells, manifold, alternator and pump on the front hubs).

### 12.x Mounts, members first and the box car's mount structure (2026-11-29)

**P15 (new, H): a mount node's beams hold the parked load.** `fe_import::mount_check`: each
held group (hub, lump, subframe) puts its static weight on the carrier nodes its links land on
(a hub its wheel's static load, the car's weight split between the axles by the centre of mass;
a lump its own mass), shared among its links by the square of each link's vertical cosine. At
each carrier node the capacity is the sum of its own group's beams' yield × |cos| to the
vertical. Band: capacity / load ≥ 1.5, the dead-load factor of structural design (EN 1990
6.4.3.2, 1.35-1.5 on permanent load). A node whose beams all lie flat (a mount on a 1 mm floor
pan) has almost none: a failure is a conversion fault (the mount on the wrong steel), never a
yield to raise. Box car: 8.6 at `b8r` (5.2 kN against 0.6 kN); Camry 14.2 (`b43r`), Rogue
26.1 (`b6c`), Silverado 8.6 (`b16r`): the real cars' mounts are on real steel. The Camry and
the Rogue fail the same rules as before this change (Camry B3 C9; Rogue C1 C9 Y1 Y5).

**The box car had no rear mount structure** (`fe_import_reduce::it_parks_for_1_s`, 20.8 mm at
`b8l`, the C pillar; `b31c`, the floor's middle, carried the rear hubs' links and yielded
parked: 0.1-1.7 kN chords of a 1 mm pan). `make_box_car.py` now has what a real car has: a
shock tower on each rear rail over the axle (100 × 70 mm box, 1.6 mm, on a nodal rigid body to
the rail's top wall), a rear cross member between the rails at the axle, the seat cross member
welded sill to sill (it floated on the pan) and a tunnel (200 × 150 mm box, firewall to the
seat cross member). Parked drift 20.8 → 5.3 mm (`b19c`, the pan's middle on the tunnel's
bottom wall: no node on the tunnel's top). Not yet ≤ 5 mm: see "members first".

**Y3: a beam that stands for no member is a brace.** A structure beam with no steel chord at
its nodes takes the brace share of its group's p50 chord; it now also counts in Y3's cap
(the braces crossing a cut carry at most 0.10 of its steel), as a brace does. It escaped the
cap before (the box car's roof: about 30 such beams at 0.6 kN crossed one cut, coarse/real 1.32).
The box car's station at the firewall (z -0.65, the front rails' rear ends, 80-100 kN of steel
no chord stands for) is 0.748 against 0.75: Y1 fails there by 0.002.

**Members first, adopted with depth (2026-11-29, `fe/rules5`; the placement rule is in §1).**
The box car's front rails were a bare 110 mm cantilever under the 389 kg engine, its rear towers
and rear cross member were joined by nodal rigid bodies (read as bolted: no section steel) and its
rear rails began 0.1 m behind the sills' ends (the 1 mm floor the only steel between, 6 kN).
`make_box_car.py` now has what a real car has: front strut towers, upper rails from the firewall to
radiator support posts on the rail noses, a strut brace over the engine between the tower tops,
the rear towers and rear cross member spot-welded, the rear rails run forward to x 2900 under the
rear seat. Box car, members first: parked 3.4 mm (`b12r`), Y1 0.83-1.07 over every judged
station, P15 3.35 (`b6l`), mirror symmetric, 0 hard lint failures. Measured on the way: one node
pair per station (both corners of a section at one station) left an 80 mm cross member's upper
corner within the 0.12 m least beam, so it was dropped and the member was a straight line of
chords (the rear floor sagged 14 mm): the Warren truss fixes it by construction; a brace across
the engine bay between the tower tops at Y3's 0.10 share (870 N) yielded 8.4 mm parked until the
deck had the strut brace that real cars hold their towers with. Box car rules still failing:
N1-N3 (the 201 kg body allows 89 nodes at N5's floor: as before), C12 (as before), C1 0.37-0.40
(was 0.153) and C9 103-109 triangles (band 130-227; passed before): at the box car's 89 body nodes
the members take the nodes the farthest-point sample put on the outer surface, and the bare front
structure (no fenders, no bumpers) is outer surface the skin cannot cover with its 0.2 share.

**Members first on the five FE models** (local, `fe_convert --park 1`, the 550 target; before
= `fe/rules4`, after = `fe/rules5`; "no chord": 30 kN cells with no node pair for a chord,
`chord_members`; the lightest node is 0.2 kg on every model before and after, mass.rs's floor):

| model | rules failing before → after | nodes (body) | body member seeds | no chord | Y1 stations | parked 1 s |
|---|---|---|---|---|---|---|
| 2012 Camry | B3 C9 → B3 C9 | 394 (165) | 99 | 5 → 7 | 0.87-1.05 → 0.84-1.03 | 2.2 → 3.2 mm |
| 2010 Yaris | C9 → C1 C9 | 396 (138) | 73 | 6 → 2 | 0.92-1.07 → 0.92-1.09 | 2.2 → 4.0 mm |
| 2001 Taurus | B2 B3 C12 C9 N9 Y1 Y5 → B3 C12 C9 N9 Y1 | 431 (165) | 8 | 9 → 9 | 0.49-1.05 → 0.47-1.08 | 3.4 → 5.3 mm |
| 2020 Rogue | C1 C9 Y1 Y5 → C1 C9 Y1 | 400 (153) | 91 | 50 → 33 | 0.46-1.11 → 0.58-1.16 | 3.6 → 2.8 mm |
| 2007 Silverado | B3 B4 C1 C9 N6 N9 → B2 B3 B4 C1 C9 N6 | 478 (155 + frame 82) | 24 (frame 49) | 15 → 6 | 0.76-1.01 → 0.88-1.04 | 22.8 → 14.4 mm |

Caused here and not yet fixed: the Yaris's C1 (0.204 m p99; the far outer surface is the low
front, y 0-0.25 m ahead of the axle) and the Silverado's B2 (one skin surface node, `bs15r`, in
no non-flat tetrahedron). The Taurus's members are found in only 8 seeds: its closed cells of 30
kN or more appear in single cuts and are read as strips in the next (the cell finder's swing,
§12 Y1), so their chains are under 0.12 m even with two missed cuts bridged; its Y1 (0.47) is
the members that still have no nodes. Every model: 0 hard lint failures, nothing broken parked.

**Members first (N10 placement; measured, not adopted then: `FE_MEMBERS=1`, removed).** `fe_import::members`:
after the mount sites, at cuts every 0.40 m along the car (and across it for cross members) each
closed cell of the body's steel of 30 kN or more gets nodes at two opposite corners of its
section, strongest first, within half the group's count; the farthest-point sample fills the
rest. On the box car it brings the judged Y1 stations to 0.92-1.16 (from 0.75-1.32) but parks
13-16 mm: the front rails' noses get many light nodes (0.5 kg), so at the per-node stability
budget (Σ k/m ≤ 8.5e6 s⁻²) each chord is 0.39 MN/m and the 0.9 m cantilever of a 110 mm deep
truss sags elastically under the hood and its own steel (W L³ / 3EI with EI ≈ 0.5 kN·m² a rail:
about 25 mm). What blocks adoption is depth, not count: a member's nodes need a second load path
above it (the upper rail, apron, strut tower: what the box car lacks and real cars have), and the
placement must keep nodes heavy enough where the members are light (N5's floor). Next: members
first with the cantilever's depth (an upper node per bay where a second member runs above
within 0.5 m), then the fleet.

### 12.y Lumps on their mounts (P16, 2026-11-29, `fe/integrate`)

**Why.** `fe/front` gave the lump stops their real gaps (P8), so a lump (engine, transmission,
cradle, tank, seat frame) hangs on its mounts alone. The zero-gap stops had been holding the
lumps up, which a real car does not do: a real engine sits on its mounts. On the merge of
members-first placement and the front fixes the Camry parked 13.8 mm at `eng4` (the engine
tilting about the line between its only two body mounts), the box car's engine sat 3.6-4.1 mm
low, and the Camry's 7.7 kg steering-rack centre node hung 7.5 mm under its 0.1 kg corners
(`mass::lump_frame` puts most of a lump's mass on its centre; the corners' node budget,
Σk/m ≤ 8.5e6 s⁻², keeps their beams soft, and a flat lump's diagonals to its centre are nearly
horizontal).

**The rule (P16, hard, `fe_import::lump_sag`).** At the springs the fit gives:

```text
rigid lump:   δ_rigid = W / Σ_links k cos²θ          θ each link's angle to the vertical
as built:     K u = f over every lump's nodes and the carrier nodes their links land on
              (all their NORMAL beams), the rest of the body fixed, f the lumps' weight;
              δ = the largest downward u_y of the lump's nodes
band:         δ ≤ 2.5 mm, and every stop's gap (L (1 − precompression)) larger than its
              ends' approach in the same solve (no stop carries at rest)
```

2.5 mm is half of P14's 5 mm parked drift: the lump's nodes drift by its sag and by the
body's own deflection under its mounts (2-4 mm on the five models), each given half. A real
engine sinks 2-4 mm into rubber mounts under its weight; the FE model's geometry is that
loaded position, so any sag of the converted lump is a departure from design that P14 counts.
δ_rigid ≤ δ always; the difference is the lump's own lattice, a lump carried by another and
the carrier node's own wall (box car: δ_rigid 1.14 mm, the lump with carriers fixed 1.38 mm,
with them free 2.45 mm; parked 1 s, 2.13 mm against its mount nodes' rigid fit).

**By construction (`hardware::lump_mount`, `hardware::sites`).**
- Each mount site is the bracket every part has (the lump's 2 nodes nearest the FE join, each to
  3 carrier nodes spanning three directions) plus the lump's centre node tied to the carrier
  node near the mount (its 12 nearest) that lies most above or below it: the most vertical
  beam to the node that carries most of the weight. Tried first and rejected: struts from
  the carrier node to the most vertical lump nodes only (the box car's engine then swayed
  on its rails, 9.2 mm parked: a mount needs shear stiffness, which the bracket gives).
- A block on fewer than three mount points pivots about the line between them. A lump also
  hangs on another lump the FE model joins it to (clusters of its FE joins) when that one
  stands on its own (at least three FE mount points to its carrier, spanning its centre of
  mass) and is lighter, or when this one does not stand: the Camry's engine has two joins to
  the body and three to its cradle (`lump_subframefront`, classified a lump, bolted to the
  body at four corners); the Rogue's has three body mounts and its roll restrictors on its
  cradle (it pitched 2.4 mm on the three alone). A heavier lump still carries one whose own
  mounts do not span its centre of mass (the Taurus cradle, as before). Never both ways.
- The box car (`make_box_car.py`) had its engine on two mounts, both at deck x 500-600: four
  now, a front and a rear one on each rail 0.35 m apart (on two it sagged 3.8 mm). An added
  front cross member was measured (no effect on the front hubs' mount node `b14r`, whose
  4.3 mm lateral drift parked is the box car's front rails' own) and removed.

**Measured** (local, parked 1 s, `fe_convert --park 1`; largest lump sag by P16):

| model | parked: merge → P16 | lumps' sag (mm) |
|---|---|---|
| box car | 4.2 mm (eng1) → 4.3 mm (b14r) | engine 2.45 |
| 2012 Camry | 13.8 (eng4) → 3.8 (b29l) | engine 1.57, cradle 1.44, battery 0.35 |
| 2010 Yaris | 4.0 → 4.2 (a seat frame lump) | seat frames 0.9-1.85, engine 0.33 |
| 2001 Taurus | 6.6 (bs0r) → 6.1 (b50r, a strut tower top rising: not a lump) | cradle 2.29, engine 1.77 |
| 2020 Rogue | 3.3 → 3.2 | engine 2.13, cradle 1.55 |
| 2007 Silverado | 18.5 (fs8r) → 18.6 (fs8r: the frame's rear end and tailgate, not a lump) | engine 1.41 |

**Mount preload, measured, not adopted.** The generator's preload
(`gen2::body2::support::preload`: the mount beams precompressed for the lump's weight, least
strain energy, no moment) was reverted on `fe/front` after the Rogue's S11 reported 5.5 J
created. The crash ledger counts a precompressed beam's energy from t = 0
(`crash_reference::metrics::beams::elastic` takes each beam's rest length from the state,
L × precompression; a broken beam stores none), so a created figure is a real gain, not a
gap at the start. Re-measured on this branch (2 S11 runs each): the preload stores 4.1 J at
t = 0 on `fe/front`'s mount construction (largest mount force 1.26 kN) and 2.5 J on P16's
(0.10 kN); both create 0 J (on P16's, crush 0.72 m and peak force 1.07-1.13 MN, as without
it). The 5.5 J does not reproduce on the integrated branch; its cause on `fe/front`'s
placement was not found. Not adopted: P16 is met without it, and the box car's FE mounts are
rigid bodies (no rubber whose compression a preload would stand for).

**S11 on the integrated branch (CPU reference; crush at the reference location, median).**
0 J created on every run. The 2012 Camry at its own 1,436 kg (4 runs): 0.77-0.80 m, peak
0.57-0.59 MN at 32-36 ms, restitution 0.27-0.28; at the tests' 1,663 kg (`fleet_accept.py
s11test`, 2 runs): 0.885-0.905 m at 91-92 ms, restitution 0.16-0.17, peak 0.80-0.89 MN,
against NHTSA 8545/7520's 0.663/0.685 m, 71/76 ms, 0.095/0.057 (`fe/front` alone: 0.64-0.65 m,
67.5 ms, 0.20-0.21). The merge commit before P16 gives the same at the model's mass (0.77 m, 1
run): the Camry's extra crush comes with members-first placement under the front fixes, not
with P16. Not yet found.

### 12.z Members at N9's spacing where N5 allows (2026-11-29, `fe/integrate2`)

**The Camry's over-crush on the merge of members-first placement and the front fixes was the
placement's bay rule.** `members::bay` stretched a light member's bays up to 0.90 m so its nodes
carried its own steel at N5's floor. The Camry's front rail (130 kN, 5.2 kg/m) was one 0.85 m bay
from the radiator support to the firewall: lower nodes at its ends only, its one upper node on the
apron (`b32l`, 0.64, 0.66, 0.24), no chord along it (at z 0.1 the only strong beam crossing the
rail's line ran from the firewall foot up to the apron, 85 kN) and the floor rails behind it two
0.78 m bays. Evidence (S11, CPU reference, 1,436 kg, `fe_crash_audit`):
- force by 0.1 m of crush 52, 130, 270, 330, 480, 507, 308, 187 kN; the front lower zone absorbed
  33 kJ at maximum crush against `fe/front`'s 60 kJ and the firewall and toe board (1.0-1.3 m from
  the front) shortened 0.19-0.35 m against 0.02-0.15 m;
- insensitive to strength: body chords × 1.5 0.73 m, all body beams × 1.5 0.72 m, braces × 5
  0.73 m, hood × 3 0.74 m; engine stops' yield × 5 0.78 m; the front cradle's mounts or all its
  beams × 10 0.79 m; stops' gaps × 0.5 0.78 m, gaps 0 0.715 m (non-physical, measured only): a
  mechanism, not a strength;
- station table (Y1) 0.84-0.99 in front of the firewall: the coarse sum of yield × cos counts the
  apron diagonal as if it stood for the rail, so Y1 cannot see a member with no chord;
- `fe/front`'s 0.51-0.58 m came with placement faults the merge removed: with no body node at
  the rail's nose its bumper bolts reached 0.37-0.56 m back (to `b24l`, `b25l`, `b22c`, `b6c`)
  and carried 154 kN of mount and 95 kN of beam stops across z 0.45 beside the rails (at 20 ms
  240 kN of the 455 kN there); on the merge the bolts land on the rail's nose (`b50l`, 0.16 m)
  as the FE model joins them. `claude/fe-import`'s 0.60 m had the zero-gap stops' 165-205 kN.

**The rule (N9 over N5 where both can hold).** Bays are at most N9's 0.50 m (`members::S_N9`)
unless the part's count is set by N5's floor (its nodes as light as its mass allows: the box car,
2.4 kg a node; every FE model's body is 4.0-4.5 kg a node at N2's count): there the stretch to
0.90 m stays (at 0.50 m the box car parked 9.7 mm and a firewall station fell to Y1 0.62, the
member share spent on the strong members' inner stations). A frame keeps 0.90 m: N9's bays on
the Silverado's frame gave 0.57-0.58 m, restitution 0.26, peak 0.93 MN against 0.49-0.50 m,
0.16, 0.81 MN, and the frame has no N5 or N9 band or reference: measured, not adopted. A bay
whose straight line leaves its member's cells by over 35 mm also splits at the bend
(`members::kink`; alone, on 0.90 m bays, it gave the Camry's rail a station at its bend and
0.74-0.76 m: the floor rails' long bays were the rest).

Measured (local, `fe_convert --park 1`; S11 at the model's mass, `crash_ref`, the range over the runs):

| model | rules failing (before → after) | parked 1 s | lump sag | S11 crush (m) | t max (ms) | restitution | created (J) | peak (MN) |
|---|---|---|---|---|---|---|---|---|
| 2012 Camry (4 runs) | B3 C1 C9 C9-edge → B3 B4 (5.84, band ≤ 5.8) C1 C9 | 3.8 → 2.4 mm | 1.53 | 0.77-0.80 → 0.62-0.65 | 84.5 → 71.0-71.8 | 0.27-0.28 → 0.25 | 0 | 0.57-0.59 → 0.62-0.66 |
| 2010 Yaris (2) | B3 C1 C9 C9-edge → B3 C1 C9 | 4.2 → 4.1 | 2.23 | 0.65-0.67 → 0.66-0.67 | 79 → 82 | 0.20 → 0.21-0.24 | 0 | 0.48-0.49 → 0.44 |
| 2001 Taurus (2) | unchanged (N9 B3 C1 C9 Y1) | 6.1 | 2.29 | 0.97-1.00 (same car) | 115 | 0.25 | 0 | 0.64-0.65 |
| 2020 Rogue (2) | B2 B3 C1 C9 Y1 → B2 B3 C1 C9 C9-edge (0.569) | 3.2 → 3.0 | 2.24 | 0.72-0.73 → 0.72-0.73 | 66 → 68 | 0.31 → 0.30-0.33 | 0 | 1.08-1.12 → 1.10-1.13 |
| 2007 Silverado (2) | N6 B2 B3 B4 C1 C9 C9-edge → N6 B2 B3 C1 C9 C9-edge | 18.6 → 19.1 | 1.41 | 0.49-0.51 → 0.49-0.50 | 68-71 | 0.16 | 0 | 0.81 |

The Camry at the tests' 1,663 kg (`fe_crash_audit --ballast 228`, 2 runs): 0.723-0.741 m at
84-85.5 ms, restitution 0.21 (audit's definition), peak 0.90 MN (2 kHz), against NHTSA 8545/7520's
0.663/0.685 m at 71/76 ms (was 0.885-0.905 m at 91-92 ms). Force by 0.1 m of crush (kN):

| crush (m) | 0-0.1 | 0.1-0.2 | 0.2-0.3 | 0.3-0.4 | 0.4-0.5 | 0.5-0.6 | 0.6-0.7 | 0.7- |
|---|---|---|---|---|---|---|---|---|
| Camry, test mass | 64-72 | 177-184 | 309-311 | 371-392 | 617-644 | 592-618 | 254-284 | 123-134 |
| NHTSA 8545 | 66 | 224 | 255 | 567 | 706 | 345 | 524 | |
| NHTSA 7520 | 33 | 199 | 230 | 490 | 674 | 303 | 477 | |

Still open: 0.04-0.08 m too much crush at the tests' mass; the engine stage comes 0.1 m late
(0.3-0.4 m low, 0.5-0.6 m high) and the engine lump rebounds off the wall (its centre at -8 to
-12 m/s at 45-55 ms: its own beams never yield); the crash rate (Y2, off by default, the deck's
1.5) is not applied. **Paint (item 2, not fixed):** on this branch the deepest paint vertex at
60 ms is the body's at rest (-0.03, 0.60, 0.83), 358 mm into the wall: the radiator support's
middle bracket (`34_radiatorsupportmidbrkt`, 0.08 kg, z 0.71-0.83), whose tip leads the body's
nearest node (`b6c`, z 0.70) by 0.13 m; the cover 70-77 mm at its upper corners. A structure node
at each sheet part's front extreme (measured: the body got `b31c` at 0, 0.59, 0.82, 1 cm from the
vertex) left it at 371 mm: the vertex goes in with no node near it lacking, so the cause is its
binding (the bracket's paint weighted to nodes that the crush moves back), not placement. Not
adopted; next: `bind.rs`'s weights for a vertex whose part has a node within 2 cm.

### 12.w B3 and B4 by construction (2026-11-29, `fe/struct6`)

**B3 (a sheet node's own part's beams spread at least 0.02).** Every node that failed had its
weak axis vertical and no node of its part within `BRACE_REACH_FLAT` (1.6 m) off that plane
(`FE_B3_DEBUG`), so `connect::hold_all` had nothing to brace to. By part:
- **Bumper beams** (Camry `bpbeam_f0`, Yaris, Rogue, Silverado rear beams; spread 0.010-0.019):
  ten nodes and two rigidifiers at the beam's own height. Its rigidifiers now stand above and
  below its centreline (four: l/r × up/down, `reduce::rigidifiers`), leaning 30° from its
  middle; they take two rigidifiers' share of its mass (`mass.rs`: four of 4 % left the Yaris
  rear beam no node to give them the 0.2 kg floor). Met on all five.
- **Closures**: the rigidifiers' lean rule tan 25° → tan 30° (`RIGID_LEAN` 0.47 → 0.58, depth
  still 0.22-0.40 m, B15): at 25° the Camry hood's hinge corner `hd0l`, with eight hood beams
  in its plane, spread 0.0191. Met on all five.
- **Bumper covers** (no rigidifiers): `nodes::depth_seeds`, inside the cover's count (N3): a node
  with no node of its part off the plane of every node it can reach takes one of the part's
  nodes on its own steel there (within 0.6 m, |cos| ≥ 0.5 to that plane's normal). Met on the
  Camry, Taurus and Rogue covers; the Yaris's 6-node rear cover (`bpr0`, `bpr1`) is still flat.
  Measured and rejected: rigidifiers on the covers (B3 met on all five, but the Rogue created
  10.5 J in S11 against 0 J: the covers' contact nodes lighter by the rigidifiers' share, the
  contact position step of §"Energy created in S11"; deciding-tradeoffs rule 1).
- **A frame** (the Silverado: `f0`, `f8`, `f11c`, `fs2`, `fs4`, a ladder in one plane):
  `depth_seeds` with the nodes added to its count (a frame has no N2/N3 band). Taken out of the
  count instead, the members' stations they displaced softened the frame: S11 crush 0.60 →
  0.71 m. Added, S11 is still 0.70 m (restitution 0.16 → 0.11), parked drift 17 → 12.7 mm: the
  frame's lower flange carries part of its mass and the springs follow the node masses. No
  reference for the Silverado: reported, B3 being hard. Still failing: `b46r` (the right
  C-pillar at the right rear door's rear edge): 36 of its 40 braces along its weak axis pass
  through that door, the other 4 are long cabin braces past B6's six; its twin `b46l` is braced
  on the left rear door's steel, which the deck welds into the body.

**B4 (body beams per node 5.0-5.8).** The floor was by construction (`fill_degree`, 5.3), the
cap was not: the Camry's shell rule (ten neighbours within 0.8 m) already gave 5.82 before any
top-up (`FE_B4_DEBUG`), B3's braces and the mirror images 5.84. `connect::trim_degree` on the
finished body (after the members' chords, before the strengths): while over 5.7 a node, the
longest brace and its mirror image go, unless an end keeps under five beams of its part, its
spread under 0.03 or no beamed tetrahedron. Chords, hardware and rigidifier beams stay.
Camry 5.84 → 5.70 (24 braces); the other four were under the cap and are unchanged.

**P6 (door seals ≤ 30)**: a seal's mirror image, added later by `mirror_beams`, is now
counted on its twin when it is made (the Silverado's front doors had 31 with the new layout).

**Taurus members (not fixed; measured).** Its 30 kN cells close in 62 cuts along the car against
the Camry's 359: the deck's welded flanges stand 4-8 mm apart mid-surface to mid-surface and the
cut graph joins walls within 4 mm (`cut::DEFAULT_TOL`). With the member finder's tolerance at
6, 8, 12, 20 mm (`FE_MEMBER_TOL`, measuring only): cells 62 → 232-304, member seeds 4 → 35-45,
N9 0.240 → 0.175-0.181 (passes), Y1 0.47 → 0.46-0.63 (still failing), but P16 2.29 → 2.69-2.98
mm (fails) and on the other models the same tolerance moves Y1, B2, B3 (Rogue Y1 0.75, Silverado
two new B2/B3 nodes). Not adopted: the tolerance must come from each deck's own flange gap
(its spot welds' lengths), which the summary does not carry yet.

**Measured** (local; `fe_convert --park 1`; S11 `crash_ref --runs 2` at the model's mass,
median, crush as `fleet_accept.py table` reads it; before = `claude/fe-import` e4c66b02d):

| model | structure rules failing | nodes | parked 1 s | lump sag | S11 crush (m) | t max (ms) | restitution | created (J) |
|---|---|---|---|---|---|---|---|---|
| 2012 Camry | B3 B4 → none | 408 → 410 | 2.41 (`b29l`) → 2.51 mm (`bpf7c`) | 1.53 | 0.671 → 0.686 | 65 → 67 | 0.22 → 0.23 | 0 → 0 |
| 2010 Yaris | B3 → B3 (rear cover) | 418 → 422 | 4.05 → 3.90 mm (a seat frame) | 2.23 | 0.685 → 0.734 | 83 → 88 | 0.18 → 0.22 | 0 → 0.02 |
| 2001 Taurus | N9 B3 Y1 → N9 Y1 | 470 → 472 | 6.12 → 6.14 mm (`b50r`) | 2.29 | 0.949 → 0.945 | 89 → 88 | 0.14 → 0.14 | 0 → 0 |
| 2020 Rogue | B2 B3 → none | 437 → 441 | 3.04 → 2.93 mm (`b44l`) | 2.24 | 0.775 → 0.761 | 60 → 60 | 0.20 → 0.20 | 0 → 0 |
| 2007 Silverado | N6 B2 B3 → N6 B2 B3 (`b46r`) | 475 → 488 | 19.1 (`fs8r`) → 12.7 mm (`fs8r`) | 1.41 → 1.76 | 0.603 → 0.702 | 70 → 81 | 0.16 → 0.11 | 0 → 0 |

The Camry at the tests' 1,663 kg (`fe_crash_audit --ballast 227.4`, runs 0 and 1): 0.730 / 0.748 m
at 85.5 / 87.5 ms, restitution 0.21 / 0.20, peak 0.89 / 0.91 MN; with the deck's crash rate (Y2,
p50 1.40, `FE_CRASH_RATE=1`, not adopted: the owner's decision) 0.656 / 0.684 m at 69 / 74 ms,
restitution 0.23 / 0.22, peak 0.86 / 0.99 MN, against NHTSA 8545 / 7520's 0.663 / 0.685 m at 71 /
76 ms, 0.095 / 0.057; Y1 then reads 1.23-1.57 against the static sections (its band does not
include the rate).

### 12.u Panels on their face, covers' counts exact, the Yaris hood (2026-11-29, `fe/panels`)

**The Yaris "hood" was its instrument-panel beam (classification, by construction now).** Its
hood slot went to `543_ipbeamlarge` and its 26 sibling parts (23.2 kg, 1.35 x 0.62 x 0.45 m at z
-0.43, under the windscreen inside the cabin), the heaviest component passing "wide, on top,
ahead of the front axle less 0.5 m"; the real hood (`1_hood`, `85_hoodinner`, 7.5 kg, 1.38 x
0.18 x 0.72 m at z +0.29) then joined the body by its rigid-body hinge joins. A hood is now also a
panel (height at most 0.6 of its lesser plan extent: the five hoods 0.21-0.26) ahead of the
windscreen's base (the front edge of the largest centred high glass pane, 0.4 m2 or more, in the
front half of the wheelbase: Camry -0.21, Yaris -0.09, Taurus -0.14, Rogue -0.11; the
Silverado's deck has no such pane and the rule stands without it). Every class of the other four
is unchanged. The Yaris hood is 7.5 kg: at N5's least 0.55 kg a node it gets 13 nodes (the
census bonnets weigh 11-37 kg on 14-30), and N3 is judged on that count (`bumper::bands`, as a
cover's: the budget's rule that a part too light keeps N5's node mass). Hood skin 0 -> 15
triangles, p99 1.0 -> 0.077 m.

**Covers' counts exact (N3, by construction).** A symmetric cover's structure leaves its skin an
even room, and the skin refills when it would end one unit short with no centre-plane place
(`skin_surface::surface_nodes_within` passes over the centre place it took earlier). Taurus rear
cover 11 -> 12 (N3 met; its B3 nodes `bpr1c`, `bprs*` are gone too); the Camry front cover keeps
19. Held to the structure's exact share whatever the room, the Yaris front cover's C1 went 0.231
-> 0.367 m: the structure keeps its last pair when the room it leaves is even.

**Closures on their outer face (`nodes::panel_fps`, built, tested, OFF).** Sites at their joins,
then the outer face's outline to the skin's 0.2 m gap, then the crests and fill (§1 "A skinned
panel"). Measured on (`FE_PANEL_FACE=closures`), against off: C1 Camry 0.112 -> 0.109, Yaris
0.235 -> 0.231, Taurus 0.100 -> 0.109, Rogue 0.189 -> 0.151 m; the Taurus rear doors' p99 0.245
-> 0.171-0.210; but fewer, larger closure triangles (C9's count Rogue 214 -> 208, band 210;
Silverado 255 -> 241, band 247), the Yaris right front door's lower hinge group 12 -> 15 beams
(P4's 4-14: its FE hinge joins are not the left's mirror and `mirror_beams` adds the left's
images), park Yaris 4.7 -> 4.5, Taurus 6.2 -> 6.7, Rogue 3.0 -> 2.8 mm, and **energy created in
S11**: the Rogue 8.3 J in one of two runs, the Yaris 390 J in one (0 J in both with it off,
everything else the same). Off by deciding-tradeoffs rule 1. Hypothesis, not proven: the outer
panel's nodes take less of the FE mass than the inner panel's (a node carries the FE mass nearest
it) and stand on the contact's front, the light, stiffly held contact node of §"Energy created in
S11" (`energy_probe` on the failing runs is the next step). Applied to covers too, it made C1
worse (Yaris 0.231 -> 0.367, Taurus 0.105 -> 0.205 m): a cover's few nodes are mostly its bolt
sites, and the outline's farthest points are its wrap's far ends; covers keep the weighted sample.

**Measured** (local; default as committed; park 1 s; S11 `crash_ref --runs 2`, runs 0 / 1;
before = `claude/fe-import` df29da3b5, park and C1 from §12.v, S11 from §12.w):

| model | rules failing before -> after | C1 p99 (m) | triangles (C9 band) | park (mm) | S11 crush (m) | restitution | created (J) |
|---|---|---|---|---|---|---|---|
| 2012 Camry | none -> none | 0.112 -> 0.112 | 262 -> 262 | (not run) | (not run) | | |
| 2010 Yaris | B3 C1 C9 -> B3 C1 C9 | 0.264 -> 0.235 | 151 -> 177 (191-335) | 4.0 -> 4.7 (a seat-bracket lump) | 0.734 -> 0.648 / 0.665 | 0.22 -> 0.25 / 0.25 | 0.02 -> 0 / 0 |
| 2001 Taurus | N3 N9 B3 Y1 -> N9 Y1 | 0.096 -> 0.100 | 228 -> 231 (223-392) | 6.2 -> 6.2 (`b50r`) | 0.945 -> 0.898 / 0.914 | 0.14 -> 0.13 / 0.13 | 0 -> 0 / 0 |
| 2020 Rogue | B3 C1 C9e -> B3 C1 C9e | 0.189 -> 0.189 | 214 -> 214 (210-369) | 3.1 -> 3.0 | 0.761 -> 0.752 / 0.768 | 0.20 -> 0.23 / 0.20 | 0 -> 0 / 0 |
| 2007 Silverado | N6 B3 C1 -> N6 B3 C1 | 0.733 -> 0.733 | 257 -> 255 | (not run) | | | |

Hard lint failures 0 on all three. The Yaris's crush and park moved with its classification (the
real hood a closure, the 23 kg beam in the body). Still open: Yaris B3 (`bpr0`, `bpr1`: its 6-node
rear cover, all six its bolts' nodes, 0 triangles) and C1/C9 (its covers' 9 and 6 nodes, 6 and 6
of them bolt nodes: 0 and 0 triangles); Rogue B3 (`bprs0c`, `bprs1`), C1 (rear cover 4
triangles, rear doors 0.21 m) and C9's edge (body); the Silverado's as §12.v.

### 12.v The body's bottom, the skin's share per part, C9's count by area (2026-11-29, `fe/skin5`)

**The body's bottom (C11, by construction).** `skin_surface::Outer`'s `.3`: per 1.5 cm column
the lowest point of the body's own shells (not glass or trim) with every other part taken
away, within 0.30 m of its own floor (its columns' 10th percentile), not over a wheel's well
(its tyre's radius and half width and 0.10 m). The voxel underside (`.2`) is the FE surface
seen from below with everything in place: the subframes, tank, exhaust and engine hide the
rails and the floor there, so the Camry's floor-level nodes stood 12-20 cm from any surface
the skin read. A floor or rail is the body's bottom whatever hangs under it, as the census's
shells are closed on their own nodes. The skin's node choice and patches read the bottom, and
`skin_snap` moves a body node within its 10 cm onto it (mount nodes stay: placement is free,
`deciding-tradeoffs` rule 7). Park drift unchanged (2.45, 4.03, 6.18, 3.04, 19.1 mm). Body
triangles facing down 28, 3, 1, 13, 2 → 68, 23, 18, 36, 23 (Camry, Yaris, Taurus, Rogue,
Silverado); body nodes on a triangle 36, 32, 36, 31, 54 → 54, 43, 47, 42, 68 %.

**The skin's share per part** (`budget::skin_share`, what each part's structure needs).
Measured (park 1 s, no paint): the body at 0.3 parked 7.0 mm (Yaris, a seat-bracket lump's
mount) and 16.2 mm (Taurus, a front skin node), at 0.25 297 mm (Taurus) and Y1 failed on the
Rogue, at 0.4 Y1 failed on four: the body keeps 0.2 (members first take up to 0.6, the fill
the rest). Doors at 0.3 gained no coverage (C1 the same to 1 mm) and moved the Taurus's Y5
from 0.44 to 0.50 (band 0.28-0.46): 0.2. Hood and lid 0.2. **A bumper cover is its skin:**
0.5, its structure keeping at least `bumper::COVER_LEAST` (6) nodes; at 1.0 (bolts only) the
covers, held by their skin nodes' holds alone, parked 170-860 mm off; with a least of 12 the
Camry's covers lost the nodes that carried C1 (0.110 → 0.166 m). A cover's outline (the edges
of its face's strips, `skin_surface::outline`) needs a node within 0.13 m, its inside 0.2 m,
and a cover fills its room. C1 p99: Camry 0.157 → 0.110 m (met), Yaris 0.754 → 0.357, Taurus
0.249 → 0.132, Rogue 0.206 → 0.194. **B2 by construction** (`skin_nodes::close_tetra`): a
skinned part's node in no beamed tetrahedron of its part gets one from its neighbours and the
part's nodes within 1.2 m, fewest new beams first (the Rogue's `bpr0`, `bpr1`, the
Silverado's `bs15r`, and the Yaris's rear cover once its skin took its share: B2 0 on all five).

**The ends pass stays at the front.** With the rear on (`FE_SKIN_ENDS=both`) the Camry's C1
went 0.110 → 0.209 m and the Rogue's 0.194 → 0.206 m (the rear end's nodes took the rear
cover's room from its outline); the Taurus 0.132 → 0.130.

**C9's count, corrected: the skinned area at the census's triangle area.** The census's
0.76-1.34 triangles a node holds where the nodes are the skin (88-97 % of a unibody shell's
nodes on a triangle, closed shells with inner faces). The converted cars' nodes are placed
members first with depth (§12.x, §12.z): the rails' upper rows, the cross members, the inner
pillars and wheelhouses are inside the outer surface and the bottom, 10-25 cm from both, and
an inner-face skin on them (C11's `dragCoef` 0 faces) is not built. On the five, with every
change above, 211-261 triangles sit on 372-438 colliding nodes (0.39-0.70 a node), while the
skin is 1.11-1.29 triangles a node on a triangle, inside the census's per-node range. A census
door's 20-29 triangles on 0.7 m² are its two faces (0.048-0.070 m² a triangle a face), the
body's p50 triangle 0.045-0.079 m² (`beamng-authoring-census.md` §4): one triangle size a face
across the census. So the band is the area the skin covers (every skinned part's outer
surface seen from the side or above, glass and trim standing in included, and the body's
bottom: `SkinReport::skinned_m2`) over that size, [A/0.079, A/0.045]
(`report::CENSUS_TRI_M2`); the per-node count stays a reported row. It is not looser where
the skin is thin: the Yaris (15.1 m², 146 triangles against 191-335) fails it, and the Taurus
and Rogue pass by one triangle.

| model | triangles (before → after) | triangles per colliding node | body nodes on a triangle | body triangles facing down | C1 p99 (m) | C9 count (area band) | C9 edge (m) | C12 | B2 | park (mm) |
|---|---|---|---|---|---|---|---|---|---|---|
| 2012 Camry | 218 → 261 | 0.70 | 36 → 54 % | 28 → 68 | 0.163 → 0.110 | 261 in 247-434 | 0.538 → 0.435 | 91.2 % | 0 → 0 | 2.4 → 2.5 |
| 2010 Yaris | 122 → 146 | 0.39 | 32 → 43 % | 3 → 23 | 0.638 → 0.357 | 146, band 191-335 | 0.504 → 0.510 | 90.0 % | 0 → 0 | 4.1 → 4.0 |
| 2001 Taurus | 202 → 224 | 0.52 | 36 → 47 % | 1 → 18 | 0.323 → 0.132 | 224 in 223-392 | 0.452 → 0.469 | 91.5 % | 0 → 0 | 6.1 → 6.2 |
| 2020 Rogue | 190 → 211 | 0.53 | 31 → 42 % | 13 → 36 | 0.236 → 0.194 | 211 in 210-369 | 0.569 → 0.567 | 90.8 % | 4 → 0 | 3.0 → 3.1 |
| 2007 Silverado | 244 → 255 | 0.58 | 54 → 68 % | 2 → 23 | 0.735 → 0.733 | 255 in 247-433 | 0.337 → 0.377 | 92.2 % | 1 → 0 | 19 → 19.1 |

Hard skin rules C2-C8: 0 on all five. Still open, and what blocks each: **C1** on the Yaris
(its hood's 31 nodes all at z -0.65 to -0.17, 14-20 cm under its panel, so its 0.7 m ahead has
no skin node and no triangle; its covers' 9 and 6 nodes by mass), the Taurus and Rogue (rear
doors, and rear covers of 11-12 nodes by mass on a 1.8 m wrap-round strip), the Silverado (the
frame's 2.6 m² seen from the side, 4 triangles on rails two nodes wide; the front cover's two
strips with one row of nodes each, the structure's 11 on its hidden brackets 10-20 cm off its
face); **C9 edge** on the Rogue (its body's 77 skin nodes over 5.6 m²); **C9 count** on the
Yaris (as C1). Each needs nodes on the outer surface where the structure places them inside.
The Taurus's rear cover now has 11 nodes against N3's 12 (its structure took 7 of its 6
units; the skin's last unit has no centre-plane place).

### 12.u Walls join within their own welds' gap (2026-11-29, `fe/frame`)

**The rule (by construction).** The summary (format 2) carries every weld between two parts
with the gap it spans (`welds.f32` / `welds.u32`, `fe-import.md` "The neutral summary"). A cut
joins two walls of different parts when they lie within `cut::DEFAULT_TOL` (4 mm), or when a
weld of that pair lies within `cut::WELD_THERE` (0.06 m) of where they meet and they lie within
that weld's own gap plus `WELD_MARGIN` (1 mm) (`CutIndex::join_tol`, used by every cut: the
members, the stations, the strengths). Links over `WELD_GAP_MAX` (30 mm: nodal rigid bodies
through spacers and bolts) join parts, not walls. Evidence: the decks' own weld lengths, node
pair to node pair (spot welds, p10 / p50 / p90 / max): Taurus 4.0 / 6.5 / 10.7 / 25.1 mm, Camry
2.6 / 4.5 / 9.3 / 18.8, Rogue 3.0 / 4.7 / 7.7 / 72.5 (one); weld beams: Camry 1.0 / 1.6 / 2.4 /
6.8, Rogue 1.2 / 1.7 / 2.8 / 8.8. One tolerance cannot hold both decks: the Taurus's flanges
stand 4-8 mm apart, the Camry's weld beams 1-3 mm. Tests: `welded_walls_close_a_cell_within_their_own_weld_gap`
(a hat 6 mm over its plate is one cell with its pair's welds there, none with another pair's,
welds 0.3 m away or welds spanning 4 mm), `the_summary_carries_each_welds_gap`, `selftest.py`
(every box car weld's gap as built, the weld files against the joins). `FE_WELD_JOIN=0`
measures without (4 mm only); `FE_MEMBER_TOL` stays a measurement.

**Measured** (format-2 summaries re-read from the decks, `fe_convert --coarse-only`, before =
the same binary with `FE_WELD_JOIN=0`; park and S11 (`crash_ref --runs 2`) on the Camry and
Taurus; local, not committed):

| model | failed rules before → after | Y1 judged stations | N9 | P16 (mm) | parked 1 s | S11 crush (m) / t max (ms) / restitution / created (J) |
|---|---|---|---|---|---|---|
| 2012 Camry | none → none | 0.89-1.13 → 0.88-1.13 | 0.196 → 0.196 | 1.52 → 1.52 | 2.49 mm (`b29l`) | 0.648, 0.669 / 61, 64 / 0.22, 0.17 / 0 |
| 2010 Yaris | B3 C1 C9 → B3 C1 C9 | 0.90-1.12 → 0.92-1.12 | 0.209 → 0.212 | 2.23 → 2.34 | - | - |
| 2001 Taurus | B3 N3 N9 Y1 → B3 C1 C9 N3 P16 Y1 | 0.48-1.05 → 0.74-1.06 | 0.240 → 0.181 | 2.29 → 2.72 | 10.17 → 10.17 mm (`bprs0r`, the rear cover) | 0.904, 0.923 / 82, 83 / 0.13 / 0 → 0.849, 0.873 / 91, 93 / 0.19 / 0 |
| 2020 Rogue | B3 C1 C9 → B3 C1 C9 | 0.87-1.13 → 0.83-1.18 | 0.205 → 0.211 | 2.24 → 2.24 | - | - |
| 2007 Silverado | B3 C1 N6 → B2 B3 C1 N6 | 0.91-1.04 → 0.90-1.06 | 0.218 → 0.196 | 1.76 → 1.53 | - | - |

The Camry's station table (z: ratio) before → after: 0.63: 0.91 → 0.88, 0.34: 0.92 → 0.91, 0.06:
0.97 → 0.96, -0.22 to -1.07 unchanged (0.99-1.01), -1.36: 0.91, -1.64: 0.95 → 0.96, -1.92:
0.93, -2.21: 0.96, -2.49: 0.98, -2.77: 0.98 → 0.97, -3.06: 0.89, -3.34: 1.02, -3.62: 1.13.

**The Taurus after.** Y1's low stations at -0.39 and -0.69 (0.48, 0.56: the rails' welded halves
read as strips) are 1.02 and 0.94; the one under the band is z -2.48 (0.74), where 298 of 572 kN
has no chord crossing within reach (`FE_CHORD_DEBUG`): the roof side rails' strips at the C
pillars (y 1.21-1.36, parts 73, 76, 92, 111, 114, 116, 161: 160 kN) and the rear floor pan's middle
(y 0.40, parts 49, 59, 150: 134 kN), more than 0.25 m from any body node. `chord_members` finds
15 cells it cannot chord (nodes on one side only within its reach: the front rails' tips at z
-0.16 to -0.04, the rear floor rails at z -0.48 to -0.56), none at -2.48. Placement, not
strength: the members first now take the Taurus body's nodes along its rails, and the roof
rails and the rear floor have none (C1 0.132 → 0.176 m and C9 fail for the same reason: the skin
nodes the members took). P16: the cradle (`lump_subframe`, 35.8 kg, carrying the 256 kg engine)
on two front mount clusters sags 2.72 mm against 2.29 (its links unchanged, Σk cos² 2.156e7 against
2.143e7: the carrier nodes' own walls on the moved body nodes). Not fixed in this round; the
park drift's worst node is the rear bumper cover (`bprs0r`, 10.2 mm, the same before and after:
the cover's own layout).

### 12.t Hubs carry what rides the wheel; a body on a ladder frame (2026-11-29, `fe/class2`)

**W8 (new, reported): a hub carries what rides its wheel.** A hub is a rigid frame of four
nodes, so whatever it carries moves with the wheel. Measured with the painted meshes and now
in the report (W8: each hub and lump group's largest reach of its FE parts from its own
nodes, and the parts past 0.3 m), the hubs carried parts reaching 0.9-1.4 m: anti-roll bars
spanning both wheels (Camry `1131_antiswaybar`, `807_antiswaybarrear`; Silverado
`mc-antiswaybar`), a cross link's rubber joined to both rear wheels (Camry
`735_susprodrubberR`), strut top mounts and link connectors bolted to the body (Camry
`27_struthousingdiskL`, `213_strutreartop`, `484_susprodconnector`), subframe bushing
sleeves and solids welded to the subframe (`784/785_susprodrigid1/2`, `664/665_subframerearsolid`),
and through the trim rule (trim goes to the group fewest joins away, a hub included) the
Taurus rear and Yaris front cross members and the Silverado drive shaft on its rear axle lump
(2.03 m). Why: the HUB_REACH limit (0.8 of the tyre radius) was applied to the wheel's
cylinder only; the suspension walk crossed bolts and welds into the carriers; trim had no
reach limit on a hub or a lump. The rule (`classify_gear`, `classify_parts::trim`): the walk
stops at a link's pivot: a part on the walk is the hub's only if it stays on its wheel's side
of the car (its box crosses the centre plane by at most 0.1 m) and is not fastened (spot
weld, weld beam, shared nodes, tied contact, nodal rigid body) to a sprung carrier (the body,
or another welded component of 5 kg, the subframe slot's least mass, that is not running
gear). Trim rides a hub only on its side within 0.9 m of the wheel's centre, a lump only with
its centroid in the lump's box grown by 0.3 m; other trim goes to the deformable groups fewest
joins away. Arms and links stay the hub's mass up to their pivots (as before; their joints are
the hub's links). Every part's mass still lands on one group or wheel (mass exact).

| model | hub kg before → after (FL, FR, RL, RR) | W6 share before → after (FE's own) | W8 hub reach before → after (m) |
|---|---|---|---|
| 2012 Camry | 42.4, 40.5, 42.0, 37.2 → 39.3, 34.0, 30.9, 30.5 | 16.4 → 14.7 % | 1.26, 0.48, 1.39, 0.54 → 0.47, 0.48, 0.54, 0.54 |
| 2010 Yaris | 37.9, 26.8, 13.6, 14.2 → 26.8, 26.8, 12.9, 13.5 | 14.8 → 14.7 % | 1.17, 0.42, 0.45, 0.45 → 0.42, 0.42, 0.45, 0.45 |
| 2001 Taurus | 36.9, 33.7, 25.7, 23.1 → 30.2, 30.6, 13.0, 13.0 | 13.1 → 11.3 % | 1.35, 0.39, 1.25, 0.63 → 0.38, 0.37, 0.59, 0.59 |
| 2020 Rogue | 37.9, 35.7, 32.8, 31.8 → 30.2, 30.5, 31.7, 31.3 | 12.9 → 12.2 % | 1.19, 0.82, 0.91, 0.60 → 0.48, 0.46, 0.61, 0.60 |
| 2007 Silverado | 68.3, 46.5, 29.9, 30.0 → 54.5, 46.5, 29.9, 30.0 | 13.9 → 13.3 % | 1.38, 0.50, 0.87, 0.87 → 0.49, 0.50, 0.87, 0.87 |

What still reaches past 0.3 m is arms, links and their pivot sleeves (0.30-0.61 m) and the
Silverado's rear leaf springs (0.70-0.87 m: a leaf runs from its hanger to its shackle). W6's
band is the FE model's own share (§12 above), met on all five.

**A body on a ladder frame (new class).** Decided from the data
(`classify_parts::{bed_test, body_on_frame}`, the report's `body_on_frame`): a frame group (a
second heavy long welded component under the body, as before) with the cab (the body group)
bolted to it, and a bed: a welded component bolted to the frame (joined to the frame's parts,
not the cab's), heavier than 0.12 of the cab (no closure), wide (0.6 of the car's width), long
(0.3 of the wheelbase), above the frame's centroid and behind the cab's rear end. The
Silverado's 145 kg of `bd-*` sheets (and what is joined to them) is one such component, bolted
to the rear rails at eight FE points; it was carried by the frame, so the frame had no node
near the bed floor and front wall. The bed is its own group (`bed`, node prefix `bd`), a
frame-class sheet structure: its nodes, beams, skin and sections are made as the frame's
(budget 6 kg a node, at least 30; members at the frame's 0.90 m bays); it hangs on the frame
alone by its own mounts (`hardware`: its FE bolt joins clustered within 0.2 m, each a named
break group `bed_mount_k` at the body mounts' 100/200 kN), never carries a hub's links
(`wheels`), and the tailgate (a closure as before) hinges on it. The cab's mounts hang on the
ladder frame, not on the bed. Silverado: body 155, frame 69 (from 82), bed 30 nodes. A bed
count band of its own (from its area, as the sheet parts' budget) needs `budget.rs`: proposed
to its owner, not applied.

**An asymmetric deck (reported).** `deck_notes`: a closure's part whose mirror twin (the same
name, the centroid mirrored within 3 cm) is carried by a non-closure group. Silverado:
`door_RR`'s twins (31.7 kg: `107-ob-doorinnerrearR`, `111-ob-doorouterrearR`,
`ob-reardoorinnerfrontR` and eight unnamed) are welded into the body: the deck has no left
rear door closure. Reported, not altered (the deck is the source).

**Waivers by node.** A waiver may name nodes or parts (`"at": ["bs16r"]`): it then covers its
rule only while every name the failing row lists is one of them and the row's count equals
its list (`rule_gate::named`), so one node's B3 never waives a B3 elsewhere on the model. A
waiver without `at` matches the rule's text as before.

### 12.s Covers at N5's floor, bolts on their face, the skin's mirror pairs (2026-11-29, `fe/cover2`)

**A cover's node floor is N5's 0.3 kg** (owner's decision, by the rulebook's own band; `bumper::COVER_NODE_KG`; `COVER_KG_LO` 0.5 stays only as the classification's least cover). A cover too light for N3's 19 at 0.3 kg keeps the floor and its count yields, recorded (Yaris front 4.6 kg: 15, rear 3.3 kg: 11). **Its bolt nodes stand on its face** (`nodes::bolt_on_face`: the cover's outer-face candidate nearest the FE join, within the 0.15 m hardware reach), so they serve as face nodes. **The skin's cap for a bumper** (`skin_surface::node_cap`) is its mass at 0.3 kg with no tenth off (it has no rigidifiers): with the tenth off the skin's need read 0 near the cover's count and the structure took all of it (Taurus rear cover 19 nodes, 0 triangles).

**The patch builder in mirror pairs** (`skin_mesh::patch_mirrored`): a symmetric part's triangles are taken with their images (both fit, else neither); one spanning the centre plane, its own image, or whose image is no candidate on its side's own FE surface goes alone. Built on each side's real surface: a mirrored left surface put the Silverado's body over its right rear door (its left twin is welded into the deck) and took that door from 19 to 7 triangles. Measured: no change to any of the five (the triangles left without an image, `SkinReport::unmirrored`: Camry body 6, Yaris 4, Taurus 4 and front cover 1, Rogue 1, Silverado 16) because they come from the sides' own surfaces and from the passes after the manifold (front closing, hole fill), which are not paired yet. The Taurus rear cover's one-sided piece is gone with the new counts.

**B3 on a skin node's holds** (`skin_nodes::hold`): while its holds spread under 0.03, the part's node on its side leaning most out of their plane. Yaris (`bpr0`, `bpr1`) and Rogue (`bprs0c`, `bprs1`) met with the new counts. Taurus `bprs4l/r` (its rear cover's wrap-round ends on the side wall, new with the larger count) still fail: every node of the cover within 1.2 m stands at their height. Tried and rejected: skipping such places in the skin's choice (in the loop: early places look flat with few nodes, Rogue trunk p99 0.080 -> 0.224, Yaris C1 0.122 -> 0.130; after the choice: N3 failed on three covers, the Yaris rear cover 0 triangles).

**The fill on the outer surface** (`nodes::fill_mask`, `FE_FILL_OUTER`, default `none`): `body` left Camry, Yaris, Taurus and Rogue node for node unchanged (their fill already stands on the outer surface, weighted 2x) and moved only the Silverado (body p99 0.203 -> 0.168 m, C9 edge 0.383 -> 0.358, B3 one node more); `covers` took the Taurus front cover's triangles 34 -> 0. Not adopted. The Taurus's and Rogue's C1 and C9 edge are their bodies' (Taurus body p99 0.294 m: the cells under the floor and behind the rear wheels; Rogue rear doors 0.21 m) and need nodes the members and mounts already place inside.

| model | rules failing (mine) before -> after | covers F/R nodes, triangles | triangles | C1 p99 (m) | C9 edge (m) | park 1 s (mm) | S11 crush (m) | restitution | created (J) |
|---|---|---|---|---|---|---|---|---|---|
| 2012 Camry | none -> none | 19/18, 17/13 -> 20/20, 25/20 | 262 -> 277 | 0.112 -> 0.118 | 0.435 | 2.50 | 0.649 / 0.663 | 0.17 / 0.17 | 0 / 0 |
| 2010 Yaris | B3 C1 C9 -> none | 9/6, 7/0 -> 15/11, 15/7 | 181 -> 196 | 0.235 -> 0.122 | 0.453 | 5.64 (a seat-bracket lump) | 0.676-0.723 (4) | 0.25-0.26 | 0 x4 |
| 2001 Taurus | C1 C9 C9e -> B3 C1 C9 C9e | 37/12, 31/11 -> 37/19, 34/14 | 200 -> 204 | 0.178 -> 0.176 | 0.551 | 5.37 (`b50r`) | 0.843 / 0.865 | 0.15 / 0.15 | 0 / 0 |
| 2020 Rogue | B3 C1 C9 C9e -> C1 C9e | 37/11, 40/4 -> 37/18, 40/19 | 210 -> 225 | 0.189 -> 0.163 | 0.567 | 3.02 | 0.760-0.787 (4) | 0.23-0.24 | 0 x4 |
| 2007 Silverado | B3 C1 -> B3 C1 | 22/-, 0 -> 22/-, 9 | 250 -> 259 | 0.733 | 0.383 | 29.1 (`fs8r`) | 0.702 / 0.721 | 0.14 / 0.14 | 0 / 0 |

Park and S11 are `fe_convert --park 1` and `crash_ref S11` on this branch only; the merged branch's own park was not re-run here (§12.u: Yaris 4.7, Taurus 6.2; §12.w: Silverado 12.7 mm), so the Yaris's and the Silverado's parks may have worsened and must be checked against a base build before merging. Closures on their outer face (`FE_PANEL_FACE=closures`) were not re-measured: the energy diagnosis (`energy_probe`) is not done.

### 12.t The Taurus's open members and its cradle (2026-11-29, `fe/taurus2`; measured, not adopted)

**Why the Taurus's station at z -2.48 is under Y1's band (0.74).** Its unchorded steel there
(`FE_CHORD_DEBUG=2` lists every piece and chord) is open steel, not closed cells: the roof side
rails at the C pillars are strips of 5-21 kN each (parts 73, 76, 92, 111, 114, 116, 161: about
75 kN a side within 0.23 x 0.14 m; their closed cell is 12-24 kN, under the members' 30 kN), and
the rear floor's middle is a 1.6 mm strip of 77 kN a side 0.16 m wide (parts 59, 150) with no
chord within `PIECE_REACH` (the nearest at 0.25-0.29 m). The member finder (`members::find`)
takes closed cells of 30 kN only, so neither has stations. N8 asks for both (a member's nodes
along it; a floor four across).

**The rule tried: open members.** At each cut along the car, the steel farther than
`PIECE_REACH` from every 30 kN closed cell, gathered within `members::OPEN_R` (0.125 m) of its
strongest piece, strongest first, is an open section when it totals 30 kN
(`members::open_sections`); open sections chain into open members as cells do (never into a
closed member) and take stations after the closed members. Test:
`a_roof_rail_is_a_member_through_its_pillar_junction` (a hat closed by its plate is one cell, its
strips no open member; open at the junction it is one open section of its own steel; a 0.4 mm
strip is a panel). `FE_OPEN_MEMBERS=1` turns it on.

**Why it is not adopted.** On the Taurus the open members take no node: the body's structure
count (132 units of 165) is spent on seeds alone, the hardware sites first (82 units: nine light
lumps' mounts 31 of them, the hinges, latches and bolts the rest) and the closed members after;
the farthest-point sample places nothing. Ranked after the closed members the open members fit
nowhere (the car is byte for byte the same); ranked before the closed members' ends (rulebook
§1 order: every member's inner stations, then the ends) Y1 falls to 0.68. Only with the light
lumps' mounts (not the engine, a subframe or a lump carrying or carried by another lump) seeded
after all members does the Taurus pass, and the Yaris's front seat frames then fail P16:

| model | base: failing; Y1; P16 | open members, light lumps' mounts after the members |
|---|---|---|
| 2012 Camry | none; 0.88-1.13; 1.52 mm | none; 0.87-1.13; 1.47 mm |
| 2010 Yaris | B3 C1 C9; 0.92-1.10; 2.35 mm | B3 C1 C9 **P16** (5.32 mm, `lseatfrontfloorbr313`); 0.91-1.12 |
| 2001 Taurus | C1 C9 P16 Y1; 0.74-1.06; 2.72 mm | **none**; 0.91-1.04; 2.08 mm |
| 2020 Rogue | B3 C1 C9; 0.83-1.18; 2.24 mm | B3 C1; 0.85-1.18; 2.02 mm |
| 2007 Silverado | B2 B3 C1 N6; 0.90-1.06; 1.53 mm | C1 **C9** N6; 0.88-1.10; 1.52 mm |

A light lump's seed kept first when no other seed lies within 0.25 m of its join (and the rest
after the members) leaves the Yaris at 5.32 mm and the Taurus failing Y1 (0.74): the seat frames
need their own nodes at their joins. Open: a priority between the light lumps' mounts and the
open members that holds both; or a count for the Taurus body's sites outside N2's structure share.

**The Taurus cradle (P16 2.72 mm at `lsubframe2`, its rear lower corner).** The FE model bolts
the cradle (`lump_subframe`, 35.8 kg) to the body only at the front rails (nodal rigid bodies at
z 0.59, x ±0.6: "BIW rail L/R O"); its rear rests on the engine's rear mount (rubber, x -0.3, z
-0.1), its left on the engine's left mount (the support I-beam, x 0.48, z 0.16), and on the
suspension (control-arm joints to the hubs at z 0.01 and 0.35, the anti-roll bar bushings at z
-0.27), which the coarse car's hubs do not reach (they hang on the body, `wheels.rs`). All its FE
mounts to groups are used (two body clusters, three engine clusters). The static solve split
(`FE_SAG_FIX`, measuring): carriers held 1.79 mm, the engine held 0.38 mm: the cradle's sag is
the engine's, whose rear left drops 2.0 mm. The engine's "body" mounts are its own bolted
accessories classified body (`f-mc-intakemanifold`, `mc-exhaustemanifold`, `MC - alternator
mount.1`, `MC - engine mount 0 support 1`: rigid bodies to `engine_solids`), so its links land on
body nodes the sample put on them in the engine bay (`b19l`/`b19r`, 1.4 kg, the cradle's centre
tie). With those four parts as the engine's trim (a hints file, measured only) P16 is 1.70 mm
with no code change (N6 then fails): a classification fix, `classify_parts.rs`. Mount carriers
chosen by mass (rulebook N10, 1.3 x the carrier's median) were measured and rejected: all twelve
nearest heavy Taurus 1.70 mm but Yaris 13.1 and Silverado 21.6 mm (heavy nodes far from the
join); the centre tie alone 3.14; the heavy ones among the twelve nearest 3.0.

**Tests.** `a_cradle_on_four_mounts_sags_under_the_limit` (`lump_sag::measure_k` on a cradle on
four rail mounts: the rigid sag equals W / Σ k cos²θ, the solve sags at least that and under 2.5
mm, and on its two front mounts alone more).

### 12.aa Parts bolted to a lump; hub links at the FE joins (2026-11-29, `fe/next2`; built, measured, off)

**Baseline of the merged branch** (`claude/fe-import-next` e5d62da79, `fe_convert --park 1`, the
fast profile; this replaces the per-branch figures above, which no merged build had):

| model | rules failing | parked 1 s (worst node) | P16 (largest) | Y1 judged |
|---|---|---|---|---|
| 2012 Camry | B2 (`bs9c`) | 1.44 mm (`lsubframefront12`) | 1.20 mm (engine) | 0.88-1.13 |
| 2010 Yaris | C1 0.178, C9 count 189 (191-335) | 1.78 mm (`hd5r`) | passes | passes |
| 2001 Taurus | B3 (`b7c`, `bprs4l`, `bprs4r`), C1 0.176, C9 count 203 (223-392), C9 edge 0.556 | 6.39 mm (`b51r`) | 1.17 mm (engine) | 0.76-1.07 |
| 2020 Rogue | N9 0.228, C1 0.192, C9 edge 0.544, Y1 0.88-1.37, P16 3.06 mm (engine) | 3.44 mm (`eng3`) | 3.06 mm | 0.88-1.37 |
| 2007 Silverado | N6 (6 over 5 cm), B2 (`b54r`), B3 (`bs16r`), C1 0.281, Y1 0.58-0.93 | 30.0 mm (`bds1l`, the bed's rear corner) | passes | 0.58-0.93 |

The Camry's zero failed rules no longer holds on the merged branch (B2 at one skin node).

**Parts bolted to a lump (`classify_parts::lump_bolts_on`, `FE_LUMP_BOLTS=1` or the hints' `"lump_bolts":
true`).** Evidence, the Taurus deck: `f-mc-intakemanifold`, `mc-exhaustemanifold`, `MC - alternator
mount.1`, `MC - engine mount 0 support 1`, `MC - engine support 1/2`, the oil and transaxle pans
are bolted (`rigid_body`) to `engine_solids` and joined to no body part; they were the body's
because the classification's step 4 joins a component to the body through any chain of joins
(the manifolds to the catalysts, the catalysts to the exhaust pipe, the pipe to the floor by a
`discrete` hanger spring). Three rules from the data, together:
1. a welded component bolted (`rigid_body`, `extra_nodes`) to a lump's solid (or to a compact heavy
   component) is that lump's own part, merged with every lump it is bolted to (the Taurus's
   alternator and A/C compressor join the engine through their brackets);
2. a component joined to the body or frame only by springs or joints is not the body's (the
   exhaust hangs on hangers; its mass is trim);
3. a lump hangs only on what its carrier holds (`hardware::fastened`: the carrier's own parts and
   trim welded, bolted or pinned to them), never on trim the carrier carries as mass.

What the rules remove, by the data (`FE_SAG_DEBUG` join clusters): the Taurus engine's body mounts
on its own manifolds (`b19l/r`, 1.4 kg) and the exhaust flanges; the Taurus cradle's two rear "body
mounts", which were its own anti-roll bar's bushings (the bar is joined to no body part: it was the
body's trim by the trim rule); the Silverado engine's mounts on its drive shaft (`mc-driveshaft`,
frame trim) and exhaust (`mc-exhaust-body`). What is left is the deck's: the Taurus engine on its
right mount (`MC - engine mount 0` on the shock housing) and three cradle mounts, the cradle bolted
to the body at its front only (12.t: its rear rests on the lower arms, which pivot on it); the
Silverado engine on its two front mounts and the transmission mount.

| model (on) | rules failing | parked 1 s | P16 |
|---|---|---|---|
| 2012 Camry | B2 (`bs7c`) | 1.24 mm | passes |
| 2010 Yaris | B2 (`bs3c`), P16 | 6.60 mm (`lseatfrontfoambot24`) | 6.55 mm (a seat foam lump on two sites) |
| 2001 Taurus | B3 (`b9c`, `bprs4l/r`), C9 count 218, C9 edge 0.545, P16 | 5.51 mm (`lsubframe4`) | 6.53 mm (cradle; carriers held 5.25, engine held 0.45) |
| 2020 Rogue | C1 0.192, P16 | 6.11 mm (`bs8c`) | 2.65 mm (engine) |
| 2007 Silverado | N6, B2 (`b54l/r`), B3 (`f7r`, `dfl3/r`), C1, C9 edge 0.352, Y1 0.58-1.01, P16 | 34.7 mm (`bds1l`) | 5.51 mm (engine: rigid 1.65 mm on its three mounts' 5e5 N/m beams) |

N6 on the Taurus passes with all three rules (one body node, `b44c`, 5.9 cm off its surface, with
rule 1 alone: the node the body's sample had put on the manifold moved). Not adopted: P16 fails on
three models once the false mounts are gone, and the parks of the Yaris, Rogue and Silverado get
worse. The P16 failures are true: what holds those lumps in the decks is not built.
- **Taurus cradle**: the deck holds its rear on the lower control arms (`MC - a-arm_tube` to
  `f-mech-controlarm-brkt-right`, joints at x ±0.41, z 0.01 and 0.35) and the tie rods, which the
  coarse car's hubs do not reach (a lump is no hub carrier). Tried (`FE_HUB_CRADLE=1` with
  `FE_HUB_JOINS=1`): the front hubs' links on the cradle's nodes, P16 3.32 mm (engine), parked
  9.5 mm at `lsubframe2`: a lump's eight nodes stand at ± its second moments, not at the arms'
  pivots, so the links to them lie flat. Needs the cradle as a subframe with nodes at its pivots.
- **Silverado engine**: its three mounts are the deck's; the sag is the mount beams' 5e5 N/m (rigid
  1.65 mm of 402 kg) and the engine's pitch about them. The rubber's rate is the rulebook's (P8 is
  BOUNDED 32,000 N/m; §"Deviations"), not the deck's: the deck's mount solids (Blatz-Ko rubber) give
  the rate, not read yet.
- **Yaris seat**: the seat rails now belong to their seat frames; the foam lump hangs on two sites.

**Hub links at the FE joins (`wheels::fe_mounts`, `FE_HUB_JOINS=1`).** Each hub's FE joins to a
carrier part (its own parts or trim held fast, `hardware::fastened`, pins counted: a leaf spring's
hanger tube is pinned to the frame's bracket), clustered within 0.15 m; when they stand both 0.3 m
ahead of and behind the wheel's centre, each join's nearest carrier node (and the next nearest
while under four) is the hub's link pool, reach 1.2 m, and the joins seed the sheet carrier. A
strut top alone, or bushings on one side, keeps the fixed layout (on the Taurus front, links only
at the strut tops parked 143 mm off). Silverado: the rear links land on `f7l` (z -2.69, the front
hanger) and `f15l`/`f16l` (z -4.48/-4.24, the shackle) as the deck joins them, and the bed's and
tailgate's rear rise further (parked 42.1 mm at `tk4r`, against 30.0 at `bds1l` with links within
0.9 m of the axle; the Camry, whose hub joins do not span its wheels, is byte for byte unchanged): the rear's rise is not the support points but the frame's and bed's own
bending (12.t: the ladder's rails give the lattice little depth). Not adopted.

### 12.ab The cabin holds at its collapse force; rule Y5 by the force that reaches it (2026-11-29, `fe/cabinfix`)

The diagnosis (`fe-import-cabin.md`, fault b1): every member, the cabin's too, yielded at its
section's mean crush force P_m, the plateau of a member already folding, about a third of the
force at which it starts to fold. Right for the crush members, whose job is to fold; wrong for
the cabin, which must not start to fold.

**Which members crush and which hold (by rule, from the FE parts).** A member holds when it lies
between the firewall and the rear bulkhead; every other member crushes
(`strength_cabin::CabinBounds`). Each boundary is the area-weighted centroid z of the body's
largest steel panel lying across the car: its normal within 45° of the car's axis, at least
0.4 of the car's width across, 0.3 m tall and 0.1 m² of steel (a dash panel, a seat-back
panel, a cab's back wall; not a floor's kick-up) that fills at least 0.3 of its outline seen
along the car (2026-12-29: a roll hoop's tube fills 0.2, and had been taken for the rear bulkhead,
which left the whole tail at P_m). The firewall is the largest such panel
between the front axle and mid-wheelbase, the rear bulkhead the largest between mid-wheelbase
and 0.3 m behind the rear axle. With no such panel the boundary is the zones' own
(`connect::zone_at`: front axle - 0.45 m, rear axle + 0.2 m), and the report says so. A cut
across the car takes the measure of its own z; a chord's own cuts (pillars, cross members) that
of the chord's middle. On the five: the firewall is found on all five (their firewall parts,
0.27-0.38 m behind the front axle); the rear bulkhead on the Silverado (the cab's back wall);
the four cars fall back to rear axle + 0.2 m (no body panel at least 0.3 m tall across the car
there: their seat-back panels are not in the body's steel or are lower). `zone_at` itself is
unchanged (it sets the crash zones in `crash.json` and the placeholder yields).

**A holding member's force (`strength::Measure::Collapse`).**

- A closed cell in compression: σ_y Σ b ρ(b) t over its flat walls (runs split where a wall
  turns more than 30°, a closed wall read from a corner), ρ Winter's effective-width ratio with
  both edges supported (every wall of a closed cell ends at a corner), the corners as their
  walls' ends (`strength::cell_collapse`). The box car's sill (100 x 150 mm, 1.5 mm): 94.8 kN
  against its P_m 39.9 kN (2.4 x).
- In bending: where the chords sharing a cell cross it a truss depth h of at least 3 cm apart
  (the placement's lower and upper node rows), the cell carries 2 M_p / h for their couple,
  M_p = Σ σ_y t |s - s₀| dl about the plastic neutral axis normal to the chords' separation
  (eight directions, the nearest taken), at least the axial collapse and never above the cell's
  squash load σ_y A (`strength::Piece::force_for`). Each chord gets its share as before
  (F / Σ|cos|): no beam above its own steel, the station sums equal the real sections at the
  new measure (Y1 is judged that way).
- An open wall (a strip): Winter's strip as before, with an outstanding flange's coefficient
  (k_σ 0.43, EN 1993-1-5 §4.4 table 4.2, ρ = (λ - 0.188)/λ²) on a run with a free edge: an
  open wall's end that meets no other wall in the cut, nor any steel the cut's part mask left
  out, nor the window's edge (`strength::free_ends`).
- Crush members keep P_m for cells and both-edges-supported strips (their values unchanged
  byte for byte: `FE_CABIN_MEASURE=crush` gives the old yields, for measuring only).

**Tension (fault b2).** The Y5 measurements used `beamDeform` for both directions.
A two-way NORMAL JBeam can now specify `rubbleTensionYield` as a positive finite number in
newtons. Use the tensile proof load σ_y A where the full section carries tension while
`beamDeform` describes a lower buckling load in compression. The explicit solver keeps these
thresholds separate on load reversal. Omitting the key preserves the symmetric initial yield.
The shared `beamStrength` still limits both directions. `rubbleBreakAtExpansion` still acts on
plastic extension from the spawn rest length. This uses the ordinary CPU and GPU beam fields
(see `jbeam_tension.rs` for CPU controls). Adding `rubbleCrushPlateau` instead selects the
separate CPU-only law in `explicit_crush.rs`, which retains its own tensile setting.

**Rule Y5, rewritten.** The changed band (each model's own real ratio x 0.75-1.25) is reverted:
on mean crush forces the real ratio came out 0.28-1.21 only because the cabin was measured by a
folding member's plateau. The check now says what Y5 means (`strength_cabin::y5`): every cabin
station's capacity (Σ yield·cos of the body's and frame's beams crossing it, plus each closed
door through its hinges and latch: the least of the door's own beams there, its hinges' and its
latch's Σ min(yield, break)·cos) is at least 1.25 x the front's peak crush force (the most the
stations ahead of the firewall carry) x the share of the car's mass behind the station (the
force that decelerates that mass while the front crushes). Y1's station table is computed with
each member at its own measure. Evidence for 1.25 and the force: the diagnosis's §3; the real
Camry's tests peaked at 829-916 kN with about 0.7 of the mass behind the cabin's front and its
cell did not fold.

| model | firewall z (m) / rear bound | Y5 (least cabin station / force reaching it) | Y1 before → after | rules failing before → after |
|---|---|---|---|---|
| Camry | -0.35 / zone fallback | 4.07 (1,472 kN at z -0.51) | 0.88-1.13 → 0.88-1.13 | B2 → B2 |
| Yaris | -0.23 / zone fallback | 2.62 | 0.93-1.08 → 0.91-1.09 | C1 C9 → C1 C9 |
| Taurus | -0.37 / zone fallback | 1.94 | 0.76-1.07 → 0.82-1.07 | B3 C1 C9 C9 → the same |
| Rogue | -0.27 / zone fallback | 2.65 | 0.88-1.37 → 0.86-1.37 (fails) | N9 C1 C9 Y1 P16 → the same |
| Silverado | -0.38 / cab back wall | **0.83, fails** (487 kN at z -0.49; real sections there 1,088 kN) | 0.58-0.93 → 0.39-0.93 (fails) | N6 B2 B3 C1 Y1 → N6 B2 B3 C1 Y1 **Y5** |

The Silverado fails Y5 with its coarse car, not its steel: the station behind its firewall
carries 487 kN where its real sections hold 1,088 kN, the members there have no chords (114
members with no node pair, Y1's own placement fault). It is reported failing, not adjusted.
Its Y1 floor fell 0.58 → 0.39 for the same reason: the unchorded steel counts at its collapse
force too. Parked drift unchanged on four (1.44, 1.78, 6.36, 3.43 mm), Silverado 30.0 → 23.5 mm;
the fit's worst ω·h and Σk/m unchanged (yields do not change stiffness).

S11 (56 km/h full-width wall, CPU reference, 4 runs; crush m, time of maximum crush ms,
restitution; 0 J created in every run before and after):

| model | crush before → after | t max | restitution | cabin bent |
|---|---|---|---|---|
| Camry | 0.60-0.63 → 0.59-0.62 | 56-57 → 54-55 | 0.14-0.15 → 0.18-0.19 | 0.32-0.33 → 0.21-0.23 |
| Yaris | 0.66-0.70 → 0.64-0.67 | 74-77 → 73-75 | 0.24-0.26 → 0.25-0.26 | 0.36-0.37 → 0.30 |
| Taurus | 0.87-0.91 → 0.85-0.88 | 78-80 → 76-77 | 0.18-0.20 → 0.19-0.21 | 0.41-0.42 → 0.36-0.37 |
| Rogue | 0.76-0.79 → 0.73-0.76 | 55-56 → 54-56 | 0.18 → 0.21-0.22 | 0.39-0.42 → 0.30-0.33 |
| Silverado | 0.79-0.84 → 0.76-0.80 | 76-77 → 74-75 | 0.15-0.17 → 0.17-0.19 | 0.35-0.36 → 0.32-0.34 |

The Camry at the tests' mass (1,663 kg, 2 runs) against NHTSA 8545 / 7520 (0.663 / 0.685 m,
71 / 76 ms, 0.095 / 0.057): before 0.621 / 0.641 m, 76.0 / 75.5 ms, 0.17 / 0.16; after
0.592 / 0.611 m, 69.0 / 70.5 ms, 0.19 / 0.19. The cabin no longer takes its part of the crush, so
the total crush is 2-4 cm less, the stop 2-6 ms sooner and the rebound larger (less energy lost
in the cell); the front's plastic work (ahead of the firewall, `fe_cabin`) rises 1-4 kJ (Camry 77.5 → 79.2, Rogue 76.6 → 80.4 kJ) while the cabin's falls (Camry 19.6 → 11.9, Rogue 33.2 → 23.1 kJ). Crush
moves away from the tests; nothing was tuned toward them.

### 12.ac B2 kept by B4's trim; the side frame as trusses (2026-11-30, `fe/sideframe`; side frame built, measured, off)

**B2 (fixed, by construction).** The 2012 Camry's `bs9c` (a centre-plane skin node) and the
Silverado's `b54r` had their tetrahedra from `skin_nodes::close_tetra`; `connect::trim_degree`
(B4's cap, later) checked only a trimmed brace's own ends, and the brace was an edge of their only
tetrahedron. The trim now keeps every common neighbour's tetrahedron. Camry: no failed rule again;
Silverado: B2 gone. Tested on a lattice whose brace closes a node's only tetrahedron.

**The side frame (§1 "The side frame"; `reduce::Options::side_frame`, `FE_SIDE_FRAME=1`).**
Found on all five (sill 0.16-0.17 m deep, B-pillar 0.15-0.18, A-pillar 0.23-0.25, roof rail
0.08-0.13; the Taurus's B-pillar and the Yaris's A-pillar are not closed cells of 30 kN in
enough cuts to chain). Measured with `fe_cabin` (S11, CPU reference, run 0, model's mass), door
opening at the belt, peak / residual (mm), doors on → doors removed:

| model | off (B2 fix only) | on, side frame before the members (`sf3`) | on, after the members (`sf4`, as built) |
|---|---|---|---|
| Camry | 52 / 7 → 107 / 48 | 48 / 3 → 165 / 34 | unchanged (no room: 5, 2, 4, 5 nodes a side are the members' own) |
| Yaris | 133 / 64 → 269 / 172 | 216 / 121 → 337 / 257 (crush 0.49 → 0.60 m) | unchanged |
| Taurus | 53 / 0 → 403 / 358 | 237 / 178 → 651 / 552 (crush 0.65 → 0.69 m) | unchanged |
| Rogue | 175 / 52 → 478 / 327 | 100 / 37 → 392 / 252 | 144 / 45 → 475 / 349 |
| Silverado | 63 / 24 → 159 / 11 | 28 / 11 → 155 / 86 (crush 0.55 → 0.65 m, t max 72 → 145 ms) | 25 / 8 → 187 / 145 (the same crush) |

Rules failing, off → sf3: Camry none → C1 (0.186 m); Yaris C1 C9 → C1; Taurus B3 C1 C9 C9 →
B3 C9 C9; Rogue N9 C1 C9 Y1 P16 → C1 C9 Y1 P16; Silverado N6 B3 C1 Y1 Y5 → N6 C1 C9 Y1 Y5.

Why it does not meet the check (doors removed within 2 x doors on, on no model): the body's count
is at N2's top (165, its nodes 4.0-4.5 kg) and is spent: the mounts, the members' 0.6 share and the
skin's 0.2 leave the Camry about 13 fill nodes. Placed before the members, the side frame's 30-34
nodes a side take the front members' stations and the floor's and roof's fill (the Yaris and Taurus
crush 4-11 cm more, the floor's and roof's plastic work doubles); placed after them (the brief's
priority: fill gives way, member nodes do not) it has no room on three models. Measured, not
adopted; off by default. What it needs, for the owner: a count for the side frame on top of N2's
band (about 30 nodes, 15 a side: sill 9-11, B-pillar 6, A-pillar 6), i.e. N2's band raised with
this evidence (the generated sedan's sill alone is 18 nodes a side), or the members' share lowered
where the front's stations allow it; the doors-removed gap also needs the joints' gussets to carry
moment, which their structure beams' strength from the joint panel's cut may not (not measured).

### 12.ad Where the body's nodes go; light lumps as mass (P17); the side frame's room (2026-11-30, `fe/budget2`; both built, measured, OFF)

**Where the body's nodes go** (`reduce::node_use`, the report's `node_use`, `FE_NODE_USE=1`;
units, an off-centre node and its image two; the seeds the placement took, in its order):

| model (body count = structure + skin) | hinges, latches, bumper bolts | lump and subframe mounts | hub links | members | fill |
|---|---|---|---|---|---|
| Camry 165 = 132 + 33 | 10, 6, 18 | 21: subframe_R 6, engine 3, cradle 4, battery (20.8 kg) 4, tank (13.3) 2, rack (9.6) 2 | 2 | 75 (11 members: rear floor support 18, B-pillar lower 10, rear bumper bracket 10, roof rail 10, B-pillar inner 6, rear mid rail 6, tunnel 5, ...) | 0 |
| Yaris 148 = 120 + 29 (N5's floor) | 14, 7, 18 | 29: subframes 6, engine 8, seat foam (46.4) 7, seat brackets (22.4, 22.0) 8 | 10 | 42 (rocker 14, floor 12, rear rail 8, roof rail 8) | 0 |
| Taurus 165 = 132 + 33 | 12, 6, 18 | 46: engine 6, seat frame (78.9) 8, HVAC (42.0) 12, cradle 4, battery (20.0) 6, heater (11.6) 5, compressor (14.3) 2, cushion (8.0) 3 | 10 | 40 (rear rail 14, floor extension 8, rail 6, upper rail 6, A-pillar lower 6) | 0 |
| Rogue 157 = 126 + 31 | 10, 6, 23 | 49: subframe_R 6, engine 6, seat (86.2) 11, battery (61.4) 4, cradle (28.9) 8, tank (16.2) 6, rear seat legs (20.8) 8 | 8 | 30 | 0 |
| Silverado cab 155 = 124 + 31 | 8, 5, 8 (+ 8 its own mounts on the frame) | 10: battery (17.9) 4, pump (12.7) 2, IP airbag bracket (8.4) 4 | 0 | 38 | 47 |

On four models the structure is all seeds: no fill, and the members' own seeds are cut by the
count before their 0.6 share (the Camry's 99 kept, 75 placed).

**The light lumps (P17), the threshold and its evidence.** The five decks' lumps (with their
trim) fall into two sets with a gap between 22.4 and 28.9 kg: under it batteries (14.4-20.8 kg),
empty fuel tanks (13.3-16.2), a steering rack (9.6), an alternator, an A/C compressor, a heater
core and a pump (11.6-14.3), seat brackets and rear seat legs (20.8-22.4), a radiator (11.0), a
seat cushion and an airbag bracket (8.0-8.4); over it engines with their transmissions
(148-457), cradles (28.9-53.4), seats with their foam (46-86), the HVAC module (42), a 61 kg
battery that is ballast (Rogue). The study's cars give their own nodes to the engine, the
transmission, the differential, the exhaust, the fuel tank (38-76 kg with fuel), the radiator
(5-14 kg) and the subframes, and carry batteries, accessories and up to 80 kg of dash ballast as
node weight (study §2.3, §3: no battery, alternator, compressor or heater part has nodes; dash
ballast nodes 13-15 kg). Threshold 25 kg: in the gap; at 25 kg over two carrier nodes or more a
lump adds at most 12.5 kg a node, within the study's heaviest shell nodes. By kind: the engine
and transmission stay (their block is the stack-up's end); cradles stay (they carry the hubs'
arms and the engine's mounts: none is under 25 kg); a fuel tank stays only when the deck joins it
to the body (the Camry's and the Rogue's sit in straps with no FE join: they keep their
clusters; empty, 13-16 kg, between the axles, they are out of both crush zones); a radiator pack,
a battery or an accessory ahead of the engine's front face and overlapping it across and in height
stays a lump whatever its mass (the front crushes it against the block: the Silverado's radiator,
the Taurus's battery and A/C compressor); seats: their brackets and legs (21-22 kg, steel bolted
to the floor) ride, their cushions with foam (46-86 kg) stay lumps on their mounts.

Built (`classify_parts::ride_light`, after the trim; `mass::ride`: the carrier nodes nearest the
FE joins and the lump's centre, weights w ≥ 0 with Σ w = M, Σ w p = M c, the least second moment
about c, an LP solved on every four candidates; added after the mirror pairs' means, so a battery
on one side keeps its centre; N5's count band counts the part's own mass). Riding, 25 kg: Camry
battery (4 nodes, the heaviest +12.1 kg) and rack (on the cradle); Yaris four seat brackets and the
battery; Taurus alternator and cushion, heater on the HVAC; Rogue rear seat legs; Silverado
battery, IP bracket, steering cylinder (frame), pump (on the engine). Mass and centre of mass
exact (0.000 mm); the inertia each adds is at most 1.2 % of the car's about one axis (Yaris rear
seat brackets, zz), under 0.6 % elsewhere. P15 passes on all five (least 8.3-28.7), P16 as
before or lower (Camry 1.20 → 0.99 mm, Yaris 0.61 → 0.49, Taurus 1.17 → 1.16, Rogue 3.06 → 3.06
fails as before, Silverado 2.01 → 1.57), N6 as before (Silverado 6 → 7 nodes over 5 cm, fails as
before). The Yaris's seat frames: their brackets ride, the foam lumps hang on the body at the
brackets' joins (7 → 14 units), parked 1.78 → 1.28 mm. Rules failing: Camry none → none; Yaris
C1 C9 → C1; Taurus B3 C1 C9 C9 → B3 C1 C9; Rogue N9 C1 C9 Y1 P16 → N9 C1 Y1 P16; Silverado
N6 B3 C1 Y1 Y5 → N6 C1 C9 (edge 0.350) Y1 and B12 at 6.9 % (the lumps' stops were its share),
7.2 % with the engine's stops topped up to P8's 50 (`hardware::support_share`, only when lumps
ride). Parked 1 s: 1.44, 1.78, 6.36, 3.43, 22.8 mm → 1.30, 1.28, 3.84, 3.17, 29.6 mm (the
Silverado's at the bed's rear corner, §12.t: its frame's placement moved).

**Not adopted: it creates energy** (deciding-tradeoffs rule 1). S11, CPU reference, crash_ref
(Camry 4 runs, the others 2), base → riding at 25 kg:

| model | crush (m) | t max (ms) | restitution | energy created (J) |
|---|---|---|---|---|
| Camry | 0.585-0.616 → 0.577-0.603 | 53.9-54.7 → 55.6-56.6 | 0.174-0.185 → 0.260-0.265 | 0 → 0-21.3 |
| Yaris | 0.651-0.669 → 0.626-0.640 | 73.8-74.9 → 68.6-68.7 | 0.254-0.255 → 0.289-0.290 | 0 → 0 |
| Taurus | 0.865-0.883 → 0.868-0.885 | 76.0-77.0 → 75.5-76.0 | 0.193-0.198 → 0.172-0.181 | 0 → 0 |
| Rogue | 0.747-0.762 → 0.715-0.728 | 54.4-54.9 → 52.9-53.5 | 0.213-0.215 → 0.191-0.196 | 0 → 0 |
| Silverado | 0.765-0.782 → 0.765-0.787 | 71.2-71.5 → 85.4-85.5 | 0.218-0.227 → 0.122-0.132 | 0 → 0 |

The Camry at the tests' 1,663 kg: 0.589 / 0.609 m, 69.5 / 71.5 ms, 0.21 / 0.20 → 0.577 / 0.593 m,
62.0 / 63.5 ms, 0.26 / 0.25 (NHTSA 8545 / 7520: 0.663 / 0.685 m, 71 / 76 ms, 0.095 / 0.057).
Isolated: the engine stops' top-up alone creates 1.3 J in one Camry run (restitution
0.190-0.193); riding without it 0-27.5 J (0.258-0.265); spread evenly over 6 nodes (the heaviest
+7.2 kg, `FE_RIDE_SPREAD=even`) 0-24.1 J: the distribution is not the cause; at 15 kg (the battery
keeps its cluster, the rack rides) 0 J but restitution 0.202-0.251. The Silverado's timing moves
with its battery and steering cylinder riding (at 15 kg, 70.7 ms, 0.21-0.22). Not traced: what the
battery's cluster on its two mounts did in the Camry's crash that its mass on four body nodes does
not (`energy_probe` next). Off by default (`"light_lumps": true` in a hints file,
`FE_LIGHT_LUMPS=1` or `FE_LIGHT_LUMP_KG` turn it on); with it off every model's car is byte for
byte the base branch's.

**What it frees, and the side frame's room.** Riding frees Camry 6 units, Yaris 1 (the foam lumps
take 7 of the brackets' 8), Taurus 8, Rogue 8, Silverado 8 on the cab and 2 on the frame. The side
frame placed after the other members (member seeds on its sections left to its rows) wants, in
units: Camry 28 (sill and A-pillar found), Yaris 50, Taurus 62, Rogue 60, Silverado 60; it gets
(light lumps riding) 0, 0, 12 (sill), 0 and 40: **short by 28, 50, 50, 60 and 20.** Even fully
freed, the room is the members' (cut by the count already). No allowance on top of N2: the
evidence is against one. The study's shells spend about 34 of their 131 on sills and pillars
within 118-138 (sills 5 rows × bottom and top, 20; A-pillar bases, middles and tops 6; B- and
C-pillar belts and tops 8; §3 table), and the generated sedan's 139-node shell carries an 18-node
sill a side within N2: both fit the side frame by spending less elsewhere. Where a converted body
spends what those shells do not: bumper bolts 8-23 units (the study's bumpers land on 4 crash-box
nodes), lump mounts 10-49, a separate skin share of 29-33 surface nodes (the study's shells skin
their structure nodes). Those are the levers, each its own decision.

**The check** (`fe_cabin`, S11, CPU reference, run 0, the model's mass; door opening at the belt,
driver's side, peak / residual mm, doors on → removed): base; light lumps (`ll`); light lumps and
the side frame (`llsf2`):

| model | base | ll | llsf2 |
|---|---|---|---|
| Camry | 52 / 7 → 107 / 48 | 55 / 14 → 172 / 70 | 59 / 14 → 423 / 350 |
| Yaris | 133 / 64 → 269 / 172 | 94 / 54 → 174 / 118 | 123 / 71 → 228 / 167 |
| Taurus | 53 / 0 → 403 / 358 | -65 / -28 → 352 / 305 | 39 / -11 → 206 / 172 |
| Rogue | 175 / 52 → 478 / 327 | 27 / 6 → 95 / 22 | 27 / 5 → 105 / 25 |
| Silverado | 63 / 24 → 159 / 11 | 32 / 9 → 161 / 98 | 23 / -5 → 158 / 70 |

Doors removed within 2 x doors on: nowhere in `llsf2` (the Yaris's peak 1.85 x, its residual
2.35 x). The cabin, doors on: toe pan rearward, toe pan upward, dash rearward (peak / residual
mm); cabin plastic kJ (of all); cabin beams bent; base / ll / llsf2:

| model | toe back | toe up | dash back | cabin kJ | bent |
|---|---|---|---|---|---|
| Camry | 88/10, 89/21, 108/29 | 187/39, 179/46, 179/57 | 85/17, 88/35, 160/56 | 12.1 (106), 11.0 (108), 9.8 (110) | 0.33, 0.32, 0.34 |
| Yaris | 125/47, 90/33, 102/42 | 171/116, 181/121, 191/143 | 319/230, 92/19, 98/44 | 16.4 (94), 13.7 (92), 12.5 (94) | 0.31, 0.31, 0.30 |
| Taurus | 111/51, 91/35, 95/53 | 226/71, 274/182, 325/97 | 106/48, 93/35, 104/31 | 22.0 (139), 20.4 (134), 22.6 (140) | 0.52, 0.49, 0.47 |
| Rogue | 106/22, 155/45, 155/58 | 79/37, 131/44, 127/48 | 81/20, -38/-20, -44/-20 | 23.1 (136), 18.5 (135), 18.3 (135) | 0.29, 0.23, 0.22 |
| Silverado | 124/10, 93/43, 36/17 | 194/157, 149/95, 163/-2 | 103/32, 43/24, 77/41 | 46.4 (176), 43.4 (180), 40.1 (178) | 0.31, 0.31, 0.30 |

The gauges are the coarse car's nodes, so a placement change moves
them (the Rogue's belt gauge 175 → 27 mm with the light lumps alone). With the side frame on, the
Silverado parks 481 mm off (`bds1l`, the bed) and a Taurus S11 run created 57 J. **The side frame
stays off**: the check is not met on any model, it worsens the Camry's doors-removed opening 4 x,
and it breaks the Silverado's park.


### 12.ae Energy created in S11, a step at a time: two mechanisms, neither the conversion's to cure (2026-11-30, `fe/energy`; measured, nothing adopted)

**How it was measured.** `energy_probe` now steps S11 with the solver's ledger and three
energies after every step (2 kHz): the crash metric's own sum (`all.energy_gain_j`'s, through
the crash suite's `Recorder`, fed every step and every 4 ms as the report is); nodes and beams
plus the raycast wheels **as the drive pass holds them** (a suspension spring only on a wheel
on the ground, an anti-roll bar only with both wheels down, spin); and that energy
**synchronised** (kinetic energy at the mean of the velocities around a sample's positions:
the solver steps kick then drift, so the plain sum carries the explicit step's own exchange
between kinetic and stored energy, tens of J on a node at ω·h 1.6, which no force creates).
The synchronised rise is the one that says energy was created. Two faults in the plain
per-step sums were found on the way and are reported, not used: the crash metric's wheel sum
casts each ray to the ground whatever its length, so it counts an anti-roll bar on a wheel
hanging off the ground (+75-89 J in every default Silverado run at 254-264 ms, +23.7 J in a
Rogue run, while the drive pass applies no such force); and the ledger's `w_contact_shift` is
the position step's first-order term (−F·δ), which reads −21 J in the step where a hood node's
70 mm shift stored +680 J.

**The cars, four S11 runs each** (synchronised energy, per step: the run's running gain and
its worst single step, J; the crash report's 4 ms value beside it):

| car | 4 ms (J) | per step, worst run (J) | worst single step | what |
|---|---|---|---|---|
| Camry, default | 0 0 0 0 | 0 | 0 | nothing |
| Yaris, default | 0 0 0 0 | 15.2 (run 3) | 15.2 at 440.5 ms | position step, door node `dfl0` |
| Taurus, default | 0 0 0 0 | 21.7 (run 2) | 21.7 at 220.0 ms | position step, front cover nodes (0.20-0.48 kg) |
| Rogue, default | 0 0 0 0 | 0 | 0 | nothing (the metric's 23.7 J is its hanging-wheel bar) |
| Silverado, default | 0 0 0 0 | 7.6 (run 0) | 7.6 at 411.5 ms | (not traced; the metric's 75-89 J is its hanging-wheel bar) |
| Camry, light lumps (`FE_LIGHT_LUMPS=1`) | 0 0 21.3 0 | 21.6-24.7 in **every** run | 24.7 at 408.5 ms | the anti-roll bar switching on |
| Yaris, closures on face (`FE_PANEL_FACE=closures`) | 0 0 0 0 | 13.2 (run 1), 21.6 (run 2) | 21.6 at 211 ms | position step, hood node |
| Rogue, closures on face | 0 0 0 0 | 659.7 (run 3) | 659.7 at 178.5 ms | position step, hood node `hd4r` |

The reported 390 J (Yaris) and 8.3 J (Rogue) of §12.u were 2-run results on `fe/panels`; on this
branch the 4 ms samples read 0 in all eight closure runs while the steps hold up to 660 J.

**Mechanism 1: the self-contact position step on a light, stiffly held skin node** (the first
finding's, §"Energy created in S11" in `fe-import.md`; every case but the light lumps):

- Rogue, closures, run 3: hood `hd4r` (0.538 kg, 19 beams, Σk/m 8.72e6 s⁻² over all its beams,
  on the skin) moved 70.2 mm in one step by the position step, out of the front bumper cover
  (`bumper_F` triangle `bpf7r bpfs8r bpfs6r`); the next step the car's energy rose +510 J
  (synchronised +660 J), beams' stored energy up ~680 J against the trend, the ledger's
  self-contact force −37 J, `w_contact_shift` −21 J.
- Yaris, closures, run 1: hood `hd6l` (0.628 kg, 20 beams, Σk/m 7.40e6, skin) moved 64.4 mm,
  against the front cover's triangle `bpfs3l bpf1l bpfs4c` (28 mm from it after the shift);
  `w_contact_shift` +433 J in that step, its beam to the body `b25l` +148 J; the next step
  `hd6l`'s kinetic energy +428 J. At rest that node is 62 mm from the cover (236 mm with
  closures off: the outer face puts the hood's front edge over the cover).
- Yaris, default, run 3: door `dfl0` (1.741 kg, 19 beams, Σk/m 7.05e6, skin) shifted 3.5 mm
  against the body's triangle `b6l bs7l bs6l` at the hinge, its hinge beam to `b41l`
  (k 9.2e5, already stretched about 15 mm) +47.7 J in the step.
- Taurus, default, run 2: front cover nodes `bpfs1r` (0.201 kg) and `bpf5r` (0.477 kg)
  shifted 4 mm against the wall.

The nodes are always skin nodes (contacters: they must collide), at or over their part's N5
least mass in the large cases (hood 0.55 kg), with Σk/m at the budget's cap. Not a push-only
beam engaging with stored energy (the Silverado's support beams that store +28 J in a step at
first contact are the explicit step's exchange: synchronised, that step is 0), not a
precompressed stop, not a break.

**Mechanism 2: the raycast wheels' anti-roll bar** (the light-lumps Camry; not the nodes and
not contact). In all four runs a rear wheel hangs off the ground after the rebound
(restitution 0.26 against 0.18) and lands at 406-416 ms; the drive pass applies the bar
(`explicit_drive::drive_pass`, `config.anti_roll`, half the wheel rate: `pack.rs`, every car)
only while both wheels of the axle are on the ground, so it switches on with the axle's travel
already 63 mm apart: ½·k_ar·Δl² = ½·18.2 kN/m·(0.063 m)² = 36 J appears at once (the landing
wheel's load jumped 3,362 → 4,513 N, k_ar·Δl = 1,151 N) and the synchronised energy rises
21.6-24.7 J in that step. The 4 ms samples caught it once in four runs (21.3 J). The engine
stops' top-up (1.3 J in one run, §12.ad) was not traced.

**Converter-side cures, measured one at a time** (four runs each; synchronised energy per step,
worst run; rules failing; park; S11 crush, t max, restitution from `crash_ref --runs 4`):

a. **N5's least node mass per part as the floor** (`FE_NODE_FLOOR=n5`, `mass::n5_floor`, off):
   body 2.4, door 1.2, hood 0.55, trunk 0.6, bumper 0.3 kg (0.8 of the part's mean where that
   is lower: the Yaris hood's mean is 0.50 kg), topped up from the part's nearest node that
   stays at or over it. On the defaults before: 70 (Camry) to 125 (Yaris) nodes were under
   their part's floor, the lightest 0.20 kg on every car. Mass exact on all five; centre of
   mass error 3.6 → 6.9 (Camry), 10.3 → 17.0 (Yaris), 7.0 → 14.8 (Taurus), 4.7 → 9.2 (Rogue),
   14.3 → 17.1 mm (Silverado); inertia errors up 0.6-2.8 points. Rules failing: the same, less
   P16 on the Rogue. Park 1.44 → 1.40, 1.78 → 1.23, 6.36 → 5.26, 3.43 → 2.57, 22.8 → 20.8 mm.
   S11: Camry 0.585-0.616 → 0.575-0.598 m, 53.9-54.7 → 52.8-53.2 ms, 0.174-0.185 →
   0.164-0.173; Yaris 0.636-0.669 → 0.620-0.653 m, 72.5-74.9 → 69.4-70.7 ms, 0.251-0.255 →
   0.231-0.242. Energy, synchronised per step, worst of four:

   | car | floor 0.2 kg | N5 floor |
   |---|---|---|
   | Camry | 0 | 1.4 (run 3, 458.5 ms) |
   | Yaris | 15.2 | 0 |
   | Taurus | 21.7 | 10.8 |
   | Rogue | 0 | **130.6** (hood `hd5r`, 0.550 kg at its floor, 19 beams, Σk/m 8.82e6, moved 43-68 mm against the cover; `w_contact_shift` +537 J and +983 J in single steps) |
   | Silverado | 7.6 | 10.8 |
   | Yaris, closures | 21.6 | 0.2 |
   | Rogue, closures | 659.7 | 20.3 (late landings, the anti-roll bar) |
   | Camry, light lumps | 24.7 | 29.8 (the anti-roll bar, unchanged) |

   It moves the energy, it does not remove it: the stored ½Σk·δ² of a node shifted δ goes as
   q²/m for the impulse q, so a heavier node stores less from the same push, but which hits
   go deep changes with the masses, and the deep ones land on nodes already at the floor.
   **Not adopted** (the Rogue fails the brief's criterion, the defaults' CG error doubles).
b. **Per-node stiffness after the top-ups**: the fit's cap holds by construction, Σk/m =
   8.500e6 at most over the NORMAL beams on every car (the fit runs on the final masses); over
   all beams (hinges, stops, supports, rigidifiers) 1.04e7 (Yaris `tk2l`), 1.07e7 (Rogue
   `dfr3`), 1.23e7 (Rogue `b25l`). The nodes that gain energy hold 14-23 beams at 7.0e6-9.9e6.
   Nothing to change in the fit: a node at the cap is what the 2 kHz budget is for.
c. **Skin or behind it**: every node that gained energy is on the collision skin (hood front
   edges, cover skin nodes, a door's skin node). None is a rigidifier or an inner-frame node,
   so dropping non-skin nodes from contact (C12) would not touch it.
d. **Parts in each other's contact range at rest**: the lint's rest check (20 mm) finds 19
   contacter-triangle pairs on the Yaris (rear doors on the body's sill, the trunk lid and rear
   cover on the body, the front cover on its beam), none inside a solid; the solver excludes
   those pairs from contact. None of the energy events is between such a pair: the hood nodes
   that fail sit 62 mm (Yaris) and more from the cover at rest.

**What it means.** The position step's cap (δ ≤ dissipation / |f_n|, per hit, first order)
does not bound the ½Σk·δ² a stiffly held skin node stores when the step moves it tens of mm,
and that is the solver's contact (spec §37). No mass, placement or contact-set choice open to
the converter removes it; a change of the closures' or covers' layout only moves which hit goes
deep. The parked features (closures on face, rigidifiers on covers, light lumps, the side frame)
wait on the contact fix; the light lumps also on the anti-roll bar (a drive-pass fault: a bar
that switches on with its axle's travel apart creates ½k_arΔl²), which the converter cannot
avoid either (the rebound that lifts the wheel is the crash's). The defaults are not clean by
the steps either: the Yaris (15 J), Taurus (22 J) and Silverado (8 J) create energy in single
steps that the 4 ms samples read as 0; only the Camry is clean in all four runs.

**The reproduction for the contact task.** Smallest converted case (local, no FE data
committed): `FE_PANEL_FACE=closures fe_convert out/fe-import/rogue-2020-ccsa --out DIR`, then
`RUBBLE_LOCAL_MODS=DIR energy_probe S11 --set car=local:car/<pc> --run 3 --ledger --coarse
DIR/car/coarse.json --from 176 --to 179` (the hood node `hd4r` shifted 70 mm at 178.0-178.5 ms;
the synchronised energy +660 J). The converted-car-free case to build from it on the box car
(`make_box_car.py`; not built here): a closure lid whose front-edge skin node has 0.5-0.6 kg,
about 19 beams at the 8.5e6 s⁻² budget and sits 60 mm above a bumper cover's triangle of
0.2-0.5 kg nodes, the cover driven back into it at 15.6 m/s (the 56 km/h wall); the test is
the synchronised energy's single-step rise (at most rounding), not the 4 ms samples. The
anti-roll bar's case needs no car: one axle, one wheel held off the ground, the other
compressed 60 mm, then lowered.

**The gate.** `fleet_accept.py s11` now also runs `energy_probe` on the four runs; its table
reports `energy_step_j` (synchronised, the running gain, largest over the runs),
`energy_worst_step_j` (its worst single step) and `metric_step_j` (the crash metric's own sum a
step at a time) beside `energy_j` (the 4 ms samples). Reported rows: the crash suite's pass
criteria and the table's verdict are unchanged.


### 12.af One node for structure and skin: measured, the skin is not spent twice (2026-11-30, `fe/shellskin`; switches built, measured, OFF)

The idea measured: a body's structure node on its outer surface is a skin node, so the skin's
separate share (0.2 of the count) could shrink and give its units to the members the count cut,
then the side frame. The data says the skin is not spent twice: the patch already uses every
structure node on the surface, and the separate nodes cover surface no structure node is near.

**Where the body's structure stands** (`FE_NODE_USE=1`: `skin_nodes::add` before the snap,
`skin_snap`'s reasons, the skin report's `shell` rows, `skin::ShellSkin`; colliding nodes, no
rigidifiers; distance to the body's side, top, underside and bottom samples):

| model | structure | ≤ 2 cm | 2-3 cm | 3-10 cm | 10-20 cm | snapped | left in reach: a mount's | on the surface after | in the patch's set | on a triangle | added (on a triangle) | body colliding on a triangle |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Camry | 132 | 64 | 4 | 29 | 35 | 21 | 22 | 69 | 69 | 58 | 33 (31) | 95 of 165, 58 % |
| Yaris | 120 | 39 | 4 | 31 | 46 | 21 | 26 | 44 | 44 | 39 | 28 (26) | 68 of 148, 46 % |
| Taurus | 132 | 28 | 9 | 36 | 59 | 22 | 20 | 34 | 33 | 21 | 33 (29) | 59 of 165, 36 % |
| Rogue | 126 | 40 | 6 | 31 | 49 | 9 | 30 | 42 | 41 | 33 | 31 (28) | 69 of 157, 44 % |
| Silverado cab | 122 | 66 | 12 | 12 | 32 | 12 | 12 | 69 | 69 | 51 | 33 (25) | 86 of 155, 55 % |

The patch's node set (`skin::skin_nodes`) is already "every colliding node within 3 cm of the
part's whole surface, side, top, underside and bottom, and no nearer another part's", and
`skin_snap` already moves every node within 10 cm onto it except a mount's (or one nearer another
part's surface, or one whose beam would fall under the least length: 1-8 a model). Every
structure node on the surface is in the set (one on the Taurus and the Rogue is nearer a door's
surface: the door's place); 64-89 % of them carry a triangle (the rest at seams and repairs). What
is not on the surface: 35-59 nodes 10-20 cm inside (the floor supports, the tunnel, the rear
rails, the rails' upper rows: members inside the shell, which the census's shells do not have)
and 12-30 mount nodes 3-10 cm off it, which stay at their FE joins.

**The skin's need is 3 x its share.** The units `skin_surface::surface_nodes` asks for on the
placed structure (every outer sample within 0.2 m of a node facing its way): Camry 113, Yaris
95, Taurus 120, Rogue 105, Silverado 92, against shares of 33, 29, 33, 31, 31. Judged where the
snap will put the structure (`skin_snap::predict`) and with the cut members placed: 103, 65,
106, 75, 92. The share is the cap on every body, before and after. **The rule for the share
stays as it was, and is now stated with its numbers: the separate surface nodes take what the
skin still needs on the placed structure, at most 0.2 of the count (`budget::skin_share`); on
the five the need is 2.8-3.9 x the cap.** A share by need alone would be 92-120 units, past
every model's room.

**The shell skin (`FE_SHELL_SKIN=1`, `reduce::Options::shell_skin`: the need judged where the
snap puts the structure, and the separate surface nodes after every seed, `Budget::skin_most_after`).**
The members cut by the count get their units first. Body count = structure + skin, before →
after: Camry 132 + 33 → 142 + 23 (members 75 → 85 units), Yaris 120 + 29 → 140 + 8, Taurus
132 + 33 → 136 + 29, Rogue 126 + 31 → 157 + 0, Silverado cab unchanged (its seeds leave fill; its
frame 63 + 6 → 69 + 0). The members placed are inside: the Camry's structure on the surface stays
69 (10 more structure nodes, none on it), the Yaris's 44 → 53 (of 20 more). Rules failing, base →
shell skin: Camry none → C1 (0.110 → 0.138 m); Yaris C1 C9 → C1 (0.178 → 0.246) C9 (189 → 186);
Taurus B3 C1 C9 C9 → B3 C1 (0.176 → 0.253) C9 (203 → 198) C9; Rogue N9 C1 C9 Y1 P16 → C1
(0.192 → 0.573: no surface node left) Y1; Silverado N6 B3 C1 Y1 Y5 → N6 B3 C1 Y1. Not adopted.

**The side frame's outer row is not the body's skin.** Of its seeds (`FE_SIDE_FRAME=1`), within
10 cm of the body's outer surface (2 cm): Camry 13 of 34 (6), Yaris 11 of 27 (4), Taurus 1 of 16
(0), Rogue 13 of 34 (4), Silverado 18 of 32 (3). The sills and the B- and C-pillars stand behind
the doors, and there the skin is the door's (C10; a body node under a door's edge is the door's
place): only the roof rail, the A-pillar's top and the sill's lower edge face out. With the side
frame given the skin's units too (side frame, shell skin and bolts on), the Camry's structure
rises 132 → 166 and its nodes on the surface 69 → 81: C1 0.626 m (Camry), 0.246 (Yaris), 0.443
(Taurus), 0.573 (Rogue), 0.361 (Silverado); B3 on six Camry nodes. With the skin's share kept
(side frame alone) it has its old room (12.ad: short by 20-60 units): Yaris C1 0.181; Taurus Y1
0.53 joins B3 C1 C9 C9; Silverado C1 0.361, C9 208, Y5 0.96. The side frame stays off; its
`fe_cabin` check was not run again: the rules fail on every model before it.

**Bumper bolts** (`share_bolts`, `FE_BOLT_SHARE=1`, `reduce::BOLT_SHARE` 0.15 m, N12's
hardware reach). Sites on the body or frame: Camry 17, Yaris 20, Taurus 17, Rogue 20, Silverado
18: the covers' clips (14-16 of them; Silverado 8) and the beams' bolts (2-8), one body seed a
site (two units off the centre plane: 18, 18, 18, 23, 8 + 10), whose hardware beams then reach
3-12 body nodes each. Distance from a site's FE join to the nearest member seed: within 0.15 m on
2, 4, 5, 5 and 0 sites; the rest 0.15-0.69 m (the clips sit on the fenders' and the lamp
surrounds' edges, not on a rail's end). Under 0.12 m (`nodes::MIN_SEP`) the bolt's seed and the
member's were already one node (the bolt's place won); sharing puts it at the member's place
and frees a unit only between 0.12 and 0.15 m (Taurus 2). Rules: Camry none, Yaris and
Silverado as before, Taurus C9 203 → 201 and edge 0.556 → 0.565, Rogue P16 passes (3.06 mm →
in band) and Y1 0.86-1.37 → 0.87-1.27. Parked 1 s: 1.44, 1.78, 6.36, 3.43, 22.8 → 1.44, 1.76,
6.12, 2.49, 22.8 mm. S11 (crash_ref 4 runs, median; energy_probe largest a step at a time),
crush m / t max ms / restitution / energy J by step: Camry 0.61 / 54 / 0.19 / 0.0 → 0.61 / 54 /
0.18 / 8.2; Yaris 0.66 / 74 / 0.25 / 15.2 → 0.68 / 73 / 0.28 / 0.0; Taurus 0.87 / 77 / 0.20 /
21.7 → 0.86 / 77 / 0.21 / 146.6; Rogue 0.75 / 55 / 0.21 / 0.0 → 0.75 / 55 / 0.22 / 0.0
(Silverado byte for byte). **Not adopted** (deciding-tradeoffs rule 1, 12.ae): the energy by step
rises on the Camry and the Taurus, the Camry's from zero. A cover's clips are where the census's
bumpers have no nodes of their own (12.ad); sharing them with the skin's nodes on the fender
edges, or a site on a surface node near its join, is the next lever there, not measured.

**What would make one node do both.** Nodes on the outer surface where the structure is: the
census's shells are their skin because their members are their panels' crests and edges (rocker,
pillar faces, roof rail, wheel arches), while the converted bodies place 35-59 nodes on members
inside the shell and leave the outer surface to the separate share. Moving a member's node to the
nearest outer surface within its own section's reach (placement is free, deciding-tradeoffs rule
7) is possible only where the member has an outer wall (the sill's lower edge, the roof rail,
the A-pillar), about 13-18 seeds a model by the side frame's count above; the inside members
(floor, tunnel, rear rails) have none. Not built.

Switches (all off; every model's car byte for byte as before with them off): `FE_SHELL_SKIN=1`,
`FE_BOLT_SHARE=1`, `FE_SIDE_FRAME=1`. Tests (`fe_import_skin`): a structure node on the box car's
outer surface is a skin node and at least two thirds carry a triangle (47 of 68); the surface
nodes only fill what the structure leaves (`surface_nodes` with the whole surface as structure:
none; with every second of its own nodes: fewer, none within 0.12 m of one); a bolt seed shares a
member's node within 0.15 m on its own side and keeps its join past it; the shell skin keeps the
box car's body count.

### 12.ag Paint at the wall: trim at the ends rides the cover; the front beam's nodes on its front wall (2026-11-30, `fe/paintwall`)

**The fault** (S11 at 60 ms, painted panels and trim at most 70 mm into the wall): the 2012
Camry 88 mm (`bumper_beam_F_trim`), the 2020 Rogue 89 mm (`bumper_beam_F`), with no node in the
wall past 1.3 mm. `fe_bind_check --probe`:
- Camry: the leading vertex (rest -0.51, 0.54, 0.85) is the foam absorber `bumper_foam_front`
  (3.75 kg, a solid, with its null contact shell 0.67 kg), trim joined only to the steel beam
  and so hosted on it. It lies between the beam and the cover; the beam's nodes at that end sit
  0.11-0.27 m away (`bpbeam_f0r` A +0.95, the rigidifier `frg2r` A -0.42, Σ|A| 1.99) and their
  frame turned 44° as the beam's end wrapped on the wall: carried ahead of them, 87 mm in while
  the beam's nodes were 21-34 mm short of it. The cover's nodes beside it (`bpfs5r`, `bpfs2r`,
  0.11-0.13 m) were 11-13 mm short.
- Rogue: the beam's painted mesh was `5_bumpercoverpiece` (0.14 kg, 108 mm ahead of the beam's
  front wall, mean) and a bracket; with the cover piece and the foam (2.04 kg) moved to the
  cover alone, the brackets above the beam (`33_frontbrkttassemblya`, `34_frontbrktassemblyb`,
  20-25 mm behind the front wall, 15-25 cm above the beam's nodes) went 130-162 mm in: their
  volume fit over the beam's nodes extrapolated upward (Σ|A| 2.9-5.6, the frame turned 64-67°)
  from a beam whose fill stood on its top and rear walls, 5-7 cm behind its front.
- Before, the beam's own fill was the weighted sample's: Camry `f0`, `f2` 62-75 mm and Rogue
  `f0` 50-55 mm behind the beam's front wall (the beam sections are 5-9 cm deep).

**The rules as built.**
1. *Trim at a car's end* (`classify_parts::trim`, `bumper::lead_past_beam`): the join that
   decides is the existing one, the trim's carrier fewest joins away (`hops`); when that carrier
   is a bumper beam and the end has a cover, the position test is the part's FE nodes'
   mass-weighted mean lead past the beam's own steel: per node, its z less the beam's front-most
   own FE node in its 5 cm lateral bin and the two beside it (behind the rear-most for a rear
   beam); nodes past the beam's span are not counted. A positive mean is the car's face there:
   the part rides the cover (its mass on the cover's nodes, exactly; the reason names the lead).
   The median was measured and not taken: the Camry's null shell read +0.7 mm (mean +11).
   `FE_TRIM_FACE=0` hosts as before.
2. *The front beam's nodes on its front wall* (`bumper::front_seeds`, seeds after the beam's
   sites in `reduce`): where the beam's section has depth (2 cm, N6's reach), its own FE nodes
   within 2 cm of the front-most in their bin are its wall; seeds on it in farthest-point order
   from the sites (the span's end, the centre, then the farthest, never within MIN_SEP 0.12 m of
   one), inside N3's 10. The bolt nodes stay at their FE joins on the rear wall (N6), the
   rigidifiers behind (B15). Front beams only by default: the rear beam on its rear wall
   (`FE_BEAM_FRONT=all`) cost the Silverado's skin 5 triangles (C9 count 250 → 245, band 247-433)
   and no frontal test reads it. `FE_BEAM_FRONT=0` places as before. The beam's end (beyond its
   bolts, the Camry's 0.49-0.59 m) keeps no node of its own: a node there would stand within
   MIN_SEP of the bolt.
3. No binding change: rule V10 and its tests as they were.

**Which parts moved host** (mass exact, each part on one group): Camry `bumperfront_null` 0.67 kg
(+11 mm) and `bumper_foam_front` 3.75 kg (+16 mm), 4.42 kg beam → cover; Rogue
`5_bumpercoverpiece` 0.14 kg (+107 mm), `49_Bumper_Null` 0.04 kg (+33 mm), `48_bumperfoamfront`
2.04 kg (+35 mm), 2.22 kg beam → cover. Stayed (behind the wall): the Rogue's two brackets
(-20, -24 mm), the Yaris's radiator, its brackets and headlamps (-84 to -260 mm), the Silverado's
three (-226 to -270 mm). The Taurus has no front beam group. Only the Camry's and Rogue's groups
changed, so only their visuals were remade (`fleet_accept.py visual`).

**Measured** (local; this branch's cars before → after; S11 on the CPU reference at 60 ms, depth
in mm; stretch paint p99 / max / past 1.6 / past 3; S11 `crash_ref --runs 2`, the Camry's after 4
(its 4 before, handoff: 0.585-0.616 m, 53.9-54.7 ms, 0.174-0.185); 0 J created at the 4 ms samples
in every run before and after):

| model | panels (leading) | glass / frames / wheels | deepest node | rest error | stretch 60 ms | at the end | rules failing | parked | crush (m) | t max (ms) | restitution |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 2012 Camry | 88 (`bumper_beam_F_trim`) → 45 (`bumper_beam_F_under`, the beam's end) | 0 / 0 / 0 → same | 0.0 → 0.0 | 0.0012 → 0.0012 | 1.21 / 2.19 / 30 / 0 → 1.18 / 1.64 / 2 / 0 | 1.15 / 1.79 / 6 / 0 → 1.12 / 1.60 / 2 / 0 | none → none | 1.44 → 1.41 mm | 0.605-0.616 → 0.601-0.621 | 53.9-54.0 → 52.5-53.2 | 0.185 → 0.246-0.254 |
| 2010 Yaris | 33 (`bumper_beam_F_under`) → 36 (same) | 0 / 60 / 90 → 0 / 44 / 89 | 5.5 → 10.8 | 0.0010 → 0.0010 | 1.19 / 2.46 / 29 / 0 → 1.20 / 3.13 / 109 / 2 | 1.15 / 3.43 / 4 / 2 → 1.17 / 3.33 / 18 / 2 | C1 C9 → C1 C9 | 1.78 → 1.76 mm | 0.651-0.669 → 0.654-0.668 | 73.8-74.9 → 82.6-83.5 | 0.254-0.255 → 0.243-0.252 |
| 2001 Taurus | 55 (`lump_subframe_interior`) → same | 0 / 0 / 0 → same | 0 → 0 | 0.0014 → same | 1.22 / 3.85 / 86 / 14 → same | 1.18 / 2.75 / 63 / 0 → same | B3 C1 C9 C9 → same | 6.36 → 6.36 mm | 0.865-0.883 → same | 76.0-77.0 → same | 0.193-0.198 → same |
| 2020 Rogue | 89 (`bumper_beam_F`) → 54 (`body_under`) | 0 / 0 / 0 → same | 1.3 → 4.0 | 0.0010 → 0.0010 | 1.14 / 3.10 / 11 / 2 → 1.14 / 2.07 / 26 / 0 | 1.09 / 2.12 / 4 / 0 → 1.09 / 2.12 / 14 / 0 | N9 C1 C9 Y1 P16 → same | 3.43 → 3.42 mm | 0.747-0.762 → 0.750-0.766 | 54.4-54.9 → 54.6-55.1 | 0.213-0.215 → 0.215-0.219 |
| 2007 Silverado | 40 (hood) → 42 (hood) | 0 / 10 / 0 → 0 / 13 / 0 | 0 → 0 | 0.0019 → 0.0019 | 1.22 / 3.66 / 61 / 4 → 1.19 / 5.06 / 47 / 4 | 1.19 / 3.66 / 88 / 6 → 1.16 / 3.81 / 80 / 10 | N6 B3 C1 Y1 Y5 → same | 22.8 → 22.7 mm | 0.765-0.782 → 0.782-0.795 | 71.2-71.5 → 75.2-76.6 | 0.218-0.227 → 0.194-0.200 |

Steps: rule 1 alone moved the Camry to 52 mm (the beam's end) and its S11 restitution to 0.25
(one check run), and moved the Rogue to 162 mm (the brackets above); rule 2 then took the Camry to
45 and the Rogue to 54. **Open, reported:** the Camry's restitution rises 0.18 → 0.25 with the
foam's 4.42 kg on the cover's nodes (NHTSA 0.06-0.10; the crush and timing unchanged): the foam
rebounds with the cover instead of crushing with the beam, which the reduction has no crushable
foam for; not traced further. The Yaris's time of maximum crush 74 → 83 ms and its deepest node
5.5 → 10.8 mm, the Silverado's 71 → 76 ms, from rule 2 (their beam groups hold their radiator
supports, 26-29 cm deep, whose nodes now stand on the beam's front: the Yaris's radiator-top
node `f4c` went). Paint past 1.6 at 60 ms rises on the Yaris (29 → 109, body and hood) and the
Rogue (11 → 26); p99 stays 1.14-1.22 on all five.

### 12.ah Member nodes on their cell's outer wall: measured, changes no rule (2026-11-30, `fe/outerwall`; not merged)

The last free placement lever of 12.af ("What would make one node do both"): a body or frame
member's station node moved to the nearest outer-surface sample inside its own cell (grown by
2 cm), so the node is structure and skin. Built behind `FE_OUTER_WALL=1` on the branch
`fe/outerwall` (pushed, not merged: its last edit, a node keeping its own half of the cell, was
not rebuilt and tested before the agent stopped).

Measured on the five, switch off against on (`fleet_accept.py reduce` and `convert`):

| model | station nodes moved | mean move | rules failing, off | rules failing, on |
|---|---|---|---|---|
| Camry | 7 of 91 | 10 mm | none | none |
| Yaris | 6 of 64 | 11 mm | C1 0.178 m, C9 189 | the same values |
| Taurus | 1 of 34 | 7 mm | B3, C1 0.176, C9 203, C9 edge 0.556 | the same values |
| Rogue | 8 of 92 | 36 mm | N9 0.228, C1 0.192, C9 edge 0.544, Y1, P16 3.07 mm | the same values |
| Silverado | 0 of 76 | - | N6, B3, C1 0.281, Y1, Y5 | the same values |

Parked drift is unchanged (the Yaris 1.76 to 1.68 mm). The members that have an outer wall in
their cell already stand within 1-4 cm of it, so moving them adds no skin: far fewer than the
13-18 seeds a model 12.af estimated, and none of the 60-70 units the skin is short. **Placement
is exhausted as a way to C1 and C9 at this node count.** What is left is the owner's decision
(handoff, "Decisions waiting"): a band for converted cars set from evidence, or a node count
above N2.

### 12.ai The body's skin fitted to C1 and C9: clears the Yaris, creates energy; built, OFF (2026-11-30)

The owner's go-ahead (2026-11-30) was to give the body the nodes its skin lacks. Measured
first with a count by hand (`FE_BODY_SKIN_EXTRA=n`: n more body nodes, surface nodes only):

| model | extra | C1 p99 (band <= 0.127 m) | C9 count | C9 edge p50 (band 0.36-0.54) |
|---|---|---|---|---|
| Yaris | 0 / 16 / 24 / 32 / 40 | 0.178 / 0.118 / 0.118 / 0.123 / pass | 189 fail / 215 / 231 / 239 / pass | 0.50 / 0.429 / 0.364 / 0.353 fail / 0.330 fail |
| Taurus | 0 / 40 / 50 / 60 / 70 | 0.176 / 0.159 / 0.084 / 0.084 / pass | 203 fail / pass | 0.556 fail / pass / 0.369 / 0.347 fail / 0.319 fail |
| Rogue | 0 / 40 / 50 / 58 / 70 | 0.192 / 0.136 / 0.127 / 0.127 / pass | pass | 0.544 fail / pass / 0.344 fail / 0.326 fail / 0.320 fail |
| Silverado | 0 / 40 / 70 | 0.281 / 0.285 / 0.309 | - | 0.36 / 0.294 fail / 0.266 fail |
| Camry | 0 / 40 / 70 | pass | pass | pass / 0.346 fail / 0.304 fail |

So the count that meets coverage is each body's own, the window is narrow (too many nodes and
the skin's edges fall under C9's band), the Rogue has no count that passes both (C1 reaches its
band at 50, the edge leaves its band before 50), and the Silverado's coverage does not depend on
the count (its worst surface is where no node may stand: see handoff item 4).

**The fit (`skin_fit.rs`, `FE_SKIN_FIT=1`):** the body takes the fewest surface nodes past its
count, in steps of 4 up to 60, with which C1 and both C9 rows pass; N1 and N2 are judged on the
count without them (the bands count a shell; a converted body also carries 32-59 inside member
nodes, 12.af); when no count passes all three the car is as built. Result: Yaris 8 nodes, **no
failed rule** (112 of 112), parked 1.82 mm, paint in the wall 36 mm; Taurus 44 nodes, B3 alone,
parked 6.36 to 4.75 mm, paint 55 mm; Rogue, Silverado, Camry unchanged. A model with no passing
count pays for the search: 16 reductions (Rogue 243 s, Silverado 332 s on a loaded machine).

**Corrected in 12.ak: the default Yaris creates the same energy without the fit; the comparison below was not like for like.**

**Why it is off.** S11 with the fitted cars (crash_ref 2 runs, energy_probe 4): Yaris crush
0.67 m, 84 ms (74 before), restitution 0.25, and **260-350 J created in one step in four runs
of four** (at 169-171 ms, in the rebound; 15 J in one run of four before); Taurus 0.86 m, 78 ms,
0.19, 141 J in one run and 26 J in another (22 J in one before). More skin nodes are more
stiffly held nodes for the self-contact position step to move (12.ae). Created energy is not
traded for a rule (deciding-tradeoffs rule 1), and the cure is on the solver's side. With the
fit off a car failing C1 or C9 says in its report's substitutions what would meet the rule.
**When the solver's fault is fixed, turn the fit on and measure again: the Yaris is then the
second model at zero failed rules.**

### 12.aj The Taurus's B3 by construction: clears B3, creates energy; built, OFF (2026-11-30)

The Taurus's three flat nodes (B3) have two causes, found with `FE_B3_DEBUG` and `FE_SKIN_DEBUG`:

- **`b7c`** (the body's front centre node, 15 own beams): not flat when its braces were chosen;
  the snap onto the paint (`skin_snap`) then moved it 0.03 m and left it at 0.0195 against the
  band's 0.02, with no node of the body left off its plane to brace to.
- **`bprs4l`, `bprs4r`** (surface nodes at the forward ends of the rear cover, on the side
  wall): every cover node within the holds' reach lies within |cos| 0.17 of one plane through
  them. The cover is one node high there: it has nothing to hold a node out of that plane.

**Built:** (1) `FE_SNAP_B3=1`: a snap that would leave the moved node or one of its own part's
neighbours under 0.02 (and flatter than it was) is not made; (2) `FE_SKIN_UNHELD=1`: a surface
place where the part has no node leaning 0.3 out of the plane of all it could reach is passed
over, and the room goes to the next widest gap (at most 4 places a part). Both on: the Taurus
has no B3 failure (C1 0.176 -> 0.178, C9 203 -> 205 triangles, edge 0.556 -> 0.554, all three
still failing); the Camry keeps no failed rule; the Yaris, Rogue and Silverado are unchanged
(the Silverado's `bs16r` still fails B3). A first, wider version of each cost coverage
elsewhere (the snap held to the braces' 0.03: Yaris C1 0.178 -> 0.187; the pass-over by spread
alone: Rogue C1 0.191 -> 0.215) and was narrowed to the above.

**Why they are off.** S11 on the Taurus, `energy_probe` a step at a time, four runs each, the
crash metric's own sum (largest rise in a step):

| | run 0 | run 1 | run 2 | run 3 | crush, t_max, restitution |
|---|---|---|---|---|---|
| both off (as before) | 1.8 J | 0 | 4.4 J | 0 | 0.87 m, 77 ms, 0.20 |
| the snap rule alone | 38.0 J | 36.8 J | 34.4 J | 42.1 J | 0.86 m, 77 ms, 0.22 |
| both on | 75.6 J | 50.5 J | 34.4 J | 63.5 J | 0.86 m, 76 ms, 0.22 |

A front node left 0.03 m behind its paint is enough to raise the energy created in the rebound
from 0-4 J to 34-42 J in every run: the same fault as 12.ae and 12.ai (the contact position
step), which this work may not change. Created energy is not traded for a rule
(deciding-tradeoffs rule 1). The pass-over alone was not crash-tested (it clears `bprs4` and
leaves `b7c`, so B3 would still fail). **When the solver's fault is fixed, turn both on and
measure again.**

### 12.ak Re-evaluation on merged main: the Yaris's energy is not the skin fit's; velocity contact removes it; a mount node of 0.29 kg (2026-11-30)

Main (e7741257f: continuous and velocity contact, #163, off by default) was merged into this
branch and everything run again. **The five cars are byte for byte what they were, the failed
rules are the same** (Camry none; Yaris C1 C9; Taurus B3 C1 C9; Rogue N9 C1 C9 Y1 P16; Silverado
N6 B3 C1 Y1 Y5), and `energy_probe` built from the branch before the merge (85363f93a) gives
the same numbers run for run: the merge changed nothing in these crashes.

S11, `energy_probe`, four runs each, the **synchronised** energy's rise in a step (J; the
measure that says energy was created, 12.ae). `energy_probe --contact discrete|edge|continuous`
is new (it was fixed to edge); velocity contact is `--contact continuous` with `DAT_RESPONSE=vel`.

| car | edge contact (the crash suite's default) | velocity contact |
|---|---|---|
| Camry, default | 8.4, 6.8, 0, 0 (at 427-456 ms) | 0, 0, 0, 0 |
| Yaris, default | **419, 370, 379, 382** (at 167-187 ms) | 0, 0, 0, 0 |
| Yaris, `FE_SKIN_FIT=1` (no failed rule) | 485, 369, 415, 428 | 0, 0, 0, 0 |
| Taurus, default | 0.6, 0, 21.7, 0 | 0, 0, 0, 0 |
| Taurus, `FE_SNAP_B3=1 FE_SKIN_UNHELD=1` | 92, 63, 32, 108 | **19,519**, 54, 0, 47 |
| Rogue, default | 3.6, 0, 6.4, 0 (at 482-484 ms) | 21.8, 0, 12.6, 0 (at 484-492 ms) |
| Silverado, default | 0, 0, 0, 0 | 0, 16.2, 0, 0 (at 357 ms) |

(Discrete contact equals edge contact on the Yaris and the Silverado: one car and a wall.
Continuous contact with position steps: Yaris 0, 463, 392, 0.)

**Corrections to 12.ai and to the handoff.**
- *The skin fit does not create the Yaris's energy.* The default Yaris creates 370-419 J in a
  step in four runs of four; fitted, 369-485 J. 12.ai compared the fitted car with "15 J in one
  run of four", which was 12.ae's Yaris, converted before 12.af-12.ah changed the car: not the
  same car, not a like-for-like baseline. Which of those changes brought the Yaris from 15 J to
  about 400 J has not been found.
- *The Silverado creates none at defaults.* Its 32-41 J in a step is the unsynchronised sum
  (support beams engaging at 101 ms, the explicit step's own exchange).
- 12.aj's Taurus comparison was on one build and stands (default 0-22 J, fixed 32-108 J).

**The Yaris, traced (the same in all four runs).** Body node `b8l` (the radiator support,
0.290 kg, 19 beams, sum k/m 8.5e6 at the cap, a contact node that is not on the skin) is moved
69-70.5 mm in one step by the contact position step, out of the front cover's triangle
`bpfs3l bpf1l bpfs4c`. It carries the engine mount `eng3`, the battery mount `lbattery1`, three
bumper-beam bolts, a cover bolt and both hood latch beams, each at k 1.3e5 N/m (the cap on a
0.29 kg node). The battery mount alone stores +426 J in that step (1/2 k d^2 = 317 J for 70 mm).
Two faults stacked:
1. **The solver's position step** moves a node 70 mm in a step with no account of the energy
   its beams store (12.ae's mechanism 1). Confirmed by exchange: with velocity contact, which
   has no position step in car-against-car and car-against-itself contact, the default and the
   fitted Yaris create 0 J in eight runs of eight.
2. **The conversion put eight mounts and latches on a 0.29 kg node.** No rule covers it: P15
   judges a mount node's yield capacity against its parked load, nothing judges its mass
   against what hangs on it. 12.ae's mass floor (0.55-2.4 kg a part) was not this rule.

**Velocity contact is not a finished cure.** On the B3-fixed Taurus one run of four creates
19.5 kJ in a step at 162 ms: the cover node `bpf12r` is 44 mm *behind* the wall and is moved
97 mm, the subframe lump's `lsubframe7` 88 mm, and the ledger still books +3,795 J to a position
step in that step. So a position step still runs in that mode (the wall's and, by the lump node,
at least one more), and a node passed through the wall first. The Rogue's and the Silverado's
late rises (357-492 ms, 12-22 J) appear only or more with it; not traced (12.ae's mechanism 2,
the anti-roll bar switching on at a landing, is the candidate). On the GPU velocity contact
runs at about 1 s a frame and has no lab control (#163).

The plan that follows from this is in `docs/handoff/fe-import.md`, "Fix plan".

### 12.al Front-wall nodes only on a group as deep as a beam: the Yaris's energy was 12.ag's (2026-11-30)

**Found** (the fix plan's step 2: the Yaris converted and probed with each later placement
change off; S11, `energy_probe`, synchronised energy's rise in a step, four runs):

| Yaris | energy (J) | at |
|---|---|---|
| as converted (12.ag's front-wall seeds on) | 419, 370, 379, 382 | 167-187 ms |
| `FE_BEAM_FRONT=0` | 0, 0, 0, 15.2 | 440.5 ms (12.ae's door node) |
| `FE_SKIN_SNAP=0` | 0, 198, 338, 130 | 170 ms |
| both off | 6.8, 7.1, 5.7, 0 | 442-459 ms |

So 12.ag's rule 2 (the front beam's count onto its front wall) took the Yaris from 15 J in one
run of four to about 400 J in every run. 12.ag's own table had the signs (the Yaris's time of
maximum crush 74 -> 83 ms, its deepest node 5.5 -> 10.8 mm, paint 33 -> 36 mm: no gain) and its
energy was read at the 4 ms samples only (0 J), which this fault never shows.

**Why.** The Yaris's and the Silverado's `bumper_beam_F` group is the beam *and the radiator
support* (the deck welds them): its bins' median depth is 0.249 m and 0.282 m, against 0.067 m
(Camry) and 0.056 m (Rogue), where the group is the beam alone. Seeds on the front wall moved the
support's nodes to the beam's face, and the body's support node `b8l` (0.29 kg, eight mounts and
latches, 12.ak) was left where the cover is pushed through it.

**The rule as built** (`bumper::front_seeds`, `BEAM_DEPTH_MOST` 0.15 m): a group whose bins'
median depth is past 0.15 m gets no front-wall seeds (`FE_BEAM_FRONT=deep` seeds it all the
same; `FE_BEAM_FRONT_DEBUG` prints the depths). The bound lies between the two kinds measured
(beams 5-9 cm, beam and support 25-28 cm); a third kind would need its own evidence.

**Measured** (four S11 runs; `fleet_accept.py` convert, check, s11):

| car | failed rules | energy a step (J) | paint in the wall | parked | crush, t max, restitution |
|---|---|---|---|---|---|
| Camry, Taurus, Rogue | as before | as before | as before | as before | byte for byte the same car |
| Yaris | C1 C9 -> C1 C9 | 419 370 379 382 -> 0 0 0 15.2 | 36 -> 33 mm | 1.76 -> 1.78 mm | 0.67 m, 83 ms, 0.25 -> 0.66 m, 74 ms, 0.25 |
| Yaris, `FE_SKIN_FIT=1` | **none (112 of 112)** | 485 369 415 428 -> **0 0 0 0** | 35 mm | 1.82 mm | 0.66 m, 76 ms, 0.26 |
| Silverado | N6 B3 C1 Y1 Y5 -> same | 0 0 0 0 -> 7.6 0.2 0.5 6.0 (at 411-493 ms) | 42 -> 40 mm | 22.73 -> 22.81 mm | 0.79 m, 77 ms, 0.20 -> 0.76 m, 72 ms, 0.23 |

The Silverado is back at 12.ae's 7.6 J (late, at a landing; not traced: 12.ae's mechanism 2 is
the candidate). **The Yaris with the skin fit is the second car that meets every acceptance
criterion**, and the fit is still off by default, for the Taurus:

| Taurus (no front beam group; unchanged by this rule) | failed rules | energy a step (J) | parked | paint |
|---|---|---|---|---|
| default | B3 C1 C9 C9-edge | 0.6, 0, 21.7, 0 | 6.36 mm | 55 mm |
| `FE_SKIN_FIT=1` | B3 | 0, 151, 30, 0 | 4.75 mm | 55 mm |
| `FE_SKIN_FIT=1 FE_SNAP_B3=1 FE_SKIN_UNHELD=1` | **none (108 of 108)** | 38, 55, 39, 27 | 4.72 mm | 53 mm |

The Taurus has no failed rule with the three switches on, and creates 27-55 J in every run:
front cover nodes (`bpf8l`, `bpf12l`, `bpf4c`: 0.20-0.34 kg, on the skin, sum k/m 8.6e6-9.2e6)
moved 78-94 mm in one step by the position step, 220-300 mm from any other part's triangle. With
no front beam group its cover meets the wall itself. This is the solver's fault of 12.ae with
nothing of the conversion's left to move; the fit stays off by default until that is fixed or
the owner decides otherwise (a default that creates energy, deciding-tradeoffs rule 1).

### 12.am Why the Yaris is clean and the Taurus is not: a cover that is not the car's face; the rule built, OFF; the fault is one fault on every car (2026-11-30)

The owner's question: why does the fitted Yaris pass everything and the Taurus not.

**A conversion difference, found.** A plastic sheet in a bumper's place was a bumper cover
whatever it was. The Yaris's and the Camry's covers are their fascias. On three cars they are not:

| car | classed as a bumper cover | what it is |
|---|---|---|
| 2001 Taurus | `BIW - tie bar module` 6.3 kg (its front 0.21 m behind the fascia's); `IN - trunk trim - I` 1.3 kg | the composite radiator support; an interior trim |
| 2020 Rogue | `831_radiatorhousing` 2.7 kg, `Air_flow_channel` 2.1 kg (and through them the radiator, its fans and hoses, about 11 kg of trim on the cover) | the radiator's housing and duct |
| 2007 Silverado | `48-mc-radiator_side` 1.9 kg, `mc-fanhousing` 2.3 kg (and the fans) | the radiator's side tank and fan shroud |

**The rule as built** (`bumper::face_only`, `COVER_FACE` 0.10 m, `FE_COVER_FACE=1`): a cover
candidate ends within 0.10 m of the outermost of its slot's candidates; one that does not is
classified by the rules that follow (trim on its carrier). Reductions with it on: Camry and
Yaris byte for byte the same; Taurus front cover 37 -> 20 nodes, B3 3 nodes -> 1 (`b7c`);
Rogue **Y1 passes** (0.86-1.37 -> in band), N9 0.228 -> 0.224, P16 3.07 -> 2.76 mm; Silverado
**B3 passes**, N6 6 -> 5 nodes, C1 0.281 -> 0.268 m. Not finished: the Taurus's tie bar module
then rides the cover as trim (one join away; a bumper outranks the body at equal joins).

**Why it is off.** S11 with it on (visuals remade; four runs; synchronised energy a step, J):

| car | failed rules | energy, rule off | energy, rule on | paint in the wall | parked |
|---|---|---|---|---|---|
| Taurus, default | B3 C1 C9 | 0.6, 0, 21.7, 0 | 19.5, 0, 73.9, 0 | 55 -> 53 mm | 6.36 -> 6.22 mm |
| Taurus, `FE_SKIN_FIT=1` | B3 | 0, 151, 30, 0 | 0.8, 0, 45.3, 0 | 55 -> 52 | 4.75 -> 4.76 |
| Taurus, fit and the B3 switches | none | 38, 55, 39, 27 | 83, 486, 5.8, 410 | 53 -> 51 | 4.72 -> 5.05 |
| Rogue, default | N9 C1 C9 Y1 P16 -> N9 C1 C9 P16 | 3.6, 0, 6.4, 0 | **0, 546, 711, 147** | 54 -> **102 mm** (band 70) | 3.42 -> 2.89 |
| Silverado, default | N6 B3 C1 Y1 Y5 -> N6 C1 Y1 Y5 | 7.6, 0.2, 0.5, 6.0 | 0, 0, 0, 0 | 40 -> 42 | 22.81 -> 28.09 |

A more truthful classification, and the Rogue creates 700 J and puts its paint 102 mm into the
wall (its body's front now leads where the radiator's mass sat on the cover). Created energy is
not traded (deciding-tradeoffs rule 1): off.

**What every traced case has in common** (this entry's and 12.ak's, 12.al's):

| car, state | node thrown | moved in one step | its distance from the wall after |
|---|---|---|---|
| Yaris (12.ag seeds) | body `b8l`, 0.29 kg | 69-70.5 mm | 68-70 mm |
| Taurus, fit and B3 | cover `bpf8l` 0.20 kg, `bpf12l` 0.34 kg | 78-94 mm | 77-92 mm |
| Taurus, fit, B3 and this rule | hood `hd3l`, 0.94 kg | 61 mm | 60-61 mm |
| Rogue, this rule | hood `hd7c`, 0.57 kg | 33-62 mm | 32-62 mm |

The node is moved by as much as it then stands from the wall: it was **at the wall**, on the
wrong side of another part's skin (a body or hood node squeezed between the cover and the wall,
or a cover node folded behind its own part), and the self-contact position step put it back on
the right side in one step, 30-94 mm, its beams (a stop, a mount, k 1.3e5-4.4e5 N/m) storing
500-1,350 J of which 80-710 J stays in the car. Two things in the solver, both outside this
work: a node may cross another part's skin at the wall, and the crossing is then repaired in one
step with no account of the energy ("prevent, not recover" is the owner's rule for contact;
#163's continuous contact is that work). Which car shows it is decided by which node its
front's layout traps: the default Camry, Yaris and Silverado trap none, the Taurus one in a run
of four, and each change of the front's nodes or classes (12.ag's seeds, the fit on the Taurus,
this rule on the Rogue) moves it to another node or another car. **The conversion cannot make
this hold on every car by placement; it can only avoid the layouts measured to trap a node.**

### 12.an Conversion audits, their tests, and telling the converter from the contact (2026-11-30)

The owner asked for unit tests that detect these conversion faults and a way to reproduce a
fault and say which layer it belongs to. Built:

**Audits** (`fe_import::audit`, printed by `fe_convert` as `audit A1..A3`; reported, not judged):

| audit | finds | the fault it came from |
|---|---|---|
| A1 a cover off the car's face | a bumper cover part ending more than 0.10 m behind its group's face | 12.am: the Taurus's tie bar module, the Rogue's radiator housing |
| A2 a beam group deeper than a beam | a bumper beam group whose median depth is past 0.15 m (it gets no front-wall seeds) | 12.al: the Yaris's and the Silverado's beam and radiator support |
| A3 a light node loaded with mounts | a body, frame or subframe node under 0.5 kg holding more than two mounts of other parts | 12.ak: the Yaris's `b8l`, 0.29 kg |

On the real models they name what was found by hand, and more: the Yaris A2 and seven A3 nodes
(`b8l` 0.29 kg with 5 mounts, `b13l` 0.42 kg with 7, `b26r` 0.30 kg with 7); the Taurus three A1
parts (the tie bar module, the trunk trim, and `MC - radiator` 2.6 kg, 0.31 m behind the face,
not seen before) and six A3 nodes.

**Tests** (synthetic decks only: the box car with parts added, `tests/fe_import_decks/`):
- `fe_import_faults`: A1 on a plastic radiator support 0.21 m behind the fascia (the default
  classification's fault pinned as it stands, the audit's finding, the rule's effect on the
  candidates, a rear slot judged from the rear); A2 on a 0.26 m beam group against a 0.10 m one
  (no seeds and a finding; seeds and none); A3 on a 0.29 kg body node given three more mounts
  (and none on the box car; none once the node is heavy); no A1 or A2 finding on the plain decks;
  the layer function on the values measured in 12.ak-12.am.
- `fe_import_cover_face` (its own binary: the switch is the process's environment): with
  `FE_COVER_FACE=1` the support is not the cover's part and every part's mass has one carrier.
- The deck helpers moved out of `fe_import_reduce` (980 -> 844 lines) into the shared module;
  its 23 tests pass unchanged.

Two first versions of A3 were wrong and the box car said so: counting hinges and latches
reported every door hinge node (six beams by design); counting mounts on both ends reported
the hubs' own nodes. It counts mounts on the carrier's side only.

**Converter or contact** (`fleet_accept.py layers MODEL`, after `s11`; `fe_layers EDGE VEL`):
the same four S11 runs under velocity contact (`energy_probe --contact continuous`,
`DAT_RESPONSE=vel`), which has no position step between a car's surfaces, beside the default
contact's; `audit::layer` reads the two:

| default contact | velocity contact | layer |
|---|---|---|
| none | none | none |
| energy | none (or under half) | the contact position step, on a layout of this car that exposes it: find the node (`energy_probe`'s `shifted` lines) and what of the conversion put it there (the audits) |
| energy | the same | not the contact step: the wheels' drive pass, a beam law, the car's own beams (read the probe's ledger at the step) |
| none, or less than half | energy | velocity contact's own |

Run on the Yaris: with 12.ag's seeds, "the contact position step" (370-419 J against 0); after
12.al with the skin fit, "none". A contact-step verdict does not clear the conversion: on the
Yaris the cure was the conversion's (12.al). It says where the energy enters, the audits say
what of the car invited it.

**What these tests do not do.** They do not run a crash: no synthetic deck yet reproduces a
node thrown at the wall, so a conversion change is still proven on the real models with
`fleet_accept.py s11` and `layers` (four runs, the synchronised energy a step, never the 4 ms
samples alone: 12.ag was adopted on those and created 400 J).

### 12.ao A ladder frame's rails are chorded; a surface node's image on its own surface: the Silverado from five failed rules to one (2026-11-30)

The owner's direction the same day: fix the converter's faults; created energy is the engine's
to prevent. Two placement faults found on the Silverado, both the converter's, both on by default.

**The frame's count holds every seed** (`seed_takes::frame_short`, in `nodes::place`;
`FE_FRAME_SEEDS=0` off). Evidence (`FE_NODE_USE=1`, `FE_CHORD_DEBUG=1`, `FE_MEMBERS_DEBUG=1`): the
frame's 60 nodes (6 kg a node) went to its seeds in order: 52 units of mounts, bolts and hub
links (cab 8, bed 8, bumper bolts 10, engine 5, rear axle 8, hub links 8, ...), then 12 of the 36
units its rails' stations ask for. Under the cab no frame node stood within 0.15 m of the rail
for up to 0.2 m along it, so `chord_members` found no pair on 114 cuts: rail cells of 143-247 kN
a side with no chord (z -0.46 to -2.70). Y1's weakest station was 0.39 and Y5's cabin station
carried 487 kN of 1,088 kN: the missing 490 kN is the two rails. A frame has no count band (N2
and N3 are the unibody's; its count already grows by B3's depth nodes), so the count grows by
the units of the seeds a structure of its size leaves out: 60 -> 86, with B3's 7, 93 (3.9 kg a
node, over the frame's 3 kg floor; N1 522). Chord cuts with no pair 114 -> 7.

**A surface node's image stands on its part's own surface** (`skin_nodes::image`). The deck has
a right rear door closure and no left one (12.t: the left door is welded into the body), so the
body's left side has a door's surface the right has not. The skin's surface nodes were mirrored
without a look: five right images stood 5-9 cm off the body's steel (`bs1r`, `bs2r`, `bs5r`,
`bs8r`, `bs10r`: N6), and `bs16r` could not be held out of its plane (B3). The rule the
structure's images already follow, now the skin's too: an image over 5 cm from both the part's
FE points (N6's measure) and its outer surface goes to the nearest of that surface within
0.2 m; with none in reach, or a node of the part already there, it is not placed.

| Silverado | failed rules | parked 1 s | S11 created, 4 runs (J) | crush / t max / restitution | paint in the wall |
|---|---|---|---|---|---|
| before | N6 B3 C1 Y1 Y5 | 22.81 mm | 7.6, 0.2, 0.5, 6.0 | 0.76-0.80 m / 74-75 ms / 0.17-0.19 | within 70 mm |
| after | C1 | 13.53 mm | 0, 0, 0, 0 | 0.69 m / 70 ms / 0.17 | 68 mm |

The Camry, Yaris, Taurus and Rogue are byte for byte as before (no frame; no image past 5 cm by
both measures; a first version judged by the outer surface alone moved one Yaris node, and by
the FE points alone moved nodes on all four: parts whose FE points are not all shells).

**C1 that is left (0.278 m) is the bed's skin.** Its outer surface is 2.62 m2, of which the
skin loses 1.48 m2 (the side panels' front and rear ends, the front wall's top). Measured, not
the cause: its node count (36 by its surface's own need instead of 30: 24 skin nodes, 14
triangles, 1.67 m2 lost) and the skin's share (0.5: 8 triangles, 2.00 m2 lost). The patch mesher
closes few triangles on an open box (two openings reported); that is the next thing to look at.

**With every built converter switch on** (`FE_SKIN_FIT`, `FE_SNAP_B3`, `FE_SKIN_UNHELD`,
`FE_COVER_FACE`, `FE_BOLT_SHARE`), failed rules: Camry none, Yaris none, Taurus none; Rogue N9
(0.223 against 0.22), C1 0.191, C9 edge 0.544; Silverado (before this entry) N6 C1 Y1 Y5. The
switches stay off: each was measured to raise the energy created in the wall crash on some car
(12.af, 12.ai, 12.aj, 12.am), which is the contact's position step (12.ak, 12.am).

Tests (`fe_import_frame`, points of our own): a frame's count grows by exactly the units its
mounts left out, a unibody's never, a seed within a beam's least length of one placed is no
shortage; an image on the surface or within 5 cm keeps its mirror, 0.12 m past the surface's end
it moves onto it, is not placed where a node stands or with no surface in reach.

**The Rogue, measured the same day (nothing changed).** Its body's 126 structure nodes are all
seeds and none is spare (`FE_NODE_USE=1`): 23 bumper bolts, 49 lump mounts (seat 11, rear seat
legs 8, front subframe support 8, tank 6, engine 6, rear subframe 6, battery 4), 16 hinges and
latches, 8 hub links, 30 on members. More surface nodes do not clear C1: with every switch and
the light lumps riding (`FE_LIGHT_LUMPS=1`), 44, 48, 52 and 56 more leave C1 at 0.158-0.164 m
(max 0.256) while the edge falls under C9's 0.36 m from 44 on. The surface the skin does not
reach is the same at every count: the rear quarters (x +-1.05, y 1.05, z -2.55 to -2.85, up to
0.45 m), the roof's rear edge, the front fenders ahead of the doors, and the front doors' lower
front corners (0.29 m); the body's patch reports two openings and 2.39 m2 of stand-ins on
6.17 m2. So the Rogue's C1 and C9 are the patch mesher's on a tall body, as the Silverado
bed's is on an open box: one piece of work, not a count. N9 (0.222-0.231 against 0.22) is the
count: its body is at N5's floor (620 kg at 4.0 kg a node is 155; 157 placed, N2 allows 165).

### 12.ap The wall's contact: three engine faults traced on one node, fixed behind switches that are off (2026-12-01)

The owner's go-ahead the same day: fix the engine's contact ("isn't the energy something the
engine should prevent and fix?"). 12.ak to 12.am blamed "the self-contact position step"; traced
hit by hit (the Rogue with `FE_COVER_FACE=1`, run 2, 175.5 ms: hood node `hd7c`, 0.573 kg, moved
45.2 mm in one step, +711 J synchronised) it is the **wall's** contact, the surface pass
(`explicit_surface.rs`), and three faults in a row:

1. **A node's mass is split equally over hits that barely weigh on it.** `hd7c` sat 2 to 3 mm
   off the wall's face, held by its own point hit against 9 to 12 kN from the structure behind
   it. Then a second hit appeared: the beam to its neighbour `258`, which was at the face, a
   contact point weighing 0.025 on `hd7c`. Mass splitting made `hd7c` two equal sub-bodies; the
   beam's hit answered for its half through a point that is 97.5 % the neighbour, so 4.4 kN
   went unopposed: 3.7 m/s in one step, 5.1 and 5.8 m/s in the next two, through the face.
2. **Nothing keeps a node out of the wall.** A node in the band is the surface pass's; a node
   inside is the node pass's; nothing stops the step that takes it from one to the other.
3. **Across the face it is in a hit per beam that ends at it, and the position step moves it
   once per hit.** 17 hits (two triangles, fifteen beams), each on a sub-body of one
   seventeenth of the node, each capped for one seventeenth of its force (delta <= budget/|fn|),
   each moving the whole node by its 2.7 mm: 45 mm, 17 times the budget, and the beams' second
   order (half K d^2, K 5.1e6 N/m) on top.

The fixes, on the CPU reference, each a switch of `ExplicitBeams` that is **off by default**
(`RUBBLE_WEIGHTED_SPLIT=1`, `RUBBLE_STATIC_GUARD=1`, `RUBBLE_BUDGETED_SHIFT=1` for `crash_ref`,
`energy_probe`, `fe_convert`; spec section 38.9 has the rules):
`weighted_split` (a hit's sub-body of a node is the share of the node the hit weighs on),
`static_guard` (a node outside a static box or shape does not end a step inside one: the closing
part of its velocity and of its position step is taken out, also from the centred damping's
correction, which had carried a guarded bumper node 4.5 mm in), `budgeted_shift` (a hit's
position impulse shared by the nodes' own masses, capped by kappa d^2 - fn d <= budget, in the
surface pass and in self contact). With the switches off nothing changes: the soft-body suite
(335 tests) passes off and on, and the five cars convert and crash as before.

**Measured, one build, four S11 runs a car** (`fleet_accept.py reduce visual convert check s11`;
energy: the synchronised energy's rise in a step; nodes in the wall: `energy_probe`'s new
measure, collidable nodes over 0.5 mm inside a static box, a step at a time).

At the converter's defaults, the switches off against on:

| car | failed rules | energy created, 4 runs (J): off | on | nodes in the wall, deepest (mm) and node-steps: off | on | crush / t max / restitution: off | on | paint in the wall (mm): off | on |
|---|---|---|---|---|---|---|---|---|---|
| Camry | 0 | 8.4, 6.8, 0, 0 | 0, 0, 0, 0 | 3.2; 4-8 | 0.0; 0-0 | 0.61 m / 53 ms / 0.25 | 0.62 m / 53 ms / 0.25 | 45 | 45 |
| Yaris | 2 | 0, 0, 0, 15.2 | 0, 0, 0, 0 | 12.2; 31-260 | 0.0; 0-0 | 0.66 m / 74 ms / 0.25 | 0.67 m / 74 ms / 0.25 | 33 | 33 |
| Taurus | 4 | 0.6, 0, 21.7, 0 | 0, 0, 0, 0 | 7.1; 2-13 | 0.0; 0-0 | 0.87 m / 77 ms / 0.20 | 0.88 m / 77 ms / 0.21 | 55 | 52 |
| Rogue | 5 | 3.6, 0, 6.4, 0 | 13.9, 0, 12.6, 0 | 12.6; 86-113 | 0.0; 0-0 | 0.75 m / 55 ms / 0.22 | 0.76 m / 55 ms / 0.22 | 54 | 55 |
| Silverado | 1 | 0, 0, 0, 0 | 0, 0, 0, 0 | 0.0; 0-0 | 0.0; 0-0 | 0.69 m / 70 ms / 0.17 | 0.69 m / 70 ms / 0.17 | 55 | 55 |

With every built converter switch (`FE_SKIN_FIT`, `FE_SNAP_B3`, `FE_SKIN_UNHELD`,
`FE_COVER_FACE`, `FE_BOLT_SHARE`):

| car | failed rules | energy created, 4 runs (J): off | on | nodes in the wall, deepest (mm) and node-steps: off | on | crush / t max / restitution: off | on | paint in the wall (mm): off | on |
|---|---|---|---|---|---|---|---|---|---|
| Camry | 0 | 0, 0.5, 2.2, 0 | 0, 0, 0, 0 | 2.7; 3-11 | 0.0; 0-0 | 0.61 m / 53 ms / 0.25 | 0.62 m / 53 ms / 0.25 | 45 | 45 |
| Yaris | 0 | 0, 0, 0, 0 | 0, 0, 0, 0 | 12.0; 225-302 | 0.0; 0-0 | 0.69 m / 74 ms / 0.28 | 0.69 m / 74 ms / 0.28 | 54 | 53 |
| Taurus | 0 | 0, 0, 53.8, 0 | 0, 0, 0, 0 | 6.0; 40-178 | 0.0; 0-0 | 0.81 m / 76 ms / 0.19 | 0.81 m / 76 ms / 0.19 | 66 | 64 |
| Rogue | 3 | 0.1, 1227.9, 0, 657.2 | 0.5, 0, 0, 0 | 4.4; 120-176 | 0.0; 0-0 | 0.75 m / 55 ms / 0.24 | 0.75 m / 55 ms / 0.24 | 38 | 39 |
| Silverado | 1 | 0, 0, 0, 0 | 0, 0, 0, 0 | 0.0; 0-0 | 0.0; 0-0 | 0.71 m / 78 ms / 0.11 | 0.71 m / 78 ms / 0.11 | 77 | 77 |

- **No node gets into the wall** with the switches on, on any car, in 40 runs (off: up to
  12.6 mm, up to 302 node-steps a run).
- **The wall crash's created energy is gone.** The Rogue with the cover-face rule went from
  1,228 and 657 J in a step to none; the Taurus with its B3 fixes from 54 J to none; the
  Yaris's 15 J and the Taurus's 22 J at defaults to none.
- **What is left is not contact's**: the Rogue's 13.9 and 12.6 J at 494 and 481 ms (0.5 J at
  489 ms with the converter's switches) are a wheel landing after the rebound, in the drive
  pass (12.ae's mechanism 2, the anti-roll bar switching on with its axle's travel apart; the
  ledger's position steps read under 0.1 J in those steps). It is there with the switches off
  too (3.6 and 6.4 J; the Camry's 8.4 and 6.8 J at 427 to 457 ms), and it moves from run to run
  with the rebound. Not fixed here.
- **The crash itself does not change**: crush within 0.01 m, time of maximum crush the same,
  restitution within 0.01, paint in the wall within 3 mm, on every car. The contact was not
  carrying the crash; it was throwing single nodes.
- So the converter switches no longer wait on the contact for energy: with them and the three
  contact switches, the Camry, Yaris and Taurus have no failed rule and create nothing in the
  wall. The Rogue (C1, C9, N9) and the Silverado (C1, and its paint 77 mm into the wall with
  the converter switches, limit 70) are the converter's (12.ao).

**One wrong turn, recorded.** The second-order cap was first taken out of self contact (three
cars showed no difference: 0.4 J against 2.2 J in one run of twelve, both wheel landings). The
Camry then created 14.5, 6.1 and 11 J at 291 to 382 ms: subframe node `lsubframefront6` (1.2 kg,
sum k/m 8.7e6) moved 2.8 mm against the body's skin by a self-contact position step, its beams
storing 32 J against a first-order 1.2 J. The cap is in self contact; the tables above are with it.

**The GPU.** The three switches are the CPU reference's so far: a GPU upload of a vehicle with one
on is refused with a clear error (`explicit_shift::assert_cpu_only`), so the lab page's crash is
still the default contact. The kernels are written and parked on branch `claude/wall-contact-gpu`
(one commit, marked not for merge): the split and the budgeted step in the surface kernels, the
guard in the node updates and the centred correction, the lab's `wallContact` option, and a
GPU-against-CPU test on the pressed-node structure. They compile, and they are not verified: the
test that exercises the switches has not run on a GPU (the Mac's was held by another job for
over 15 minutes), self contact's cap is not ported (three kernels), and the additions fail
`compile_cost.py --dup-check` on 77 kernels (+798 to +2,748 duplicated statements each, 1.1 to
4.5 %: they sit in helpers inlined at 2 to 12 sites, and that ratchet only comes down because it
is Chrome's first-load compile). Each addition needs one call site, or its own define, then the
Modal two-build A/B (bit for bit with the switches off, no row slower) and Chrome's WGSL check.

Tests (structures of our own): `engine-softbody` host `explicit_shift` (8: the pressed node and
its marginal hit, 5.0 m/s against 0.3 m/s; the guard, 17 mm inside against none at 80 kN, and
its correction step; the 17-hit budget, 11 kJ against 21 J of 21 J taken out; the cap's
arithmetic). Not covered: car against car (vehicle contact shares its position step by the
sub-bodies' masses on purpose, spec section 37: the same factor, a different trade, untouched);
the rigid proxies of the World (the split and the budget apply to them, the guard does not).

### 12.aq The skin fitted on every part; a pit's floor; a glass's free edge; the wheels' bar; four cars with no failed rule (2026-12-01)

The owner's direction the same day: go on fixing what is open (the Rogue's and the Silverado's
rules, the wheel landing's energy, the switches). What was found and built, in the order it was
measured.

**The skin's fit takes every part** (`skin_fit`, `FE_SKIN_FIT=1`; was the body alone, 12.ai). The
Rogue with 48 more body skin nodes has a body that passes on its own (its outer surface to its own
skin p99 0.117 m) and still fails C1 at 0.160: what is left is its four doors (0.19-0.26 m each,
13-15 nodes on 0.8-0.9 m2: a tall SUV's doors at a sedan door's count). So the fit is by part.
Each reduction reports, per part, its outer surface farther than C1's band from **any** part's
skin (`PartSkin::far_m2`: its share of what C1 judges). Round by round the parts that hold at
least a quarter of the largest share take a step more surface nodes (the body and a part with no
count band 4, up to 60; a closure or a bumper 2, up to 8, and never past the count its mass
allows at N5's least node mass), until C1 and both C9 rows pass. A part whose last three steps
did not lower its share by 5 % takes no more (the body is exempt: the Taurus's share goes
0.165, 0.265 at 12 nodes, none at 44). A round whose reduction fails (a cover's node with no
mass left to take) is tried again a part at a time and the part that fails is left as it was.
N1 and each fitted part's N2 or N3 are judged without the fitted nodes, as the body's were.
A round that fails a rule the car did not fail as built is undone and what grew takes no more
(the body's step alone when the body grew: the Silverado's cab at 8 more nodes has skin edges
under C9's 0.36 m). A part takes a last pair where a whole step no longer fits its mass. When
no round passes, the nearest miss is kept and said so in the report's substitutions (it was:
the car as built).

| car | fitted (surface nodes past the count) | C1 without the fit (m) | C1 with it (m) |
|---|---|---|---|
| Camry | none needed | passes | 0.118 |
| Yaris | body 8 | 0.178 | 0.117 |
| Taurus | body 44 | 0.142 | 0.123 |
| Rogue | body 8, front doors 4, rear doors 2 | 0.192 | 0.121 |
| Silverado | body 4, trunk 6, bumper_beam_F 6, bumper_F 8, bumper_beam_R 8, bed 30 (the nearest miss) | 0.255 (0.278 before the pit rule) | 0.129 |

(Without the fit: at the converter's defaults on this build, the Silverado's with the other
switches. With it: every switch on.) The Silverado still fails, by 2 mm: 0.148 m2 of its 14.5 m2
is farther than the band from any skin, against the 1 % C1 allows (0.145). Of it 0.093 m2 is the
cab's (its rear window above the bed and its left side where the deck welds the rear door in)
and 0.055 m2 the bed's, which is at the most nodes its mass allows.

**A pit's floor is not judged by coverage** (`skin_surface::pits`, on; `FE_PIT=0` off). The
envelope's ball is 1.0 m across; a pickup's bed is 1.6 m wide and open above, so the ball enters
it and touches the middle of its floor only: an island of outer surface 0.6 by 0.55 m (0.30 m2),
0.9 m from the nearest skin triangle, and the Silverado's C1 was that island (drawn:
`FE_SKIN_DUMP`, the scratch `draw.py`). The lint's own hole rule drops a skin piece under 2.5 m
round (`skin_mesh::drop_islands`), so C1 asked for skin the hole rule forbids. An island under
0.39 m2 (a square 2.5 m round) that faces up and has no other outer surface of the car within
0.15 m is a pit's floor: its samples are marked (`PIT`), stay places for nodes and patches, and
are left out of C1; their area is in the report (`skin.pit_m2`). The four other cars have none.
Two first versions were wrong and the tests say so: taking the samples out of the surface
altogether moved the box car's nodes (it has a 0.28 m2 floor island behind its cabin) and it
parked 7.9 mm off against 5; without "faces up" and "stands apart" the rule took the Silverado's
step bumper and a cowl panel of the Yaris.

**A glass's free edge takes a node on the part's hidden steel** (`surface_nodes_inner`, on;
`FE_GLASS_EDGE=0` off). Glass is a place for a node only along its border with outer steel.
Where the visible glass ends with no outer steel within 0.10 m but the part's own FE steel
within 5 cm (a backlight's lower edge over a deck the lid hides), the edge is a place too: the
Taurus's C1 0.176 -> 0.142 m at defaults. Where the steel is farther (the Silverado's rear
window is cut off 13 cm above the cab's back wall by the bed's shadow in the envelope's concave
corner) no node is placed: it would stand on glass alone (N6 failed on three nodes when tried).

**The Rogue's N9 is waived with its reason** (`tools/fe-import/models/rogue-2020-ccsa.json`,
`rule_gate`). Its body's nearest-neighbour spacing is 0.223-0.229 m against 0.22: a tall SUV body
(620 kg, 6.2 m2) at N2's count; 0.22 m would need about 179 nodes against N2's 166. The two bands
cannot both hold; the count band holds. `fleet_accept.py table` now reports a waived rule apart.

**The wheels' anti-roll bar** (`ExplicitBeams::series_bar`, `RUBBLE_SERIES_BAR=1`, off by default;
`explicit_bar.rs`, `docs/deformable-vehicles.md` section 6). 12.ae's mechanism 2, fixed on the CPU
reference: a bar acts with a wheel off the ground too, the hanging wheel's spring and the bar in
series, so nothing switches on at a landing. The Rogue's 13.9 and 12.6 J at 481-494 ms (0.5 J
with the converter's switches) are gone: 0 J in four runs, and 0 J in all 20 runs of the five
cars. Two first versions created energy themselves, and the fitted Silverado and the Yaris
showed it; both are recorded because each looked right on four cars:
- v1 moved a wheel to where it hangs whenever its load went negative. The ray reaches to full
  droop and a hanging wheel is shorter, so a ray that found the ground between the two was
  taken as a landing (the damper makes a load of the closing speed) and stretched the bar at
  once: 46.6, 61.9, 259.1, 55.2 J in a step at 344-426 ms on the fitted Silverado, none with the
  switch off.
- v2 added that the ground meets a wheel only at or above the length it hangs at, and kept
  v1's move: a wheel on the ground whose damper took its load below zero for a step was moved
  to its hanging length and back, and the bar's energy with it (the Yaris 31.4 J at 326.5 ms,
  the Camry 0.1 J; the Silverado still 42-256 J).
- As built: whether a wheel touches is decided by lengths alone (the ground at or above where
  it hangs); a wheel that touches stays at the ground's length and a load its damper takes
  below zero is clamped, as the old rule did.

**Tried and taken out: nodes on crests.** A rule that moved each surface node onto the nearest
crease or outline of its part within 0.10 m, a node on a crest covering both faces: C1 at
defaults went 0.178 -> 0.134 (Yaris), 0.176 -> 0.139 (Taurus), 0.192 -> 0.159 (Rogue), and the
Camry from passing to 0.198: a node at a panel's edge has a mirror image over 5 cm off the other
side's surface more often (12.ao's image rule moves or drops it), and the right rear quarter
lost its triangles. Not kept; the fit above passes the same cars without it.

**With every built switch** (`FE_SKIN_FIT`, `FE_SNAP_B3`, `FE_SKIN_UNHELD`, `FE_COVER_FACE`,
`FE_BOLT_SHARE`; the contact's `RUBBLE_WEIGHTED_SPLIT`, `RUBBLE_STATIC_GUARD`,
`RUBBLE_BUDGETED_SHIFT`; `RUBBLE_SERIES_BAR`), `fleet_accept.py reduce visual convert check s11`,
four S11 runs a car, one build:

| car | rules passed | failed | waived | park (mm) | paint in the wall (mm) | crush (m) | t max (ms) | restitution | created energy a step, 4 runs (J) | nodes in the wall |
|---|---|---|---|---|---|---|---|---|---|---|
| Camry | 100/100 | none | none | 1.34 | 45 | 0.62 | 53 | 0.25 | 0.0, 0.0, 0.0, 0.0 | none |
| Yaris | 112/112 | none | none | 1.82 | 53 | 0.69 | 74 | 0.28 | 0.0, 0.0, 0.0, 0.0 | none |
| Taurus | 108/108 | none | none | 4.66 | 64 | 0.83 | 79 | 0.18 | 0.0, 0.0, 0.0, 0.0 | none |
| Rogue | 107/108 | none | N9 | 2.70 | 37 | 0.76 | 55 | 0.24 | 0.0, 0.0, 0.0, 0.0 | none |
| Silverado | 98/99 | C1 | none | 19.11 | 89 | 0.70 | 73 | 0.12 | 0.0, 0.0, 0.0, 0.0 | none |

The Camry at the tests' 1,663 kg (`s11test`, two runs, on the bar's first version; the bar acts
after the rebound): crush 0.66 m (NHTSA 8545 / 7520: 0.663 /
0.685), maximum crush at 67 / 68.5 ms (71 / 76), restitution 0.22-0.26 (0.095 / 0.057). At
maximum crush 40.6 of the 203 kJ is elastic: mounts 18.1 kJ (the hubs' links 4.0 with no
yield, the bumper beam's bolts 3.7, the engine's mounts 3.5, the steering rack 2.4, the
cover's clips 2.0, the subframe 1.7), the body's structure 12.7 (the cabin 7.2, the front
5.3). 10.7-11.4 kJ of it is the rebound (the real car's: 0.7-1.9 kJ). Restitution is the one
number of the three that does not
match; see `docs/handoff/fe-import.md`, "Strength at 2 kHz and what is left to remap".

**The switches stay off by default**, the contact's and the bar's because they change the engine
and their kernels are not built (12.ap, "The GPU"), the converter's because the lab page then
runs the default contact, where they create energy (12.ak-12.am). Tests (planes of our own and
the box car): `fe_import_skin_fit` (a pit's floor is marked and stays a place; a step bumper, a
panel at a seam and a whole floor are none; a free glass edge takes nodes with steel 3 cm under
it and none at 13 cm or unknown; fitted nodes are past the count, a door's twin takes its
source's, the count rules are judged without them), `engine-softbody` host `explicit_bar` (the
old rule with both wheels down; a landing switches nothing on, against the old rule's 1,147 N
and 36 J at once; ground under a hanging wheel is no landing, whatever the damper's load; the bar lifts a
lightly loaded wheel; the force is the energy's derivative).

### Experimental front bumper rear web (B2, B3, B10, B15, Y4)

Set `FE_BUMPER_WEB=1` during generation to test the rear wall of the kit
midsize's pressed front reinforcement. **Leave it off for release builds.**
The normal model uses four non-contact B15 points. In S01 run 5 a yielded
upper brace (`bpbeam_frg1l`) swung ahead of the reinforcement. At 144 ms
the brace was 50.54 mm inside the block in continuous contact while the
reinforcement's nearest contact node was still 35.6 mm clear. At that sample
the drawn reinforcement had 78 mm clearance. Enabling collision on an
off-surface brace would place material outside the source section.

The experiment keeps the centre and outboard anchors and the same 15 nodes.
The four internal braces take positions on the rear wall and participate in
contact. The front points and rear points alternate between the upper and
lower flanges. At about 60 mm deep by 110 mm high, a rectangular section
with coincident stations cannot carry a 120 mm minimum beam between its
walls. The staggered layout has 124 mm minimum beam length and at least
0.033 direction spread on this fit. Every point has at least five neighbours
and belongs to a non-flat tetrahedron. There are no extra skin triangles.
The source must contain the pressed section and a counterpart at every
mirrored station. The existing section calculation sets Y4 strength.

The CPU reference using series bars and eight matched variations exposes
a trade-off. In S01 maximum depth over all nodes fell to 0.12 mm with
continuous contact (13.41 mm with edge contact). Maximum recorded CCD
energy removal was 316 J, compared with 323 J before the change. The median
peak change in left door gauge increased from 107 to 120 mm and cabin
width change increased from 39 to 45 mm. In S11 median dynamic crush at
the reference location increased from 592 to 608 mm. Rebound fell from
4.39 to 4.07 m/s, but peak CFC60 deceleration rose from 54 to 66 g. The
CCD removal channel reported 0 J for this S11 candidate.

**Known failure.** At 108 km/h against the half-width wall the edge-contact
guard found the colliding cover node `bpfs3l` 7.16 mm inside the wall at
32 ms after impact. The limit is 1 mm. That runner does not expose contact
work. Keep the guard unchanged and investigate contact and section response
before adopting the experiment. Also inspect the visual ownership audit.
The experimental closer web nodes can attract the ends of both front
rails (`front_rail_l_s4` and `front_rail_r_s4`) to the reinforcement.
Their intended structural owner remains the body.

Run the topology and parked checks from `engine/`. The last command
reproduces the outstanding wall failure.

```sh
FE_BUMPER_WEB=1 cargo test --profile fast -p engine-softbody-authoring --test kit_panels -- --ignored
FE_BUMPER_WEB=1 cargo test --profile fast -p engine-softbody-authoring --test kit_designs
FE_BUMPER_WEB=1 cargo test --profile fast -p engine-softbody-authoring --test kit_bumper -- --nocapture
```

### Sharing front reinforcement brace strength

During generation, `FE_BUMPER_BRACE=1` limits the combined yield of links
from a physical face node to the upper and lower virtual points at one
station. Both links represent the same section. Count only the links
actually present and divide the Y3 brace allowance between them. Retain
any lower yield already set by Y4. This leaves material chords, contact
nodes and the drawn reinforcement unchanged. The allowance is an estimate.

Run `FE_BUMPER_BRACE=1 cargo test --profile fast -p engine-softbody-authoring
--test kit_bumper -- --nocapture` from `engine/` to check S01 variation 5
in continuous and edge modes and the 108 km/h half-wall regression.
The S01 check includes virtual points. Check the other variations with
`tools/vehicle-kit/front_check.py` on the exported rig. A passing
reinforcement check does not establish clearance of other assemblies
across speeds or approach angles.

### Experimental hood striker and lamp housing

The front corner has two separate load paths to check after changing the
reinforcement. A closure must rotate about its hardware. A detached lamp
must still have a physical back wall. These generator switches default
off and require a fresh export.

* `FE_LOCAL_HOOD_LATCH=1` limits tensile attachment on the hood side of a
  source latch to the existing 150 mm hardware reach. A more distant row
  may rest on the local receiver in compression. Holding that row in
  tension too clamps a long strip of sheet to the carrier. The remaining
  links share one site's force and stiffness allowances, including their
  mirrors. Generation fails if no retaining link survives.
* `FE_CLOSURE_SECTION=1` reads a bonnet or a boot lid as a sheet of its own.
  Y1's weakest section and Y3's share of the braces are taken from its own
  steel, not the whole car's, and a beam that passes over a row of its nodes
  counts as a brace. Pushed end-on by itself the midsize's bonnet then takes
  2.2 kJ over 0.4 m, 1.5 with the local latch, where it took 3.7 and the crash
  solver's sheet takes 0.36 to 0.42 (`tools/vehicle-kit/bonnet_push.py`,
  `engine-crash-lab`'s `bonnet`). Doors are left out: they are boxes with a
  beam inside, and read this way a door's rear edge came open in the wall.
* `sheet_shear` (a hint, on for the stock midsize and `kit_rally`; `FE_SHEET_SHEAR=1` or `0`
  overrides it) lets the beams inside a panel of the body (its roof,
  its floor) carry the shear of its sheet. Y1 cuts the car across, which tells
  what a sheet holds pressed end-on: a buckled roof 1 m wide 17 kN, shared by
  twelve beams. What ties its middle to its edges is shear, which it goes on
  carrying once it has buckled (EN 1993-1-5 §5.3, a square bay for every two
  triangles of nodes). The roof's middle beams go from 0.6 to 0.9 kN to 17 to
  20 kN. A side of the panel that has no beam gets one first, with a yield by
  the rules that all beams have. The windscreen's header had none from its
  corner to its middle. It raises yields only, and none along a panel's rim.
* `FE_HOUSING_DEPTH=1` places the two lamp bracing points on the source
  housing together with the seven existing surface samples. All nine
  participate in contact. The search keeps the minimum node spacing and
  rejects a housing with insufficient depth for B3. On this surface-only
  layout the optical layers blend over twice the regularisation length
  to avoid a sharp weight transition between walls. They stay bound to
  their own housing through separation.

Run the combined regression from `engine/` with

```sh
FE_BUMPER_BRACE=1 FE_LOCAL_HOOD_LATCH=1 FE_HOUSING_DEPTH=1 \
  cargo test --profile fast -p engine-softbody-authoring --test kit_bumper -- --nocapture

FE_BUMPER_BRACE=1 FE_LOCAL_HOOD_LATCH=1 FE_HOUSING_DEPTH=1 \
  cargo run --profile fast -p engine-softbody-lab --example vehicle_gen_rig -- \
  kit_midsize --out "$PWD/out/front-trial" --audit
```

The test checks lamp ownership and clearance at 108 km/h with eight
approaches to the half wall. It evaluates the full drawing on approach
zero. Look for buried noncontact points separately from contact-node
depth. A change to the hood alone can bury an internal lamp brace.
Also check full frontal rebound, cabin loads and continuous contact work
on the exported rig before promoting a combination. The site ratings
are estimates. A passing clearance test does not calibrate them.

Use `tools/vehicle-lab/kit-hood.py RIG TRACE` on matched recordings.
Compare the three physical segment lengths, overall chord and crest
relative to the rear edge with the bow of the same tracked paint
vertices. A shorter chord with preserved segments suggests a fold.
A short first segment can instead mean the first bay collapsed axially.
The bow is measured relative to the moving chord. It can increase with
little change to the height of the crest above the cowl.

The ordinary recorder samples at 4 ms intervals. To identify a particular
node and catch peaks between samples, run the CPU diagnostic from `engine/`
on that same export. Keep the preset even when overriding speed and
overlap. S01 uses a 2 m block and S11 uses a 4 m wall, with different
recording durations.

```sh
RUBBLE_LOCAL_MODS="$PWD/out" RUBBLE_SERIES_BAR=1 \
  cargo run --profile fast -p engine-softbody-lab --example wall_depth -- \
  S01 local:front-trial/kit_midsize/kit_midsize.pc 64 0.4 continuous 8
RUBBLE_LOCAL_MODS="$PWD/out" RUBBLE_SERIES_BAR=1 \
  cargo run --profile fast -p engine-softbody-lab --example wall_depth -- \
  S11 local:front-trial/kit_midsize/kit_midsize.pc 108 0.5 edge 8
```

Each JSON line lists nodes with positive centre depth, deepest first.
Compare `peak_mm` at every step with `recorder_peak_mm` on the usual
cadence. `longest_inside_ms` counts consecutive inside samples times the
step length. `collision` distinguishes contact nodes from virtual supports.
The CCD counter excludes static wall work. A null counter is unavailable.

### Experimental tensile failure of a closure

Y10 still limits finite **force** cutoffs in the main body. The stock generated
midsize also accepts `FE_HOOD_FRACTURE=1` during kit export. Only the hood's
internal yielding links, including the braces, then carry the separate JBeam
flag `rubbleBreakAtExpansion: true`. Each link fails independently when its
unconstrained plastic rest length would grow beyond its initial length times
`1 + deformLimitExpansion`. Compression still folds the metal. An expansion
limit alone retains its usual capping behavior. Hardware retains its own
break forces and groups. No scenario outcome is prescribed.

The outer sheet and light inner frame use their grade elongations as provisional
strain limits. Test-specimen elongation is a proxy on long reduced links.
Validation against measured tears and sensitivity to link length remain open.
The model does not accumulate cyclic damage or resolve cracks within a face.

The exporter checks that each hood face has at least two tearable sides.
The explicit solver retires a face after a supporting side fails. Check the
ordinary CPU regressions and the isolated component pull from `engine/` with

```sh
HOOD_JBEAM=/absolute/path/to/kit_midsize_hood.jbeam \
  cargo test -p engine-softbody --test hood_rupture -- --include-ignored --nocapture
```

The component test applies balanced opposing loads to a free hood until the
two loaded regions separate. It checks that surviving collision faces stay on
one side. This is an extreme mechanical test with the hardware removed.

Set `HOOD_PULL_JSON` to an absolute output filename to record the physical
positions before loading, at the first failure, at separation and one free
step later (`before`, `first`, `release`, `after`). Coordinates are world metres
in node order. Faces index that order. Beam endpoints are node names.
The per-step `history` counts failures, links still carrying load across the
two regions and disabled faces. Multiply step numbers by `dt` for seconds.
Each entry in `failures` records the node positions, cumulative broken links and
disabled faces at the end of a step in which links failed. Face invalidation
takes effect on the next step. Use the final `dead` mask for the released part.

### Experimental local support for virtual sheet ties

The reduced hood has long stabilization ties as well as actual surface
edges. In the isolated tensile pull some long ties kept loading the local
edges after the surface had torn. Deleting fewer collision triangles would
have spanned real openings with stretched faces.

Run `FE_HOOD_PATCHES=1 HOOD_REQUIRE_PATCHES=1 bash tools/vehicle-kit/hood-trial.sh out/patches`
from `engine/` to export and check this variant. The trial enables
`FE_HOOD_FRACTURE=1`, a prerequisite. On an existing export rerun the
generated hood pull with `HOOD_REQUIRE_PATCHES=1` to require passive
supports and retention of a majority of the original collision area
on each side. Faces crossing the split are excluded. The JSON
`coverage` rows use areas at rest, independent of how far the surviving
triangles stretch.

Each supported triangle edge has an independent active break group.
An embedded tie subscribes passively to the two end supports and the
longest intervening span along the shortest path on the sheet. For a
given strain this span opens the furthest. Inner reinforcement projects
to the nearest supported node. A tie local to one node keeps its own
rupture law alone. This is a three-site approximation. Longer paths
can survive an unsampled intermediate break until a site or the tie
itself fails. The audit lists the actual `sheet_sites` and `sheet_ties`
separately from attachment hardware. Passive release uses the native
JBeam `breakGroupType=1` mechanism, with up to three sites per tie.

Coverage on an individual side is different from global connectivity.
The severe tensile test can release one- and two-node pieces retaining
point contact only. It stops applying load at separation, which occurs
at different times for different configurations. Verify ordinary impacts
separately. The rule does not calibrate fracture energy or resolve cracks
inside a triangle.
