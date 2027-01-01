# The crash solver

A CPU solver for crashes, written fresh beside the older soft-body one. Real parts and real
numbers go in: shape, gauge, steel grade, speed. How much a thing crushes, springs back,
tears or takes up comes out. Nothing is tuned to a crash.

- `crates/engine-crash`: the solver. It takes a plain model of sheets, members, joints and
  bodies, and knows nothing about vehicles. It depends only on `glam` and `serde`.
- `crates/engine-crash-lab`: builds things for it to break, checks the results and records them.
- `tools/crash-replay`: the page that plays recordings, with the cars in the Kit's paint or as bare
  collision metal ([how the paint is carried](#the-paint)).

How whole cars do against real crash tests is in
[`measurements/crash-solver-cars.md`](measurements/crash-solver-cars.md).

## What must hold

These are laws, not targets. The only allowance is computer rounding.

1. Nothing passes through anything, at any speed, angle or overlap.
2. Nothing fuses. Parted wrecks can always be pulled apart.
3. Energy is never created, and all of it is accounted for (`ledger.rs`).
4. Momentum and spin are kept.
5. Contact only pushes and rubs. Apart from friction the right amount for it to take is nothing.
6. No padding, no pushing back out, no memory of sides, no frozen or scaled motion, no step
   undone, no detail that depends on the camera.

Everything else is judged as a share of the right answer for that object, from the best source
there is: theory, then a real test of the same thing, then the same equations solved very
finely. Two errors are always reported apart: **solving error** (this against the same
equations solved finely) and **model error** (the finely solved answer against the truth).

## The parts

**Sheet metal** (`sheet.rs`). Triangles with a real gauge. The strain is a linear map of the
three edge products, so forces act along edges and momentum is exact. Metal that flowed is a
changed rest shape. The stress is followed at four depths, each with its own plastic strain,
hardening and rate, so stretching and bending share one yield.

Metal can be crushed until its cells are slivers. A cell too small for the step springs softer, up
to a third of its size, and past that it is weaker (`sheet/flow.rs`): metal that springs further
than that would hold energy like rubber. Whatever a cell lets go when that changes is booked as
heat, and none comes back. Strain is worked out from the edges themselves, not from products of
their lengths, because a sliver half a metre long and a hair wide loses its width in those.

How stiff a cell may be depends on the mass that it has to move, and the metal at a point can be shared
out between the cells there in any way (`portion.rs`, after Irons 1971). The usual third of its own leaves
a small cell among large ones with next to nothing, though it moves what they brought too. Shared out by
mass and by how fast each rings, which is the split that softens the sheet as a whole the least, the steel of a car
is 9 to 16 % less soft at the same step, and 10 to 27 % fewer of its cells are weaker than their metal.
It costs nothing while the car crashes.

A triangle joined to nothing, a scrap of foil torn from all its neighbours, counts on less still. Softened to ring at 1.7
over the step it is stable while it rings, but crumpled, slack and let go within one step it leaves with up to 1.7² times the
energy it came with. One 9 g scrap of a cart made 2 kJ so. It counts on 1/1.7² of its metal, so no step gives back
more than it took.

**Bending** (`crease.rs`). The curvature of a triangle comes from the fold angles at its three
edges. It is exact for a cylinder on a regular mesh, and a coarse mesh folds at its edges with
the same work as a real hinge line.

**Hidden folds** (`fold.rs`). Thin metal pressed in its plane buckles, then folds at a few per
cent of its yield stress. A cell longer than a fold cannot show that and would be two to four
times too strong, so it may also shorten inside itself at the work real folds take: Abramowicz
and Jones's mean stress, falling as a hinged strip does, from Winter's buckled load, until the
folds pack solid at 73 %. A third of the work is hinge lines right across a wall; two thirds is
where its corners roll, within a fold's length of them. So a cell's strength depends on its
distance from a corner, a flange with a free edge counts as half a wall, and an open sheet has
only its hinges. Nothing in it is fitted. The formula's coefficients check against each other
(9.53 / 0.73 = 13.06) but have not been read from the original papers.

| Square tube | Plain mesh, share of the published force | With hidden folds |
|---|---|---|
| 50 × 1.5 mm in a press | settles at 0.9 from 8 cells a side | 0.96 to 1.13, 1 to 6 cells a side |
| 300 × 1.2 mm in a press | 3.9, 2.4, 2.9, 2.1, 1.7, 1.6 at 4 to 24 cells, still falling | 0.93 to 1.05, 1 to 6 cells |
| 50 mm pair, off-centre | settles at 1.2 from 5 cells | 0.83 of the fine mesh, 2 to 4 cells |

Real tubes scatter about 15 % round the formula. Off-centre the law is about 15 % too weak
against the fine mesh. The weak spot found so far: the small tube on two cells a side leans over
when pressed slowly (0.74 at 4 m/s). Learned on the way:

- A perfectly flat tube folds 30 to 50 % harder than one a third of a gauge out of flat, which is
  well within a real tube's tolerance. `Model::wave` puts that in.
- The first version spread a wall's strength evenly. It passed in the press and failed when the
  corners were hit.
- A press has to be slow, or getting the metal moving adds to the force: ρAv², which was 9 % of
  it for the wide tube at 16 m/s.
- A plain mesh needs about three cells to half a fold before it can be used as a reference.

**Glass** (`pane.rs`, `sheet/brittle.rs`, `Material::breaks`). A sheet that springs until its surface
is pulled harder than it takes, and then breaks. Which way depends on how it is made:

- *A windscreen*, two panes with a layer between them, cracks at
  [50 MPa](https://research.chalmers.se/en/publication/177358), triangle by triangle. A cracked one is as
  strong as its layer, 0.76 mm of PVB at [20 MPa](https://pmc.ncbi.nlm.nih.gov/articles/PMC10976227): it
  stays, bends easily, stays bent, and leaves its load to its neighbours. So cracks run. The layer does not
  tear yet.
- *Every other window* is tempered. Its surface is pressed together by about 100 MPa when it is made, so it
  takes 150. Where one spot is pulled harder than that, the whole pane falls to dice.

A crack crosses a pane in less than a millisecond, so the whole pane goes in one step. Its points fly on by
themselves, each with its share of the glass, so momentum and spin stay exactly what they were. What the
pane held springs once more at half its force and is then heat, which keeps the books right to the square of the
step. Dice have no surface, but every point still lands on every surface it meets, and what the pane shared
with other metal stays as it was. Dice bounce little: on hard ground a glass corner yields where its rim
is pulled apart, at a pressure of 2σ/(1 − 2ν) (Hertz).

| Checked by `tests/glass.rs` | |
|---|---|
| A strip bent slowly breaks at | 0.97 (tempered) and 0.96 (windscreen) of the load that beam theory gives |
| A block goes through a free pane at 20 m/s | momentum and spin kept to rounding, energy to 0.02 %, nothing crossed |
| A pane joined to steel and tied to a post shatters | the steel keeps its shape and the post its weight; energy to 0.08 % in one step of 1/16,000 s, less with shorter ones |
| Dice fall 1 m on the road | come back 3 cm and lie still |

What this leaves out: cracks do not start at a flaw or an edge's notch, so there is one strength and no
scatter; a cracked windscreen cannot be pierced; and how small the dice are is only drawn.

**Tears** (`tear.rs`, `sheet/tear.rs`, `contact/rip.rs`, `Material::necks`). Sheet metal parts along the edges
of its triangles. Nothing is taken away: one point becomes two, which have its mass, its velocity and its
place between them, so momentum, spin and energy stay what they were.

- *When.* A sheet kept from narrowing necks when it is drawn by its hardening exponent n (Hill), later when it may
  narrow or is drawn both ways (Keeler, Goodwin). In the neck it is drawn on by 0.54 of its gauge before it parts,
  the rule that ships' plates are judged by ([Storheim 2016, p. 73 and
  103](https://www.ntnu.edu/documents/20587845/701457412/Storheim_PhD_Thesis_NTNU_2016.pdf)). A triangle is longer
  than a neck, so the larger it is the less it bears. That is what makes coarse and fine meshes agree.
- *Where.* At the corner of the triangle that is over its limit, along the two edges (or one, at a border)
  that most pulls on for their length and gauge.
- *How it runs on.* Metal is drawn hardest right at the end of a crack, and a large triangle shows only the mean.
  With the first rule alone a crack stopped where it began, and the force on a torn plate hardly fell. So an
  open crack goes on where opening the next edge gives more energy than the neck there takes (virtual crack
  closure, Rybicki and Kanninen 1977).
- *A cell that the step makes weaker than its metal* gives way like a hole, and what it is drawn says nothing of
  its metal. That was an eighth of the car's cells, slivers on the doors' flanges with one per cent of its
  sheet, and in the side test every tear but a few began in one: 24 to 29 points tore, where with four times the
  steps 2 did. Such a cell is judged by how far the sheet round it was drawn as a whole: the mean of what the metal of its
  triangles was, each in its own plane. Then none tears there. Its outline told that before, and a crumpled sheet's outline is
  short however far its metal is drawn.
- *What looks pressed together has folded.* A thin sheet that is sheared is drawn one way and hardly pressed across,
  since it folds at once (Wagner 1929). A softened cell shows that as metal that narrows as much as it is drawn, which never
  necks. So what it is pressed across beyond a strip's own narrowing and the strain it folds at is not counted. A weakened panel
  in shear then tears at 1.05 of what a strip necks at. This is only for softened cells: with it for all, crushed
  tubes of mild steel tore that should not.
- *Shreds.* A triangle that has parted from all others has no edge left to part along, and was drawn on without end. Drawn
  too far it goes, as a pane's dice do (`pane.rs`): its points keep its mass and its motion, and what it held turns to heat.
- Each side is drawn back by half of what the neck was, so the two do not touch as they part. A point goes only
  where that crosses nothing. From then on they are surfaces to each other like any others.

The proof is a cone of 60° pushed through a 6 mm plate until it tears ([Alsos and Amdahl
2009](http://www.ciar.org/ttk/mbt/papers/ijie02/armor.x.ijie.vol36.pp799-807.on_the_resistance_to_penetration_of_stiffened_plates__part_1_experiments.alsos_amdahl.2008.pdf)),
of the steel as it was measured, nothing fitted:

| | Test | 60 mm cells | 40 mm cells |
|---|---|---|---|
| Tears after | 203 mm | 204 mm | 213 mm |
| Most force | 1500 kN | 1516 kN | 1572 kN |
| Force once torn | 670 kN | 352 kN | 774 kN |

A standard test piece of mild steel (20 mm wide, marks 80 mm apart) is drawn by 38 to 40 % when it parts; [its data
sheet](https://www.ssab.com/products/brands/ssab-form-deep-drawing-steel/products/ssab-form-04) asks for 38 at least.

What this leaves out:

- **Strong steel tears too late.** The same piece of a 980 MPa grade is drawn by 25 %, and real ones by about half
  of that. The sheets of the Kit are mild steel and up to 360 MPa; what is stronger there is a member.
- Members do not tear.
- Cracks do not begin at holes or at sharp folds, which a mesh this coarse has not got.

**Positions** (`simd.rs`). The elements read positions as whole numbers of 1.9 nm, wrapped to
32 bits. Steel is so stiff that 32-bit floating positions a car's length from their origin
make it hum; whole numbers subtract exactly.

**Rigid things** (`frame.rs`). An engine, a wheel, or a member's cross-section. A frame has six
freedoms and carries points: its own surface, and sheets joined to it. A push on a carried point
moves the whole frame, so contact has one path for everything. Within a step carried points move
evenly to where the frame takes them, because that is what contact checks. After every push that
place is worked out anew from where the frame then turns to. A push once moved a splinter's
corners along the arc they were on instead: they strayed from it by millimetres, and it split every
step of a 160 km/h head-on for seconds.

A few welded points in a line have next to no inertia about it, and what a step swings is square to
that line only to within some 10⁻⁴. A body with a millionth of its inertia left there was spun up so,
to more than a turn a step, and the sheet it hung on paid 500 kJ into the finest car's 190 and
200 km/h crashes. Every frame now has at least a thousandth (`SLIM`), too little to be felt.

**Members** (`beam.rs`, `span.rs`, `fiber.rs`, `section.rs`). Rails, pillars, sills. A chain of
stations, each a frame, joined by lengths of real section: a list of thin walls with a gauge. A
length's shape is six numbers (how long it is, its twist, and how far each end has turned from the
line between them, two ways), and the forces are exactly the slopes of the work in them, so
momentum and spin are exact. The metal is followed in strips, four to a wall, at two places along
the length. The member's outline is carried by its stations and is what contact sees.

How the length shares its shape out inside itself is solved within the step, as the least of one
energy: both places carry the same pull, and walls bend and webs shear until they push back alike.
Leaving that unfinished, or a step late, makes energy: wrecks once gained 3 % of a 200 km/h
head-on in the 300 ms after it.

A turned end gives way more easily than one in line, so how fast a length can ring is worked out
again as it bends (`ring.rs`). Turns past 115° are counted as they happen (`swing.rs`), because no
smooth measure of them exists there.

Folds follow the same published work as in sheets, with two differences. A member shows no folds
however short its lengths, so they always have their best length. And metal that yields before it
buckles hardens, so it squashes evenly until folding is cheaper; then *one* fold takes the rest
while the metal round it springs back. That is why a hinge is one fold long and does not depend on
how the member is cut up.

Inside a sharp bend a strip's place can leave it no length at all, or less than none. Where its folds are
packed it still has 27 %, and from there its strain goes on evenly, so whatever it pushes with, squashing it has
paid for. It was once held at 2 % instead, and pushed without being paid: one bent rail made 40 kJ in a
190 km/h wall crash.

| Square tube, cut into 2 to 10 lengths | Members | Right answer |
|---|---|---|
| Pressed, 50 × 1.5 and 100 × 1.8 mm | 0.92 to 1.01 | 1, Abramowicz and Jones |
| Greatest bending moment, 100 × 1.2 mm, share of the plastic moment | 0.73 to 0.74 | 0.69 (Kecman), 0.74 (fine mesh) |
| the same, 80 × 1.6 mm | 0.91 to 0.95 | 0.93, 0.88 |
| the same, 50 × 1.5 mm | 1.05 | 1.00, 0.97 |
| Work to bend it 50°, 50 × 2.5 mm | 0.79 to 0.82 | 0.78 (fine mesh) |
| the same, 50 × 1.5 mm | 0.53 to 0.64 | 0.42, 0.44, 0.45 at 8, 12, 16 cells a side |
| the same, 80 × 1.6 mm | 0.45 to 0.50 | 0.29 |
| the same, 100 × 1.2 mm | 0.28 to 0.30 | 0.28 bent in 20 ms, 0.18 in 40 ms |

So members press and peak rightly, and **once a hinge has formed it can be up to 1.7 times too
strong**. That is model error, not solving error: it does not change with the lengths or the step.
The law packs the fold solid at about 30° and starts another; the finely meshed tube goes on
folding the one it has. Kecman's peak is from [Masuda and Chen
2017](https://intechopen.com/chapters/58298); no measured moment against angle for a square steel
tube has been found that could be read, so the reference after the peak is our own fine mesh.

Rule for builders: a length should be about two folds (4H) or more, which is 12 to 20 cm for rails.
Shorter lengths are right too, but each runs through a whole fold of its own. Longer ones leave a
rail too few places to fold: cut every 25 cm, a car's rails kicked its cabin up 20 cm at the wall,
against 8 to 12 cm on a finer mesh.

**Joints** (`joint.rs`). Bodies welded together move as one frame, and a sheet's point tied to a
body moves with it, so what holds costs next to nothing: a car has thousands of spot welds. What a
joint carries is what it takes to make its two sides move alike, mass times acceleration less what
else pushes on them. The load goes round a loop of welds as current through wires, and is shared
over a joint's spots as bolts share it. A spot holds with its strength, (N/N₀)² + (S/S₀)² = 1, and
the load beyond that draws it open. It lets go once it has been drawn as far as a real one is, so
one step's jolt does not break a weld that would have held. Its strength rises with speed as its
steel's does. The parts then move on as they were moving: momentum, spin and energy are untouched.
The work of drawing a spot out (a few joules) is not counted.

Neighbouring spots between the same two things act as one group that yields as metal does: what one
cannot carry goes to the others before any of them lets go. A solver in which each spot could slip
by itself was written and measured first by making every weld up to ten times as stretchy: crush,
stop and peak at the wall stayed within the scatter between two runs, so it was not kept.

**Mounts** (`mount.rs`). Rubber, bushings, hinges, latches, springs: six ways to shift and turn,
each free, springy or firm, with a damper, rubber's loss, dry friction, a load at which it yields and the work it takes to break.
Loaded several ways at once it yields when Σ (load/most)² reaches 1, and then gives as metal flows,
in each way by load/most²: a hinge bent open does not come out of its door for that. (It used to
lose the same share of every load, which made a block that slid sideways soft from the front too.)
A strut also has a stop at each end of its travel. Without one a hub whose wheel had gone swung nine
metres through the road on its spring.

*How firm a firm mount is* (`room.rs`). As firm as the step can carry, which depends on what else
pulls on the same bodies. Members use nearly all of that, so beside them mounts have a small share. A
body that nothing but mounts holds has the rest for them, less what its own sheets need. Mounts
used to have the small share everywhere, and the light columns of a barrier's honeycomb then gave
several centimetres before they began to crush.

*A mount drawn far out* pushes one of its two sides with a lever as long as it was drawn. That side
is the one that is harder to turn, and the mount is softened as the lever grows, by what it adds to
how fast the mount rings. Before this rule a rider's belt, drawn out half a metre at 190 km/h, turned
its 0.3 kg bracket with 12 kN on that lever, though it had been fitted with none. The bracket's spin
changed sign every step and grew until it struck the floor, and the books showed 296 kJ that contact
had made. `a_far_drawn_mount_does_not_whip_its_bracket` in `joints.rs` holds it to that.

**Halves and webs** (`tube.rs`, `web.rs`). A sill or a door pillar is struck *across*, and is crushed
flat before it bends. One station with a stiff outline cannot do that. So a member can be cut along
its length into an outer and an inner half, each a chain of its own, as the real one is two pressed
shells. What joins the halves is a web: the walls that the cut goes through. Pushed together it
folds by the same law as any wall, and only in the way it is pushed. A closed section has two webs
and an open channel one. A half knows the walls of the other, because the two twist as one tube.

Where a step cannot carry a station's turning, the station is made harder to turn, which leaves
every member at its metal's true stiffness; what is still too stiff then softens, as in sheets.

**Contact** (`contact/`). Nothing is crossed when a step starts and nothing is crossed when it
ends, so which side a thing is on is never in question.

1. *Find* (`watch.rs`, `block.rs`, `see.rs`). The mesh is cut into patches of up to eight points.
   Patches, pairs of patches and pairs of triangles each wait until things have moved enough to
   matter, and two that a plane parts only count what brings them together across it. So what
   slides past, goes away or flies along at 200 km/h costs next to nothing. Eight patches in a row
   make a block, which owns all that is known of its pairs: their waits, gaps and springs. A block
   is one core's work from the search to the pairs that would cross, so cores share it freely.
2. *Push* (`press.rs`). Within the true gauge a spring pushes the pair apart. All the springs that
   lean on a point share the stiffness the step can carry.
3. *Stop* (`solve.rs`, `group.rs`). Before positions move, any pair that would still cross loses
   exactly its closing speed, equally and oppositely, together with every other pair it leans on.
   Which of them push is found exactly (an active set, walked downhill, so it always ends).
   Stops that share nothing that moves are independent, and each such group is one core's work.
   A stop's push can make others meet. Nearly all of those already press on each other, so the
   springs that lean on what was pushed are asked at once, and only then is everything looked at
   again. That takes one round a step in a 100 + 100 km/h head-on, where it used to take five.
   When a pair would first be too close is found with a plane that turns with the two (`shape.rs`).

If that does not settle, or something turns so fast that its real way is a curve and not a line,
only part of the step is safe. Then *nothing has moved yet*: a shorter way is tried, and the rest of
the step follows after it. No step is undone.

Every pair has an energy account. What a spring or a stop takes from the motion goes in, and
no more than that ever comes back out. That is why contact takes and makes nothing. Pairs that
lean on each other push through each other, so one can end a step owing what its neighbour
holds; the group settles it. (Writing such a debt off once made 23 kJ in a 200 + 200 km/h hit.)

A push acts along one line for both sides (`grip.rs`). The two points are seldom quite in line, and
equal and opposite pushes at points out of line would add spin from nowhere.

A pair may dip a tenth closer than its kept gap in a step, because surfaces that slide and turn come
closer along a curve; a stop opens it again by as much, so dips cannot add up. That opening takes work
where something squeezes the pair, so only one that holds energy opens; any other just stops. (An edge
held in a tight fold with 600 kN made 1.3 kJ in a second while two 160 km/h wrecks were pulled apart;
now 0.07 kJ at the worst moment, of 3,400.) What a pair owes counts as made by contact until it is paid.

Pairs that only stop do sink, a tenth at a time: in one crash of a coarse car one came to 10⁻¹² m,
and no part of the step was short enough to go on (`what_owes_sinks_to_a_floor`). So from half the gap
kept on nothing dips any more, but for a hair, and a pair that has come there stays there. At first it
was opened again there instead. Then the wrecks of fast head-ons made 400 W for as long as they lay
still: squeezed with 14 kN, a pair sank, was opened against that, and sank again
(`what_is_squeezed_makes_nothing`).

Whether a pair dips was first told by one plane that must stay between the two for the step. Between long edges that
turn together no plane does, though they hardly come closer, and those were let sink after all, up to a tenth a step. One such
pair, 0.01 mm apart and squeezed with 200 kN, was thrown open every tenth step and made 130 W while the wrecks of a 200 km/h
head-on lay still. Now it goes by how close the two really come (`what_turns_sinks_no_further_either`), and from a quarter of a
second after the blow contact makes nothing more.

`dipped` in `audit.rs` asks every close pair whether it kept to that, and the contact tests ask it at
every step. That finds a hole long before anything is through it. Three were found so:

- Pairs whose way a push changed by less than a micron a step were not looked at again. A jam
  squeezes gaps to less than that, and a corner went through a window by 0.3 microns a step.
- Something that whirls has its sums of ways begun anew now and then. When that happened in the first
  part of a split step, the pairs round it were not told.
- A stop may ask for no more than a pair closes at that moment. Where turning things meet that can
  already be so: nothing was pushed, nothing had changed, and the pair was taken as stopped. Now
  the step is split.

When a step is split only what must turn anew, and what is pushed from then on, is looked at again
(`Watches::go_on`): any stretch of a straight way that was seen to be clear is clear. A pair found
too late to be pushed counts as not yet clear. The first version forgot that, and one fender went
through another at 200 km/h (`what_was_found_too_late_is_found_again`).

What a pair can hold is limited by its metal (`hold.rs`). A sheet struck flat springs until its
Hugoniot elastic limit, σ(1−ν)/(1−2ν), and each m³ holds half that squared over its hemmed-in
stiffness; what is beyond has flattened it and is heat, on a line of its own in the ledger. Steel
comes off a blow at some 7 m/s however hard it was struck. Without this, two engines meeting threw a
scrap of bumper out at over 400 m/s. What has no metal given, as a tyre, springs back in full.

Rubbing and stopping are found in turn, three times each, because each changes the other's answer. A
stop anywhere in a wreck jolts everything it is joined to, and where that lies on the ground friction
has to answer the jolt in the same step. When it only did so before the stops, a wreck at rest walked
off at 7 cm/s, a hair with every stop (`tests/rest.rs`). The springs are asked for what may meet only after both. A
pair that is stopped may not close at all from then on, and rubbing alone holds a good many: asked
before it, 21 kJ of a 56 km/h wall crash went into flattened sheets instead of the 12 to 15 that
steps three to six times shorter come to.

Metal rubs with a friction coefficient of 0.3. A model may say that a part grips more (`Model::rough`),
and then it does so on whatever it touches. How much rubbing takes is reported with every
crash, and [looks too high](measurements/crash-solver-cars.md#where-the-energy-goes).

A run that starts with surfaces already touching is refused: neither would have a side. Overlaps are
put right by whoever builds the model. Shapes over 2 m across are measured in 64 bits, because the
whole-number positions wrap at 4 m. That was a real hole: a triangle stretched to 4.5 m once let a
point through.

**Spinning things** (`tumble.rs`). A splinter's axis wanders wildly. It is followed so that its spin
is exact and its energy does not drift, at any speed.

**Scrap comes to rest.** A crash leaves small rigid pieces, and three things that would stop them were
missing, so some bounced and spun for as long as anyone looked:

- *A piece on one spot* (`pivot.rs`). What hangs on one corner of a sheet, or on some in a line, could
  turn there without any resistance: two pieces of 2 kg went round at 40 rad/s for seconds. In a car the
  sheet has to bend round the spot. That is a plate with a rigid boss in it, which springs by a known
  formula and holds a couple of 21·m₀·a, with m₀ = σt²/4 and a the spot's radius: about 2 N·m for
  0.8 mm of steel. The 21 is computed, the least dissipation over all ways of bending by von Mises'
  rule, and hardly depends on how wide the sheet is. A piece that spins stops after ½Iω² over that
  couple, within 3 % (`tests/pivots.rs`). Three corners or more hold a thing by themselves.
  What counts is a piece's own spots, whatever it is joined to: three side panels in a chain, each on
  a spot of its own, swung by 0.3 m for as long as anyone looked when only the chain as a whole was asked.
  What is glued to the sheet all round a corner is no spot, and the model says so (`Tie::glued`): the
  barriers' honeycomb.
- *A corner that lands* (`hold.rs`). A rigid piece that hangs on nothing came off the ground as fast as it
  met it. It lands on a corner, which yields: dropped from a metre it now comes back some centimetres.
  This holds only where nothing on either side can bend. Given to every pair instead, it took 61 kJ of a
  head-on crash that belongs in the metal.
- *Air* (`air.rs`, `Sim::air`). A light bracket that spins flat on the ground has tips at 30 m/s, and the
  drag on it is some ten times its friction. It is reckoned for loose pieces only.

Four seconds after a head-on crash at 100 km/h the frames had 45 to 160 J, and now they have 7 to 24 J,
nearly all of it in one loose bracket that spins on the ground. The crash itself stayed the same within the
scatter of eight runs.

**Wrecks stop rocking** (`lag.rs`). A wreck rocks on its struts and tyres two or three times a second, and
ours went on for five seconds. Two losses were missing:

- *Rubber* loses about the same share of what it holds in every swing, however fast that is
  ([farm tyres](https://lirias.kuleuven.be/bitstream/123456789/184517/1/08PP024.pdf),
  [an aircraft's tyre](https://ntrs.nasa.gov/api/citations/19800018802/downloads/19800018802.pdf)). It had a
  damper that suited a hopping wheel, 12 swings a second, and took a fifth as much from a rocking car.
  Now four springs with dampers behind them stand beside its spring (`Mount::loss`), and the loss is
  within 12 % of what is asked for from half a swing a second to a hundred. Held still they carry nothing.
- *A strut sticks* in its seal and its guides (`Mount::rubs`): 2.8 N for every 100 N on the wheel, as
  [measured on a MacPherson strut](https://www.researchgate.net/publication/365679473_Friction_of_a_MacPherson_suspension_system_at_various_load_cases),
  which quotes 75 to 350 N a wheel from others. Ours is about 110 N.

Both agree with the textbook's weight on a spring within 5 %, and their books are right to rounding
(`tests/losses.rs`). How much a tyre loses is not chosen by any crash: tyres that were struck
[lose 0.04 to 0.08](https://arxiv.org/pdf/2606.10437), and with 0.05 one resists rolling with a hundredth
of its load, as [those on sale](https://legislation.gov.uk/eur/2020/740/annex/I/part/1) do (6.5 N/kN and less
to 10.6 and more). The tyre before took 46 at 30 km/h and 92 at 56. Ours has sixteen staves that would each
ring by themselves where a real tread is one belt under tension; damping that costs it 5 N/kN more at low speed,
and it takes 25 at 56 km/h. A belt is due when cars are to be driven. At 100 km/h head-on and at 56 km/h into a wall no car as a whole moves faster than
7 mm/s from 2.5 s on, where that took 4 s and 5 s; how it crumples stayed the same within the scatter.

**Several cores** (`crew.rs`, `gather.rs`). Work is cut into the same pieces however many cores there
are, and each point adds up its pushes in the same order. So one, two or four cores end a crash
with the same bits.

**What metal books as heat is what it took from the motion**: the mean of its load before and after a
step, times how far it gave. Booked at the load after alone, heat came out of nothing whenever a stress
rose to its yield within a step (0.7 % of the sheets' heat in a 200 km/h head-on), and when a mount
broke, whose load has gone to nothing by then. The books of that crash close to 0.01 % of its energy
now, where they were 0.1 % off. Only the books changed: every crash ends with the same bits as before.

**What has weight has a surface.** The solver holds up only what has one. A builder must see to it that
everything that can come loose does: a hub, a bracket, a radiator's weight. The Kit's builder
(`car/bare.rs`) gives a bare weight one triangle where it is, and leaves no point off the metal.
Such a triangle is no surface that a car has, so it only stands in (`Model::stand_ins`,
`contact/spare.rs`): it sleeps while anything welded to its body has a surface of its own, and wakes
when that is lost, once nothing goes through it. A radiator that breaks away with a strip of its
support still has a surface, but not where its weight is: on that strip alone it swung about under the
road for seconds. So a stand-in further from all that its piece has than it is wide wakes too, as soon
as it comes within 3 cm of something that never moves. (Waking it at once cost 15 % more in the blow, for
rubbing against crushed metal that no car has there.)

**Damping.** Metal damps its own ringing in proportion to pitch. Each triangle damps the pull
along its own edges, and each crease its own torque, so damping can neither push nor turn a
thing. (Damping the points' forces instead leaked spin.)

**Step.** Explicit leapfrog. Stretching waves cross a triangle far faster than bending ones, so
where the step is too long only the *stretching* is made softer, by just enough. Bending,
yield stress and flow stay the metal's own. `Sim::softened` reports how much metal that is and
by how much.

What it costs, measured on two 300 mm square tubes of 1.2 mm steel meeting at 60 km/h a side
(`--example rates`, 7 cm cells, 20 ms):

| Step rate | Energy in bent metal | Share of the settled answer |
|---|---|---|
| 64 kHz and up | 12 to 13 % | 1.0 to 1.1 |
| 32 kHz | 11.6 % | 0.95 |
| 16 kHz | 8.7 % | 0.7 |
| 8 kHz | 7.0 % | 0.6 |
| 4 kHz | 1.0 % | 0.1 |
| 2 kHz | 0.2 % | 0.0 |

The step a mesh needs grows with its cells. On a whole car of 25 cm cells the answer settles from
8 to 16 kHz ([measured](measurements/crash-solver-cars.md)). Before hidden folds were modelled the
same mesh needed 128 kHz: metal that folds pushes back far more softly than metal that squashes, so it
hides less behind a soft step.

**The step may change as a run goes on** (`Sim::fit`). Metal, webs, mounts and pressed surfaces go on
holding the energy they held, so none appears and what cannot be kept is booked. Three rules make that
true. What a member's station weighs when it turns is settled once, for the shortest step to come: a
station that got lighter would have to spin up on energy from nowhere. And forces act from the middle of
one step to the middle of the next, however long each is. And its first half is the end of the last step, so
there it is the metal as it was then that pushes; stiffer or softer metal begins half way. Changing every
millisecond of a crash without that third rule put its books out by 1.5 %, and with it by 0.1 %.

`pace.rs` uses that, for whoever asks (`calm=2000` in `--example crash`; it is off otherwise). Nearly all
bending is over within 160 ms, and what goes on after it, sliding and rocking, does not need stiff metal.
So once a second more of what metal takes up and contact pushes with would add less than 5 % to what the
metal has taken up, steps get longer, and the moment it is twice that they are short again. The first
touch of a blow then falls into one long step, which makes no difference that shows in eight runs.

Steps must not get long at once. Softer metal with the same energy in it pushes less, and what it held in
place springs out: the seats jerked at 8 g. Growing by a tenth every 5 ms, which is slow against how
fast a wreck shakes, they feel 2.6 g, and with even steps 2.7 g.

**It stays off since metal can tear.** Two wrecks from 70 km/h each (35 cm cells, 1.5 s) tore at 65 places after
they had stopped with 2,000 steps a second, and nowhere with even ones. A long step softens metal so far that it holds
next to nothing: at 2,000 steps 84 % of a car's sheet would have to be drawn a third longer before it yields, at
16,000 only 1 % ([measured](measurements/crash-solver-cars.md#speed)). It is then drawn further than the metal would be, and
nothing tells that stretch from a real one.

## The car, from the Kit

`car/` in the lab makes the model. The solver knows none of what follows.

- **What bends and what does not** (`parts.rs`). A part under two cells of metal, and under a cell and
  a half long, is one rigid piece. A narrow part that is longer bends, however little metal it has.
  Judged by its metal alone, the strip under a door's window was a rigid bar a metre long: a pole
  met 125 kN there where the real cars had 10 to 20.
- **Boxes pressed into panels become members** (`hollow.rs`). The top of the rear panel, where the boot
  latches, is a closed box 13 by 5 cm that the Kit has only as shape. So are the shelf's rear edge,
  which carries the lid's hinges, and the upper rails beside the engine. Cells of 25 cm made one flat
  sheet of both walls. At 56 km/h into a wall the lid and the panel's top came 25 to 29 cm forward, from
  slowing down alone; now 4 to 9 cm. A panel whose walls stand 12 mm to half a cell apart is sliced
  every 4 cm. Where the slices close, that stretch takes the outline found there and its own share of
  the panel's mass. The rest of the panel holds on to it as one piece of metal, with no weld to let go.
  A channel open on one side stays a sheet.
- **Window frames are tubes** (`frame.rs`). Round a door's window runs a closed section, 5 cm wide and
  2.3 cm deep. The Kit fits one sheet to a part, so it had a flat strip there, 2.4 to 5.2 mm thick, with the
  mass of both walls: about a hundred times softer sideways. The frames waved like ribbon and hung across the
  opening, and a cart dented the door 26 cm at its upper edge, where real ones left 16. The Kit
  knows how thick the metal is that it measured, and how far to either side of the strip it lies. Where a strip
  is over 1.5 times that thick, it becomes a tube along its middle, as wide, that deep, and as heavy.
  Four of the Kit's parts are such strips, and all four are these frames. The dent is now 18 cm. The sill takes
  more of the push instead and dents 16 cm, from 14; the finer car had 15 there already, and real ones have 12.
- **Overlaps are cleared without losing parts** (`clear.rs`, `weave.rs`). Panels that the Kit draws through each other must
  start apart. Cutting away what crossed took 0.46 m² of the car's 33 m² of sheet, the beam above the windscreen with it.
  Now a sheet that weaves through another is first put on its own side of it as a whole, moved by a fifth of a cell at the
  most. What still crosses is cut finer, and only the pieces that cross go: 0.15 m². `gaps.rs` counts the fasteners that hold
  nothing within a cell of them, 29 of 429, and `tests/kit.rs` that no part is lost.
- **A joint outlives the metal cut from under it** (`rejoin.rs`). Some of those pieces had a weld at their
  corner, and it went with them. Which ones they are changes with any change to the car: once it was a strut tower's
  last hold on the wall beside it, and by standing the car bent the panel in front by 0.27 %. Now what is left of
  the sheet next to such a joint, within 0.4 of a cell, is held by it: two or three places in a car. It bends by 0.12 %.
- **What is rigid and long is held at both ends** (`build.rs`). A tail lamp hung on one end swung like a door.
- **What is cut in two** (`rod.rs`). A closed or open section of four corners or more, at least 4 cm
  deep in the direction it can be hit from, and on average no more than 30 cm under the outside of
  the car. That finds the sills, the door pillars, the bumper beams and the beams that carry the
  radiators, on any car.
- **Joints** (`holds.rs`, `welds.rs`). Spot welds have the strength and stretch that weld tests
  found, and a test holds them to it. No joint of two members is left hanging on one or two spots.
  A weld goes by the thickness its sheet was measured at (`Piece::measured`). The Kit makes a part's
  sheet thinner where it is drawn with too much area, so that its weight comes out right; by that
  thickness, small brackets had half their strength, and the rear door's beams came off in 10 ms.
  Subframes hang on M14 bolts of class 10.9, 72 kN each, or on what the nut tears out of the rail.
- **Doors hang on their pillars** (`hang.rs`, `mounts.rs`), at the places where the Kit measured their
  hinges and latches. A hinge that sits on a painted side holds the pillar behind it. A hinge yields
  at 35 kN, two M8 bolts of class 8.8 sheared, and a latch at 18 kN, between the
  [11 kN that the law asks for](https://www.law.cornell.edu/cfr/text/49/571.206) and the 29 kN of its
  three M6 screws. I found no published tests of what real ones hold. A hinge's
  straps then fold by their length, 4 cm, and a striker bends over by 2.5 cm (both assumed) before they
  let go. With no more than the law's minimum, at guessed places, the front doors flew off at 60 + 60 km/h.
  With hinges that gave 1 cm, the rear door's came out in the side test, where none did in four real ones
  (NHTSA 7517, 7523, 8558, 8560).
- **What a mount holds has a weight.** Each hinge plate gets 0.25 kg of its door or pillar. On a
  6 g plate a 35 kN hinge is a spring that no step can follow: it span up to 10,000 m/s and made half
  of a crash's energy out of nothing. The solver does not refuse such a model yet.
- **A car that the Kit does not have** (`listed.rs`) comes as a list of its parts: `--example car -- 0.25 OUT from=LIST.json`.
  Each part is a sheet by its triangles, a member by its path and outline, or a block, with its metal, gauge and
  weight; then come the joints with their places, bare weights and what carries them, and the axles. It is cut to
  cells like the Kit's car, and the solver sees no difference. A list that cannot be a car is refused with the
  reason: a weld more than 8 cm from metal that it is to hold, a bolt or hinge more than 25, a name that is missing or there
  twice, or a front axle that is not where `z` counts from (people sit, and poles strike, by that). `crash` puts two
  people into a car as heavy as the Kit's; `all=KG` and `each=KG` say otherwise for another.
  `tools/vehicle-kit/list_car.py` makes a node-beam car from the same list ([how, and how the two compare](vehicle-kit.md#a-new-vehicle-from-one-list)).
- **The front subframe is a frame** (`cradle.rs`). The Kit has one solid block for it. As a block it
  hit the wall with 300 to 470 kN after 20 ms, where the real cars' load cells had 45 to 70, tore
  off all its bolts, and left nothing to push on the engine later. The Kit's own bolts, engine
  brackets and mass centre lie on a rectangle, so it is now four welded box tubes on those lines.
  Their 70 × 60 × 2.3 mm is an assumption: steel cradles of this class are pressed from 1.8 to
  3.1 mm sheet and weigh [15 to 35 kg](https://www.steel.org/wp-content/uploads/2021/02/02-Track-3-McKune.pdf).
- **The steering is a rack on the subframe and a column on the dash** (`rack.rs`). The Kit has both as one solid
  1.4 m across and 14 cm thick, bolted to both. It is that thick because the older solver takes no thinner
  block (`LUMP_HALF` in `fit_lumps.py`), and that long because the rods to the wheels are in it. In a crash it
  filled the gap between engine and firewall and held the dash off the subframe like a strut, up to 75 kN. It is a tube
  45 mm thick and 625 mm long now, the size of [a rack that is sold for a
  car](https://www.nws-rackbar.com/steering-rack-rebuild-kits/steering-rack-bar/steering-rack-bar-for-vw.html). The
  column's 8.7 kg ride where it is bolted. Its shaft has joints and slides together, so it is not drawn. Nor are
  the rods to the wheels, which their arms' mounts hold straight.
- **A strut pushes with a whole plate** (`strut.rs`), as wide as [a mount that is sold for a
  car](https://partsfinder.bilsteingroup.com/article/febi/27362), 155 mm. Held by its three studs alone, the finest mesh
  let them punch into the tower's top as the car stood. Where panels overlap and are moved clear of each other, the plate
  stays and the other panel moves. A test holds a standing car to 0.2 % of lasting strain, which is how a steel's yield
  point is defined.
- **The engine** keeps the Kit's mass and inertia and gets a skin 0.625 m deep. The Kit's box is the
  solid with that inertia, which is smaller than a real engine with its manifolds. Four-cylinder
  engines of about this size are 608 to 642 mm deep.
- **Tyres** (`tyre.rs`) are sixteen staves of tread on springs round a rigid rim, as stiff as a
  published relation of a tyre's size and pressure has it. A rigid wheel jammed between wall and
  sill. They slide on dry concrete with a coefficient of 0.75: locked wheels were
  [measured at about 0.76](http://mfes.com/friction.html), and
  [0.6 to 0.8](https://assets.noviams.com/novi-file-uploads/ndaa3/pdfs-and-documents/publications_videos/Crash-Reconstruction-Basics.pdf)
  is what investigators go by. Metal's 0.3 let a car that was hit from the side slide away too fast.
- **Windows are as thick as they are heavy** (`parts.rs`). The Kit gives a windscreen the mean gauge of the
  layers it was measured in, 1.8 mm, and lets the rest of its mass ride on it. It has 5.2 mm of glass now, the
  rear window 3.7, front doors 3.2 and rear doors 4.3.
- **Blocks are cut back** (`boxes.rs`) only on the side where something else reaches into them.
- **It is loaded as the tested cars were** (`laden.rs`, off with `empty=1`): riders on their seats'
  beams who swing to and fro at 7 Hz (assumed: that stops them within 0.2 to 0.3 m), and ballast in the boot up
  to the test's weight.
- **Riders have bodies** (`people.rs`), as wide and heavy as crash-test dummies ([a
  man](https://www.humaneticsgroup.com/sites/default/files/2020-11/es-2-tps.pdf), [a small
  woman](https://www.humaneticsgroup.com/sites/default/files/2020-06/sid-iis-tps.pdf)): a stiff trunk, and on
  either side a leg, and an arm with ribs, that go in at the loads the dummies are checked with ([49 CFR 572.184 to
  572.188](https://www.law.cornell.edu/cfr/text/49/part-572/subpart-U)). A side crash needs them. The doors meet them
  within 30 ms and their weight pushes back; until then the car goes from under them, held to them by no more
  than the friction of a seat's cloth (0.4, assumed). In the cart's side test (eight runs of each) they took the dent
  at the hip from 0.292 to 0.249 m and in mid-door from 0.326 to 0.289, where two real cars had 0.24 and 0.27. Assumed
  too: how far from the car's middle they sit (0.38 m), and that arms add 5 cm to her chest on the side where
  its maker leaves one off. Left out: heads, and what the seats and the doors' trim would add. From front to back they
  cannot be squashed, and at 190 km/h into a wall that shows. The cabin is gone by then, the riders are between the
  dashboard and the floor behind them, and the car crushes 1.97 m where it was 2.39. Some of that is real, for people
  take up room. How much is not known. It is not their weight (2.33 m when that is let go early), nor how long their
  thighs are (2.01 when those give way at the 10 kN a thigh is allowed to bear).

### What the wall feels, and when

The wall is a grid of load cells like the laboratories', and the runner prints its force by region
over time. That is what found the subframe. Crush, stopping time and peak could all look right with
the wrong parts carrying the load.

Force at 56 km/h (kN), means over 5 ms. Ours is solved finely (15 cm cells, 48,000 steps), two runs:

| After | Two real cars | Ours, steering as a block | Ours, as a rack |
|---|---|---|---|
| 10 to 15 ms, the rails begin to fold | 276, 224 | 338 | 340 |
| 20 to 25 ms | 332, 409 | 638 | 628 |
| 25 to 30 ms, the engine meets the wall | 697, 794 | 823 | 731 |
| 35 to 40 ms, between the humps | 382, 367 | 321 | 343 |
| 50 to 55 ms, engine and subframe pushed from behind | 539, 605 | 691 | 310 |
| 65 to 70 ms | 295, 299 | 158 | 293 |
| 80 to 85 ms | 116, 116 | 17 | 145 |

As a block the steering made the second hump too, but too hard and too short: the cabin stopped dead on a strut that no car has,
with 72 g where real ones have 40 to 47. As a rack the slowing fits better (40 % off the mean of the real curves, which are 20 %
off each other; it was 60 %), the car crushes 0.68 m like a real one (0.67; it was 0.59), and the second hump is half as high as it
should be. The engine meets the firewall at the right time, 40 ms, so there is no gap too many. What stands behind the firewall
gives way too easily. The Kit has nothing there: no brake booster, heater or air conditioner, which in a real car are what an
engine that comes in pushes on.

**The first hump is too early and too low down.** Our subframe's nose is too stiff. It meets the wall with 360 kN at 25 ms, where the
real one's cells had 100 to 140. That jolt shears the two bolts at its rear, and it is no longer there to be pushed
at 50 ms. Bolts as strong as an M14's own shank (72 kN for 56) go all the same, 4 ms later. The walls of its tubes are an
assumption, so they are not what to turn until it fits: the shape of a real one has to be found first.

### Where the engine and the cabin are, and when

The real cars also had accelerometers on top of the engine, below it, and on the cross member under the rear seat.
Summed up twice, they say how far each had gone (m). No part of the car was built from this:

| After 56 km/h | 20 ms | 30 ms | 40 ms | 50 ms | 60 ms |
|---|---|---|---|---|---|
| Engine, two real cars | 0.31, 0.31 | 0.41, 0.40 | 0.41, 0.39 | 0.40, 0.39 | 0.39, 0.39 |
| Engine, ours | 0.31 | 0.43 | 0.44 | 0.44 | 0.44 |
| Engine, ours solved finely | 0.31 | 0.43 | 0.44 | 0.43 | 0.44 |
| Cabin, two real cars | 0.29, 0.29 | 0.42, 0.42 | 0.53, 0.52 | 0.61, 0.60 | 0.66, 0.64 |
| Cabin, ours | 0.29 | 0.41 | 0.51 | 0.59 | 0.65 |
| Cabin, ours solved finely | 0.29 | 0.41 | 0.51 | 0.59 | 0.65 |

## Checking it

```bash
cargo test --release -p engine-crash -p engine-crash-lab
```

- `engine-crash/tests/sheet_theory.rs`: stretch, droop, pitch, yield load, plastic moment and
  spin against textbook answers.
- `engine-crash/tests/beam_theory.rs`: a member's droop, pitch, twist, buckling load and plastic
  moment against textbook answers, and one tumbling free.
- `engine-crash/tests/joints.rs`: a weld's load and the load it tears at, a ring that flies apart
  and loses nothing, an engine's pitch on its mounts, a door on its hinges, a mount that yields and
  breaks, and a panel that peels off a rail and is then hit by it. All against exact answers.
- `engine-crash/tests/tear.rs`: a strip that tears in flight keeps its mass, momentum, spin and energy; a
  hood's lining tears off along the fold; a test piece stretches as its data sheet says; and a sheet with a
  speck of tiny cells stretches nearly as far as one without.
- `engine-crash/src/portion.rs`: no metal is counted on twice, and a sheet with a speck does not ring up in a step
  100 times too long. Counting on twice the metal, it does.
- `engine-crash/src/span.rs`: a length crushed flat and bent double books all that is done to it.
- `engine-crash/src/sim/steps.rs`: a crash whose step changes every millisecond keeps its books to 0.1 %.
- `engine-crash-lab/tests/plate.rs`: the cone through a plate, on two meshes, against the real test.
- `engine-crash/tests/extremes.rs`: splinters, slivers, torn triangles and stubs thrown about far
  harder than a crash does, a ring spun round a post, and a splinter rattling between two plates.
  Their energy has to stay accounted for, and rigid things have to keep their shape.
- `engine-crash/tests/bodies.rs`: a spinning plate and a corner's blow against the exact answers,
  and blocks thrown at each other and a sheet.
- `engine-crash/tests/rest.rs`: a block jammed against another on the ground stays where it lies, and a
  strut stops at the end of its travel.
- `engine-crash/tests/blows.rs`: a plate thrown at a wall comes back no faster than its metal can
  spring, and a scrap caught between two engines is not shot out.
- `engine-crash-lab/tests/tubes.rs`: tubes against the published folding force on five meshes
  each, and an off-centre pair against a mesh fine enough to show every fold. Members in four
  divisions against the same force.
- `engine-crash-lab/tests/bends.rs`: members bent to 50° against Kecman's peak, against each other
  cut into different lengths, and against a mesh fine enough to show the hinge.
- `engine-crash-lab/tests/materials.rs`: one box and one hit in four materials.
- `engine-crash-lab/tests/contact.rs`: tubes, sheets and hoods at up to 200 + 200 km/h, a
  stack squeezed flat, an endless squeeze, and crushed tubes drawn apart again. Every step's
  motion is asked by `crossing.rs`, which shares no method with the solver, whether anything
  crossed.
- `engine-crash-lab/tests/kit.rs`: a whole car is built, weighed and stood on its wheels; two meet at
  200 km/h each; two that met at 60 are dragged apart; a cylinder is pushed into its doors. It takes
  about 5 minutes.

Whole cars:

```bash
cargo run --release -p engine-crash-lab --example car -- 0.25 /tmp/car
cargo run --release -p engine-crash-lab --example crash -- /tmp/car/kit.model.json headon speed=200 out=/tmp/rec
```

`rest=1` goes on until the wrecks lie still, and `tow=1` then drags them apart. `rest` means that 95 % of
what still hangs together has moved less than 2 cm/s for half a second. The
page plays such a recording slowly at first and then faster, up to real speed.

The crashes there are (`src/crash.rs`), and the [standard scenarios](crash-reference.md) they set up:

| Name | What | Scenario | Real tests beside it |
|---|---|---|---|
| `wall` | Straight into a rigid wall | S11 at 56 km/h, S12 at 40, S07 at 190 | NHTSA 8545, 7520; 9692, 7793 |
| `offset` | A crushable block over 40 % of the front, driver's side | S01 at 64, as it is really tested | |
| `rigid` | The same, rigid | S01 as this repository has it | Video |
| `block` | The same, 0.9 m wide | S10 at 200 | Video |
| `side` | A 1,368 kg cart with a crushable face into the driver's side, crabbed at 27° | S14 at 62 | NHTSA 7517, 8560 |
| `square` | The same, straight | S03 at 50 | |
| `corner` | A 2,490 kg cart at 15° into 35 % of the front, driver's side | The oblique test, 90 | NHTSA 8790, 9124 |
| `pole` | Carried sideways at 75° into a 254 mm pole | S13 at 32 | NHTSA 7523, 8558 |
| `headon` | Two cars, whole fronts | | |
| `half` | Two cars, half of each front | S08 at 55 each | Video |
| `post` | Nose into the same 254 mm pole, at its middle | | |
| `broadside` | Carried straight sideways into the same pole, at its middle | | |
| `hammer` | 2,750 kg of steel, 1.0 by 0.5 by 0.7 m, straight down on the roof of a car that stands | | |

Those that need another vehicle (S02, S04 to S06, S09) are not set up yet. The pole has the tests' real shape and strikes where theirs did, 1.11 m behind
the front axle. As there, the car is carried on pads and does not grip the road; ours slide with 0.3,
which slows it by about 3 % by the time it stops. The runner prints the force on the barrier as well as the
car's own motion, both filtered as the tests' are. For a car hit from the side it prints how deep the
dents are along the tests' five heights, as the laboratories measure them: how much further in the
outermost surface is, laid over the car as it was by the half that was not struck. The deepest is
looked for only where the cart or pole faced the car.

`python3 tools/crash-study/suite.py run OUT` crashes the car in all eleven tests that need no other
vehicle, `show OUT` prints them beside the real cars' numbers, and `page OUT FOLDER` puts their
recordings on a replay page. `runs=8` does each eight times, the car a little askew, and gives the
scatter. Do that before believing a peak: over eight 56 km/h walls the crush was 0.64 to 0.67 m and
the hardest slowing 42 to 71 g, so a single run can look right by luck.

**The doors.** The law also asks how hard a door is to push in: a 305 mm steel cylinder goes slowly
457 mm into it ([49 CFR 571.214, S6](https://www.law.cornell.edu/cfr/text/49/571.214)). That tells a
weak door from a wrong crash. `--example door` does it, without seats, and the Kit's tests ask it of
both doors:

| Force (kN) | Asked | Front door | Rear door |
|---|---|---|---|
| Mean over 152 mm | 10.0 | 18.3 | 27.4 |
| Mean over 305 mm | 15.6 | 32.1 | 52.0 |
| Most within 457 mm | 31.1 | 66.3 | 97.0 |

## Crushable barriers

`src/barrier.rs` builds them from published numbers. Honeycomb folds up at one steady pressure until its
folds are packed, so a block is columns: small bodies behind the corners of the sheet on its face, each on a
mount that yields at the pressure times its patch. The sheets are metal like the car's.

Folds form at the end that is struck, so what is behind them still holds its shape: columns are glued to
their neighbours by the honeycomb's shear strength times the area between them. That makes a block between
two sheets a sandwich, which bends as a beam. The offset block's bumper is sawn through twice from side to
side, as its rule says, so its three rows are not glued to each other.

This decides what a struck car looks like. The side cart's bumper is a sandwich between two 3.2 mm plates.
In the real tests its dent is level across both doors and the pillar between them (231 to 247 mm at the
hip). Before the columns were glued, the plates had their real gauge and the mounts their room, it
wrapped round the pillar: 407 mm in the rear door and 179 at the pillar.

| | Honeycomb, front to back | Faces | Weight, balance | From |
|---|---|---|---|---|
| Offset block | 90 mm at 1.711 MPa (330 mm high); 450 mm at 0.342 MPa | 0.81 mm | fixed | [49 CFR 587.14](https://www.law.cornell.edu/cfr/text/49/587.14) |
| Side cart | 102 mm at 1.69 MPa (203 mm high); 381 mm at 0.31 MPa | 3.2 mm before and behind the bumper, 0.81 mm | 1,368 kg, 1.129 m behind the front axle | [49 CFR 587.6](https://www.law.cornell.edu/cfr/text/49/587.6), [TP-214D](https://www.nhtsa.gov/sites/nhtsa.gov/files/tp214d-09_app_b_checksheets.pdf), [a model of it](https://www.dynalook.com/conferences/european-conf-2001/development-and-validation-of-a-us-side-impact.pdf), [a maker](https://www.argosyinternational.com/products/crash-test-barriers/nhtsa-fmvss-214-side-impact-barrier/), NHTSA 7517 |
| Oblique cart | 300 mm at 0.724 MPa; 300 mm at 1.711 MPa | 2.3 mm, 0.5 mm between | 2,490 kg, 0.907 m | [a maker](https://www.argosyinternational.com/products/crash-test-barriers/nhtsa-oblique-small-overlap-mobile-deformable-barrier/), NHTSA 8790 |

- **Checked**: each soft block alone takes its certified force to within 3 % all the way. With the bumper
  on it takes 5 % (offset) and 16 % (side) more work, because the sheet beside the bumper is drawn down; that is
  the same however short the steps are. The side face takes up 124 kJ where its maker says 124 to 139 kJ.
  Pushed in by a bar 0.36 m wide, the side cart's bumper takes 1.05 times what beam theory gives for a sandwich
  on a bed that crushes. At 16,000 steps a second it takes two centimetres to reach three quarters of that.
- **Shear strengths** are a maker's for honeycombs that crush at the same pressure
  ([CR III 5052](https://hexcel.com/wp-content/uploads/2025/12/HexWeb_CRIII_DataSheet.pdf)): 1.4 MPa
  across the ribbons and 2.2 MPa along them for the bumpers, 0.38 and 0.64 MPa for the soft blocks.
- **Assumed**: the densities of the harder honeycombs, how high the oblique cart's weight is and how hard it is
  to turn, both carts' wheels, that they have no springs, and that folds pack at 73 % of the depth, as in sheet metal.
- **In doubt**: the side bumper's plates. [Honda's model of this cart](https://global.honda/en/technical-review/PDF/021-1/21-1_150e.pdf)
  has 3.175 mm before and behind the bumper, and NHTSA's procedure says so too. [Another maker](https://afl-crashtestbarriers.fr/wp-content/uploads/2024/06/FMVSS-214.pdf)
  prints 0.3 mm, with which the face would weigh 6 kg less than the 25 kg published for it.
- **Air** (`Mount::air`). The cells are shut at both ends by the sheets glued to them, so a crash presses
  their air as a gas: p = p₀ ((h₀/h)^1.4 − 1). The certified strengths are without it: they are of small open
  samples, pressed by 5 mm a minute. None of the rules mentions a vent. *Checked* against a real cart that ran
  into a flat wall at 35 km/h (Honda's figure 9; its axes have no numbers, but its area is the cart's energy,
  and the rest of the face touches one bumper's depth in): ours goes in 0.228 m, the real one 0.227. Without
  air it was 0.261. The force is 0.90 to 1.18 of the real one from 50 mm on. Nothing was adjusted to it.

Two tubes, sheets or hoods:

```bash
cargo run --release -p engine-crash-lab --example clash -- tubes speed=200 out=/tmp/rec
```

runs a scene, prints where the energy went and saves a recording. `--example tube` crushes tubes
of any size on several meshes at once (`mesh=4,12f,b3` is 4 cells a side, 12 without hidden folds,
and a member of 3 lengths), and `bend=50` bends them instead. `--example bench` times a step; on one
2.1 GHz core a triangle takes 50 ns and 74 ns while crushing, and a separate length of member with
its two stations and its skin 1.2 µs and 1.9 µs.

How far your own computer is from real time with one, two and four cars crashing:

```bash
cargo run --release -p engine-crash-lab --example live
```

It takes a minute or two, and gives for each crash and number of cores how long a second of it takes, at its
hardest and once it is quiet. ([Here](measurements/crash-solver-cars.md#speed) is what it says on the machine
that all of this was measured on.)

**Eight numbers at a time** (`simd.rs`). Metal and pairs are worked on in eights: in one register with AVX2, in two
on 64-bit ARM (Apple's processors among them), and as plain arrays elsewhere. A test holds what each
machine uses to the plain arrays, operation by operation and bit by bit. The ARM version passes it and
the solver's other unit tests under an emulator; it has not been timed on a real ARM machine.

## The paint

The solver never sees any of this: it is the Kit's own drawing (`kit_midsize.glb`: body panels, glass,
lamps, seats) laid over a finished recording. `src/paint` in `engine-crash-lab` ties it to the metal
once, and `tools/crash-replay/scene.js` moves it.

- **Each drawn corner lies on the nearest triangle of its own part**, at a fixed place and distance
  from it. A part the solver has no sheet for follows the metal next to it on the same door, lid or
  body. Half of all corners are within 20 mm of their metal.
- **No drawn triangle spans two pieces of metal**: sheets that share corners, or one member. A part cut from
  several sheets is several pieces. Where they come apart the drawing tears; tied to both, it was stretched
  between them into threads metres long.
- **Where the metal tears the drawing is cut** (`torn.js`): a drawn triangle over the crack goes in pieces, each with
  the side it lies on, from the moment the solver parted them.
  One that lies over two pieces of metal side by side that are joined only a long way round, like a sill and the floor
  next to it, is cut from the start. Else what tears off elsewhere draws it out into a thread.
- **What stands off its metal hangs from it** (`paint/hang.rs`): wheel-arch liners, window trim, grilles, carpet. Tied corner by
  corner to the nearest triangle, neighbours went with different metal and every fold became a saw. So such a drawing has
  hangers 8 cm apart, each on the metal round it, and is spread between them. Two that are pulled far apart have torn: each
  side stays whole with its own metal, only the triangles that would bridge the gap are left out, and the gap stays open.
- **Layers** (`layer` in `paint/mod.rs`): the metal of two sheets never crosses, but each drawing stands off its own, so an
  inner panel could show through an outer one. Skin, what is on it, what is in it and a door's lining are drawn up to 3 cm
  nearer or further (a lining's back 15 cm) when it is decided which is in front. Nothing moves.
- **What keeps its shape** (seats, dashboard, wheel, mirrors, handles) moves as one, with the best fit
  of all the metal round its foot.
- **Dents are round and folds sharp**: a corner turns with the triangles round it that have turned
  alike (all of it within 30 degrees, none beyond 70).
- **Folds that the metal is too coarse to show** (`paint/crumple.rs`, the `fold` example, `folds.js`; only if asked for). A cell that
  is longer than a fold [shortens inside itself](#the-parts) at the work real folds take. Paint laid flat on it shrank with it, which no steel does,
  so a crushed hood looked like a pillow of plastic: at 56 km/h into a wall its outer sheet is 6.8 % shorter on average, over 15 % in a fifth of it, and nowhere
  more than 0.2 % longer. So a finer sheet (2 cm) is laid over the cells of the skin after the crash, one way: it keeps its length, bends
  at its own gauge until it yields and then for good, and lies on its cell as if on springs that make packed folds as long as the solver's.
  No number is fitted to a picture. In its tests a panel pressed 3, 6 and 10 % shorter keeps its length within 2 %, its folds are within a factor of
  two of the length and height that the energy foretells (longer by half: they keep the length that they had at first), a pulled one stays flat, and
  78 % of the bend of steel stays when it is let go but 18 % of that of a bumper's plastic. It takes 15 s for a car and stands off by 30 mm at most.
  The metal, its contact and its recording stay as they were; without folds in the recording the page draws what it did.
  Where metal only bent (less than half a percent shorter) nothing is added: there the solver's flat triangles would show.
- **Paint comes off creases of steel, and stays on plastic** (the same example and files). A crease of a crushed box rolls round 0.72 (C t²)^⅓
  (Wierzbicki and Abramowicz 1983), 4 to 5 mm for a panel. That stretches its face by about a tenth, more than baked paint takes, over
  that radius times the angle: 4 to 9 mm. So that share of the paint goes along a line that is bent for good by over a radian, none under 0.6 (both
  assumed, from pictures of wrecks; I found no published test of a car's paint in such a bend). It goes in flakes of a few millimetres, primer at
  their rims and bare metal inside. Bumper covers keep theirs: their paint is
  [mixed with a flex additive](https://msp.images.akzonobel.com/prd/dh/nusbav/documents/27/f2/26/bc/tds_sikkens_lv_eoa_english.pdf) and they bow rather than crease.
- **Slimmed** from 1.16 million triangles to 528,000, by taking out corners whose surface moves by less than
  0.4 mm, and leaving no edge over 50 mm. Collision uses the solver's own mesh, whole.
- **What it cannot show**: a thing drawn without metal of its own (the steering wheel, a seat's back)
  touches nothing, and may stick out through a panel. "Collision metal" on the page shows what the
  solver has.
- **Glass** (`glass.js`). A pane goes when the solver breaks it, and dice are drawn between the pane's points: while
  they fly near each other a die is where it was among them, and later beside the nearest. How they spread round
  the points, and the pattern of a windscreen's cracks, is the drawing's alone; which triangles are cracked is
  the solver's. Trim is tied to the metal round a window, never to the glass.
- **How jagged it looks** is counted by `tools/crash-replay/teeth.mjs`: what drawn edges grew by, and apart from that the
  surface that is not drawn. Read both: the first version of the hangers left out whole patches, up to a quarter of a wheel arch's
  liner, and by the first number alone looked nearly perfect. At 25 cm cells, before hangers and with them:

  | Crash | Edges grew by | Not drawn |
  |---|---|---|
  | Head-on, 100 km/h each, at 120 ms | 773 m, 123 m | 0, 0.7 % |
  | Pole, 32 km/h, at 100 ms | 157 m, 23 m | 0, 0.2 % |
  | Side, 62 km/h, at 200 ms | 165 m, 21 m | 0, 0.2 % |
  | Wall, 56 km/h, at 200 ms | 179 m, 27 m | 0, 0.3 % |

- **Window frames** hang out in the open once a door's top bends away from the roof. The Kit has them as one flat strip on a
  2.5 or 5 cm grid and drew the grid's staircase; `kit/drawn.rs` now smooths the outline of every closure's inner panel. The
  physics files are the same bytes.
- **Tried and rejected**: sharper folds (all of it within 12 degrees, none beyond 40, or less). Hoods look less like pillows, but the
  drawing's triangles do not follow the metal's edges, so each fold becomes a ragged line. Also a bed for the folds above that is as stiff as elastic
  bending asks for: once steel yields it bends fifteen times as easily, and the folds then got shorter the finer the sheet was.
- **Still wrong**, by cause, from a review of stills and sequences of eight crashes:
  - *Mesh and step*: the trunk ripples too much. Part of it was ours: the builder threw away metal and holds where parts
    overlapped (see [the car](#the-car-from-the-kit)). With those kept, the outer lid's faces turn by 3.4 degrees instead of 4.7
    (rms, 56 km/h offset at 0.1 s, four runs each) and the inner lid's by 6.1 instead of 7.2. The finest car's outer lid turns by
    1.8. In a picture the tail looks almost the same. Finer cells for the lid alone do not help. Joining the lid's edge to its
    inner panel all round makes it stiffer on a bench and ripple more in a crash, 4.8 degrees. Big folds look puffy, and
    reflections and lower edges polygonal, also for want of finer metal.
  - *Material*: the plastic of bumper covers cracks since its sources were followed (`Material::plastic`), beside the struck
    corner of an offset crash, not at a wall. Cells of 25 cm seldom show the stretch at a sharp crease, so it
    cracks less than a real cover would. How much of a bend springs back we found no measurement of.
  - *Windscreen*: at 100 km/h each it folds deeply. It is not stretched like cloth: its area stays within 2 %, while the front of
    the cabin comes from 0.93 m to 0.55 m below the roof's edge and takes the glass along. Whether a real one would leave its glue
    first is open.
  - *Not known to be right*: how far a fast head-on throws the tails up. They rise by 8 degrees at 80 km/h each, 24 at 100, 52 at
    130 and 88 at 160, where a car then stands on its nose for 0.6 s. That pause is as it should be: the middle of the car
    slows by 8 m/s² as it rises (the plain mean of its points, not its centre of mass), and a car that balances within
    5 degrees of upright takes about as long to fall as a pendulum of its height. How hard the crash turns it we could check
    against nothing: we found no pitch measured in a real crash above 56 km/h.
  - *Kit*: bits of fuel flap, tail lamp and lower grille stick out; riders are plain boxes, drawn dark blue like clothes.
  - *Drawing*: dice hang in window openings; a door's lining shows through its skin where a barrier presses.

```bash
# From engine/: the drawing (some minutes, once), the car, its paint, a crash, and the page's folder.
cargo run --locked --profile fast -p engine-softbody-lab --example vehicle_gen_rig -- kit_midsize --out "$PWD/out/gen/kit_midsize_new"
cargo run --release -p engine-crash-lab --example car -- 0.25 out/crash
cargo run --release -p engine-crash-lab --example paint -- out/crash/kit.model.json out/gen/kit_midsize_new/kit_midsize/kit_midsize.glb out/crash/car.json
cargo run --release -p engine-crash-lab --example crash -- out/crash/kit.model.json headon speed=100 ms=9000 rest=1 tow=1 check=320 out=out/crash
# To see folds: paint with `folds=1` at its end, which keeps the skin's triangles under 2 cm, and then put them into the recording.
cargo run --release -p engine-crash-lab --example fold -- out/crash/headon-100.json out/crash/kit.model.json
node tools/crash-replay/stills.mjs out/crash/headon-100.json out/crash/still.png car=out/crash/car.json at=0,0.1,0.3,1
```

A page of several crashes, each with its picture and its own address, from the list `crates/engine-webgpu/crash-tests.json`:
`tools/crash-replay/tests.py`. It also counts metal that is drawn out further than metal goes (`stretched.py`).

A film of one crash: at real speed, then slowly, close up, and as bare metal coloured by its strain:

```bash
python3 tools/crash-replay/film.py out/crash/headon-100.json out/crash/headon-100.mp4 car=out/crash/car.json title="Head-on, 100 km/h each"
```

The paint fits only the car it was made for: another cell size needs its own.
