# The strike window's speed

A strike window works out a hit in up to 1,032 substeps of 16.2 µs of the step it falls in. It
is what the worst step of every destruction scene is made of. This says what bounds its time,
what the kernels do about it (`strike_tiles.slangh`), and what is left.

## A launch costs too much to be a substep

| | Tesla T4 (CUDA) | Chrome on GitHub's Mac (Apple Paravirtual device) |
|---|---|---|
| 2,064 empty launches | 4.9 ms | 9 ms direct, 400 to 430 ms indirect |
| one group of 256 threads, 1,032 rounds of two barriers | | 2 ms |
| 32 groups waiting for each other's words, 1,032 rounds | 5 to 6 ms (40 groups) | 22 ms with a body of 200 steps, one group alone 10 ms |
| a launch a round instead, 32 groups | | 31 ms |

`tools/webgpu-profile/launch-cost/run.py` measures the right column on any machine with Chrome.
So a window is one launch: its pieces are shared out to tiles, a group each, which wait for each
other's words within the launch.

**Groups do work side by side on Apple's GPUs, but an atomic load there may be answered from a
cache for as long as the launch lasts.** With `atomicLoad` two groups got two substeps done in a
launch; with a read-modify-write in its place 32 groups did all 1,032. A storage barrier alone
did not help. `load_shared` and `store_shared` (common.slang) are that read and write.

64 groups did not run side by side on that Mac. How many do is found while running
(`fr_sw_beside`): a launch that gets a tile next to nowhere makes the next one ask for fewer
groups, and later windows begin with that number. What a hit comes to does not depend on it.

## A substep is as long as its longest thread

A tile's substep is a few rounds between barriers, and each lasts as long as the thread with
the most to do in a row, at 5 to 7 cycles an instruction and 600 to 900 for a word of a buffer
on the T4. 8 ms are 12,000 cycles a substep there.

| T4, `fr_sw_run`, ms in all over the first steps | `plate_weight` | `wall_ball_ram` | `tall_wall_ball` | `house_ball_ram` |
|---|---|---|---|---|
| tiles, a thread per joint and per pair it holds | 30.0 | 79.9 | 124.7 | |
| one code path for pairs and their points | 30.8 | 84.9 | 154.1 | 192.4 |
| ... dividing as WebGPU does | 10.0 | 67.7 | 117.8 | 156.5 |
| ... pairs that are near go round the threads | 9.7 | 54.0 | 101.0 | 158.3 |

- **Pairs that are near go round the threads.** Most pairs stand clear, and the few that do not
  sit side by side in the lists: one thread had three contacts in a row, at 4,000 cycles each.
  The threads now ask for a place each and take one at a time.
- **Division.** nvcc divides and takes roots as a CPU does, by a routine where the hardware's
  last bit is off. WebGPU and Metal ask for less, and so do these kernels
  (`platform-differences.md`, "Faster paths").
- **Instructions.** The T4's cache holds 128 KB of them; the loop was 131 to 160 KB, now 105.
- **A piece's contacts are counted, matched and sorted by a group each.** `fr_sw_count`,
  `fr_sw_meets` and `fr_sw_sort` were a thread a piece: the piece with the most contacts, some
  300, held up all others, and its sort alone was a fifth of `wall_row2_ball`'s worst step.
- **Tiles weigh the same.** A tile has 24 pieces one with another, not 48, and their
  sides are shared out evenly, for every tile waits for the slowest. The T4 has 40
  places for a group; `house_ball_ram` used 7 of them and now uses 14.
- **Fourteen points at a time.** Whether a pair's boxes are apart goes four points side by side
  (`sw_apart`), not one after the other.

That got a substep on the T4 to 25,200 (`house_ball_ram`), 25,300 (`wall_row2_ball`), 23,100
(`tall_wall_ball`) and 14,700 cycles (`wall_ball_ram`). Then:

- **A tile looks at all of its pairs every eighth substep.** Of a thousand and more, few come near
  in a while. A look keeps the hot ones: those whose pieces come together before the next look on
  the way they go, or as far from it as each allows itself. A piece that strays farther says so,
  and the tiles that look at it look again. Nothing is skipped that could have done something:
  with every point of every hot pair kept, the results are the same bit for bit.
- **A box's side settles most near pairs.** Whether one side of a box keeps all of the other clear
  is asked before its fourteen points are.
- **A near pair in its boxes' own axes.** Its points are turned once, not each there and back, and
  the spring's sine and exponential are a series where that is exact to 1e-7.
- **Pairs that touch get up to four threads, each a fixed quarter of the points.** What a quarter
  comes to is added apart, so the result does not depend on how many threads there were.
- **What hot pairs do to a piece is summed in whole numbers** (2^-30 of a metre a second, 64 bits
  in two words). It does not depend on the order, needs no list and no sort. Joints keep their
  fixed places: twelve atomic adds a joint cost 2,000 cycles a substep.
- **Threads of a warp go together** (`threads_together`): after a loop of different lengths CUDA
  runs what follows once for each party.
- **Tiles of 12 pieces at least, not 24**, where the device has room for as many groups: a hit's
  few hot pieces get more threads.
- **What a joint does to a piece is added in one order, whatever the tiles.** A tile with more
  joints than its group has memory for keeps the rest in the buffer, as the same numbers. In the
  first of these kernels (836ddccdb) it added those as whole numbers instead, so what a hit came to
  depended, by 1e-7 m, on how many groups the device ran side by side. `the_tiles_change_nothing`
  holds one group against forty now, bit for bit. (That kernel's film also stopped after its first
  moment: it took a piece's new words for a second motion. `strike_through`'s film test found it.)

| T4, cycles a substep (the window's longest launch) | `house_ball_ram` | `wall_row2_ball` | `tall_wall_ball` | `wall_ball_ram` |
|---|---|---|---|---|
| before | 25,200 | 25,300 | 23,100 | 14,700 |
| the look every eighth substep, tiles of 24 | 22,200 | 20,800 | 22,000 | 13,100 |
| tiles of 12, a shorter sum | 17,200 | 18,700 | 22,100 | 11,600 |

What did not help, and is not there: several threads for every near pair (the threads take the
warps of the joints), points dealt one by one in a shared loop (threads that take turns gain
nothing), four points side by side (more registers than the T4 has), the pair as a function of
its own (its arguments go through memory).

What was between barriers before these, in cycles a substep on the T4 (the busiest tile; `wait` is
for other tiles, the rest its own):

| | wait | scan of the pairs | joints, contacts, strikers | points | their sum | pieces |
|---|---|---|---|---|---|---|
| `plate_weight`, one tile, nothing in contact | 0 | 2,000 | 4,800 | 0 | 0 | 2,100 |
| `wall_row2_ball`, step 2 | 11,300 | 5,500 | 6,900 | 2,200 | 800 | 4,900 |
| `tall_wall_ball`, step 2 | 6,600 | 3,700 | 8,300 | 500 | 200 | 6,300 |
| `house_ball_ram`, step 5 | 2,300 | 1,800 | 10,100 | 4,100 | 1,800 | 4,500 |

## The whole step

The destruction matrix on one T4 (2026-12-31): the worst step, the GPU's own time of a frame, the
median of its rounds. A GPU that has rested runs at a third of its clock at first, so each row
works for a second before its frames count.

| Row | worst step | tiles of 24 | before | with nvcc's division |
|---|---|---|---|---|
| `wall_row2_ball.window` | 17.0 to 17.2 ms | 17.8 ms | 23.6 ms | 27.3 ms |
| `wall_ball_ram.window` | 11.3 ms | 12.2 ms | 13.5 ms | 16.2 ms |
| `house_ball_ram.window` | 14.9 ms | 16.8 ms | 21.3 ms | 23.6 ms |
| `tall_wall_ball.window` | 20.2 ms | 20.2 ms | 22.3 ms | 25.4 ms |

The first two columns ran in turn on one GPU. On an NVIDIA L4 (2023), 40 groups, the second was
13.8, 8.7, 12.9 and 14.9 ms; the first has not run there. By its rated
clock that is about as many cycles a substep as the T4's: what counts is how fast one group is, not how many there are.

By the wall clock, before the T4's clock was allowed for, the same steps were 62 to 64, 39 to 95,
100 to 116 and 153 to 162 ms with a launch a substep, then 50 to 52, 26, 78 to 79 and 131 to 140
with tiles alone.

Up to the row "before", strict floats (`ENGINE_CUDA_FMAD=0`) gave the same lines as a launch a
substep for these rows, `plate_weight` and `wall_shot_spall`: every bond, body and crush event
after every frame (269 lines, none otherwise). Of what came since, which pairs are worked out
(the look every eighth substep) is bit for bit the same too, in four scenes by the software
renderer. The near pairs' sums are in another order and to another rounding, so they are held to
what a scene's own last bit does:

- The CPU's window agrees within the same bounds (`the_window_matches_its_twin`).
- The scorecard on the T4 is what it was: standing 99 (10 of 10 outcomes), impacts 97 (16 of 16),
  lost supports 93 (8 of 8), the held-out hits 96 (14 of 14). By `platform_agreement.py`'s rule, five
  runs against five of the older kernel's, all 34 scenes agree and 13 of the 14 held-out hits.
- The one that does not, `ho_glance60_v80`, breaks some 670 bonds or some 780 as a hair's breadth
  has it, which five runs do not show. In 200 runs each, no two alike, the two kernels part by
  chance: of the last 136, which were run to settle it, 39 with this kernel break more than 750 and
  34 with the older one (p = 0.58), their medians 682 and 684.5. The 200 with 40 groups and the first
  64 with 10 are the same bit for bit, which is the tiles' test on the T4.
- Two more go either way on their own, and a run may fall on the other side of them. In 24 runs
  each, `ho_glance30_v45`'s ball ends 0.05 m short of through and 0.01 m past it, give or take 0.19
  and 0.20 m, and is through in 12 runs with the older kernel and 15 with the first of these; the
  held-out score is 92 or 96 by which way the most of five fall. `b5_ball_v15` breaks 404 to 770
  bonds and 404 to 936, no more than 430 of them in 14 runs and in 13.

**The target is 8 ms and no hit step meets it yet**, on the T4 or the L4. 8 ms are 12,000 cycles a
substep on a T4 for everything, the wait included; the tiles take 12,000 to 22,000.
