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

What is still between barriers, in cycles a substep on the T4 (the busiest tile; `wait` is for
other tiles, the rest its own):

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

| Row | median step | worst step | with nvcc's division |
|---|---|---|---|
| `wall_row2_ball.window` | 1.8 ms | 23.7 ms | 27.3 ms |
| `wall_ball_ram.window` | 6.1 ms | 13.6 ms | 16.2 ms |
| `house_ball_ram.window` | 20.6 ms | 21.3 to 21.5 ms | 23.6 ms |
| `tall_wall_ball.window` | 10.6 ms | 22.2 to 22.4 ms | 25.4 ms |

By the wall clock, before the T4's clock was allowed for, the same steps were 62 to 64, 39 to 95,
100 to 116 and 153 to 162 ms with a launch a substep, then 50 to 52, 26, 78 to 79 and 131 to 140
with tiles alone.

With strict floats (`ENGINE_CUDA_FMAD=0`) the kernels now and those with a launch a substep give
the same lines for these rows, `plate_weight` and `wall_shot_spall`: every bond, body and crush
event after every frame (269 lines, none otherwise). The CPU's window agrees too
(`the_window_matches_its_twin`).

**The target is 8 ms and no hit step meets it yet.** 8 ms are 12,000 cycles a substep on a T4
for everything, the wait included; the tiles take 25,000 to 32,000.
