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

## The whole step

The destruction matrix on one T4, each build in turn twice (2026-12-31). Median and worst step:

| Row | before | now |
|---|---|---|
| `wall_row2_ball.window` | 8.2 / 62 to 64 ms | 1.8 / 50 to 52 ms |
| `wall_ball_ram.window` | 20.6 to 23.1 / 39 to 95 ms | 6.7 / 26 ms |
| `house_ball_ram.window` | 44.0 to 44.6 / 100 to 116 ms | 32.0 to 32.4 / 78 to 79 ms |
| `tall_wall_ball.window` | 23.4 to 27.0 / 153 to 162 ms | 16.1 to 17.7 / 131 to 140 ms |

With strict floats (`ENGINE_CUDA_FMAD=0`) both builds give the same lines for all four rows:
every bond, body and crush event after every frame. The CPU's window agrees too
(`the_window_matches_its_twin`).

**The target is 8 ms and no hit step meets it yet.** What is left, in `tall_wall_ball`:
`fr_sw_run` 105 ms over four steps (six windows), `fr_sw_meets` 36, `fr_sw_count` 28, the
engine's solver 8, `fr_sw_sort` 7.
