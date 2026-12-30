# Destruction on CUDA: the matrix and where the time goes

Measured 2026-11-28 on Modal, Tesla T4 (driver 620.70.06, SASS 75, fast floats: the
default), one container of 2 cores and 4 GiB; branch `claude/doc-cudacover`, commit
`0ac460966` (the noise runs and the two-build run on `23935b631`'s code, which differs
only in the matrix tool). Measurement only: no kernel, shader or physics changed.

**Since 2026-12-30** the matrix builds its worlds in code and steps them live on any
platform (`stress-rubble`'s `destruction_matrix`); CUDA runs the same host as the others
(`docs/world-on-cuda.md`). The numbers of this page are the older CUDA host's, which replayed
saved worlds (`fracture_replay`, `make.sh` and `ROW.ffx` below are gone).

```sh
cd engine
tools/destruction-matrix/run.sh             # one build: the table
PROFILE=1 tools/destruction-matrix/run.sh   # and the time by kernel
tools/destruction-matrix/run.sh --noise     # the build against itself (3 times for the noise)
tools/destruction-matrix/run.sh --base REF [--head REF]   # two commits
```

## The rows

Each row is a portable fracture world (`crates/engine-cuda/tests/fixtures/ROW.ffx`)
written by stress-rubble's `fracture_fixture` the moment the scene's shots are launched,
with its wgpu trace beside it (`ROW.ffx.wgpu.txt`, 60 frames on the M3 Max).

| row | scene, profile | what it covers |
|---|---|---|
| `wall_shot_spall.threshold` | 0.2 m anchored wall, 4.1 kg ball at 100 m/s | the threshold rule, a predicted strike |
| `wall_shot_spall.load_path` | same, load path | the in-step contact fracture, the load path's sweeps |
| `wall_shot_spall.impact_local` | same, analytic local impact | the analytic strike |
| `wall_shot_spall.blast_gpu` | same, the stress solver | vibe-land's GPU stress solver in the frame |
| `wall_shot_gated.threshold` | the shot 6 frames later, gated | frames behind the quiet gate (`fr_quiet`, `Cmd::IngestMerge`), skipped frames 2 to 5, then the strike |
| `wall_shot_gated.load_path` | same, load path | the gate with the load path |
| `wall_shot_late.load_path` | the shot 6 frames later, not gated | the control for the gated load-path row |
| `house_breaks.threshold` | the idle house, gated, the host breaks 40 bonds before frames 10 and 30 | `fr_host_breaks`, in quiet frames; 29 frames skipped |
| `house_idle.threshold` | the idle house | a frame where nothing happens |
| `crush_wall.threshold` | the crush tests' wall and ball, crushing on | `fr_crush_*`, crush events read back through the status ring |
| `plate_weight.load_path` | a 250 kg weight set on a cantilever plate's tip, no shot | a standing load: the load path breaks the root at frame 3 |
| `wall_row_shot.threshold` | two walls in a row, a ball at 250 m/s | two structures |
| `shot_grid.threshold` | 8 x 6 anchored walls (10,560 chunks, 24,384 bonds), a shot into each front wall, 2 frames apart | scale |

The scale row is walls, not `engine-world/src/city.rs`'s house grid: the city's houses are
built for `engine_world::World` (Shardwright packs placed by the World), not as a
stress-ref `Scene`, which is what `ThresholdWorld` takes. 10,560 chunks is past the
project's 10,000-body target; at frame 60 5,348 bonds are broken into 1,562 pieces.

## The table (one build, `run.sh`)

`1st brk`: the first frame with a broken bond and how many; `broken`, `pieces`, `crush`:
after frame 59; `quiet`: frames the gate skipped; `repeat`: two CUDA runs bit for bit
(bond states, bodies and crush events, every frame); `vs wgpu`: frames whose bond-state
hash equals the Mac trace's; `ms`: median GPU ms a frame, frames 10 to 59 of the second
run (events on the stream); launches a frame, rigid + fracture.

| row | 1st brk (frame, bonds) | broken | pieces | crush | quiet | repeat | vs wgpu | T4 ms | M3 Max ms | launches |
|---|---|---|---|---|---|---|---|---|---|---|
| crush_wall.threshold | 4, 181 | 182 | 57 | 2 | 0 | yes | 7/60 | 2.347 | 3.27 | 181+56 |
| house_breaks.threshold | 10, 40 | 80 | 8 | 0 | 29 | yes | 60/60 | 1.593 | 2.40 | 181+44 |
| house_idle.threshold | none | 0 | 0 | 0 | 0 | yes | 60/60 | 0.867 | 2.97 | 181+41 |
| plate_weight.load_path | 3, 3 | 6 | 2 | 0 | 0 | yes | 60/60 | 1.342 | 3.14 | 189+90 |
| shot_grid.threshold | 0, 238 | 5348 | 1562 | 0 | 0 | yes | 2/60 | 3.451 | 6.44 | 177+41 |
| wall_row_shot.threshold | 0, 776 | 776 | 278 | 0 | 0 | yes | 60/60 | 2.574 | 3.14 | 175+41 |
| wall_shot_gated.load_path | 7, 328 | 329 | 101 | 0 | 5 | yes | 10/60 | 3.004 | 3.51 | 189+93 |
| wall_shot_gated.threshold | 6, 118 | 118 | 33 | 0 | 5 | yes | 60/60 | 1.914 | 2.78 | 175+44 |
| wall_shot_late.load_path | 7, 328 | 329 | 101 | 0 | 0 | yes | 10/60 | 2.971 | 3.39 | 189+90 |
| wall_shot_spall.blast_gpu | 0, 119 | 119 | 34 | 0 | 0 | yes | 60/60 | 4.577 | 6.29 | 175+532 |
| wall_shot_spall.impact_local | 0, 45 | 45 | 2 | 0 | 0 | yes | 60/60 | 1.397 | 2.66 | 175+51 |
| wall_shot_spall.load_path | 1, 356 | 356 | 111 | 0 | 0 | yes | 60/60 | 3.137 | 3.67 | 189+90 |
| wall_shot_spall.threshold | 0, 119 | 119 | 34 | 0 | 0 | yes | 60/60 | 1.924 | 3.56 | 175+41 |

M3 Max: the median wall time of a waited frame, frames 10 to 59 of the wgpu trace (not like
for like with the T4's GPU time; under the GPU lock, which queues other jobs but does not
keep other users off the GPU). The scale row:
3.45 ms a frame on the T4, 6.4 ms on the Mac (the first frame 818 ms there: pipelines).

**The host's events (2026-11-28, `claude/doc-lostsupport`).** Two rows use them
(`make.sh`: a lost-support scene's removals, support changes and loads recorded as
`world.host_calls`, replayed through the same helpers): `house_settlement.threshold` (665
chunks; the settling footings' supports off at frame 2, the roof's and the replacement ramp's
loads rewritten every frame) repeats bit for bit and equals the Mac's trace on 60/60 frames,
0.884 ms a frame on the T4; `b8_sudden.load_path` (250 frames; the ground column's ten chunks
removed at frame 49, the load path's first breaks at 59 and 60) repeats bit for bit and equals
the trace to frame 68 (69/250), then drifts as the other load-path rows do, 1.708 ms a frame.
With the host's events absent the matrix's 14 rows are bit for bit against the commit before
them (`run.sh --base 4eb3b124e --head 805c82f0e`: PASS, none slower).

**CUDA against wgpu.** Nine rows match the Mac's bond states on all 60 frames. The other
four are chaotic past a point, and each diverges only after the bodies already have: the
body hashes are equal across hosts on every frame before the first split (a static scene
steps the same) and differ from the first frame bodies move apart (native wgpu and CUDA
round differently), and the bond states follow later, through a break that depends on
moved bodies:

- `crush_wall.threshold`: equal through frame 6 (the strike's 181 breaks and both crushes
  at frame 4 identical); at frame 7 CUDA breaks one more bond (182 against 181).
- `shot_grid.threshold`: equal on frames 0 and 1 (the first shot's 238 breaks, the
  second's 356); from frame 2 the later shots' predicted breaks differ by a few bonds a
  shot (887 against 885 at frame 2; 5,348 against 5,329 at frame 59).
- `wall_shot_gated.load_path` and its ungated control `wall_shot_late.load_path`: equal
  through frame 9 (the strike's 328 and 329 identical); at frame 10 wgpu breaks 18 more
  (347 against 329). The gate is not the cause: on each host the gated and ungated runs
  are bit for bit the same (bond states and bodies, every frame), on CUDA and on wgpu.

The quiet gate is lossless on both hosts: on wgpu the fixture writer's check of the words
a skipped frame leaves (`GpuFracture::quiet_frame`) found none wrong on any frame of the
three gated rows, and the two load-path rows above are bit for bit with and without it on
each host. The Mac's own traces repeat run to run (the gated rows written twice: the same
bond-state and body hashes every frame). Crush events
read back through the CUDA status ring equal the crushes counted (2 events, 2 chunks).

## Noise and the threshold (two builds)

`run.sh --noise` runs the two-build form with one build on both sides: per row, 3
processes of each side in alternating order (base head, head base, base head), each
process two runs of the fixture (bit for bit, else the row fails), its time the median of
frames 10+ of its second run; a side's time is its processes' median. Three such runs (each
one container: 78 to 110 s, $0.015 to $0.022):

| row | median ms (3 runs) | head − base, ms (runs 1, 2, 3) | % | widest process spread, ms |
|---|---|---|---|---|
| crush_wall.threshold | 2.333 | +0.004, -0.001, +0.013 | +0.2, -0.0, +0.6 | 0.018 |
| house_breaks.threshold | 1.603 | -0.003, +0.004, -0.000 | -0.2, +0.3, -0.0 | 0.413 |
| house_idle.threshold | 1.234 | +0.019, -0.012, +0.232 | +1.5, -1.1, +18.7 | 0.659 |
| plate_weight.load_path | 1.344 | -0.000, -0.006, -0.001 | -0.0, -0.5, -0.1 | 0.684 |
| shot_grid.threshold | 3.391 | +0.004, +0.017, +0.004 | +0.1, +0.5, +0.1 | 0.019 |
| wall_row_shot.threshold | 2.587 | +0.011, +0.007, +0.000 | +0.4, +0.3, +0.0 | 0.017 |
| wall_shot_gated.load_path | 3.015 | +0.009, -0.006, -0.013 | +0.3, -0.2, -0.4 | 0.036 |
| wall_shot_gated.threshold | 1.930 | +0.026, +0.003, -0.007 | +1.4, +0.2, -0.4 | 0.034 |
| wall_shot_late.load_path | 2.971 | +0.004, +0.012, +0.007 | +0.1, +0.4, +0.2 | 0.025 |
| wall_shot_spall.blast_gpu | 4.600 | +0.002, +0.001, +0.015 | +0.0, +0.0, +0.3 | 0.040 |
| wall_shot_spall.impact_local | 1.404 | +0.002, -0.002, +0.009 | +0.1, -0.1, +0.6 | 0.264 |
| wall_shot_spall.load_path | 3.143 | -0.016, +0.001, -0.010 | -0.5, +0.0, -0.3 | 0.035 |
| wall_shot_spall.threshold | 1.947 | -0.109, -0.008, +0.009 | -5.2, -0.4, +0.4 | 0.115 |

Within a process a row's frames are steady (the idle house: 1.253 to 1.283 ms over 60
frames); what moves is a process's level, now and then by a few tenths of a ms (one process
of the plate, of the idle house, of the house's breaks), as the vehicle matrix's one-car rows
do. The median of three absorbs a single slow process, except on the idle house, whose
level moved in two of its six processes in run 3 (+18.7 %).

**The threshold** (`THRESHOLD`, `NOISE_MS`, the defaults of `fracture_replay --two-builds`):
a row is slower only when the head's median is more than **5 %** and more than **0.05 ms**
over the base's, **and** more than either side's own process spread. The fixed part is the
vehicle matrix's; the noise above stays inside it for every row but the idle house (worst
1.5 % and 0.026 ms on the rows without a moving level), and the spread part keeps a row
whose level moves from failing on its own noise (the idle house's +0.232 ms against a spread
of 0.659 ms; it failed run 3 before the spread rule was added). Bit for bit is exact.

**Two builds** (`run.sh --base 8626ff6ae --head 23935b631`: two commits built by
`build_ref.sh` in local Docker, 66 s and 11 s, then one container 93 s, $0.019): every row
bit for bit within and across the builds, the largest difference +0.067 ms (+5.8 %) on the
idle house inside its spread (0.257 ms), every other row within ±0.5 %: PASS.

## Sanitizers

`run_cuda_tests.sh --features stress --tests fracture_world --sanitize synccheck --filter
bit_for_bit` and the same with `memcheck` (a local Docker build, then a T4 with
compute-sanitizer 12.8; the six fixtures under 1 MB ship in the archive): both tests pass,
**0 errors** under each tool, over the threshold wall shot, the gated wall shot, the host's
breaks, crushing, and 4 frames each of the load path, the analytic strike and the stress
solver (synccheck container 14.4 s, memcheck 21.4 s).

Again on the final kernels (2026-11-29, 11ed9e7ff: 107 fracture entries, 11 coupling
entries with main's merge the default; the archive built with
`ENGINE_CUDA_EXPLICIT_MODULES=none`, since the fracture world launches no vehicle module
and their fatbins take most of an emulated build): both tests pass, **0 errors** under
each tool (synccheck container 15.2 s, memcheck 21.8 s), and under synccheck with the tile
merge (`--env STRESS_INGEST_MERGE=tile`, 18.2 s). Without a sanitizer, `fracture_world`
and `fracture_kernels` pass 6 of 6 under each merge. The same six fixtures, so the opt-in
kernels added since (the host's lost-support calls, the strike's plug) are not under a
sanitizer yet: they have no CUDA fixture.

## Where the time goes

A third run of each row times every launch of the fracture stage between two events on
the stream (`CudaFracture::profile`), and the rigid step by its plan's phases
(`CudaSim::set_profiling`); frames 10 to 59 averaged. The events cost GPU time of their
own: the sums run 3 % (41 fracture launches) to 14 % (532) over the table's ms, so a
launch's time here includes an event pair's.

| row | frame ms | rigid step ms (launches) | fracture stage ms (launches) | top fracture kernels, ms a frame (launches) |
|---|---|---|---|---|
| wall_shot_spall.threshold | 1.92 | 1.49 (175): primal 0.91, broadphase 0.25 | 0.49 (41) | ingest_merge 0.250 (1), fr_loads 0.014, fr_strike_find 0.012, the split's three scans 0.011 each (2) |
| wall_shot_spall.impact_local | 1.40 | 1.15 (175) | 0.33 (51) | ingest_merge 0.065, fr_strike_find 0.012 |
| wall_shot_spall.load_path | 3.14 | 2.61 (189): primal 1.36, graph 0.57, broadphaseGrid 0.34 | 0.91 (90) | ingest_merge 0.309, fr_lp_sweep_even 0.088 (8), fr_lp_sweep_odd 0.088 (8); the in-step contact fracture 0.201 (36) |
| wall_shot_spall.blast_gpu | 4.58 | 1.49 (175) | 3.74 (532) | blast_native_wide 2.549 (454 launches of 33 entries), blast_native 0.533 (1), ingest_merge 0.267, blast_topology 0.068 (12), blast_wide_gate 0.049 (16) |
| crush_wall.threshold | 2.35 | 1.85 (181) | 0.61 (56) | ingest_merge 0.132, fr_strike_crush 0.093, fr_crush_bill 0.042, the status ring copy 0.026 (with 98 KB of crush events) |
| plate_weight.load_path | 1.34 | 1.17 (189) | 0.58 (90) | fr_lp_sweep_even 0.082 (8), fr_lp_sweep_odd 0.080 (8), contact fracture 0.201 (36) |
| house_idle.threshold | 0.87 | 0.72 (181) | 0.23 (41) | none above 0.012 ms: 40 launches of 5 µs |
| house_breaks.threshold | 1.59 | 1.05 (181) | 0.34 (44) | ingest_merge 0.082 |
| wall_row_shot.threshold | 2.57 | 2.00 (175): primal 1.15, broadphase 0.42 | 0.65 (41) | ingest_merge 0.410, ingest_rows 0.011, fr_loads 0.017 |
| shot_grid.threshold (10,560 chunks) | 3.45 | 2.63 (177): primal 1.34, broadphase 0.61 | 0.86 (41) | ingest_merge 0.513, ingest_rows 0.058, fr_loads 0.027, fr_strike_bounds 0.019, fr_strike_find 0.019 |

What the numbers say about the candidate costs:

- **The stress solver's launches: supported, the largest destruction cost.** A `blast_gpu`
  frame queues 532 fracture launches (the brief's estimate: about 490). 454 of them are the
  wide solve's: 26 entries launched once an iteration and `w_proj_solve` twice (16
  iterations), and 6 once a frame, at 5.6 µs each with the events, near a launch's floor:
  2.55 ms a frame, though no island of this wall needs the wide path's width; the native
  solve itself is one launch of 0.53 ms. Without the events the row's frame is 2.65 ms over
  the threshold row's (4.58 against 1.92 ms), about the wide launches' sum.
- **The load path's sweeps: small.** 16 launches, 0.18 ms a frame. A load-path frame is
  1.2 ms over a threshold frame, but most of that is the rigid step (2.61 against 1.49 ms:
  the profile's step with the shots as TOI CCD bodies, `graph` 0.57 against 0.11 ms and the
  grid broadphase 0.34 ms) and the in-step contact fracture (36 launches, 0.20 ms).
- **A quiet frame's launches: supported, but about 0.2 ms.** An idle or skipped frame
  still queues 41 to 44 fracture launches (the brief's estimate: about 38) of about 5 µs:
  0.21 ms a frame on the idle house. Its rigid step costs 3.4 times that (181 launches,
  0.72 ms).
- **`fr_loads` and `fr_breaks` over every chunk and bond: not supported.** `fr_loads` is
  0.006 to 0.027 ms (the latter at 10,560 chunks), `fr_breaks` 0.004 to 0.006 ms.
- **The per-frame readback: not supported.** The status ring's copy (counters, the engine's
  counters, crush events when crushing) is 0.009 ms a frame, 0.026 ms with crush events.

Not on the list, and the largest fracture-stage kernel in eight of the thirteen rows: the
contact ingest's merge, `coupling.ingest_merge`, 0.25 to 0.51 ms in one launch (a thread
a chunk; each sorts its records by insertion and finds its manifolds by a linear search,
so a chunk with many contact rows runs long while the rest wait). It grows with the contact
rows, not the chunks: 0.004 ms on the idle house, 0.25 ms on the struck wall, 0.41 ms on the
two walls, 0.51 ms on the scale row. Across every row the rigid step is the larger part of
the frame (0.72 to 2.63 ms; `primal` the largest phase), and in every row but the stress
solver's the fracture stage is under 1 ms.

## 2026-11-28: the wide solve left out when no island can be wide

**What changed.** The stress solver's frame list (`plan::solver::frame`) takes a new
schedule option, `solver::Opts::wide`: whether any island can ever take the wide path. It
is decided at set-up from the solver's own node and bond records
(`stress_layout::blast_islands`): the largest component over every bond between two
dynamic nodes, whatever its health, bounds every island the topology can build (breaking
only splits; a bond's ends and the nodes' weights are never written after set-up; a
`blast_gpu` structure placed later makes a new solver). When that bound is at most
`wide_min`, `w_classify` lists no row on any frame and every wide launch past `w_reset`,
`w_classify` and `w_args` dispatches no groups; those three write only what the wide
kernels and their gate read, so the 33-entry group (454 launches a frame at 16
iterations) is left out. Both hosts pass it: wgpu (`GpuBlastSolver`, from the specs it
makes) and CUDA (`SolverRecord::opts_of`, from the world's saved solver buffers and
parameters). The fixture layout is unchanged. A new matrix row needs the wide path:
`wall_shot_spall.blast_wide` (`make.sh`: `STRESS_BLAST_WIDE_MIN=64` when written, so the
wall's 200-node island is wide; the bound is 200 against `wide_min` 64 and the group stays).
Not done: dropping the group later in a run once the one-frame-late status shows no wide
row (it would need a status word, and a host's health write could rejoin an island).

**Commands.** `tools/destruction-matrix/run.sh` (one build, the working tree) and
`tools/destruction-matrix/run.sh --base fdb983127` (two builds, head the working tree;
container 102 s, $0.020). Mac: stress-rubble's `fracture_fixture --scene wall_shot_spall
--profile blast_gpu --frames 60` under the GPU lock, the head build three times and the
same build with `wide_reachable` forced true (the base's list) twice, median wall ms of
frames 10 to 59 of each trace; the lock queues GPU jobs but does not keep other users off
the GPU.

| row | T4 base ms | T4 head ms | launches a frame (base, head) | Mac base-list ms | Mac head ms | bit for bit |
|---|---|---|---|---|---|---|
| wall_shot_spall.blast_gpu | 4.644 | 2.747 (-40.8 %) | 175+532, 175+59 | 5.46, 5.48 | 3.30, 3.51, 3.53 | yes (T4 both builds; the Mac trace's hashes equal the base's on all 60 frames) |
| wall_shot_spall.blast_wide | 5.109 | 5.117 (+0.2 %) | 175+532, 175+532 | not measured | not measured | yes |
| the other 12 rows | | -1.0 % to +0.9 % | unchanged | not affected (no solver) | | yes |

Verdict: PASS (every row bit for bit within and across the builds, none slower past the
threshold). The blast_gpu row's fracture stage, timed launch by launch: 3.76 ms in 532
launches before, 1.15 ms in 59 after (`blast_native` 0.53 ms and `ingest_merge` 0.26 ms
now its largest). The Mac suites (fracture 7/7, ingest_gpu, threshold_split, fracture_log,
fracture_models 11/11, threshold_crush 2/2, blast_gpu_world 9/9, fracture_setup 2/2,
blast_native_vs_reference 11/11, blast_motion 3/3) pass.

## 2026-11-28: the contact ingest's merge, a group a chunk tile

**What the merge did** (`fracture_replay --merge-stats`, a measurement that reads the
ingest's buffers back after each frame; T4, the old kernel). The struck walls' chunks
with records hold 9 to 32 records each (at most 22 to 40 a chunk; 546 to 606 records in
56 to 60 chunks on `wall_shot_spall.threshold`, 4,340 in 355 on `wall_row_shot`, 28,000
in 2,600 of 10,560 on `shot_grid`), a handful of manifolds each (3 to 4 records a
manifold). One thread a chunk sorted by insertion (k(k-1)/2 comparisons at worst, each a
slot and then a key read from device memory, one after the other) and searched its
manifolds in device memory: the warp's longest lane, up to about 250 dependent read
pairs, set the kernel's time, and only a few warps had work (the records sit in a few
chunks), so it was latency, not bandwidth or arithmetic: 0.25 ms for 600 records. The idle
house has no records (0.004 ms).

**An option, off by default (since 2026-11-29).** The tile merge below is its own entry,
`ingest_merge_tile`, which a host runs in place of `ingest_merge` with
`STRESS_INGEST_MERGE=tile` in its environment (`plan::ingest::merge_kernel`; the lists,
grid and bindings are the same). Without it both hosts run main's kernel, one thread a
chunk, whose generated WGSL is byte for byte main's. The reason: against main's own build
on the Mac (wgpu on Metal, the load path, the perforating wall shot) the tile merge left
the bond states, the chunks' bodies and the shot's speed equal but the load path's peak
utilization different in its 7th digit (0.02463429 against 0.02463426), found by building
each kernel commit in turn. The bond states and bodies the verdict below compares do not
see that. So this section's times are the option's, and the tables above it (made before
the tile merge) are the default's.

**What changed** (`coupling.slang` `ingest_merge_tile`, then named `ingest_merge`; the regenerated Metal and WGSL). The
same grid (a group per 64 chunks, `plan::ingest::merge`, the quiet gate's slot), 256
threads a group. The group's threads read their chunks' segments; thread 0 lists the
chunks with records in chunk order and takes them in batches of at most 320 records; all
256 threads then merge a batch at once in workgroup memory: each record's place in its
chunk's contact order by counting the records before it (`record_before` is a total
order, keys then slots, so the places are the insertion sort's), whether the record at
each place is its other body's first, and one thread per manifold merging that body's
records in place order through the same `merge_record` as before. A chunk of more than
320 records is merged by thread 0 alone with the old code (`merge_serial`). The output is
the same words: the sorted slots, the manifolds and their counts. Every loop is bounded
(rounds by the 64 chunks, the tile by 320, the owner search by 8 steps, the serial path by
its segment). Checked with the tile set to 8 records (most chunks by the serial path,
many batches a group): every row's bond states equal the Mac trace as with the old kernel.

**Commands.** `tools/destruction-matrix/run.sh` (one build) and `run.sh --base 4ed66485b`
(two builds, head the working tree; 127 s on Modal); then `PROCS=5 run.sh --base
4ed66485b house_idle.threshold plate_weight.load_path` twice (the idle house's level).
Mac: stress-rubble's `fracture_fixture` for four rows under the GPU lock, the head build,
the base's coupling files (`git checkout 4ed66485b --` the four files, rebuilt) twice, the
head again; median wall ms of frames 10 to 59; the lock queues GPU jobs, it does not keep
other users off the GPU.

| row | merge ms before, after (profile) | T4 base ms | T4 head ms | Mac base ms (2 runs) | Mac head ms (2 runs) |
|---|---|---|---|---|---|
| wall_shot_spall.threshold | 0.284, 0.051 | 1.949 | 1.716 (-12.0 %) | 2.776, 2.758 | 2.715, 2.745 |
| wall_shot_spall.load_path | 0.312, 0.075 | 3.144 | 2.892 (-8.0 %) | 3.803, 3.805 | 3.763, 3.747 |
| wall_shot_spall.impact_local | 0.065, 0.018 | 1.402 | 1.348 (-3.9 %) | not measured | |
| wall_shot_spall.blast_gpu | 0.258, 0.050 | 2.696 | 2.456 (-8.9 %) | not measured | |
| wall_shot_spall.blast_wide | 0.270, not listed | 5.036 | 4.813 (-4.4 %) | not measured | |
| wall_shot_gated.threshold | not listed, 0.048 | 1.922 | 1.715 (-10.8 %) | not measured | |
| wall_shot_gated.load_path | not listed, 0.079 | 3.006 | 2.751 (-8.5 %) | not measured | |
| wall_shot_late.load_path | not listed, 0.074 | 2.966 | 2.726 (-8.1 %) | not measured | |
| wall_row_shot.threshold | 0.410, 0.097 | 2.597 | 2.279 (-12.3 %) | 3.290, 3.292 | 3.246, 3.247 |
| shot_grid.threshold | 0.513, 0.077 | 3.392 | 2.956 (-12.9 %) | 3.691, 3.705 | 3.583, 3.595 |
| crush_wall.threshold | 0.132, 0.019 | 2.333 | 2.225 (-4.6 %) | not measured | |
| house_breaks.threshold | 0.082, 0.016 | 1.593 | 1.472 (-7.6 %) | not measured | |
| house_idle.threshold | 0.004, 0.007 | 1.051 | 1.103 (+4.9 %, spread 0.18/0.33) | not measured | |
| plate_weight.load_path | not in the top kernels | 1.335 | 1.346 (+0.8 %) | not measured | |

Verdict: PASS, every row bit for bit within and across the builds; the Mac's traces' bond
state and body hashes equal the stored traces on all 60 frames of the four rows. The idle
house's +0.05 ms is its moving level (the reruns: -0.082 ms and +0.147 ms, spreads 0.35 to
0.44 ms); its merge itself went from 0.004 to 0.007 ms (a group's set-up over 319 empty
chunks). On the Mac the merge is a small part of a frame: 1 to 3 % faster on the four rows.
Mac suites: fracture 7/7 (+1 ignored), ingest_gpu 1/1, threshold_split 1/1, fracture_log
1/1, fracture_models 11/11, threshold_crush 2/2, blast_gpu_world 9/9 (one run failed its
timing test, `a_frames_gpu_time_is_measured_without_waiting`, GPU 1.92 against wall 1.41 ms;
it passed three times alone and in the next full run), fracture_setup 2/2,
blast_native_vs_reference 11/11, blast_motion 3/3, binding_limits 4/4, entry_tables 1/1,
kernel_limits' threadgroup memory and threadgroup size checks; Chrome compiles the module
(`chrome_wgsl_check.mjs coupling`); `compile_shaders.sh --check` current. Not measured:
`tools/build-time/compile_cost.py` covers the engine's explicit modules only, not stress-gpu's.

## 2026-11-28: launch overhead (measurement and a proposal; nothing changed in the step)

**The floor** (`fracture_replay --launch-floor` after the idle house's frames:
`CudaFracture::launch_floor`, `crates/engine-cuda/src/fracture_host_floor.rs`; events
around a run of launches of `fracture.fr_loads`, not around each; three repeats in one
T4 container, the first one noisier):

| launches | empty `_gs` (640 blocks, counts 0) | direct, one block | in a CUDA graph: empty `_gs`, one block |
|---|---|---|---|
| 200 back to back | 5.03 to 5.07 µs | 4.36 to 4.37 µs | 4.63, 3.92 µs a node |
| 2000 back to back | 5.02 to 5.06 µs | 4.06 to 4.35 µs | 3.81 to 4.64, 3.22 to 3.92 µs a node |

So a launch that does nothing costs about 4 to 5 µs of GPU time on the T4 here, and a
CUDA graph of the same launches saves only 0.5 to 1 µs of it: the cost is the GPU's own
per-kernel overhead (dependent kernels on one stream), not the host's submission. An
empty event pair read 0.9 to 6.2 µs (unreliable; it is why the profile's per-launch times
run high).

**Launches that do no work** (`TOP=300 MODAL_OPTS="--env FRACTURE_PROFILE_EMPTY=1"
tools/destruction-matrix/run.sh`: with `FRACTURE_PROFILE_EMPTY=1` the profiled run waits
after each indirect fracture launch and reads the workgroup counts it used; one of zero is
listed as `kernel [empty]`). In every row the empty ones are the split's 19 passes and the
log's 3 behind `fr_gate` on frames without a new break, and on the load-path rows also the
in-step contact fracture's split and passes (53 a frame). Shares below use 4.2 µs a launch
and the frame ms of the merge change's head build:

| row | frame ms | launches (rigid+fracture) | all launches at the floor | empty fracture launches a frame | their floor |
|---|---|---|---|---|---|
| crush_wall.threshold | 2.225 | 181+56 | 1.00 ms (45 %) | 27 | 0.113 ms (5 %) |
| house_breaks.threshold | 1.472 | 181+44 | 0.94 ms (64 %) | 25 | 0.106 ms (7 %) |
| house_idle.threshold | 1.103 | 181+41 | 0.93 ms (85 %) | 22 | 0.092 ms (8 %) |
| plate_weight.load_path | 1.346 | 189+90 | 1.17 ms (87 %) | 53 | 0.223 ms (17 %) |
| shot_grid.threshold | 2.956 | 177+41 | 0.92 ms (31 %) | 18 | 0.074 ms (3 %) |
| wall_row_shot.threshold | 2.279 | 175+41 | 0.91 ms (40 %) | 22 | 0.092 ms (4 %) |
| wall_shot_gated.load_path | 2.751 | 189+93 | 1.18 ms (43 %) | 53 | 0.223 ms (8 %) |
| wall_shot_gated.threshold | 1.715 | 175+44 | 0.92 ms (54 %) | 22 | 0.092 ms (5 %) |
| wall_shot_late.load_path | 2.726 | 189+90 | 1.17 ms (43 %) | 53 | 0.223 ms (8 %) |
| wall_shot_spall.blast_gpu | 2.456 | 175+59 | 0.98 ms (40 %) | 35 | 0.147 ms (6 %) |
| wall_shot_spall.impact_local | 1.348 | 175+51 | 0.95 ms (70 %) | 22 | 0.092 ms (7 %) |
| wall_shot_spall.load_path | 2.892 | 189+90 | 1.17 ms (41 %) | 53 | 0.223 ms (8 %) |
| wall_shot_spall.threshold | 1.716 | 175+41 | 0.91 ms (53 %) | 22 | 0.092 ms (5 %) |

The rigid step's empty launches were not counted: its launcher is in
`crates/engine-cuda/src/lib.rs`, at its size cap, and this task does not change the rigid
step. Its idle-house time, 0.70 ms for 181 launches (3.9 µs each), is the floor: there the
rigid step is all launch overhead.

**Proposal** (none adopted; each is lossless by construction, same kernels in the same
order on the same data, and would be proven by the two-build matrix):

1. *The split behind a device-side condition.* `fr_gate` already decides on the GPU
   whether the split runs; on CUDA (12.4+ drivers) its 19 passes and the log's 3 can sit in
   a conditional graph node whose handle `fr_gate` sets (`cudaGraphSetConditional`), so a
   frame without a break launches none of them: 0.09 ms a threshold frame, about 0.2 ms a
   load-path frame (its contact split too), no readback. On wgpu there is no equivalent
   (WebGPU has no conditional or indirect command buffers); the same list would stay.
2. *The rigid step as a replayed graph.* Its list is fixed between host inputs; captured
   once (with its pass-slot copies as copy nodes) and relaunched, it saves 0.5 to 1 µs of
   the 4 µs a launch: about 0.1 to 0.17 ms a frame over 175 to 189 launches. Small next to
   (3), cheap to prove.
3. *Fewer launches for a fixed sequence.* A run of short passes that always follow one
   another (the split's 19, the rigid step's per-colour passes) as one kernel with the pass
   boundaries kept as grid-wide barriers (a cooperative launch over the resident blocks):
   one launch's floor in place of n. The largest possible gain (on the idle house most of
   0.93 ms), the most work, and each fused kernel must keep its pass order and its
   bounds; Metal and WebGPU have no grid-wide barrier, so it would be CUDA's executor only.
4. *One-frame-late host gating* is not lossless for the split (a break in frame k is not
   known from frame k-1's status); it fits only conditions that cannot turn back on (the
   wide path above, a profile with no crushing).
