# The grouped car's wheels: the member step's drive chain shortened

A car in a contact group steps on its own workgroup (`splitMemberHead` in
`slang/kernels/explicit_beams_split.slang`): the coupling's step, then its wheels
(`splitDrive`), then the node phase. On a wheel lane the drive was one chain: the full
context, the rays, a barrier, the bars (lane 0), a barrier, the tyres (each summing its
hubs' beam forces), the end, a barrier.

## 1. The bound (CUDA T4, time only, a throwaway build)

| skipped in the member step | lab8_t2 | pile8 | lab8_t18 | derby20_t2 |
|---|---|---|---|---|
| the whole drive | -6.4 % | -5.2 % | -3.8 % | -8.4 % |
| rays and bars | -2.0 % | -1.5 % | -1.2 % | -0.2 % |
| tyres and end | -2.0 % | -1.5 % | -1.0 % | -5.4 % |

The existing `PERF_SPLIT_WHEELS_AHEAD` (rays and bars in the last step's rest dispatch)
measured +14.1 % on lab8_t2 and -11.0 % on lab8_t18: not a default candidate.

## 2. The port

The wide path's two moves (wide-floor.md §2–3) on the member's own step, governed by the
same switches (perf2 bits 5 and 6; pad bits 15 and 16; on by default), in member-only
functions:

- **Rays beside the context**: wheel w's rays run on lane 32 + w (another SIMD group) on
  a context of the frame alone (`drvCtx` with `frameOnly`), beside the full context on
  lane w. Wheels that see bodies keep their rays on the wheel lanes (`wideRaysHere`).
- **Hub sums beside**: wheel w's hub beam sums run on lane 64 + w at the drive's start
  (`splitHubSums`) into the wheel's records 8..9 (DRV_PRE); its tyre adds the contact
  accumulators at its time (`drvHubForces`, with `DrvCtx.hubSums` set only here). Nothing
  in the drive writes what the sums read. Lane 64 + w zeroes the records after the
  drive's last barrier.

`drvTyre` and `drvTyreBody` read their hub forces through one helper (`drvHubForces`, a
loop over the hub nodes), so each module keeps one copy of `drvForceNow` a tyre.

## 3. Results

CUDA T4, on against off (`perf2=96`; each bit alone on the four rows below):

| row | both | rays beside (32) | hub sums (64) |
|---|---|---|---|
| lab8_t2 | -1.2 % | -1.1 % | +0.2 % |
| pile8 | -0.9 % | -1.0 % | +0.0 % |
| lab8_t18 | -0.6 % | -0.7 % | +0.1 % |
| derby20_t2 | -1.4 % | -0.5 % | -0.6 % |

The full CUDA matrix (36 rows, `perf2=96`): every row bit for bit, none slower (the
single-car and own-step rows' -4 % to -9 % include the wide path's same bits). Metal
(`run.sh perf2=96`): pile8 -1.2 %, derby20_t2 -1.6 %, both bit for bit. The engine-metal
parity tests and the loop cap test pass, as do group_split_gpu and self_split_gpu.
