# Force computed twice: equal forces, different end state (repro)

**RESOLVED (2026-12-01): a side effect in the measurement, not an engine defect.** Part (b)'s
conclusion below is wrong. `selfTwoBodyForce` is not pure: it calls
`selfTwoBodyCore(..., shifts = true, ...)`, and on the generated sedan the self contact *is*
dissipative. So the core also applies the hit's §37 position step (`shiftAdd`, atomic adds into
the shift accumulators). The duplicate therefore applied every hit's position step twice.
- The returned force was the same bits, which is why the census, comparing forces only, saw no
  difference.
- The census's third copy added a third shift.
- The production kernel is right: one step per hit, as the CPU reference.

The evidence and the fix are on `origin/claude/build-dependent-result` (b6337f3c5,
`docs/measurements/build-dependent-result.md`). `measure.diff` here now carries that fix: the
duplicates call the core with `shifts = false` (`selfTwoBodyForceNoShift`). With it, 2^16 is bit
for bit on all five rows (CUDA, `run-bound.sh f4 a2=65536`).

The rule for measurement patches: duplicate only pure work. Check the call for atomics, stores
and `out` parameters first.

The original note follows, kept for the record.

---

An open defect lead found during `docs/measurements/hit-application.md` (2026-12-01). It is not
fixed here.

**What was seen.** In the members' rest dispatch, `selfRound`'s two-body branch can compute each
hit's force a second time and store it again. This is measurement bit 2^16 of
`measure.diff` (`explicit_beams_self_hits.slang`, "MEASURE 2^16").
- (a) The second copy equals the first word for word in every hit.
- (b) Even so, the A/B's end state differs from the build's own off half on every row.

That is repeatable within a build: no "differs from its own last round" message appears, and every
round of each half agrees with itself. A pure function of unchanged inputs repeats, so either
something else in the module is layout-dependent, or something reads a value that is never
written. Two examples of the first kind: a register value that is read before it is written, or a
race that a longer instruction stream exposes. Not proven.

## Setup (from `engine/`, on commit 880a739ac or later of `claude/hit-application`)

```bash
git apply tools/hit-application/measure.diff   # the measurement patch (kernels only)
```

It adds `HA_M(bit)` (bits of the second measurement word, `gP.beamOrderPad0`) and these bits:
- 2^16: the force twice.
- 2^20: the self census.
- With both 2^16 and 2^20: each hit's flags in `gNext[at + 22]`. Bit 1 means computed twice, 2
  means the copies differ, 4 means a third copy summed straight from the beams (fb = 0, no
  records) equals the first, 8 means the third copy equals the second.
- The census sums these flags per vehicle into the second census record.

Every run below is CUDA on Modal (T4), with strict floats and the levels fix on in both halves.

## (a) The two copies are equal, word for word

```bash
ROUNDS=1 ENGINE_CUDA_FMAD=0 RETRIES=0 \
MODAL_OPTS="--env RUBBLE_REPLAY_PERF_SET=268435460 --env RUBBLE_REPLAY_SELF_CENSUS=1 --env RUBBLE_REPLAY_A2=1114112" \
  tools/scenario-matrix/run.sh --cuda perf=0 pile8 headon
```

Read the `census raw car N: [a.x a.y a.z a.w b.x b.y b.z b.w]` lines. With 2^16 the b record is
(hits computed twice, copies differing, third == first, third == second) over 10 frames of 34
substeps. Measured:

| row | car | b record |
|---|---|---|
| pile8 | 0 | 5815, 0, 5815, 5815 |
| pile8 | 1 | 10158, 0, 10158, 10158 |
| pile8 | 3 | 22687, 0, 22687, 22687 |
| headon | 0 | 4673, 0, 4673, 4673 |

Every car of both rows has 0 differing. So the force's inputs (hit record, fb records, counts,
masses, flags) do not change between the copies, and the fb records equal the direct beam sums.

## (b) The end state differs with the duplicate in

```bash
ROWS="pile8 pile32 headon clash8 mountain20_t7" tools/hit-application/run-bound.sh force a2=65536
# = ENGINE_CUDA_FMAD=0 PROFILE_SPLIT=1 ROUNDS=3 RETRIES=0 \
#   MODAL_OPTS="--env RUBBLE_REPLAY_PERF_SET=268435460" tools/scenario-matrix/run.sh --cuda a2=65536 ROWS
```

`a2=MASK` is `explicit_replay`'s switch: the second measurement word's MASK on the on half only,
so both halves run in one process from one state, 10 frames each.

Every row came out `bit4bit NO`, in two separate builds (`out/logs/ha-force.log`,
`ha-force3.log`, gitignored). After 10 frames these are the first differing words, as on / off:
- **pile8**:
  - nodes: 25,885 of 52,608 words; [0] 0x3f375b2b / 0x3f368677, [1] 0xc21e6b04 / 0xc21e6a74
  - beams: 183,055 of 587,104
  - acc: 1,739 of 13,152; [39] 0xffffe944 / 0x0, [40] 0x721 / 0x0, [41] 0x101a / 0x0
  - clip: 77 of 17,536
  - misc: 70
- **headon**:
  - nodes: 6,576 of 13,152; [0] 0x3ee1924c / 0x3edbc57b
  - acc: 242 of 3,288; [3] 0x16d9 / 0x120
  - clip: 12
  - misc: 36

So after 10 frames the whole state has diverged. The first differing frame and substep are not
known yet. To find them, run with `--ab-frames 1` (FRAMES=1) and `AB_STEPS=1..34`. The node indices
of the first differing words are global nodes; nodes 0.. belong to vehicle 0.

Control: the same patch with other bits on the on half was bit for bit on every row. Those bits
are 2^15 (the fill twice), 2^17 (the adds again ×0), 2^18 (4 extra barriers), 2^19 (the list save
twice) and 2^14 (the rest's prologue twice). So a duplicate as such does not change the state.

## Leads (unverified)

- A local read before it is written in the member module, whose register value depends on the
  code around it. nvcc warnings on the generated `.cu`, or a build with
  `-Xptxas -warn-double-usage` / `--Werror all-warnings`, may show it.
- A race in the round that the longer computation exposes. A hit's lanes then go on to
  `selfAddOne`, whose integer adds are order-free; the 2^17 control (adds twice) was bit for bit.
- `selfTwoBodyCore`'s `budget` (an out parameter) is unused on this path. Check whether
  `contactResponse` writes it on every path.
