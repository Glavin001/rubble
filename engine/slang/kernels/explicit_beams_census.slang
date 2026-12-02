// The loop census build (measurement only; never shipped): the explicit kernels with
// EB_LOOP_CENSUS, so every capped loop counts its entries and passes per loop id
// (explicit_loop_cap.slang `ebCensus`). Built in its own target directory: engine-cuda
// with `ENGINE_CUDA_EB_SRC=explicit_beams_census.slang` (engine-webgpu: RUBBLE_EB_SRC with
// the file's path); counted with RUBBLE_LOOP_CENSUS=1 (the host appends and marks the
// census words: engine-exec's pad_fleet_next, as a portable fixture loads) and printed by engine-cuda's explicit_replay
// with RUBBLE_REPLAY_LOOP_CENSUS=1.
#define EB_LOOP_CENSUS 1
#include "explicit_beams.slang"
