// Measurement source (RUBBLE_EB_SRC=<this file>): the shipped kernel with the rides'
// ballasts compiled in (explicit_beams_ride_ballast.slang). Never shipped; with the
// ablation mask's bits 1, 16 and 128 clear it runs the shipped path (the self pairs' and
// the members' rest dispatches carry their extra rows, which return at once).
#define EB_RIDE_BALLAST 1
#include "explicit_beams.slang"
