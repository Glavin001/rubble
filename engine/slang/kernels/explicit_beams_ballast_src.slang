// Measurement source (RUBBLE_EB_SRC=<this file>): the shipped kernel with the rest
// dispatch's ballast workgroup compiled in (explicit_beams_rest_ballast.slang). Never
// shipped; with the word after the beam order's bit 14 clear it runs the shipped path.
#define EB_REST_BALLAST 1
#include "explicit_beams.slang"
