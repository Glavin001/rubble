#!/usr/bin/env bash
# One film's views on one platform: a ball through a house in `World`, then a picture of the
# pieces' loads, of what every joint carries, and of the inside of the hit.
#
#   RUBBLE_GPU=metal tools/platform-tests/film.sh FILM_BIN OUT [WEB_BUILD]     (from engine/)
#
# FILM_BIN is `destruction_film`. With WEB_BUILD (run.sh chrome --build-only's folder) Chrome's
# World simulates and FILM_BIN only draws (none, "": the take is left undrawn); each picture
# says what simulated it.
set -euo pipefail
film=${1?FILM_BIN} out=${2:?OUT} web=${3:-}
mkdir -p "$out"
run=("$film")
take=$out/house.take
if [[ -n $web ]]; then
    run=(python3 tools/platform-tests/chrome.py --files "$out" --timeout 3600 "$web" destruction_film)
    take=house.take
fi
# (The ball meets the wall in step 26.)
"${run[@]}" run house "$take" --forces --inside 26 > "$out/house.txt" 2>&1 || { tail -20 "$out/house.txt"; exit 1; }
grep 'running on' "$out/house.txt"
[[ -n $film ]] || exit 0
"$film" draw "$out/house.take" "$out/loads.png" --view load --still 60
"$film" draw "$out/house.take" "$out/forces.png" --view forces --still 27
"$film" inside "$out/house.take" "$out/inside.png" --still 40
