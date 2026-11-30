#!/usr/bin/env bash
# Shows a car converted from a finite-element model (fe_convert's JBeam folder) on the web
# pages: links the folder into the served mods folder and lists it in __mods/index.json,
# the local-vehicles list the vehicle lab and the crash lab read. Prints the URLs.
#
#   engine/tools/fe-import/web_view.sh CAR_DIR [NAME] [LABEL]
#
# CAR_DIR is fe_convert's --out folder (its files.json, <model>/<model>.pc, crash.json).
# NAME (default: CAR_DIR's name) is the folder under __mods; LABEL is the menu's name.
# The car is linked, never copied: converted cars derive from FE models with no stated
# licence and stay in the gitignored engine/out/ (engine-webgpu/__mods is gitignored too).
# The link goes into engine/crates/engine-webgpu/__mods (what a server over engine-webgpu
# and the recorders serve) and, when there is a site build, engine/web-dist/__mods.
# Then serve engine-webgpu (never file://), for example:
#   python3 -m http.server 8080 -d engine/crates/engine-webgpu
# The pages need a web build there first (CONTRIBUTING.md; to iterate:
# RUBBLE_WEB_PROFILE=fast RUBBLE_WEB_PARTS="kernels world" bash engine/scripts/build-web.sh).
set -euo pipefail
ENGINE="$(cd "$(dirname "$0")/../.." && pwd)"
if [[ $# -lt 1 || ! -d "$1" ]]; then
  echo "usage: $0 CAR_DIR [NAME] [LABEL]  (CAR_DIR: fe_convert --out folder)" >&2
  exit 2
fi
CAR="$(cd "$1" && pwd)"
NAME="${2:-$(basename "$CAR")}"
[[ -f "$CAR/files.json" ]] || { echo "error: $CAR/files.json missing: not a converted car folder (fe_convert --out)" >&2; exit 1; }
PORT="${PORT:-8080}"
LABEL="${3:-}"
# The index row: the folder, its configurations (each .pc with its node count, from the
# converter's reduce_report.json), the label.
ROW="$(python3 - "$CAR" "$NAME" "$LABEL" <<'PY'
import json, os, sys
car, name, label = sys.argv[1], sys.argv[2], sys.argv[3]
files = json.load(open(os.path.join(car, "files.json")))
pcs = [f for f in files if f.endswith(".pc")]
if not pcs:
    sys.exit(f"error: {car}/files.json lists no .pc")
for f in files:
    if not os.path.isfile(os.path.join(car, f)):
        sys.exit(f"error: {car}/files.json lists {f}, which the folder does not contain")
report = {}
try:
    report = json.load(open(os.path.join(car, "reduce_report.json")))
except (OSError, ValueError):
    pass
nodes = report.get("counts", {}).get("nodes")
model = report.get("model") or name
size = sum(os.path.getsize(os.path.join(car, f)) for f in files)
print(json.dumps({
    "folder": name,
    "label": label or f"FE {model} (converted)",
    "vehicle": name,
    "megabytes": round(size / 1e5) / 10,
    "note": "converted from a finite-element model (fe_convert); " + ("painted mesh bound to its nodes (fe_import::bind)" if any(f.endswith(".rskin") for f in files) else "no painted mesh"),
    "configs": [{"pc": pc, "nodes": nodes} for pc in pcs],
}))
PY
)"
link_into() {
  local mods="$1"
  mkdir -p "$mods"
  if [[ -e "$mods/$NAME" && ! -L "$mods/$NAME" ]]; then
    echo "error: $mods/$NAME exists and is not a link: not replaced" >&2
    exit 1
  fi
  ln -sfn "$CAR" "$mods/$NAME"
  python3 - "$mods/index.json" "$ROW" <<'PY'
import json, sys
path, row = sys.argv[1], json.loads(sys.argv[2])
try:
    index = json.load(open(path))
except (OSError, ValueError):
    index = []
index = [e for e in index if e.get("folder") != row["folder"]] + [row]
index.sort(key=lambda e: e.get("label", ""))
open(path, "w").write(json.dumps(index, indent=2) + "\n")
PY
  echo "linked $mods/$NAME -> $CAR"
}
link_into "$ENGINE/crates/engine-webgpu/__mods"
WEBDIST_MODS="$ENGINE/web-dist/__mods"
if [[ -d "$ENGINE/web-dist" && "$(cd "$WEBDIST_MODS" 2>/dev/null && pwd -P)" != "$(cd "$ENGINE/crates/engine-webgpu/__mods" && pwd -P)" ]]; then
  link_into "$WEBDIST_MODS"
fi
PC="$(python3 -c 'import json,sys; print(json.loads(sys.argv[1])["configs"][0]["pc"])' "$ROW")"
CARKEY="local:$NAME/$PC"
ENC="$(python3 -c 'import sys, urllib.parse; print(urllib.parse.quote(sys.argv[1], safe=""))' "$CARKEY")"
cat <<EOF

Serve it (from the repo root; never file://):
  python3 -m http.server $PORT -d engine/crates/engine-webgpu
Then open:
  parked:           http://localhost:$PORT/vehicle-lab.html?mode=drive&car=$ENC
  frontal wall:     http://localhost:$PORT/vehicle-lab.html?mode=crash&crashKind=wall&kmh=56&car=$ENC
  crash reference:  http://localhost:$PORT/crash-lab.html?crashRef=S11&f.car=$ENC
On the pages the car is the Car menu's "(local)" entry (vehicle lab) and the car
parameter's "(imported, local)" group (crash lab); the URL's car is $CARKEY.
EOF
