"""Build the B8 standalone scene from an unmodified street_transfer recording.

From engine:
  export RUBBLE_LAB_OUT=$(mktemp -d "$PWD/out/b8-observe-XXXXXXXX")
  cargo test --release --locked --offline --manifest-path stress-oracle/Cargo.toml -p stress-ref --test two_buildings street_transfer
  python3 tools/physics-lab/observe_two_buildings.py "$RUBBLE_LAB_OUT"
"""
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "acceptance"))
import two_buildings


def build(folder):
    runs = json.loads((folder / "two_buildings.json").read_text())
    two_buildings.measure(runs)
    two_buildings.challenge(runs)
    for run in runs:
        active = run.pop("active")
        counts = [0] + [sum(map(len, ids)) for _, ids, _ in active]
        run["peak"] = max(counts)
        run["steps"] = len(active)
        for frame in run["frames"]:
            frame["awake"] = counts[frame["n"]]
            frame["route"] = two_buildings.margin(frame, run["level"], run["offset"])
            frame["adjacent"] = two_buildings.margin(frame, run["level"] + 1, run["offset"])
    payload = json.dumps(runs, separators=(",", ":"), allow_nan=False)
    template = (HERE / "two_buildings_3d.html").read_text()
    (folder / "scene.html").write_text(template.replace("__B8__", payload))
    print(folder / "scene.html", [(r["peak"],len(r["frames"])) for r in runs])


if __name__ == "__main__":
    build(Path(sys.argv[1]))
