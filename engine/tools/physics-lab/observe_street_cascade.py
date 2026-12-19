"""Render the integrated five-storey B7/B8 CPU experiment.

From engine:
  export RUBBLE_LAB_OUT=$(mktemp -d "$PWD/out/street-XXXXXXXX")
  cargo test --release --locked --offline --manifest-path stress-oracle/Cargo.toml -p stress-ref --test street_cascade
  python3 tools/physics-lab/observe_street_cascade.py "$RUBBLE_LAB_OUT" --check-energy

--check-energy fails after writing the replay if any final budget is missed.
"""
import argparse
import json
from pathlib import Path
import sys


sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "acceptance"))
from contracts import require
from two_buildings import margin


def build(folder):
    runs = []
    for name in ("cascade", "reinforced", "miss", "light"):
        run = json.loads((folder / f"{name}.json").read_text())
        frames = run["frames"]
        require(frames[-1]["n"] == 110000 and run["name"] == name, "incomplete trace")
        # B8 player clearance remains a separate check at its original time.
        direct = name in ("cascade", "reinforced")
        f = next(f for f in frames if f["n"] == 20000)
        clearance = margin(f, 4, run["offset"])
        require(clearance > .01 if direct else clearance < 0, "wrong crossing at 400 ms")
        require(margin(f, 5, run["offset"]) < 0, "upper opening unblocked")
        speed = .1 if name == "light" else 28
        budget = .001 * .5 * 1400 * speed * speed
        # Static prestress caches linear strain energy. Dynamic steps
        # cache the energy at the kick start. Cross-check the endpoint
        # balance against the original ledger with both pose corrections.
        # Combining the ~9.2 MJ totals can round by a few nanojoules.
        initial = frames[0]["bond_pose"] - frames[0]["bond_cached"]
        for frame in frames:
            shift = frame["bond_pose"] - frame["bond_cached"] - initial
            require(abs(frame["residual"] - frame["cached_residual"] - shift) < 1e-8,
                    "bond potential and mechanical balance disagree")
        ok = all(abs(frames[-1][k]) < budget for k in ("loss", "residual"))
        require(run["energy_ok"] == ok and run["budget"] == budget, "inconsistent energy check")
        print(name, "route at 400 ms (m)", clearance, "energy", "PASS" if ok else "FAIL")
        # Drop alternate regular samples only for film. Keep all event poses.
        events = set(run["hit"] + run["release"] + run["moving"])
        run["frames"] = [f for f in frames if f["n"] % 1000 == 0 or f["n"] in events]
        for f in run["frames"]:
            require(len(f["boxes"]) == 52, "missing geometry")
            for box in f["boxes"]:
                box["center"] = [round(x, 6) for x in box["center"]]
                box["rotation"] = [[round(x, 6) for x in row] for row in box["rotation"]]
        runs.append(run)
    require(runs[0]["hit"][1:3] == runs[1]["hit"][1:3], "reinforced impact differs")
    payload = json.dumps(runs, separators=(",", ":"), allow_nan=False)
    template = Path(__file__).with_name("street_cascade.html").read_text()
    (folder / "scene.html").write_text(template.replace("__CASCADE__", payload))
    print(folder / "scene.html")
    return all(r["energy_ok"] for r in runs)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path)
    parser.add_argument("--check-energy", action="store_true")
    args = parser.parse_args()
    if not build(args.folder) and args.check_energy:
        sys.exit("Final energy budget exceeded")
