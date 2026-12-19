"""Render the integrated five-storey B7/B8 CPU experiment.

From engine:
  export RUBBLE_LAB_OUT=$(mktemp -d "$PWD/out/street-XXXXXXXX")
  cargo test --release --locked --offline --manifest-path stress-oracle/Cargo.toml -p stress-ref --test street_cascade
  python3 tools/physics-lab/observe_street_cascade.py "$RUBBLE_LAB_OUT" --check-energy

For the 70-block extension, also run the ignored facing tests. Their heavy
energy assertions currently fail after recording. Then render masonry.html:
  cargo test --release --locked --offline --manifest-path stress-oracle/Cargo.toml -p stress-ref --test street_cascade facing:: -- --ignored
  python3 tools/physics-lab/observe_street_cascade.py "$RUBBLE_LAB_OUT" --masonry

--check-energy fails after writing the replay if any final budget is missed.
"""
import argparse
import json
from pathlib import Path
import sys


sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "acceptance"))
from contracts import require
from two_buildings import margin


def build(folder, masonry=False, single=None):
    runs = []
    names = (("facing", "refined", "light_facing") if masonry else
             ("cascade", "reinforced", "miss", "light"))
    if single is not None:
        require(masonry and single in names, "unknown masonry case")
        names = (single,)
    for name in names:
        run = json.loads((folder / f"{name}.json").read_text())
        frames = run["frames"]
        steps = 220000 if name == "refined" else 110000
        samples = [f["n"] for f in frames]
        require(frames[-1]["n"] == steps and run["name"] == name and
                run["dt"] == 2.2 / steps and samples == sorted(set(samples)) and
                set(samples).issuperset(range(0, steps + 1, steps // 220)),
                "incomplete or unordered 10 ms trace")
        # B8 player clearance remains a separate check at its original time.
        direct = name in ("cascade", "reinforced", "facing", "refined")
        f = next(f for f in frames if f["n"] == steps * 2 // 11)
        clearance = margin(f, 4, run["offset"])
        require(clearance > .01 if direct else clearance < 0, "wrong crossing at 400 ms")
        require(margin(f, 5, run["offset"]) < 0, "upper opening unblocked")
        speed = .1 if name in ("light", "light_facing") else 28
        require(run["speed"] == speed, "incorrect pulse control")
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
        count_a = 90 if masonry else 20
        if masonry:
            # The masonry proof has its own time step and a larger body A.
            # Keep the full energy series even when the film drops poses.
            run["timeline"] = [[f["n"], f["loss"], f["residual"]] for f in frames]
            facing = run["facing"]
            events.update(facing[key] for key in ("first_free", "first_recontact", "peak_step"))
            require({f["n"] for f in frames}.issuperset(events - {None}), "missing release pose")
            require(facing["peak_moving"] == (70 if direct else 0), "wrong release control")
        run["frames"] = [f for f in frames if f["n"] % (steps // 110) == 0 or f["n"] in events]
        for f in run["frames"]:
            require([b["id"] for b in f["boxes"]] ==
                    [[0, i] for i in range(count_a)] + [[1, i] for i in range(32)],
                    "missing or reordered geometry")
            for box in f["boxes"]:
                box["center"] = [round(x, 6) for x in box["center"]]
                box["rotation"] = [[round(x, 6) for x in row] for row in box["rotation"]]
        runs.append(run)
    if not masonry:
        require(runs[0]["hit"][1:3] == runs[1]["hit"][1:3], "reinforced impact differs")
    payload = json.dumps(runs, separators=(",", ":"), allow_nan=False)
    template = Path(__file__).with_name("street_cascade.html").read_text()
    output = folder / ("index.html" if single else "masonry.html" if masonry else "scene.html")
    output.write_text(template.replace("__CASCADE__", payload))
    print(output)
    return all(r["energy_ok"] for r in runs)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path)
    parser.add_argument("--check-energy", action="store_true")
    parser.add_argument("--masonry", action="store_true")
    parser.add_argument("--single", choices=("facing", "refined", "light_facing"))
    args = parser.parse_args()
    if not build(args.folder, args.masonry, args.single) and args.check_energy:
        sys.exit("Final energy budget exceeded")
