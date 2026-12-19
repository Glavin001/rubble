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
from math import isclose, isfinite
from pathlib import Path
import sys


sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "acceptance"))
from contracts import require
from two_buildings import margin


def check_footprints(run):
    """Check the raw local-coordinate evidence before rendering any highlights."""
    recorded = run.get("footprints")
    if recorded is None:  # Older replays predate contact histories.
        return []
    frames = run["frames"]
    require(all(isfinite(f["modelled_loss"]) for f in frames), "missing modeled loss")
    sizes = {tuple(b["id"]): b["half"] for b in frames[0]["boxes"]}
    episodes = recorded["episodes"]
    patches = []
    poses = []
    for event in episodes:
        front = event["front"]
        pair = [tuple(key) for key in event["pair"]]
        require(len(pair) == len(front["bounds"]) == 2 and pair[0] < pair[1] and
                all(key in sizes for key in pair), "unknown crush pair")
        first = front["first"]  # Number of completed steps before the episode.
        require(type(first) is int and 0 <= first < frames[-1]["n"] and
                front["work"] > 0 and front["peak_area"] > 0, "invalid crush episode")
        # Keep the first pose recorded after onset. Do not invent an exact pose.
        poses.append(next(f["n"] for f in frames if f["n"] > first))
        patch = {}
        for key, bounds in zip(pair, front["bounds"]):
            if bounds is None:
                continue
            lo, hi = bounds
            require(len(lo) == len(hi) == 3 and all(
                -h-1e-9 <= a <= b <= h+1e-9 for a, b, h in zip(lo, hi, sizes[key])),
                "crush bounds outside material")
            patch[key] = bounds
        require(patch, "no material reached strength")
        patches.append(patch)

    # A shared piece can change partners. A gap on any local axis
    # separates two boxes. Overlap means the history is inconclusive.
    distinct = [True] * len(patches)
    for i, a in enumerate(patches):
        for j, b in enumerate(patches[:i]):
            for key in a.keys() & b.keys():
                if all(max(l, u) - min(h, v) <= 1e-9 for l, h, u, v in zip(*a[key], *b[key])):
                    distinct[i] = distinct[j] = False
    require(distinct == [e["disjoint"] for e in episodes], "wrong disjoint classification")
    work = [e["front"]["work"] for e in episodes]
    for key, value in [("total", sum(work)),
                       ("disjoint", sum(w for w, ok in zip(work, distinct) if ok))]:
        require(isclose(recorded[key], value, abs_tol=1e-9), "wrong crush total")
    require(recorded["total"] <= frames[-1]["modelled_loss"] + 1e-9, "unfunded crush work")
    return poses


DUAL = ("both_street", "both_light")
ENDPOINT = ("endpoint_street", "endpoint_light", "endpoint_refined")


def check_transfer(run):
    """Verify first-contact attribution before drawing it. Several donors may share a step."""
    evidence = run.get("donors", [])
    if run["name"] in ("both_light", "endpoint_light"):
        require(not evidence and not any(run["hit"]) and not any(run["release"])
                and not run["peak"], "light pulse triggered damage")
        return []
    require({r[0] for r in evidence} == set(range(1, 6)), "missing first-contact pair")
    for i, receiver in enumerate((15, 23, 26, 29, 20), 1):
        pairs = [r for r in evidence if r[0] == i]
        for _, n, src, dst, impulse in pairs:
            valid = src == [[0, 15], [1, 15], [1, 23], [1, 26], [1, 29]][i-1]
            if i == 2 and src[0] == 1 and 32 <= src[1] < 224:
                valid = True
            require(n == run["hit"][i] and dst == [1, receiver] and valid and
                    len(impulse) == 3 and all(map(isfinite, impulse)) and any(impulse),
                    "invalid first-contact pair")
        load = sum(r[-1][0] if i == 1 else -r[-1][2] for r in pairs)
        require(load > 0 and isclose(load, run["delivered"][i], abs_tol=1e-12),
                "first-contact impulse mismatch")
    hit, release, motion = run["hit"], run["release"], run["moving"]
    return [6-i for i in range(2, 5) if not hit[i] < release[i] < motion[i] < hit[i+1]]


def build(folder, masonry=False, single=None, both=False, endpoint=False):
    endpoint = endpoint or single in ENDPOINT
    both = both or single in DUAL or endpoint
    masonry = masonry or both
    runs = []
    names = ENDPOINT if endpoint else DUAL if both else (("facing", "refined", "light_facing") if masonry else
             ("cascade", "reinforced", "miss", "light"))
    if single is not None:
        require(masonry and single in names, "unknown masonry case")
        names = (single,)
    for name in names:
        run = json.loads((folder / f"{name}.json").read_text())
        frames = run["frames"]
        steps = 220000 if name in ("refined", "endpoint_refined") else 110000
        samples = [f["n"] for f in frames]
        require(frames[-1]["n"] == steps and run["name"] == name and
                run["dt"] == 2.2 / steps and samples == sorted(set(samples)) and
                set(samples).issuperset(range(0, steps + 1, steps // 220)),
                "incomplete or unordered 10 ms trace")
        # B8 player clearance remains a separate check at its original time.
        direct = name in ("cascade", "reinforced", "facing", "refined", "both_street",
                          "endpoint_street", "endpoint_refined")
        f = next(f for f in frames if f["n"] == steps * 2 // 11)
        clearance = margin(f, 4, run["offset"])
        require(clearance > .01 if direct else clearance < 0, "wrong crossing at 400 ms")
        require(margin(f, 5, run["offset"]) < 0, "upper opening unblocked")
        speed = .1 if name in ("light", "light_facing", "both_light", "endpoint_light") else 28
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
            if both:
                run["order_errors"] = check_transfer(run)
                if run["order_errors"]:
                    print("Release before 1 mm FAIL on levels", run["order_errors"])
                other = run["receiver_facing"]
                events.update(other[k] for k in ("first_free", "first_recontact", "peak_step"))
                peak, counts = run["simultaneous_facing"]
                events.add(peak)
                require(counts == ([70, 192] if direct else [0, 0]), "wrong simultaneous count")
                if direct:
                    pose = next(f for f in frames if f["n"] == peak)
                    for body, lo in enumerate((20, 32)):
                        free = {b["cluster"] for b in pose["boxes"] if not b["anchored"]
                                and b["id"][0] == body and b["id"][1] >= lo}
                        require(len(free) == counts[body], "shared or anchored facing")
                    require(run["hit"][1] < other["first_free"] <= peak, "premature release on B")
            events.update(facing[key] for key in ("first_free", "first_recontact", "peak_step"))
            events.update(check_footprints(run))
            require({f["n"] for f in frames}.issuperset(events - {None}), "missing release pose")
            require(facing["peak_moving"] == (70 if direct else 0), "wrong release control")
        run["frames"] = [f for f in frames if f["n"] % (steps // 110) == 0 or f["n"] in events]
        for f in run["frames"]:
            require([b["id"] for b in f["boxes"]] ==
                    [[0, i] for i in range(count_a)] + [[1, i] for i in range(224 if both else 32)],
                    "missing or reordered geometry")
            for box in f["boxes"]:
                box["center"] = [round(x, 6) for x in box["center"]]
                box["rotation"] = [[round(x, 6) for x in row] for row in box["rotation"]]
        runs.append(run)
    if not masonry:
        require(runs[0]["hit"][1:3] == runs[1]["hit"][1:3], "reinforced impact differs")
    payload = json.dumps(runs, separators=(",", ":"), allow_nan=False)
    template = Path(__file__).with_name("street_cascade.html").read_text()
    output = folder / ("index.html" if single else "endpoint.html" if endpoint else
                       "both.html" if both else "masonry.html" if masonry else "scene.html")
    output.write_text(template.replace("__CASCADE__", payload))
    print(output)
    return all(r["energy_ok"] and not r.get("order_errors") for r in runs)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path)
    parser.add_argument("--check-energy", action="store_true")
    parser.add_argument("--masonry", action="store_true")
    parser.add_argument("--both", action="store_true", help="Masonry on both buildings")
    parser.add_argument("--endpoint", action="store_true", help="Compare brittle release at two step sizes")
    parser.add_argument("--single", choices=("facing", "refined", "light_facing", *DUAL, *ENDPOINT))
    args = parser.parse_args()
    if not build(args.folder, args.masonry, args.single, args.both, args.endpoint) and args.check_energy:
        sys.exit("Energy or release order failed")
