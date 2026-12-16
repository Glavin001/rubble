"""Find ordinary/continuous kit-review recordings suitable for a detail comparison.

Read-only. Match the served export, schedules, settings, initial pose and time grid.
Run prepare.py to check the actual intersections before building the comparison.
"""
import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import runpy
from urllib.parse import parse_qs

prep = runpy.run_path(str(Path(__file__).with_name("prepare.py")))
SCENES = ("corner50", "corner90", "corner130", "frontal56", "half108")


def load(path):
    return json.loads(path.read_text())


def classify(folder, scene, digest, count):
    trace = load(folder / f"{scene}.trace.json")
    if trace["rigDigest"] != digest:
        raise ValueError("different export")
    nodes = load(folder / f"{scene}.nodes.json")
    stats = load(folder / f"{scene}.stats.json")
    continuous = parse_qs(trace["query"]).get("continuous", ["0"]) in (["1"], ["true"])
    options = prep["validate"](scene, nodes, trace, stats, digest, count, continuous)
    for pose in nodes["data"]:
        mask = pose.get("collisionFaces")
        if (not isinstance(mask, list) or len(mask) % 3
                or any(type(i) is not int or not 0 <= i < count for i in mask)
                or len(pose["n"]) != count * 12 + 4):
            raise ValueError("missing or invalid node/face sample")
    if not (folder / f"vehicle-lab-{scene}.mp4").stat().st_size:
        raise ValueError("empty video")
    identity = [options, nodes["data"][0], [p["t"] for p in nodes["data"]]]
    key = hashlib.sha256(json.dumps(identity, sort_keys=True, allow_nan=False).encode()).hexdigest()
    return key, "continuous" if continuous else "ordinary"


def discover(roots, scene, digest, count):
    groups = defaultdict(lambda: dict(ordinary=[], continuous=[]))
    rejected = []
    folders = {p.parent.resolve() for root in roots for p in root.rglob(f"{scene}.trace.json")}
    for folder in sorted(folders):
        try:
            key, mode = classify(folder, scene, digest, count)
            groups[key][mode].append(str(folder))
        except (ValueError, OSError, TypeError, KeyError, IndexError, AttributeError) as error:
            reason = f"missing field {error}" if isinstance(error, KeyError) else str(error)
            rejected.append(dict(folder=str(folder), reason=reason))
    pairs, singles = [], []
    for group in groups.values():
        (pairs if all(group.values()) else singles).append(group)
    return dict(scene=scene, rigDigest=digest, candidates=pairs, unpaired=singles, rejected=rejected)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("rig", type=Path, help="generated kit_midsize folder containing files.json")
    parser.add_argument("roots", type=Path, nargs="+", help="local recording directories to search recursively")
    parser.add_argument("--scene", choices=SCENES, default=SCENES[0])
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args()
    for root in args.roots:
        if not root.is_dir():
            parser.error(f"Not a directory: {root}")
    try:
        files = load(args.rig / "files.json")
        digest = prep["rig_digest"](args.rig, files)
        parts = {k: v for f in files if f.endswith(".jbeam") for k, v in load(args.rig / f).items()}
        count = sum(len(parts[name]["nodes"]) - 1 for _, name, *_ in parts["kit_midsize"]["slots"][1:])
        report = discover(args.roots, args.scene, digest, count)
    except (ValueError, TypeError, OSError, KeyError, IndexError, AttributeError) as error:
        parser.error(str(error))
    if args.json:
        print(json.dumps(report, indent=2))
    else:
        print(args.scene, digest)
        for kind in ("candidates", "unpaired"):
            for i, group in enumerate(report[kind], 1):
                for mode, folders in group.items():
                    for folder in folders:
                        print(kind, i, mode, folder)
        for row in report["rejected"]:
            print("skipped", row["folder"], row["reason"])
        if not report["candidates"]:
            print("No matching pair")
    return 0 if report["candidates"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
