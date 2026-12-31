"""Make a portable, offline inspection page from kit-review.sh outputs."""
import argparse
import base64
import json
import math
import runpy
from pathlib import Path
from urllib.parse import parse_qs, parse_qsl


def fragment_map(data, nodes, count, rig=None):
    """Use the actual detached sets. Slots can split into noncontiguous pieces."""
    frames, poses = data["frames"], nodes["data"]
    if (len(poses) != len(frames) + 1 or abs(poses[0]["t"]) > 1e-6
            or any(nodes[k] != data[k] for k in ("query", "rigDigest"))):
        raise ValueError("Mismatched recording and node trace")
    reader = runpy.run_path(str(Path(__file__).with_name("kit-hood.py")))
    owners = []
    if rig is not None:
        parts = {k: v for path in (rig / "kit_midsize").glob("*.jbeam")
                 for k, v in json.loads(path.read_text()).items()}
        main, = (v for v in parts.values() if v.get("slotType") == "main")
        order = [(name.removeprefix("kit_midsize_"), (x, z, -y)) for _, name, *_ in main["slots"][1:]
                 for _, x, y, z, *_ in parts[name]["nodes"][1:]]
        if len(order) != count:
            raise ValueError("Node count does not match export")
        reader["check_rest"]([p for _, p in order], reader["positions"](poses[0]["n"], count))
        owners = [name for name, _ in order]
    coords = []
    for f, pose in zip(frames, poses[1:]):
        if not math.isclose(f["t"], pose["t"], abs_tol=1e-6):
            raise ValueError("Stale fragment map")
        seen = set()
        for piece in f["retention"].get("fragments", []):
            ids = piece.get("nodeIds")
            if (not isinstance(ids, list) or not ids or len(ids) != piece["nodes"] or ids[0] != piece["firstNode"]
                    or any(type(i) is not int or not 0 <= i < count for i in ids)
                    or len(set(ids)) != len(ids) or seen.intersection(ids)):
                raise ValueError("Invalid fragment membership")
            seen.update(ids)
        points = reader["positions"](pose["n"], count)
        # Quantize only the small display copy to millimetres. No node is culled.
        coords.append([[round(v * 1000) for v in p] for p in points])
    return dict(owners=owners, mm=coords)


def panel_frames(data, nodes, rig, pair):
    if rig is None:
        raise ValueError("A panel comparison requires --rig")
    if (len(nodes["data"]) != len(data["frames"]) + 1
            or any(nodes[k] != data[k] for k in ("query", "rigDigest"))):
        raise ValueError("Panel trace and recording differ")
    tool = runpy.run_path(str(Path(__file__).resolve().parents[1] / "vehicle-kit/panel_crossings.py"))
    result = tool["inspect"](rig, nodes, [pair], draw=True)["comparisons"][0]
    # Each video frame follows a step. The node trace also includes rest.
    poses = result["plots"][1:]
    if any(not math.isclose(f["t"], p["t"], abs_tol=1e-6)
           for f, p in zip(data["frames"], poses)):
        raise ValueError("Panel samples and video times differ")
    return dict(names=pair, poses=poses)


def pack(trace, rig=None, pair=None):
    name = trace.name.removesuffix(".trace.json")
    data = json.loads(trace.read_text())
    q = parse_qs(data["query"])
    kind = q["crashKind"][0]
    frames = data["frames"]
    stats = json.loads((trace.parent / (name + ".stats.json")).read_text())["stats"]
    schedule = stats.get("continuousSchedule", {})
    if q.get("continuous", ["0"])[0] in ("1", "true"):
        steps = schedule.get("requestedSteps", 0)
        if not (schedule.get("requested") and steps > 0 and schedule.get("scheduledSteps") == steps):
            raise ValueError(f"{name} lacks full continuous contact scheduling evidence")
    if q.get("wallContact") == ["1"] and not stats.get("wallContact"):
        raise ValueError(f"{name} requested wall contact but the solver did not enable it")
    if (not frames or not data.get("rigDigest") or stats["car"]["nonFinite"]
            or not all(stats[k] for k in ("surfaceContact", "edgeContact", "seriesBar"))
            or abs(stats["t"] - len(frames)/60) > 0.0001):
        raise ValueError(f"{name} needs a complete finite kit run with surface, edge and series bar enabled")
    for i, frame in enumerate(frames):
        expected_sample = i in (0, len(frames)-1) or i % 6 == 5
        if expected_sample and not frame.get("damage", {}).get("vertices"):
            raise ValueError(f"{name} frame {i} is missing rendered vertices")
        if (frame["frame"] != i or abs(frame["t"] - (i + 1) / 60) > 0.0001
                or not frame["retention"] or frame.get("damage", {}).get("issues")):
            raise ValueError(f"{name} frame {i} has invalid or incomplete evidence")
        r = frame["retention"]
        if r["bridgingTriangles"]:
            raise ValueError(f"{name} frame {i} has live triangles bridging disconnected pieces")
        fragments = r.get("fragments", [])
        if abs(sum(x["kg"] for x in fragments) - r["outsideMainKg"]) > 0.001:
            raise ValueError(f"{name} frame {i} has inconsistent detached mass")
        if fragments and abs(r["sampledAtS"] - frame["t"]) > 0.0001:
            raise ValueError(f"{name} frame {i} has stale fragment positions")
    if kind == "pole":
        label = f'Post · {float(q["offset"][0]):g} m offset'
    elif kind == "offset":
        label = f'{100 * float(q["overlap"][0]):g}% overlap'
    elif kind == "wall":
        label = "Full width"
    else:
        label = kind
    node_path = trace.parent / (name + ".nodes.json")
    pieces = [p for f in frames for p in f["retention"].get("fragments", [])]
    cloud = pieces and node_path.exists() and any("nodeIds" in p for p in pieces)
    if pair or cloud:
        nodes = json.loads(node_path.read_text())
        if pair:
            data["panels"] = panel_frames(data, nodes, rig, pair)
        if cloud:
            data["cloud"] = fragment_map(data, nodes, stats["car"]["nodes"], rig)
    movie = trace.parent / ("vehicle-lab-" + name + ".mp4")
    return dict(**data, name=name, label=label, speed=q["kmh"][0],
                nodes=stats["car"]["nodes"], arrival=stats["arrivalKmh"],
                movie=base64.b64encode(movie.read_bytes()).decode("ascii"))


def group_views(runs):
    """Only share a timeline across cameras after comparing every frame."""
    grouped = {}
    for run in runs:
        options = parse_qsl(run["query"], keep_blank_values=True)
        view = dict(options).get("view", "corner")
        if view not in {"corner", "high", "side", "wide"}:
            raise ValueError(f"Unknown camera {view}")
        key = tuple(sorted((k, v) for k, v in options if k != "view"))
        main = grouped.setdefault(key, dict(run, views={}))
        if any(main.get(k) != run.get(k) for k in ("frames", "cloud", "panels")):
            raise ValueError(f'{run["name"]} disagrees with {main["name"]} on the same timeline')
        if view in main["views"]:
            raise ValueError(f'Duplicate {view} view for {run["name"]}')
        main["views"][view] = run["movie"]
        main.pop("movie", None)
    return list(grouped.values())


def build(folder, title, note, rig=None, pair=None):
    runs = sorted((pack(p, rig, pair) for p in folder.glob("*.trace.json")), key=lambda r: float(r["speed"]))
    if not runs:
        raise ValueError("No *.trace.json recordings")
    if len({r["rigDigest"] for r in runs}) > 1:
        raise ValueError("Recordings used different vehicle files")
    runs = group_views(sorted(runs, key=lambda r: (float(r["speed"]), r["name"])))
    payload = json.dumps(dict(title=title, note=note, runs=runs), separators=(",", ":"), allow_nan=False)
    template = Path(__file__).with_suffix(".html").read_text()
    (folder / "index.html").write_text(template.replace("/*RECORDINGS*/", payload.replace("<", r"\u003c")))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("folder", type=Path)
    ap.add_argument("--title", default="Midsize crash review")
    ap.add_argument("--note", default="")
    ap.add_argument("--rig", type=Path, help="label detached nodes using the matched midsize export")
    ap.add_argument("--pair", nargs=2, help="compare two collision parts in a node trace, e.g. fender_L door_FL")
    args = ap.parse_args()
    build(args.folder, args.title, args.note, args.rig, args.pair)
