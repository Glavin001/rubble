"""Make a portable, offline inspection page from kit-review.sh outputs."""
import argparse
import base64
import json
from pathlib import Path
from urllib.parse import parse_qs, parse_qsl


def pack(trace):
    name = trace.name.removesuffix(".trace.json")
    data = json.loads(trace.read_text())
    q = parse_qs(data["query"])
    kind = q["crashKind"][0]
    frames = data["frames"]
    stats = json.loads((trace.parent / (name + ".stats.json")).read_text())["stats"]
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
        if main["frames"] != run["frames"]:
            raise ValueError(f'{run["name"]} disagrees with {main["name"]} on the same timeline')
        if view in main["views"]:
            raise ValueError(f'Duplicate {view} view for {run["name"]}')
        main["views"][view] = run["movie"]
        main.pop("movie", None)
    return list(grouped.values())


def build(folder, title, note):
    runs = sorted((pack(p) for p in folder.glob("*.trace.json")), key=lambda r: float(r["speed"]))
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
    args = ap.parse_args()
    build(args.folder, args.title, args.note)
