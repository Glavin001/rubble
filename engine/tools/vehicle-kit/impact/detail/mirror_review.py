"""Build a self-contained mirror comparison from two kit-review.sh runs.

From engine/ with NumPy and ffprobe:
  python3 -I tools/vehicle-kit/impact/detail/mirror_review.py BEFORE_RIG BEFORE_CAPTURE AFTER_RIG AFTER_CAPTURE OUT.html

Both continuous runs need corner50 and clip50, including full node traces.
Videos must be the original matching kit-review recordings. Their frame counts
and timelines are checked, but a substituted video cannot be detected.
"""
import argparse
import base64
import json
from pathlib import Path
import runpy
import subprocess
from urllib.parse import parse_qs

import numpy as np

assembly = runpy.run_path(str(Path(__file__).with_name("mirror_assembly.py")))
prep = assembly["prep"]
read = assembly["read"]


def check_movie(path):
    info = subprocess.check_output(["ffprobe", "-v", "error", "-select_streams", "v:0",
                                    "-show_entries", "stream=width,height,codec_name:frame=best_effort_timestamp_time",
                                    "-of", "json", str(path)])
    movie = json.loads(info)
    stream, = movie["streams"]
    times = [float(f["best_effort_timestamp_time"]) for f in movie["frames"]]
    if (stream["codec_name"] != "h264" or stream["width"] * 9 != stream["height"] * 16
            or len(times) != prep["FRAMES"]
            or not np.allclose(times, np.arange(prep["FRAMES"]) / prep["FPS"], atol=.00001)):
        raise ValueError(f"Unexpected video timing or format at {path}")
    return stream["width"], stream["height"]


def movie(path):
    check_movie(path)
    return base64.b64encode(path.read_bytes()).decode("ascii")


def series(rig, folder, scene, report, anchors):
    parts = {k: v for f in read(rig / "files.json") if f.endswith(".jbeam") for k, v in read(rig / f).items()}
    names = [n for _, part, *_ in parts["kit_midsize"]["slots"][1:] for n, *_ in parts[part]["nodes"][1:]]
    index = {name: i for i, name in enumerate(names)}
    trace = read(folder / f"{scene}.nodes.json")
    nodes = np.array([prep["skin"]["positions"](p["n"], len(names)) for p in trace["data"]])
    center = assembly["post"]["post_center"](nodes[0], trace["query"])
    base = rig / "kit_midsize/kit_midsize"
    weights = prep["skin"]["hood_skin"](base.with_suffix(".rskin"), index, "mirror_L")
    left = report["sides"]["L"]
    paint = prep["draw"](nodes[1:], weights[:left["paint_vertices"]])
    depths = assembly["post"]["signed_depth"](paint, center)
    pins = [index[n] for n, *_, opt in parts.get("kit_midsize_mirror_l", {}).get("nodes", [])[1:]
            if opt["collision"]]
    if len(pins) != left["collidable"] or (pins and (left["untracked_links"] or not left["mount_links"])):
        raise ValueError("Unexpected mirror topology")

    def mm(points):
        return np.rint((points - [center[0], 0, center[1]]) * 1000).astype(int).tolist()

    history = []
    for i, (pose, points, depth) in enumerate(zip(nodes[1:], paint, depths)):
        # Only thin the illustration. Always include the maximum-depth witness.
        ids = np.unique(np.r_[np.arange(0, len(depth), 4), depth.argmax()])
        sample = left["samples"][i] if pins else {}
        history.append(dict(paint=mm(points[ids]), inside=(depth[ids] > 0).tolist(),
                            door=mm(pose[[index[n] for n in anchors]]), physical=mm(pose[pins]),
                            depth=max(0., float(depth.max() * 1000)), state=sample))
    return dict(video=movie(folder / f"vehicle-lab-{scene}.mp4"), frames=history,
                digest=report["rigDigest"], vertices=len(paint[0]), peak=left["paint_post"]["peak_mm"],
                nodePeak=(left["node_post"] or {}).get("peak_mm"), groups=left.get("mount_links"),
                released=left.get("first_separated_ms"), swing=left.get("peak_attached_swing_deg"))


def pair(before, after, scene, offset):
    a, b = [assembly["inspect"](*config, scene, True) for config in (before, after)]
    options = parse_qs(a["query"])
    runtime = [read(folder / f"{scene}.stats.json")["stats"] for _, folder in (before, after)]
    for key in ("bitExact", "debris", "ownTravel", "pieceLabels", "scene", "targetKmh",
                "vehicleSleep", "vvBandMm", "wheelsHitBodies"):
        if runtime[0][key] != runtime[1][key]:
            raise ValueError(f"Recorded {key} differs across {scene} captures")
    if (a["query"] != b["query"] or options["kmh"] != ["50"] or float(options["offset"][0]) != offset
            or a["sides"]["L"]["nodes"] or not b["sides"]["L"]["collidable"]):
        raise ValueError(f"Expected matched visual-only and physical mirror runs for {scene}")
    anchors = b["sides"]["L"]["door_reference"]
    return [series(*cfg, scene, report, anchors) for cfg, report in ((before, a), (after, b))]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("before_rig", "before", "after_rig", "after", "output"):
        parser.add_argument(arg, type=Path)
    args = parser.parse_args()
    data = [pair((args.before_rig, args.before), (args.after_rig, args.after), scene, offset)
            for scene, offset in (("corner50", .82), ("clip50", 1.12))]
    template = Path(__file__).with_suffix(".html").read_text()
    args.output.parent.mkdir(exist_ok=True, parents=True)
    args.output.write_text(template.replace("/*CAPTURES*/", json.dumps(data, allow_nan=False, separators=(",", ":")).replace("<", "\\u003c")))
    print(args.output.resolve())
