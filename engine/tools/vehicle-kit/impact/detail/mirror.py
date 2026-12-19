"""Separate painted mirror / rigid post overlap from the car's collision-face audit.

Run after prepare.py. This reads the packed visual binding, not a surrogate
box around the door. It only checks the left mirror in the kit post scenarios.
"""
import argparse
import hashlib
import json
import math
from pathlib import Path
import runpy
from urllib.parse import parse_qs

import numpy as np

prep = runpy.run_path(str(Path(__file__).with_name("prepare.py")))
view_digest = runpy.run_path(str(Path(__file__).with_name("include.py")))["view_digest"]
RADIUS = .127
SIDES = 16


def signed_depth(points, center):
    """Positive inside. Use the nearest side or end of the finite post."""
    angles = (np.arange(SIDES) + .5) * math.tau / SIDES
    normals = np.stack([np.cos(angles), np.sin(angles)])
    planes = (points[..., [0, 2]] - center) @ normals
    side = RADIUS * math.cos(math.pi / SIDES) - planes.max(axis=-1)
    return np.minimum(side, np.minimum(points[..., 1], 3 - points[..., 1]))


def post_center(nodes, query):
    # engine-world/src/vehicle_lab/mod.rs places the fixed post from the
    # resting node bounds. kit-review uses the default 1 m approach gap.
    options = parse_qs(query, strict_parsing=True)
    if (options.get("crashKind") != ["pole"] or "gap" in options
            or len(options.get("offset", [])) != 1):
        raise ValueError("Expected a kit-review post run with default gap")
    x = nodes[:, 0]
    return np.array([(x.min() + x.max()) / 2 + float(options["offset"][0]),
                     nodes[:, 2].max() + 1.0 + RADIUS])


def summarize(points, center, cameras):
    """All paint vertices enter the test. Thin only the diagram's dot cloud."""
    if len(cameras) != len(points) or not np.isfinite(points).all():
        raise ValueError("Expected a finite mirror pose for each camera")
    depths = signed_depth(points, center)
    frames = []
    for i, (vertices, depth, vp) in enumerate(zip(points, depths, cameras), 1):
        projected = vertices @ vp[:3] + vp[3]
        if np.any(projected[:, 3] <= 0):
            raise ValueError("Mirror behind camera")
        xy = projected[:, :2] / projected[:, 3:] * [720, -405] + [720, 405]
        flat = (vertices[:, [0, 2]] - center) * 1000
        # Always include the deepest sample even at glancing contact.
        ids = np.unique(np.r_[np.arange(0, len(depth), 4), depth.argmax()])
        frames.append(dict(frame=i, ms=round(i * 1000 / prep["FPS"]),
                           count=int(np.sum(depth > 0)),
                           inside_mm=round(1000 * max(0., depth.max()), 2),
                           plan=flat[ids].round(2).tolist(), inside=(depth[ids] > 0).tolist(),
                           pixels=xy[ids].round(2).tolist()))
    return dict(vertices=points.shape[1], center=list(center), frames=frames)


def inspect(root, continuous, work, scenes):
    files = json.loads((root / "files.json").read_text())
    digest = prep["rig_digest"](root, files)
    parts = {key: v for f in files if f.endswith(".jbeam")
             for key, v in json.loads((root / f).read_text()).items()}
    names = [n for _, part, *_ in parts["kit_midsize"]["slots"][1:]
             for n, *_ in parts[part]["nodes"][1:]]
    base = root / "kit_midsize/kit_midsize"
    material, rest, _ = prep["view"]["primitives"](base.with_suffix(".glb"), "mirror_L")[0]
    weights = prep["skin"]["hood_skin"](base.with_suffix(".rskin"),
                                         {n: i for i, n in enumerate(names)}, "mirror_L")
    if material != "paint" or not rest or len(weights) < len(rest):
        raise ValueError("Expected packed left mirror with a leading paint primitive")
    output = {}
    for scene in scenes:
        trace = json.loads((continuous / (scene + ".nodes.json")).read_text())
        saved = json.loads((work / (scene + ".continuous.json")).read_text())
        if (digest != trace["rigDigest"] or saved["rig_digest"] != digest
                or trace["query"] != saved["query"] or len(trace["data"]) != prep["FRAMES"] + 1):
            raise ValueError(f"{scene} does not match the prepared review")
        nodes = np.array([prep["skin"]["positions"](row["n"], len(names)) for row in trace["data"]])
        center = post_center(nodes[0], trace["query"])
        points = prep["draw"](nodes[1:], weights[:len(rest)])
        cameras = []
        for i, pose in enumerate(nodes[1:], 1):
            side = json.loads((work / scene / "collectcc" / f"side{i:02d}.json").read_text())
            vp = np.array(side["vp"]).reshape(4, 4)
            clip = pose @ vp[:3] + vp[3]
            xy = clip[:, :2] / clip[:, 3:] * [720, -405] + [720, 405]
            if not np.allclose(xy, np.array(side["proj"][:len(names)])[:, :2], atol=.02, rtol=0):
                raise ValueError(f"{scene} stale camera at frame {i}")
            cameras.append(vp)
        output[scene] = summarize(points, center, cameras)
        digest_input = (continuous / (scene + ".nodes.json")).read_bytes()
        output[scene]["pose_sha256"] = hashlib.sha256(digest_input).hexdigest()
        output[scene]["view_sha256"] = view_digest(work / scene / "collectcc")
    (work / "mirrors.json").write_text(json.dumps(output, separators=(",", ":"), allow_nan=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("rig", "continuous", "work"):
        parser.add_argument(arg, type=Path)
    parser.add_argument("scenes", nargs="+", choices=["corner50", "corner90", "corner130"])
    parser.add_argument("--fail-on-overlap", action="store_true",
                        help="Write the report, then return 1 if any paint vertex lies inside the post")
    args = parser.parse_args()
    inspect(args.rig, args.continuous, args.work, args.scenes)
    report = json.loads((args.work / "mirrors.json").read_text())
    failed = False
    for scene, case in report.items():
        samples = [f for f in case["frames"] if f["count"]]
        peak = max((f["inside_mm"] for f in samples), default=0)
        print(f"{scene}  {len(samples)} of {len(case['frames'])} poses inside  {peak:.2f} mm maximum")
        failed |= bool(samples)
    if args.fail_on_overlap and failed:
        raise SystemExit(1)
