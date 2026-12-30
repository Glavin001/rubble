"""Compare two matched midsize Vehicle Lab recordings on the same packed skin.

From engine/ with NumPy installed:
    python3 tools/vehicle-kit/impact/detail/prepare.py RIG ORDINARY CONTINUOUS WORK corner50 half108

Frame 0 is rest. Frame 1 is the first recorded image. "livefaces" and
"collectcc" identify ordinary and continuous contact in the viewer's JSON.
"""
import argparse
import hashlib
import json
import math
from pathlib import Path
import re
import runpy
from urllib.parse import parse_qs

import numpy as np

KIT = Path(__file__).resolve().parents[2]
view = runpy.run_path(str(KIT.parent / "vehicle-lab/kit-hood-view.py"))
skin = view["hood"]
inspect = runpy.run_path(str(KIT / "panel_crossings.py"))["inspect"]
PARTS = ("fender_l", "door_front_outer_l", "bumper_cover_front_c")
LABELS = ("livefaces", "collectcc")
FRAMES = 48
FPS = 60


def rig_digest(root, files):
    """Match vehicle-lab-record.mjs rigDigest() for the full kit_midsize export.

    The lab downloads the manifest and vehicle files except the offline crash
    description. For these ASCII paths localeCompare sorts '_' before '.'.
    """
    served = ["files.json"] + [f for f in files if not f.endswith("/crash.json")]
    hashes = []
    for name in sorted(served, key=lambda s: s.lower().replace("_", "!")):
        if not re.fullmatch(r"files\.json|kit_midsize/[A-Za-z0-9_]+\.[a-z]+", name):
            raise ValueError(f"Unexpected midsize export path {name}")
        h = hashlib.sha256()
        with (root / name).open("rb") as stream:
            for chunk in iter(lambda: stream.read(1 << 20), b""):
                h.update(chunk)
        hashes.append([name, h.hexdigest()])
    return hashlib.sha256(json.dumps(hashes, separators=(",", ":")).encode()).hexdigest()


def validate(scene, nodes, trace, run, digest, count, continuous):
    """Check that the video timeline, physics poses and solver statistics match."""
    if nodes["rigDigest"] != digest or trace["rigDigest"] != digest or trace["query"] != nodes["query"]:
        raise ValueError(f"{scene} rig or recording mismatch")
    options = parse_qs(nodes["query"], keep_blank_values=True, strict_parsing=True)
    requested = options.pop("continuous", ["0"])
    expected = ("1", "true") if continuous else ("0", "false")
    if len(requested) != 1 or requested[0] not in expected:
        raise ValueError(f"{scene} wrong continuous option")
    stats = run["stats"]
    settings = parse_qs(run["query"], keep_blank_values=True, strict_parsing=True)
    if (run["name"] != scene or not settings or any(options.get(k) != v for k, v in settings.items())
            or options.get("car") != ["kit_midsize"] or options.get("visual") != ["full"]
            or any(len(v) != 1 for v in options.values()) or stats["car"]["nodes"] != count
            or stats["car"]["nonFinite"] or not math.isclose(stats["t"], FRAMES / FPS, abs_tol=1e-6)
            or not all(stats[k] for k in ("wallContact", "edgeContact", "seriesBar", "surfaceContact"))):
        raise ValueError(f"{scene} invalid full vehicle run")
    schedule = stats["continuousSchedule"]
    steps = FRAMES * 2000 // FPS if continuous else 0
    if (schedule["vehicles"] != 1 or schedule["requested"] is not continuous
            or schedule["requestedSteps"] != steps or schedule["scheduledSteps"] != steps
            or schedule["vehicleContactActive"] is not continuous):
        raise ValueError(f"{scene} incomplete continuous schedule")
    frames, poses = trace["frames"], nodes["data"]
    if len(frames) != FRAMES or len(poses) != FRAMES + 1 or poses[0]["t"] != 0:
        raise ValueError(f"{scene} needs rest and {FRAMES} recorded poses")
    for i, (frame, pose) in enumerate(zip(frames, poses[1:])):
        if (frame["frame"] != i or not math.isclose(frame["t"], pose["t"], abs_tol=1e-6)
                or not math.isclose(pose["t"], (i+1)/FPS, abs_tol=1e-6)
                or frame.get("damage", {}).get("issues")):
            raise ValueError(f"{scene} invalid video frame or pose {i+1}")
    # Lab defaults can change without a corresponding change to the query.
    runtime = ("bitExact", "debris", "ownTravel", "pieceLabels", "scene", "targetKmh",
               "vehicleSleep", "vvBandMm", "wheelsHitBodies")
    return options, {key: stats[key] for key in runtime}


def record(root, folder, scene, digest, count, continuous):
    def read(kind):
        return json.loads((folder / f"{scene}.{kind}.json").read_text())

    nodes = read("nodes")
    options = validate(scene, nodes, read("trace"), read("stats"), digest, count, continuous)
    # Also validates slot order, rest pose and live triangle ownership.
    faces = inspect(root, nodes, None)
    if continuous and faces["samples_with_hits"]:
        raise ValueError(f"{scene} continuous capture has surviving face crossings")
    xyz = np.array([skin["positions"](row["n"], count) for row in nodes["data"]])
    return (options, nodes["data"][0], [p["t"] for p in nodes["data"]]), xyz, faces


def fit(source, target):
    """Batched least-squares rigid registration. Points are row vectors."""
    a, b = source.mean(axis=1, keepdims=True), target.mean(axis=1, keepdims=True)
    u, _, vt = np.linalg.svd((source-a).transpose(0, 2, 1) @ (target-b))
    u[:, :, -1] *= np.sign(np.linalg.det(u @ vt))[:, None]  # exclude reflections
    rotation = u @ vt
    return rotation, b - a @ rotation


def cabin(nodes, roof):
    """World camera transforms, with fit residuals because the roof can deform."""
    current = nodes[:, roof]
    initial = current[:1]
    r, t = fit(initial, current)
    error = np.sqrt(np.mean(np.linalg.norm(initial @ r + t - current, axis=-1)**2, axis=1))
    anchors = [dict(origin=o[0].tolist(), x=m[0].tolist(), y=m[1].tolist(), z=m[2].tolist(), rms_m=e)
               for m, o, e in zip(r, t, error)]
    return anchors, r, t


def unit(v):
    return v / np.maximum(1e-20, np.linalg.norm(v, axis=-1, keepdims=True))


def candidates(part, points, faces, count=120):
    """Spread marker candidates over outward-facing paint in the rest pose."""
    triangles = np.asarray(faces)
    a, b, c = points[triangles].transpose(1, 0, 2)
    normals = np.zeros_like(points)
    face_normals = unit(np.cross(b-a, c-a))
    for column in triangles.T:
        np.add.at(normals, column, face_normals)
    normals = unit(normals)
    # The left side faces +X. The front bumper wraps around both corners.
    if part == "bumper_cover_front_c":
        outward = unit((points - [0, 0, -.05]) * [1, 0, 1])
        facing = (normals * outward).sum(axis=1)
    else:
        facing = normals[:, 0]
    ids = np.flatnonzero(facing > .55)
    if not len(ids):
        raise ValueError(f"{part} has no outward paint candidates")
    p = points[ids]
    chosen = [np.argmin(np.linalg.norm(p - p.mean(axis=0), axis=1))]
    distance = np.full(len(p), np.inf)
    for _ in range(count-1):
        distance = np.minimum(distance, ((p - p[chosen[-1]])**2).sum(axis=-1))
        if distance.max() == 0:
            break
        chosen.append(distance.argmax())
    return ids[chosen]


def draw(nodes, packed):
    """Vectorized kit-hood.py vertex() for the packed position and two gradients."""
    used = sorted({i for weights, _ in packed for i, *_ in weights})
    column = {i: j for j, i in enumerate(used)}
    w = np.zeros((3, len(packed), len(used)))
    for vertex, (weights, _) in enumerate(packed):
        for node, a, u, v in weights:
            w[:, vertex, column[node]] = a, u, v
    samples = nodes[:, used].transpose(1, 0, 2).reshape(len(used), -1)
    p, u, v = (w @ samples).reshape(3, len(packed), len(nodes), 3).transpose(0, 2, 1, 3)
    normal, tangent = unit(np.cross(u, v)), unit(u)
    offset = np.array([off for _, off in packed])
    return (p + tangent * offset[:, :1] + np.cross(normal, tangent) * offset[:, 1:2]
            + normal * offset[:, 2:])


def measures(a, b):
    """Compare matched paint vertices in cabin axes, then remove the part's motion too."""
    r, t = fit(a, b)
    angle = np.degrees(np.arccos(np.clip((np.trace(r, axis1=1, axis2=2) - 1)/2, -1, 1)))
    centre = np.linalg.norm((a-b).mean(axis=1), axis=-1)
    def p95(x):
        return np.quantile(np.linalg.norm(x, axis=-1), .95, axis=1)

    raw, shape = p95(a-b), p95(a @ r + t - b)
    return [dict(frame=i, ms=round(1000*i/FPS, 1), vertices=a.shape[1],
                 centroid_mm=round(1000*centre[i], 2), angle_deg=round(angle[i], 2),
                 paint_p95_mm=round(1000*raw[i], 2), shape_p95_mm=round(1000*shape[i], 2))
            for i in range(len(a))]


def prepare(root, ordinary, continuous, work, scenes):
    files = json.loads((root / "files.json").read_text())
    digest = rig_digest(root, files)
    parts = {k: v for f in files if f.endswith(".jbeam")
             for k, v in json.loads((root / f).read_text()).items()}
    names = [n for _, part, *_ in parts["kit_midsize"]["slots"][1:] for n, *_ in parts[part]["nodes"][1:]]
    index = {n: i for i, n in enumerate(names)}
    stations = runpy.run_path(str(Path(__file__).with_name("offset_roof.py")))
    roof = [index[n] for n in stations["from_rows"](parts["kit_midsize_body"]["nodes"][1:])]
    base = root / "kit_midsize/kit_midsize"
    meshes = {}
    for part in PARTS:
        material, points, faces = view["primitives"](base.with_suffix(".glb"), part)[0]
        packed = skin["hood_skin"](base.with_suffix(".rskin"), index, part)
        if material != "paint" or len(packed) < len(points):
            raise ValueError(f"Expected {part} to start with a packed paint primitive")
        meshes[part] = packed[:len(points)], candidates(part, np.asarray(points), faces)

    output = dict(anchors={}, tracks={}, paint={})
    for scene in scenes:
        if not re.fullmatch(r"[A-Za-z0-9_-]+", scene):
            raise ValueError(f"Invalid scene name {scene}")
        a, b = [record(root, d, scene, digest, len(names), cc)
                for d, cc in [(ordinary, False), (continuous, True)]]
        if a[0] != b[0]:
            raise ValueError(f"{scene} settings, times or starting conditions differ")
        output[scene + ".all-faces"], output[scene + ".continuous"] = a[2], b[2]
        nodes = [a[1], b[1]]
        transforms = [cabin(n, roof) for n in nodes]
        output["anchors"][scene] = dict(zip(LABELS, [v[0] for v in transforms]))
        tracks, paint = [], {}
        for part, (packed, ids) in meshes.items():
            aligned = []
            markers = [dict(part=part, vertex=int(i)) for i in ids]
            for label, xyz, (_, r, t) in zip(LABELS, nodes, transforms):
                points = draw(xyz, packed)
                aligned.append((points-t) @ r.transpose(0, 2, 1))
                for marker, i in zip(markers, ids):
                    marker[label] = points[:, i].round(7).tolist()
            tracks.extend(markers)
            paint[part] = measures(*aligned)
        output["tracks"][scene], output["paint"][scene] = tracks, paint
    work.mkdir(parents=True, exist_ok=True)
    for name, data in output.items():
        (work / f"{name}.json").write_text(json.dumps(data, allow_nan=False, separators=(",", ":")))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("rig", "ordinary", "continuous", "work"):
        parser.add_argument(arg, type=Path)
    parser.add_argument("scenes", nargs="+")
    args = parser.parse_args()
    try:
        prepare(args.rig, args.ordinary, args.continuous, args.work, args.scenes)
    except (OSError, ValueError, KeyError, IndexError, TypeError, np.linalg.LinAlgError) as exc:
        parser.error(str(exc))
