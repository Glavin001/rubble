"""Build a self-contained matched-pose review after prepare.py and capture.cjs.

From engine/ with ffmpeg on PATH:
    python3 -I tools/vehicle-kit/impact/detail/build.py RIG ORDINARY CONTINUOUS WORK corner50 half108
"""
import argparse
import base64
from itertools import combinations
import json
import math
from pathlib import Path
import runpy
import subprocess
from urllib.parse import parse_qs

HERE = Path(__file__).resolve().parent
gap = runpy.run_path(str(HERE / "gap.py"))["gap"]
panels = runpy.run_path(str(HERE.parents[1] / "panel_crossings.py"))
pack = runpy.run_path(str(HERE.parents[2] / "vehicle-lab/kit-review.py"))["pack"]
LABELS = ("livefaces", "collectcc")
FRAMES = 48
WIDTH, HEIGHT = 1440, 810
# Editorial camera choices shared with capture.cjs. All outcomes come from the traces.
KEY = dict(corner50=16, corner90=16, corner130=8, frontal56=8, half108=32)


def read(path):
    return json.loads(path.read_text())


def compact(data):
    return json.dumps(data, allow_nan=False, separators=(",", ":"))


def uri(path, mime):
    return f"data:{mime};base64," + base64.b64encode(path.read_bytes()).decode("ascii")


def encode(folder):
    movie = folder / "side.mp4"
    subprocess.run([
        "ffmpeg", "-v", "error", "-xerror", "-nostdin", "-y", "-framerate", "60", "-start_number", "1",
        "-i", str(folder / "side%02d.jpg"), "-frames:v", str(FRAMES), "-c:v", "libx264",
        "-preset", "fast", "-pix_fmt", "yuv420p", "-crf", "13", "-g", "5",
        "-movflags", "+faststart", str(movie)
    ], check=True)
    return uri(movie, "video/mp4")


def scene_nodes(rig):
    parts = {k: v for f in read(rig / "files.json") if f.endswith(".jbeam")
             for k, v in read(rig / f).items()}
    main, = (p for p in parts.values() if p.get("slotType") == "main")
    names = [n for _, part, *_ in main["slots"][1:] for n, *_ in parts[part]["nodes"][1:]]
    if not names or len(names) != len(set(names)):
        raise ValueError("Expected unique node names in the exported slot order")
    return {n: i for i, n in enumerate(names)}


def pose(points, faces, hits, frame):
    """Small, centred display copy in millimetres. Evidence uses the original metres."""
    centre = [round(1000 * sum(axis) / len(axis)) for axis in zip(*points)]

    def mm(p):
        return [round(1000 * x) - c for x, c in zip(p, centre)]

    return dict(vertices=[mm(p) for p in points], faces=faces,
                hits=[[pair, mm(hit["point_m"])] for pair, hit in hits],
                beams=frame["beams"]["broken"], kg=frame["retention"]["outsideMainKg"])


def recording(rig, folder, work, scene, count, continuous):
    trace = read(folder / f"{scene}.nodes.json")
    video = pack(folder / f"{scene}.trace.json", rig)
    suffix = "continuous" if continuous else "all-faces"
    report = read(work / f"{scene}.{suffix}.json")
    data = trace["data"]
    options = parse_qs(trace["query"], keep_blank_values=True)
    mode = options.pop("continuous", ["0"])
    expected = ("1", "true") if continuous else ("0", "false")
    if (len(mode) != 1 or mode[0] not in expected or video["nodes"] != count
            or any(video[k] != trace[k] for k in ("query", "rigDigest"))
            or len(data) != FRAMES + 1 or len(video["frames"]) != FRAMES
            or report != json.loads(compact(panels["inspect"](rig, trace, None)))
            or (continuous and report["samples_with_hits"])):
        raise ValueError(f"{folder}/{scene} inconsistent run, face report or contact mode")

    hits = [[] for _ in data]
    for comparison in report["comparisons"]:
        for event in comparison["events"]:
            hits[event["sample"]].extend((comparison["pair"], h) for h in event["hits"])
    xyz = [panels["reader"]["positions"](row["n"], count) for row in data]
    frames, previous = [], None
    for i, frame in enumerate(video["frames"], 1):
        if not math.isclose(frame["t"], data[i]["t"], abs_tol=1e-6):
            raise ValueError(f"{folder}/{scene} stale node sample {i}")
        faces = data[i]["collisionFaces"]
        frames.append(pose(xyz[i], None if previous == faces else faces, hits[i], frame))
        previous = faces
    run = dict(rig=video["rigDigest"], video="data:video/mp4;base64," + video["movie"],
               count=report["samples_with_hits"], frames=frames)
    return dict(run=run, xyz=xyz, hits=hits, rows=data, options=options)


def project(vp, point):
    x, y, z = point
    u, v, _, w = [vp[k]*x + vp[k+4]*y + vp[k+8]*z + vp[k+12] for k in range(4)]
    return WIDTH * .5 * (1 + u/w), HEIGHT * .5 * (1 - v/w), w


def projection(folder, angle, i, arm, tracks, label):
    """Validate capture.cjs ordering of nodes, paint markers, then piercing points."""
    stem = folder / f"{angle}{i:02d}"
    view = read(stem.with_suffix(".json"))
    points = arm["xyz"][i] + [t[label][i] for t in tracks]
    points.extend(hit["point_m"] for _, hit in arm["hits"][i])
    vp, pixels = view["vp"], view["proj"]
    if (view["size"] != [WIDTH, HEIGHT] or len(vp) != 16 or len(pixels) != len(points)
            or not stem.with_suffix(".jpg").stat().st_size):
        raise ValueError(f"{stem} incomplete view")
    for k, (point, pixel) in enumerate(zip(points, pixels)):
        if (len(pixel) != 5 or not all(map(math.isfinite, pixel))
                or not math.dist(project(vp, point), pixel[:3]) < .02):
            raise ValueError(f"{stem} stale projection for point {k}")
    return pixels


def xy(pixel):
    return [round(v, 1) for v in pixel[:2]]


def onscreen(pixel):
    x, y, z = pixel[:3]
    return 0 <= x < WIDTH and 0 <= y < HEIGHT and z > 0


def visible(pixels, indices):
    # Within 3 mm of the nearest MSAA depth. This is a surface visibility hint.
    return [[j, *xy(pixels[k])] for j, k in enumerate(indices)
            if onscreen(pixels[k]) and abs(pixels[k][2] - pixels[k][3]) < .003]


def geometry(row):
    ids = row["collisionFaces"]
    faces = {tuple(sorted(ids[i:i+3])) for i in range(0, len(ids), 3)}
    return {e for f in faces for e in combinations(f, 2)}, faces


def witness(i, candidates, arms, index, pixels, start):
    """Track an actual edge and face only while both survive in both runs."""
    live = [geometry(arm["rows"][i]) for arm in arms]
    times = [i] if candidates[i] else sorted((k for k in candidates if candidates[k]), key=lambda k: abs(k-i))
    for source in times:
        for k, hit in candidates[source]:
            names = hit["edge"] + hit["face"]
            nodes = [index[n] for n in names]
            edge, face = tuple(sorted(nodes[:2])), tuple(sorted(nodes[2:]))
            if not all(edge in edges and face in faces for edges, faces in live):
                continue
            pick = dict(source=source, nodes=names,
                        xy=[[xy(p[j]) for j in nodes] for p in pixels],
                        gaps=[1000 * gap(*(arm["xyz"][i][j] for j in nodes)) for arm in arms])
            if source == i:
                p = pixels[0][start+k]
                pick.update(dot=xy(p), behind=round((p[2]-p[4])*1000, 1) if onscreen(p) else None)
            return pick
    return None


def detail(scene, folders, arms, index, anchors, paint, tracks):
    key = KEY[scene]
    if scene == "half108":
        pair, part, angle = ["bumper_F", "fender_L"], "bumper_cover_front_c", "cover"
    else:
        pair = ["fender_L", "headlamp_l"] if scene == "frontal56" else ["door_FL", "fender_L"]
        part, angle = "fender_l", "high"
    subset = [j for j, t in enumerate(tracks) if t["part"] == part]
    if not subset or len(paint[part]) != FRAMES + 1:
        raise ValueError(f"{scene} missing {part} measurements")
    indices = [len(index) + j for j in subset]
    candidates = {i: [(k, hit) for k, (pair_name, hit) in enumerate(arms[0]["hits"][i]) if pair_name == pair]
                  for i in range(1, FRAMES+1)}
    times = [i for i in candidates if candidates[i]]

    def sample(i, view):
        pixels = [projection(d, view, i, arm, tracks, label)
                  for d, arm, label in zip(folders, arms, LABELS)]
        return dict(pick=witness(i, candidates, arms, index, pixels, len(index) + len(tracks)),
                    count=len(candidates[i]), visible=[visible(p, indices) for p in pixels],
                    roof=[round(1000 * anchors[d][i]["rms_m"], 1) for d in LABELS])

    return dict(key=key, pair=pair, first=min(times, default=0), last=max(times, default=0),
                part=part, series=[sample(i, "side") for i in candidates],
                alt=None if scene == "frontal56" else sample(key, angle), angle=angle,
                metrics=paint[part][1:], ids=[tracks[j]["vertex"] for j in subset])


def build(rig, ordinary, continuous, work, scenes):
    if len(set(scenes)) != len(scenes):
        raise ValueError("Specify each scene only once")
    index = scene_nodes(rig)
    anchors, paint, tracks = [read(work / f"{name}.json") for name in ("anchors", "paint", "tracks")]
    rows, details, digests = [], {}, set()
    for scene in scenes:
        arms = [recording(rig, d, work, scene, len(index), cc)
                for d, cc in [(ordinary, False), (continuous, True)]]
        a, b = arms
        runs = [arm["run"] for arm in arms]
        digests.update(run["rig"] for run in runs)
        if len(digests) != 1 or a["options"] != b["options"] or a["rows"][0] != b["rows"][0]:
            raise ValueError(f"{scene} mismatched rigs, settings or initial poses")
        query = a["options"]
        kind = dict(pole="Post", wall="Full wall", offset="Half wall")[query["crashKind"][0]]
        title = f'{float(query["kmh"][0]):g} · {kind}'
        rows.append(dict(name=scene, title=title, runs=runs))
        folders = [work / scene / label for label in LABELS]
        details[scene] = detail(scene, folders, arms, index, anchors[scene], paint[scene], tracks[scene])

    (work / "data.json").write_text(compact(details))
    template = (HERE / "template.html").read_text()
    for scene, data in details.items():
        folders = [work / scene / label for label in LABELS]
        data["movies"] = [encode(d) for d in folders]
        if data["alt"]:
            data["photos"] = [uri(d / f'{data["angle"]}{data["key"]:02d}.jpg', "image/jpeg") for d in folders]
    values = dict(TOTAL_COUNT=(FRAMES + 1) * len(rows),
                  HIT_COUNT=sum(row["runs"][0]["count"] for row in rows),
                  RUN_DATA=rows, LOUPE_DATA=details)
    for name, data in values.items():
        if name not in template:
            raise ValueError(f"Missing {name} in the template")
        template = template.replace(name, compact(data).replace("<", "\\u003c"))
    mirror = runpy.run_path(str(HERE / "include.py"))["mirror_section"](work, scenes, continuous)
    if mirror and "<!--MIRROR-->" not in template:
        raise ValueError("Template lacks a location for the mirror study")
    (work / "index.html").write_text(template.replace("<!--MIRROR-->", mirror))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("rig", "ordinary", "continuous", "work"):
        parser.add_argument(arg, type=Path)
    parser.add_argument("scenes", nargs="+", choices=KEY)
    args = parser.parse_args()
    try:
        build(args.rig, args.ordinary, args.continuous, args.work, args.scenes)
    except (OSError, ValueError, TypeError, KeyError, IndexError, ZeroDivisionError, subprocess.CalledProcessError) as exc:
        parser.error(str(exc))
