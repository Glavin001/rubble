"""Create a local interactive 15° comparison with NHTSA 7371. Requires FFmpeg.
Run pair_noses.py on each trace and vehicle-lab-record.mjs --offsetViews on
each revised run first. Do not publish the reference files.
"""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import runpy
import subprocess
from urllib.parse import parse_qs

CAMERAS = ("004", "009", "010")
OFFSETS = (0, 2, 3, 5, 6, 9, 11, 12)


def read(path):
    return json.loads(path.read_text())


def camera_stills(folder, target, run):
    source = folder / "views"
    manifest = read(source / "views.json")
    if (manifest["rigDigest"] != run["digest"] or set(manifest["cameras"]) != set(CAMERAS)
            or manifest["query"] != read(folder / "noses.json")["query"]
            or manifest["nodesHash"] != hashlib.sha256((folder / "offset.nodes.json").read_bytes()).hexdigest()
            or [f["sample"] for f in manifest["frames"]] != [run["close"] + dt for dt in OFFSETS]):
        raise ValueError(f"Camera recording does not match {folder}")
    for frame in manifest["frames"]:
        i = frame["sample"]
        if (abs(frame["t"] - run["rows"][i]["t"]) > 1e-7
                or len(set(frame["views"].values())) != len(CAMERAS)):
            raise ValueError(f"Stale or duplicated view at sample {i}")
        for camera in CAMERAS:
            name = f"{i}.jpg"
            image = (source / camera / name).read_bytes()
            if hashlib.sha256(image).hexdigest() != frame["views"][camera]:
                raise ValueError(f"Wrong image for camera {camera} at sample {i}")
            (target / camera).mkdir(exist_ok=True)
            (target / camera / name).write_bytes(image)
    return manifest["cameras"]


def stills(movie, frames, folder):
    folder.mkdir(exist_ok=True)
    selection = "+".join(f"eq(n\\,{n})" for n in frames)
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", str(movie), "-vf", "select=" + selection,
                    "-fps_mode", "vfr", "-q:v", "2", str(folder / "still%03d.jpg")], check=True)
    for i, frame in enumerate(frames, 1):
        (folder / f"still{i:03d}.jpg").replace(folder / f"{frame}.jpg")


def simulation(folder, target, speed):
    report, result = (read(folder / f"{file}.json") for file in ["noses", "drive"])
    query = parse_qs(report["query"])
    if (result["rigDigest"] != report["rigDigest"] or query["pairTest"] != ["offset"]
            or abs(result["cars"][0]["launch_kmh"] - speed) > .1
            or abs(result["cars"][1]["launch_kmh"]) > .1):
        raise ValueError("Expected matching offset evidence with a stationary target")
    # Movie starts at the first completed frame. Nodes include the reset state.
    trace = read(folder / "offset.trace.json")
    if trace["rigDigest"] != report["rigDigest"] or parse_qs(trace["query"]) != query:
        raise ValueError("Recording mismatch")
    rows = {}
    for frame in report["frames"]:
        i = frame["sample"]
        if not i:
            continue
        if abs(trace["frames"][i-1]["t"] - frame["t"]) > .0001 or abs(frame["t"] - i/60) > .0001:
            raise ValueError("Expected one recording per 60 Hz frame")
        rows[i] = dict(t=frame["t"], outlines=frame["outlines"],
                       hits=[[h["first"], h["second"], h["witness"]["point_m"]] for h in frame["hits"]])
    stack = read(folder / "stack.json")
    if stack["rigDigest"] != report["rigDigest"]:
        raise ValueError("Mismatched bumper tracking")
    for sample in stack["frames"]:
        if sample["frame"] in rows:
            rows[sample["frame"]]["motion"] = sample["rearward_mm"]
            rows[sample["frame"]]["own"] = [part for part, n in sample["steel_hits"].items() if n]
    close = round(60*result["first_close_s"])
    if not all(close + dt in rows for dt in OFFSETS):
        raise ValueError(f"Missing impact-aligned nose samples for {folder}")
    movie = folder / "vehicle-lab-offset.mp4"
    stills(movie, [n-1 for n in rows], target)
    shutil.copyfile(movie, target / "crash.mp4")
    checks = {}
    if (folder / "contact.json").exists():
        contact = read(folder / "contact.json")
        if contact["rigDigest"] != report["rigDigest"] or contact["query"] != report["query"]:
            raise ValueError("Different contact run")
        checks.update(work=contact["net_impulse_work_removed_j"], remaining=contact["remaining"])
    if (folder / "severity.json").exists():
        cuts = read(folder / "severity.json")
        if (cuts["rigDigest"] != report["rigDigest"] or cuts["query"] != report["query"]
                or cuts["samples"] != result["samples"]):
            raise ValueError("Different visual run")
        loose = {hit["sample"] for hit in cuts["hits"] if any(
            owner.startswith("fragment-") for owner in hit["owners"])}
        attached = {hit["sample"] for hit in cuts["hits"] if hit["owners"] == ["main", "main"]}
        checks.update(loose=len(loose), attached=len(attached), pairs=len(cuts["pairs"]))
    return dict(rows=rows, close=close, digest=report["rigDigest"], checks=checks,
                final=result["final_gap_m"], speeds=[c["pre_power_mps"] for c in result["cars"]],
                gap=result["gap_before_power_m"], powered=result["powered_pass"])


def build(old, new, fast, reference, out):
    out.mkdir(parents=True, exist_ok=True)
    data = {k: simulation(f, out/k, v) for k, f, v in
            [("old", old, 50), ("new", new, 50), ("fast", fast, 115)]}
    if data["new"]["digest"] != data["fast"]["digest"]:
        raise ValueError("Use the same export for both new recordings")
    if camera_stills(new, out/"new", data["new"]) != camera_stills(fast, out/"fast", data["fast"]):
        raise ValueError("Use the same fixed cameras for both speeds")
    # Burned-in camera time in the official 1,000 fps sequences.
    for camera in CAMERAS:
        stills(reference / f"v07371C{camera}.mp4",
               [23 + round(dt*1000/60) for dt in OFFSETS], out/camera)
    page = Path(__file__).with_suffix(".html").read_text()
    player = ""
    for key, folder in [("fast", fast), ("new", new)]:
        movie = out / key / "film.json"
        if not movie.exists():
            continue
        film = read(movie)
        if (film["rigDigest"] != data[key]["digest"] or set(film["movies"]) != set(CAMERAS)
                or film["nodesHash"] != hashlib.sha256((folder / "offset.nodes.json").read_bytes()).hexdigest()):
            raise ValueError("Mismatched motion comparison")
        for camera, record in film["movies"].items():
            if (record["hash"] != hashlib.sha256((movie.parent / f"film-{camera}.mp4").read_bytes()).hexdigest()
                    or record["source"] != hashlib.sha256((reference / f"v07371C{camera}.mp4").read_bytes()).hexdigest()):
                raise ValueError(f"Stale movie for {camera}")
        data[key]["film"] = film
        tracks = runpy.run_path(str(Path(__file__).with_name("offset_tracks.py")))
        motion = movie.parent / "motion.json"
        if motion.exists():
            marks = read(motion)
            if (marks["nodesHash"] != film["nodesHash"] or marks["zero"] != film["zero"]
                    or marks["movie"] != film["movies"]["009"]["hash"]):
                raise ValueError("Stale roof tracks")
            data[key]["motion"] = marks
            if key == "fast":
                (movie.parent / "motion-review.md").write_text(tracks["motion_review"](marks))
        for car, stem in enumerate(("striker", "hood")):
            path = folder / "film" / (stem + ".json")
            if path.exists():
                destination = movie.parent / path.name
                tracks["build"](path, film, movie.parent / "film-009.mp4",
                                115 if key == "fast" else 50, destination, car)
                data[key][stem] = read(destination)
    if ("film" in data["fast"] and "film" in data["new"]
            and data["fast"]["film"]["cameras"] != data["new"]["film"]["cameras"]):
        raise ValueError("Use identical film cameras at both speeds")
    if "film" in data["fast"]:
        player = Path(__file__).with_name("offset_player.html").read_text()
        player = player.replace("/* OVERLAY */", Path(__file__).with_name("offset_overlay.js").read_text())
    review = out / "damage" / "audit.json"
    if player and review.exists() and (review.parent / "index.html").is_file():
        audit = read(review)
        if all(audit[run]["nodesHash"] == data[key].get("film", {}).get("nodesHash")
               for run, key in (("fast","fast"),("slow","new"))):
            for run, key in (("fast","fast"),("slow","new")):
                data[key]["kickMs"] = audit[run]["kickMs"]
            player = player.replace('<!--DAMAGE-->', '<div class="pair"><span id="clockNote" class="real"></span>'
                                    '<a href="damage/">Re-timed film, fasteners &amp; aftermath →</a></div>')
    page = page.replace("<!--PLAYER-->", player)
    escape = out.parent / "escape" / "offset115" / "drive.json"
    extra = ""
    if escape.exists():
        result = read(escape)
        if result["rigDigest"] == data["fast"]["digest"] and result.get("withdrawal") == "pose":
            extra = (f'<p><a href="../escape/">Separate driver test ↗</a> · At 115 km/h the pose-aware drivers '
                     f'{"passed" if result["powered_pass"] else "failed"} the powered separation check. '
                     f'Final main-body clearance {result["final_gap_m"]:.2f} m. '
                     f'Including loose parts {result["final_all_gap_m"]:.2f} m. The films above keep the original controls.</p>')
    page = page.replace("<!--ESCAPE-->", extra)
    (out / "index.html").write_text(page.replace("__DATA__", json.dumps(data, allow_nan=False, separators=(",", ":")).replace("<", r"\u003c")))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("old", "new", "fast", "reference", "out"):
        p.add_argument(key, type=Path)
    build(**vars(p.parse_args()))
