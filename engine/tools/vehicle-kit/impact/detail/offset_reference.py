"""Create a local interactive 15° comparison with NHTSA 7371. Requires FFmpeg.
Run pair_noses.py on each offset trace first. Do not publish the reference files.
"""
import argparse
import json
from pathlib import Path
import shutil
import subprocess
from urllib.parse import parse_qs


def read(path):
    return json.loads(path.read_text())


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
        rows[i] = dict(outlines=frame["outlines"],
                       hits=[[h["first"], h["second"], h["witness"]["point_m"]] for h in frame["hits"]])
    stack = read(folder / "stack.json")
    if stack["rigDigest"] != report["rigDigest"]:
        raise ValueError("Mismatched bumper tracking")
    for sample in stack["frames"]:
        if sample["frame"] in rows:
            rows[sample["frame"]]["motion"] = sample["rearward_mm"]
            rows[sample["frame"]]["own"] = [part for part, n in sample["steel_hits"].items() if n]
    close = round(60*result["first_close_s"])
    if not all(close + dt in rows for dt in (0, 2, 3, 5, 6, 9, 11, 12)):
        raise ValueError(f"Missing impact-aligned nose samples for {folder}")
    movie = folder / "vehicle-lab-offset.mp4"
    stills(movie, [n-1 for n in rows], target)
    shutil.copyfile(movie, target / "crash.mp4")
    return dict(rows=rows, close=close, digest=report["rigDigest"],
                gap=result["gap_before_power_m"], powered=result["powered_pass"])


def build(old, new, fast, reference, out):
    out.mkdir(parents=True, exist_ok=True)
    data = {k: simulation(f, out/k, v) for k, f, v in
            [("old", old, 50), ("new", new, 50), ("fast", fast, 115)]}
    if data["new"]["digest"] != data["fast"]["digest"]:
        raise ValueError("Use the same export for both new recordings")
    # Burned-in camera time in the official 1,000 fps sequences.
    for camera in ("004", "009", "010"):
        stills(reference / f"v07371C{camera}.mp4",
               [23+ms for ms in (0, 33, 50, 83, 100, 150, 183, 200)], out/camera)
    page = Path(__file__).with_suffix(".html").read_text()
    (out / "index.html").write_text(page.replace("__DATA__", json.dumps(data, allow_nan=False).replace("<", r"\u003c")))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("old", "new", "fast", "reference", "out"):
        p.add_argument(key, type=Path)
    build(**vars(p.parse_args()))
