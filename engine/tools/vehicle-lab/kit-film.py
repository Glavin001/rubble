"""Cut a side-by-side MP4 from the angles collection with ffmpeg and drawtext.

    python3 -I tools/vehicle-lab/kit-film.py out/review

All views are real rendered frames. Align on the first observed contact
and repeat each 60 Hz frame three times at 30 fps for sixth-speed playback.
"""
import argparse
import json
from pathlib import Path
import runpy
import subprocess
from urllib.parse import parse_qs


SPEEDS = (50, 90, 130)
ANGLES = (("corner", "FRONT QUARTER"), ("side", "SIDE"), ("high", "OVERHEAD"))


def text(label, x, y, size, color="eaf2f3", bold=False, show=None):
    extra = "" if not show else f":enable='{show}'"
    font = "Arial Bold" if bold else "Arial"
    return (f"drawtext=font='{font}':text='{label}':fontsize={size}:"
            f"fontcolor=0x{color}:x={x}:y={y}" + extra)


def collect(folder):
    review = runpy.run_path(str(Path(__file__).with_name("kit-review.py")))
    shots, starts = {}, {}
    selected = []
    for path in folder.glob("*.trace.json"):
        shot = review["pack"](path)
        query = parse_qs(shot["query"])
        if (query["crashKind"] != ["pole"] or query.get("offset") != ["0.82"]
                or query.get("view", [""])[0] not in dict(ANGLES) or int(shot["speed"]) not in SPEEDS):
            continue
        key = query["view"][0], int(shot["speed"])
        stats = json.loads((folder / (shot["name"] + ".stats.json")).read_text())["stats"]
        contact = next((e for e in stats["events"] if e["text"].startswith("first contact at ")), None)
        if contact is None:
            raise ValueError(f"No contact in {shot['name']}")
        starts[key] = round(contact["t"] * 60) - 1
        if not 0 <= starts[key] < len(shot["frames"]):
            raise ValueError(f"Contact outside recording in {shot['name']}")
        shots[key] = shot
        selected.append(shot)
    if len({r["rigDigest"] for r in selected}) != 1 or len(review["group_views"](selected)) != 3:
        raise ValueError("Expected three matched speeds from the same export")
    missing = [(v, s) for v, _ in ANGLES for s in SPEEDS if (v, s) not in shots]
    if missing:
        raise ValueError(f"Record the angles collection first. Missing {missing}")
    for speed in SPEEDS:
        if len({starts[v, speed] for v, _ in ANGLES}) != 1:
            raise ValueError(f"First contact differs across views at {speed} km/h")
    before = min(2, min(starts.values()))
    count = before + min(len(shots[k]["frames"]) - n for k, n in starts.items())
    return shots, {k: n - before for k, n in starts.items()}, count


def captions(frames):
    changes = []
    for i, row in enumerate(frames):
        r = row["retention"]
        bolts = sum(1 for d in r["damaged"] if d["name"].startswith("fender_L_bolt")
                    and d["firstReleasedS"] is not None)
        kg = r["outsideMainKg"]
        label = {0: "No fender release", 1: "1 fender mount open"}.get(bolts, f"{bolts} fender mounts open")
        if kg:
            label += f"   /   {kg:.2f} kg off body"
        if not changes or changes[-1][1] != label:
            changes.append((i, label, kg))
    for j, (start, label, kg) in enumerate(changes):
        end = changes[j + 1][0] if j + 1 < len(changes) else len(frames)
        yield text(label, 24, 475, 24, "ffbf80" if kg else "96edda", True, f"between(n,{start},{end-1})")


def render(folder):
    shots, starts, count = collect(folder)
    cmd = ["ffmpeg", "-nostdin", "-loglevel", "error", "-y"]
    graph = []
    for i, (view, heading) in enumerate(ANGLES):
        for j, speed in enumerate(SPEEDS):
            shot, start = shots[view, speed], starts[view, speed]
            cmd.extend(["-i", folder / f'vehicle-lab-{shot["name"]}.mp4'])
            filters = [f"trim=start_frame={start}:end_frame={start+count}", "setpts=PTS-STARTPTS",
                       "scale=636:358:flags=lanczos", "pad=640:528:2:98:color=0x111a20",
                       text(f"{speed} km/h", 24, 32, 36, "eef7fb", True),
                       *captions(shot["frames"][start:start+count])]
            graph.append(f"[{i*3+j}:v]" + ",".join(filters) + f"[c{i}{j}]")
        filters = ["hstack=inputs=3", "pad=1920:676:0:82:color=0x0c1317",
                   text("RUBBLE    /    VEHICLE LAB", 26, 26, 22, "97ead8", True),
                   text("Glancing post impact    /    0.82 m offset", 580, 25, 25, "f3f7f9", True),
                   text(f"0{i+1}    /    {heading}", 1500, 26, 21, "bad0d6", True),
                   text("Generated midsize sedan     /     Chrome WebGPU     /     Aligned at first observed contact", 24, 634, 19, "afc3ca"),
                   text("1/6 SPEED", 1760, 632, 19, "96edda", True), "setsar=1", "setpts=6*PTS", "fps=30",
                   # setpts moves the last frame's start, leaving its duration at 1/60 s.
                   "tpad=stop_mode=clone:stop=3", f"trim=end_frame={3*count}"]
        graph.append("".join(f"[c{i}{j}]" for j in range(3)) + ",".join(filters) + f"[p{i}]")
    graph.append("[p0][p1][p2]concat=n=3:v=1:a=0[out]")
    cmd += ["-filter_complex", ";".join(graph), "-map", "[out]", "-an", "-c:v", "libx264",
            "-preset", "fast", "-crf", "16", "-pix_fmt", "yuv420p", "-movflags", "+faststart",
            folder / "three-speeds.mp4"]
    subprocess.run(cmd, check=True, timeout=120)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("folder", type=Path)
    render(ap.parse_args().folder)
