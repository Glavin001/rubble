#!/usr/bin/env python3
"""A film of a recorded crash: at real speed, from before the touch to the end, then in slow motion.

  python3 tools/crash-replay/film.py REC.json OUT.mp4 [car=CAR.json] [title=...] [own=1] [jobs=3] [frames=DIR]

Four shots: the whole crash at its real speed, the crash slowed down from where it is seen best, close
up, and the bare metal coloured by how far it is bent for good. `car` dresses the cars (the `paint`
example of engine-crash-lab writes it), `own=1` in the colours of its own drawing. A recording that lasts until the wrecks lie still (`rest=1` of
the `crash` example) makes the best film; a long wait before they are pulled apart is cut. Needs ffmpeg, node and playwright (NODE_PATH=$(npm root -g)).
The pictures are kept in `frames` if it is given, and drawn anew every time.
"""
import json
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
# Where each kind of crash is seen from: yaw, pitch, how far (m) and what is in the middle, for the
# whole, for slow motion and close up. The recording is named after its crash.
SEEN = {
    "headon": ((-0.6, 0.2, 15, (0, 0.6, 0)), (-1.6, 0.12, 12.5, (0, 0.6, 0)), (-1.4, 0.32, 7, (0, 0.6, 0))),
    "half": ((-0.6, 0.2, 15, (0, 0.6, 0)), (-1.57, 1.15, 13, (0, 0.6, 0)), (-1.1, 0.4, 8, (0, 0.6, 0))),
    "wall": ((2.45, 0.2, 13, (0, 0.6, -2)), (1.57, 0.1, 9.5, (0, 0.7, -2)), (2, 0.35, 6.5, (0, 0.6, -1))),
    "offset": ((2.45, 0.25, 13, (0, 0.6, -1.5)), (1.4, 0.75, 10.5, (0, 0.6, -1.5)), (0.8, 0.35, 7, (0, 0.6, -0.8))),
    "rigid": ((2.45, 0.25, 13, (0, 0.6, -1.5)), (1.4, 0.75, 10.5, (0, 0.6, -1.5)), (1.75, 0.75, 6.5, (0, 0.6, -0.8))),
    "side": ((0.75, 0.3, 14, (0.6, 0.6, -1.2)), (0.3, 1.1, 12, (1, 0.6, -2)), (0.6, 0.45, 7.5, (0.3, 0.6, -1.8))),
    "corner": ((2.3, 0.3, 15, (0.6, 0.6, 0.3)), (1.57, 1.15, 13, (0.8, 0.6, 0.3)), (0.95, 0.4, 9, (0.3, 0.6, -0.5))),
    "pole": ((0.7, 0.3, 11, (0.2, 0.6, -1.8)), (1.57, 1.2, 10, (0, 0.6, -2.2)), (0.9, 0.35, 7, (0.6, 0.7, -1.9))),
    "broadside": ((0.7, 0.3, 11, (0.2, 0.6, 0)), (1.57, 1.2, 10, (0, 0.6, 0)), (0.9, 0.35, 7, (0.6, 0.7, 0))),
    "hammer": ((0.8, 0.22, 11, (0, 0.8, -1.3)), (1.57, 0.12, 8.5, (0, 0.9, -1.3)), (0.9, 0.4, 6, (0, 0.9, -1.3))),
}
ALIKE = {"post": "wall", "block": "offset", "square": "side", "pile4": "headon", "pile8": "headon"}
WIDE, HIGH, RATE = 1280, 720, 60


def shots(name, last, apart):
    whole, slow, near = SEEN[ALIKE.get(name, name)]
    # Which moment (s) of the crash to show when (s) in the shot; the label; pictures a second.
    before, seen = 0.9, 2.5
    real = f"0:{-before},{before + last:.3f}:end"
    if apart and apart > seen + 1:
        # Nobody has to watch wrecks lie still for long.
        again = apart - 0.3
        real = f"0:{-before},{before + seen}:{seen},{before + seen + 0.01}:{again},{before + seen + 0.01 + last - again:.3f}:end"
    return [
        ("Real speed", 60, real, whole, []),
        ("Slow motion", 30, f"0:-0.01,7.5:0.14,10.5:{min(0.44, last):.3f}", slow, []),
        ("Slow motion, close", 30, "0:0,5:0.125", near, []),
        ("The metal itself: yellow to red is bent for good", 30, "0:0,5:0.125", near, ["bare=1", "dents=1"]),
    ]


def draw(rec, folder, shot, part, parts, car):
    _, fps, beats, (yaw, pitch, far, mid), more = shot
    subprocess.run(
        ["node", HERE / "stills.mjs", rec, "-", f"film={folder}", f"part={part},{parts}", f"fps={fps}", f"beats={beats}",
         f"yaw={yaw}", f"pitch={pitch}", f"far={far}", f"mid={','.join(map(str, mid))}", f"w={WIDE}", f"h={HIGH}", *more, *car],
        check=True)


def label(weight, text, folder, y, size):
    """What ffmpeg writes at the top right. From a file, so that no letter in it means anything else."""
    at = folder.with_suffix(f".{size}.txt")
    at.write_text(text)
    font = subprocess.run(["fc-match", "-f", "%{file}", f"Inter,sans:{weight}"], check=True, capture_output=True, text=True).stdout
    return (f"drawtext=fontfile={font}:textfile={at}:expansion=none:x=w-tw-32:y={y}:fontsize={size}:"
            "fontcolor=white:box=1:boxcolor=black@0.45:boxborderw=8")


def cut(folder, shot, title):
    pictures = len(list(folder.glob("*.jpg")))
    last = max(int(f.stem) for f in folder.glob("*.jpg"))
    if pictures != last + 1:
        sys.exit(f"{folder}: {pictures} of {last + 1} pictures")
    out = folder.with_suffix(".mp4")
    look = ",".join([
        "tpad=stop_mode=clone:stop_duration=0.6", f"fps={RATE}",
        label("bold", title, folder, 24, 40), label("medium", shot[0], folder, 82, 24)])
    subprocess.run(
        ["ffmpeg", "-nostdin", "-v", "error", "-y", "-framerate", str(shot[1]), "-i", folder / "%04d.jpg", "-vf", look,
         "-c:v", "libx264", "-crf", "20", "-pix_fmt", "yuv420p", "-r", str(RATE), out], check=True)
    return out


def main():
    rec, out, *rest = sys.argv[1:]
    o = dict(a.split("=", 1) for a in rest)
    read = json.loads(Path(rec).read_text())
    car = [f"car={o['car']}"] if "car" in o else []
    car += ["own=1"] if o.get("own") == "1" else []
    with tempfile.TemporaryDirectory() as temp:
        base = Path(o.get("frames", temp)).resolve()
        base.mkdir(parents=True, exist_ok=True)
        todo = []
        every = shots(Path(rec).stem.split("-")[0], read["t"][-1], dict((n, t) for t, n in read.get("marks", [])).get("Pulled apart"))
        for k, shot in enumerate(every):
            folder = base / str(k + 1)
            folder.mkdir(exist_ok=True)
            for old in folder.glob("*.jpg"):
                old.unlink()
            # The long shots in two halves.
            parts = 2 if k < 2 else 1
            todo += [(rec, folder, shot, p, parts, car) for p in range(parts)]
        with ThreadPoolExecutor(int(o.get("jobs", 3))) as pool:
            list(pool.map(lambda t: draw(*t), todo))
        clips = [cut(base / str(k + 1), shot, o.get("title", read["title"])) for k, shot in enumerate(every)]
        names = base / "clips.txt"
        names.write_text("".join(f"file '{c}'\n" for c in clips))
        subprocess.run(["ffmpeg", "-nostdin", "-v", "error", "-y", "-f", "concat", "-safe", "0", "-i", names, "-c", "copy",
                        "-movflags", "+faststart", out], check=True)
    print(out)


if __name__ == "__main__":
    main()
