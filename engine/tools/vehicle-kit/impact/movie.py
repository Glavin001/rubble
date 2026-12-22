#!/usr/bin/env python3
"""Render an exported crash recording on the CPU with no simulation reruns.

    python3 tools/vehicle-kit/impact/movie.py out/cine/pole --shot track

The input directory holds film/ and report.json. Every rendered source frame
is a sample in the recording. At 25 fps each 4 ms sample lasts 40 ms on screen.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

HERE = Path(__file__).resolve().parent
BLENDER = "/Applications/Blender.app/Contents/MacOS/Blender" if sys.platform == "darwin" else "blender"


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("run", type=Path)
    p.add_argument("--shot", choices=["track","high","detail","portrait","inside"], default="track")
    p.add_argument("--width", type=int, default=1600)
    p.add_argument("--samples", type=int, default=10)
    p.add_argument("--threads", type=int, default=10)
    p.add_argument("--chunk", type=int, default=16)
    p.add_argument("--blender", default=os.environ.get("BLENDER", BLENDER))
    p.add_argument("--encode-only", action="store_true")
    args = p.parse_args()
    if args.width % 32 or min(args.chunk, args.threads, args.width, args.samples) < 1:
        p.error("positive arguments required, width must be divisible by 32")
    root = args.run.resolve()
    film = root / "film"
    out = root / args.shot
    scene = json.loads((film / "scene.json").read_text())
    total = scene["frames"]
    if total != len(scene["times_ms"]) or total < 2:
        p.error("a dense recording is required")
    dts = [round(b-a,2) for a,b in zip(scene["times_ms"], scene["times_ms"][1:])]
    if min(dts) <= 0 or max(dts) != min(dts):
        p.error("only uniformly spaced recordings may be encoded as constant frame rate")
    out.mkdir(exist_ok=True)
    # Refuse to silently reuse stale frames, including geometry-only modifications.
    h = hashlib.sha256()
    inside = args.shot=="inside"
    sources = [HERE/"section.py"] if inside else [HERE/"render.py", HERE/"coatings.py"]
    if inside:
        sources.append(film/"nodes.bin")
    for path in [*sources,film/"scene.json",film/"mesh.bin"]:
        h.update(path.read_bytes())
    for i in range(total):
        h.update((film/f"frame_{i:04d}.bin").read_bytes())
    h.update(f"{args.width} {args.samples} {args.shot}".encode())
    cache = out/"source.sha256"
    if cache.exists() and cache.read_text() != h.hexdigest():
        p.error(f"{out} was rendered with other inputs or settings. Use a fresh directory.")
    if not cache.exists() and any(out.glob('f*.png')):
        p.error(f"unidentified PNGs in {out}. Use a fresh directory.")
    cache.write_text(h.hexdigest())
    with (out/"render.log").open("a") as log:
        for start in range(0,total,args.chunk):
            end = min(start+args.chunk, total)
            if all((out/f"f{i:04d}.png").is_file() for i in range(start,end)):
                continue
            if args.encode_only:
                p.error(f"missing frames in {out}")
            print(f"{args.shot}   {start+1}–{end} / {total}", flush=True)
            command = [args.blender, "-b", "-t", str(args.threads), "--factory-startup",
                       "--python-exit-code", "1", "-P", str(sources[0]), "--"]
            if inside:
                command.extend([str(root), *map(str, range(start,end)), "--sequence"])
            else:
                command.extend([str(film), str(out), "--shot", args.shot, "--resume",
                                "--start", str(start), "--stop", str(end)])
            command.extend(["--width", str(args.width), "--samples", str(args.samples)])
            subprocess.run(command, check=True, stdout=log, stderr=subprocess.STDOUT, timeout=295)
    target = root/f"{args.shot}.mp4"
    subprocess.run(["ffmpeg","-v","error","-y","-framerate","25","-i",str(out/"f%04d.png"),
                    "-frames:v",str(total),"-c:v","libx264","-crf","14","-preset","fast",
                    "-pix_fmt","yuv420p","-g","12","-movflags","+faststart",str(target)],
                   check=True, timeout=180)
    print(target)


if __name__ == "__main__":
    main()
