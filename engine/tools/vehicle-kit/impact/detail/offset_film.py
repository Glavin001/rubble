"""Local-only NHTSA 7371 comparison. One video track locks the two halves.
Run after --offsetFilm. Retain only scripts in git, never the reference media.
"""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import subprocess

# Nearest burned-in zero, by decoded frame index. C010 has a different
# container fps. Every camera actually captures one picture per millisecond.
ZERO = {"009": 22, "004": 22, "010": 23}


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def check_frames(film, folder):
    frames = film["frames"]
    if len(frames) < 21 or set(film["cameras"]) != set(ZERO):
        raise ValueError("Expected all three cameras and impact")
    previous = {}
    for i, frame in enumerate(frames):
        ms = i - 20
        step = film["zero"] + 2 * ms
        if (frame["ms"] != ms or frame["step"] != step or frame["sample"] != (3 * step + 99) // 100
                or frame["sample"] > len(film["poses"]) or len(set(frame["views"].values())) != 3):
            raise ValueError(f"Missing or misaligned frame at {ms} ms")
        for view in ZERO:
            h = digest(folder / view / f"{i}.jpg")
            if h != frame["views"][view] or h == previous.get(view):
                raise ValueError(f"Stale {view} at {ms} ms")
            previous[view] = h


def encode(camera, source, folder, target, count):
    trim = ZERO[camera] - 20
    # Index, not decoder time, determines the match. No resampling, optical
    # flow, nonuniform scale or alignment after the first contact.
    size = "960:960" if camera == "010" else "1152:768"
    crop = "crop=ih:ih," if camera == "010" else ""
    vf = (f"[0:v]trim=start_frame={trim}:end_frame={trim+count},settb=1/30,setpts=N,scale={size},setsar=1,format=yuv420p[r];"
          f"[1:v]{crop}settb=1/30,setpts=N,scale={size},setsar=1,format=yuv420p[s];"
          "[r][s]hstack=inputs=2:shortest=1[out]")
    temp = target.with_suffix(".tmp.mp4")
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", str(source), "-framerate", "30",
                    "-i", str(folder / camera / "%d.jpg"), "-filter_complex", vf, "-map", "[out]",
                    "-an", "-c:v", "libx264", "-threads", "4", "-preset", "veryfast", "-crf", "16",
                    "-g", "12", "-bf", "0", "-r", "30", "-fps_mode", "cfr",
                    "-movflags", "+faststart", str(temp)], check=True)
    info = json.loads(subprocess.check_output(["ffprobe", "-v", "error", "-show_entries",
                      "stream=nb_frames,r_frame_rate,duration", "-of", "json", str(temp)]))["streams"][0]
    if (int(info["nb_frames"]) != count or info["r_frame_rate"] != "30/1"
            or abs(float(info["duration"]) - count/30) > .001):
        raise ValueError(f"Lost frame on {camera}: {info}")
    temp.replace(target)


def build(run, reference, out):
    folder = run / "film"
    film = json.loads((folder / "film.json").read_text())
    contact = json.loads((run / "contact.json").read_text())
    if (film["nodesHash"] != digest(run / "offset.nodes.json") or film["rigDigest"] != contact["rigDigest"]
            or film["query"] != contact["query"] + "&record=1&clean=1&survey=1"):
        raise ValueError("Wrong paired recording")
    check_frames(film, folder)
    out.mkdir(exist_ok=True, parents=True)
    movies = {}
    for camera in ZERO:
        src = reference / f"v07371C{camera}.mp4"
        path = out / f"film-{camera}.mp4"
        print(path, flush=True)
        encode(camera, src, folder, path, len(film["frames"]))
        movies[camera] = dict(hash=digest(path), source=digest(src), zero=ZERO[camera])
    manifest = dict(rigDigest=film["rigDigest"], nodesHash=film["nodesHash"], zero=film["zero"],
                    count=len(film["frames"]), movies=movies, cameras=film["cameras"])
    (out / "film.json").write_text(json.dumps(manifest))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("run", "reference", "out"):
        p.add_argument(key, type=Path)
    build(**vars(p.parse_args()))
