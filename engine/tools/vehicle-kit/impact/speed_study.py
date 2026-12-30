"""Synchronized speed comparison from six existing Rubble recordings and track renders.

Run from engine/ with --wall RUN1 RUN2 RUN3 --post RUN4 RUN5 RUN6 --out DIR.
Use render.py --align-to BASE/film for faster shots at the same obstacle.
"""
import argparse
import base64
import csv
import io
import json
from pathlib import Path
import subprocess

from PIL import Image, ImageDraw
from study import label, LIGHT, MUTED, MINT, GOLD

# Each selected frame is a real 4 ms sample. Show every second sample at 12.5 fps.
SAMPLES = range(15, 100, 2)
TIMES = [4 * i - 100 for i in SAMPLES]
INK = "#0c141e"
COLORS = [MINT, "#80bbff", GOLD]


def read(path):
    return json.loads(path.read_text())


def inspect(paths, scenario):
    rows = []
    for run in paths:
        scene = read(run/"film/scene.json")
        camera = read(run/"sequence/camera.json")
        offset = camera.pop("studio_offset", [0, 0, 0])
        camera["location"] = [x+y for x,y in zip(camera["location"], offset)]
        x, y, z = scene["obstacles"][0]["box"]["centre"]
        barrier = [round(v+d, 5) for v,d in zip((x,-z,y), offset)]
        state = scene["provenance"]
        sig = (state, camera, barrier, scene["beams"], scene["skin"])
        if rows and first != sig:
            raise ValueError(f"Mismatched camera, barrier, topology or physics settings in {run}")
        first = sig
        audit = read(run/"audit.json")
        checks = read(run/"checks.json")
        if scene["scenario"] != scenario or state["run"] != 0 or checks["scenario"] != scenario:
            raise ValueError(f"Unexpected scenario or run in {run}")
        if any(abs(scene["times_ms"][k]-ms) > .01 or audit["frames"][k]["ms"] != ms
               for k, ms in zip(SAMPLES, TIMES)):
            raise ValueError(f"Unsynchronized recording in {run}")
        m = read(run/"report.json")[scenario.lower()]["metrics"]
        key = "car.crush_" if scenario == "S11" else "car.side_crush_left_"
        speed = scene["speed_kmh"]
        if rows and speed <= rows[-1]["speed_kmh"]:
            raise ValueError("Supply runs in ascending speed order")
        issues = list(checks["issues"])
        if audit["max_node_mm"] > 0:
            issues.append("sampled physical node inside barrier")
        rows.append(dict(scenario=scenario, speed_kmh=speed,
                         initial_kj=round(m["all.ke_start_j"]/1000, 2),
                         peak_mm=round(1000*m[key+"peak"]), residual_mm=round(1000*m[key+"residual"]),
                         broken=sum(g["broken"] for g in checks["beams"].values()),
                         contact_removed_j=round(checks["energy"]["contact_j"], 6),
                         energy_rise_j=round(checks["energy"]["gain_j"], 5),
                         rise_percent=round(100*checks["energy"]["fraction"], 6),
                         visual_mm=audit["peak_visual"]["visual_mm"], node_mm=audit["max_node_mm"],
                         issues=" / ".join(issues), samples=[audit["frames"][k] for k in SAMPLES]))
    return rows


def image_at(run, i):
    with Image.open(run/"sequence"/f"f{SAMPLES[i]:04d}.png") as im:
        if im.size != (1024,576):
            raise ValueError("Expected 1024 × 576 track frames")
        return im.convert('RGB')


def poster(paths, rows, i):
    board = Image.new('RGB', (1920,1080), INK)
    d = ImageDraw.Draw(board)
    label(d, 26, 42, "RUBBLE", 28, MINT, "bold")
    label(d, 182, 42, "Mid-size sedan    /    Impact speed comparison", 28, LIGHT, "bold")
    label(d, 1894, 42, f"{TIMES[i]:+d} ms", 30, LIGHT, "mono", "rm")
    d.line((26,81,1894,81), fill="#354551", width=2)
    for j,(run,row) in enumerate(zip(paths,rows)):
        col = j%3
        x, y = 26 + col*626, 117 + j//3*462
        if col == 0:
            name = "FRONTAL   /   FULL-WIDTH WALL" if not j else "SIDE   /   75° POST"
            label(d, x, y, name, 21, MUTED, "bold")
        board.paste(image_at(run,i).resize((616,346), Image.Resampling.LANCZOS), (x,y+24))
        color = COLORS[col]
        d.rectangle((x, y+24, x+615, y+27),fill=color)
        label(d, x, y+401, f'{row["speed_kmh"]:g} km/h', 28, color, "bold")
        count = row["samples"][i]["broken"]
        label(d, x+616, y+401, f'{row["peak_mm"]:,} mm peak crush    /    {count} broken', 21, LIGHT, "regular", "rm")
    d.rectangle((26,1023,1894,1026), fill="#354551")
    d.rectangle((26,1023,26+round(1868*i/(len(TIMES)-1)),1026),fill=MINT)
    label(d,26,1054,"CPU reference     /     Continuous contact     /     Broken counts refer to beams",19,MUTED)
    label(d,1894,1054,"0.10×     /     8 ms per sample",19,LIGHT,"mono","rm")
    return board


def encode(out, paths, rows):
    cmd = ["ffmpeg","-v","error","-nostdin","-y","-f","rawvideo","-pix_fmt","rgb24",
           "-s","1920x1080","-r","25/2","-i","pipe:0","-vf",
           "tpad=start_mode=clone:start=5:stop_mode=clone:stop=14,fps=25,format=yuv420p",
           "-c:v","libx264","-crf","14","-movflags","+faststart","-threads","4",str(out/"Speeds.mp4")]
    with subprocess.Popen(cmd, stdin=subprocess.PIPE) as ff:
        for i,ms in enumerate(TIMES):
            board = poster(paths,rows,i)
            if ms in (96, 160, 296):
                board.save(out/f"Impact-{ms}ms.jpg",quality=96,subsampling=0)
            ff.stdin.write(board.tobytes())
        ff.stdin.close()
        if ff.wait(timeout=90):
            raise RuntimeError("Video encoding failed")


def jpeg(path):
    with Image.open(path) as image:
        buf = io.BytesIO()
        image.convert("RGB").save(buf,"JPEG",quality=94,subsampling=0)
        return "data:image/jpeg;base64,"+base64.b64encode(buf.getvalue()).decode()


def gallery(out, paths, rows, plan):
    for path, row in zip(paths, rows):
        row["images"] = [jpeg(path/"sequence"/f"f{k:04d}.png") for k in SAMPLES]
        if plan:
            row["plan"] = {TIMES[i]:jpeg(plan/path.name/f"f{SAMPLES[i]:04d}.png") for i in (17,42)}
    template = Path(__file__).with_name("speed_study.html").read_text()
    (out/"Speeds.html").write_text(template.replace("__RECORDS__",json.dumps(rows,allow_nan=False))
                                 .replace("__TIMES__",json.dumps(TIMES)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--wall", nargs=3, type=Path, required=True)
    parser.add_argument("--post", nargs=3, type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--plan", type=Path, help="Directory with overhead stills by run name")
    parser.add_argument("--data-only", action="store_true")
    args = parser.parse_args()
    rows = inspect(args.wall, "S11") + inspect(args.post, "S13")
    args.out.mkdir(exist_ok=True, parents=True)
    with (args.out/"Speeds.csv").open("w",newline="") as f:
        table = csv.DictWriter(f,[k for k in rows[0] if k != "samples"],extrasaction="ignore")
        table.writeheader()
        table.writerows(rows)
    if not args.data_only:
        encode(args.out, args.wall+args.post, rows)
        gallery(args.out, args.wall+args.post, rows, args.plan)
