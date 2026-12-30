"""Package the recorded pair, pileup or canopy poses and the stock weighted vehicle renderer for offline inspection."""
import argparse
import base64
import gzip
import json
import math
import struct
from pathlib import Path

HERE = Path(__file__).resolve().parent
RENDER = HERE.parents[1] / "crates/engine-webgpu"


def frames(folder, baseline, skin, *, overlay=False):
    # A different physics record must never inherit a published energy verdict.
    data = (folder / "chain.jsonl").read_bytes()
    if baseline is not None and data != baseline.read_bytes():
        raise ValueError("solver history differs from the selected baseline")
    lines = iter(data.splitlines())
    header = json.loads(next(lines))
    meta = json.loads((skin / "sedan.json").read_text())
    if header.get("design") != "kit_midsize" or meta.get("design") != header["design"]:
        raise ValueError("expected matched Vehicle Kit midsize mesh and recording")
    if any(not header.get(k) or meta.pop(k, None) != header[k] for k in ("edges", "faces")):
        raise ValueError("solver and flexbody topology differ")
    timeline = []
    retired = {}
    previous = 0.
    with (folder / "poses.bin").open("rb") as src:
        count, nodes, beams = struct.unpack("<III", src.read(12))
        if count not in (1, 2, 8) or (count == 1) != ("bayFaces" in header):
            raise ValueError("unsupported integration")
        if count == 8 and (baseline is None or baseline.samefile(folder / "chain.jsonl")):
            raise ValueError("eight-car replay needs a separate repeat recording")
        if (nodes, beams, header["hz"]) != (meta["nodeCount"], len(header["edges"]), 2000):
            raise ValueError("wrong vehicle or time base")
        for step, line in enumerate(lines):
            r = json.loads(line)
            if (step != r["step"] or len(r["cars"]) != count or not math.isfinite(r["delta"])
                    or r["work"] - previous != r["delta"]):
                raise ValueError("incomplete physics recording")
            previous = r["work"]
            timeline.append([r["delta"], r["work"], sum(c["broken"] for c in r["cars"]), r.get("new", []),
                             [c["mesh"]["broken"] for c in r["cars"]] if "mesh" in r["cars"][0] else None,
                             r.get("bay"), r.get("bracketBroken")])
            if count == 1 and "mesh" in r["cars"][0]:
                if not r.get("bay") or len(r["bracketBroken"]) != 2:
                    raise ValueError("missing canopy state")
            if "mesh" not in r["cars"][0]:
                if step % 4 == 0 or r.get("new", []) or r["delta"] > .0001:
                    raise ValueError("missing pose at an event or regular sample")
                continue
            if struct.unpack("<I", src.read(4))[0] != step:
                raise ValueError("pose time differs from audit")
            if overlay:
                retired[step] = []
            for car in r["cars"]:
                if overlay:
                    dead = car["mesh"].get("retired")
                    if (not isinstance(dead, list) or any(type(i) is not int or
                            not 0 <= i < len(header["faces"]) for i in dead) or len(dead) != len(set(dead))):
                        raise ValueError("missing or invalid retired collision faces")
                    retired[step].append(dead)
                xyz = struct.unpack(f"<{6*nodes}f", src.read(24*nodes))
                rest = struct.unpack(f"<{beams}f", src.read(4*beams))
                if not all(map(math.isfinite, xyz + rest)):
                    raise ValueError("non-finite state")
                ids = car["mesh"]["broken"]
                if (len(set(ids)) != car["broken"] or len(ids) != car["broken"]
                        or any(not 0 <= i < beams for i in ids)):
                    raise ValueError("damage flags differ from audit")
                if ids != [i for i, x in enumerate(rest) if math.copysign(1, x) < 0]:
                    raise ValueError("pose beam failures differ from audit")
                if len(car["mesh"]["xyz"]) != nodes:
                    raise ValueError("missing surface positions")
                for i, p in enumerate(car["mesh"]["xyz"]):
                    if tuple(p) != xyz[6*i:6*i+3]:
                        raise ValueError("solver node differs from its zero-offset recorded position")
        if len(timeline) != header["end"]+1 or src.read(1):
            raise ValueError("incomplete or extra poses")
    if overlay:
        mode = "Strict" if header.get("require_deformable") else "Ordinary"
        meta["overlay"] = dict(label=mode, triangles=header["faces"], dead=retired)
    meta["cars"] = count
    if count == 1:
        meta.update(bayFaces=header["bayFaces"], brackets=header["bayBeams"][-2:],
                    strength=header["strength"], speed=header["speed"])
    return meta, timeline


def pack(folder, baseline, view, skin=None, *, review=None, target=None, overlay=False):
    skin = skin or folder
    visual, timeline = frames(folder, baseline, skin, overlay=overlay)
    if review is not None:
        visual["review"] = review
    names = ("panel-detail", "fragment-skin-wgsl", "rim-tear", "fragment-skin",
             "fx-particles", "vehicle-lab-film", "crash-facility", "showcase-car-render")
    modules = [[n+".mjs", (RENDER / (n+".mjs")).read_text()] for n in names]
    page = (HERE / "flex_chain.html").read_text()
    page = page.replace("__MODULES__", json.dumps(modules).replace("</", r"<\/"))
    page = page.replace("__VISUAL__", json.dumps(visual)).replace("__TIMELINE__", json.dumps(timeline))
    page = page.replace("__VIEW__", view)
    for key, name in [("__SKIN__", "sedan.bin"), ("__POSES__", "poses.bin")]:
        base = skin if key == "__SKIN__" else folder
        blob = gzip.compress((base / name).read_bytes(), compresslevel=1, mtime=0)
        page = page.replace(key, base64.b64encode(blob).decode())
    target = target or folder / view / "index.html"
    target.parent.mkdir(exist_ok=True)
    target.write_text(page)
    print(target)


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("folder", type=Path)
    cli.add_argument("baseline", type=Path, nargs="?")
    cli.add_argument("--skin", type=Path)
    cli.add_argument("--view", choices=("impact", "line", "above"), default="impact")
    cli.add_argument("--overlay", action="store_true", help="Show active vehicle faces below the same painted pose")
    args = cli.parse_args()
    pack(args.folder, args.baseline, args.view, args.skin, overlay=args.overlay)
