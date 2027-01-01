#!/usr/bin/env python3
"""The Crash tests page: every crash of crates/engine-webgpu/crash-tests.json, to turn round and slow down.

  python3 tools/crash-replay/tests.py run OUT [TEST ...]    # from engine/: crash what OUT lacks
  python3 tools/crash-replay/tests.py page OUT FOLDER       # the page with those recordings

`run` needs the release examples of engine-crash-lab and `vehicle_gen_rig` of engine-softbody-lab. It builds and
paints each car once (some minutes) and crashes on one core a test, four at a time. OUT has a folder a
car; remove a recording to have it made again. `page` needs node and playwright for the pictures
(NODE_PATH=$(npm root -g)). A new test is a new entry in the list: `crash`, `kmh` and `ms` are what the `crash`
example takes, `at` the moment of its picture (a share of the recording), `view` where it is seen from, `crew` false
leaves the drawn people out, `live` is how the Vehicle Lab stages it. `page` also counts stretched metal (stretched.py).
"""
import base64
import json
import shutil
import subprocess
import sys
import zlib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from stretched import told

ENGINE = Path(__file__).resolve().parents[2]
LIST = ENGINE / "crates/engine-webgpu/crash-tests.json"
BIN = ENGINE / "target/release/examples"
PAGE = ("index.html", "scene.js", "folds.js", "glass.js", "torn.js", "debris.js", "litter.js")


def recording(out, t):
    return out / t["car"] / f"{t['crash']}-{t['kmh']}.json"


def paint(out, t):
    return out / t["car"] / ("whole.json" if t.get("crew", True) else "empty.json")


def call(*args):
    subprocess.run([str(a) for a in args], check=True, cwd=ENGINE)


def car(out, kit, tests):
    at = out / kit
    at.mkdir(parents=True, exist_ok=True)
    model, glb = at / "kit.model.json", at / "visual" / f"{kit}.glb"
    if not model.exists():
        call(BIN / "car", 0.25, at, f"kit={kit}")
    for t in tests:
        if not paint(out, t).exists():
            if not glb.exists():
                call(BIN / "vehicle_gen_rig", kit, "--drawing", "--out", at)
            call(BIN / "paint", model, glb, paint(out, t), "whole=1", *([] if t.get("crew", True) else ["less=_crew"]))


def run(out, only):
    tests = [t for t in json.loads(LIST.read_text())["tests"] if not only or t["id"] in only]
    kits = {t["car"]: [o for o in tests if o["car"] == t["car"]] for t in tests}

    def crash(t):
        if not recording(out, t).exists():
            call(BIN / "crash", out / t["car"] / "kit.model.json", t["crash"], f"speed={t['kmh']}", f"ms={t['ms']}",
                 "rest=1", "empty=1", "check=320", "cores=1", f"out={out / t['car']}")

    with ThreadPoolExecutor(4) as pool:
        list(pool.map(lambda k: car(out, k, kits[k]), kits))
        list(pool.map(crash, tests))


def page(out, to):
    to.mkdir(parents=True, exist_ok=True)
    spec = json.loads(LIST.read_text())
    for f in PAGE:
        shutil.copy(ENGINE / "tools/crash-replay" / f, to / f)
    index = to / "index.html"
    index.write_text(index.read_text().replace("<title>Crash replays", "<title>Crash tests"))

    def dressed(t):
        name = f"car-{t['car']}{'' if t.get('crew', True) else '-empty'}.json"
        return name, paint(out, t)

    def pack(named):
        name, source = named
        # The paint as it is, squeezed: a third of the size.
        raw = base64.b64decode(json.loads(source.read_text())["paint"])
        (to / name).write_text(json.dumps({"packed": base64.b64encode(zlib.compress(raw, 9)).decode()}))

    def entry(t):
        rec, shown = json.loads(recording(out, t).read_text()), to / f"{t['id']}.json"
        print(f"{t['id']}: {told(rec)}")
        rec["view"] |= t.get("view", {})
        shown.write_text(json.dumps(rec, separators=(",", ":")))
        call("node", ENGINE / "tools/crash-replay/stills.mjs", shown, to / f"{t['id']}.png",
             f"car={paint(out, t)}", "own=1", f"at={t['at']}", "w=640", "h=360", "scale=2", "clean=1")
        call("ffmpeg", "-nostdin", "-v", "error", "-y", "-i", to / f"{t['id']}.png", "-q:v", "3", to / f"{t['id']}.jpg")
        (to / f"{t['id']}.png").unlink()
        more = {k: t[k] for k in ("id", "about", "fault", "kmh", "each") if k in t}
        more |= {"car": dressed(t)[0], "name": spec["cars"][t["car"]], "picture": f"{t['id']}.jpg"}
        return [f"{t['id']}.json", t["title"], "", more]

    with ThreadPoolExecutor(3) as pool:
        list(pool.map(pack, sorted({dressed(t) for t in spec["tests"]})))
        listed = list(pool.map(entry, spec["tests"]))
    (to / "list.json").write_text("[\n" + ",\n".join(json.dumps(e) for e in listed) + "\n]\n")


if __name__ == "__main__":
    what, out, *rest = sys.argv[1:]
    if what == "run":
        run(Path(out).resolve(), rest)
    else:
        page(Path(out).resolve(), Path(rest[0]).resolve())
