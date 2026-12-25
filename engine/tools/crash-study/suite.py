#!/usr/bin/env python3
"""The crash-test suite: every standard crash on the Kit's car, beside the real tests of it.

  python3 tools/crash-study/suite.py run  OUT [cell=0.25] [rate=16000] [jobs=4] [TEST ...]
  python3 tools/crash-study/suite.py show OUT [fine=OUT2]
  python3 tools/crash-study/suite.py page OUT FOLDER [paint=CAR.json] [more=RECORDINGS]

`run` builds what is missing (from `engine/`, with cargo), then crashes and films. `show` prints a
table: our answer, the same car solved finer if there is one, the real cars, and how much ours is of
theirs. `page` puts the recordings into the folder that the replay page is served from.
"""
import json
import re
import shutil
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
LAB = ["cargo", "build", "--release", "--locked", "-p", "engine-crash-lab", "--example"]
CRUSH = r"^  crush \(m\): ([\d.]+)"
STOP = r"stops at \(ms\): ([\d.]+)"
BACK = r"comes back at \(share\): ([\d.]+)"
PEAK = r"^  slowed most \(g\): ([\d.]+)"
FORCE = r"pushes the barrier with \(kN\): ([\d.]+)"
FACE = r"face is pressed in \(m\): ([\d.]+)"


def gains(ms, who):
    pair = r"([\d.]+), -?[\d.]+" if who == "car" else r"-?[\d.]+, ([\d.]+)"
    return rf"^  {ms} ms on the car gains, the cart loses \(m/s\): {pair}"


def dent(high):
    return rf"dented {high} mm up \(m\): ([\d.]+)"


FRONT = [("Crush (m)", CRUSH), ("Stops after (ms)", STOP), ("Comes back at (share)", BACK), ("Hardest slowing (g)", PEAK)]


def front(*real):
    """What is read of a car that hits something standing, with what the real cars did."""
    return [(name, look, r) for (name, look), r in zip(FRONT, [*real, *[()] * 4])]


# Name, speed (km/h), how long (ms), label, and what is read: its name, where it stands in the
# runner's report, and the real tests' numbers (docs/crash-reference/nhtsa).
TESTS = [
    ("wall", 40, 200, "Wall, 40 km/h", front((0.489, 0.475), (74.7, 69.3), (0.107, 0.149), (31.5, 34.1))),
    # Nine midsize sedans: their mean less and plus their scatter.
    ("wall", 56, 200, "Wall, 56 km/h",
     front((0.625, 0.715), (65.6, 74.6), (0.099, 0.185), (39.9, 47.3)) + [("Hardest push (kN)", FORCE, (921, 829))]),
    ("wall", 190, 120, "Wall, 190 km/h", front()),
    ("offset", 64, 200, "Crushable block, 40 % overlap, 64 km/h", front()),
    ("rigid", 64, 200, "Rigid block, 40 % overlap, 64 km/h", front()),
    ("block", 200, 120, "Narrow rigid block, 200 km/h", front()),
    ("half", 55, 200, "Half-overlap head-on, 55 km/h each", front()),
    ("corner", 90, 200, "Angled cart into the front corner, 90 km/h", [
        ("Car gains by 100 ms (m/s)", gains(100, "car"), (14.27, 15.40)),
        ("Cart loses by 100 ms (m/s)", gains(100, "cart"), (10.1, 10.7)),
        ("Hardest push on the car (g)", r"slowed most \(g\): ([\d.]+),", (55.3, 61.5)),
        ("Cart's face pressed in (m)", FACE, (0.277, 0.309))]),
    ("side", 62, 200, "Cart into the side, crabbed, 62 km/h", [
        ("Car gains by 50 ms (m/s)", gains(50, "car"), (6.34, 6.40)),
        ("Car gains by 100 ms (m/s)", gains(100, "car"), (6.56, 6.71)),
        ("Hardest push on the car (g)", r"slowed most \(g\): ([\d.]+),", (31.8, 35.6)),
        ("Dent, sill (m)", dent(295), (0.122,)),
        ("Dent, hip (m)", dent(501), (0.247, 0.238)),
        ("Dent, mid door (m)", dent(616), (0.275, 0.258)),
        ("Dent, window sill (m)", dent(932), (0.159, 0.154)),
        ("Cart's face pressed in (m)", FACE, (0.179,))]),
    ("square", 50, 200, "Cart into the side, square on, 50 km/h", [
        ("Car gains by 100 ms (m/s)", gains(100, "car"), ()),
        ("Dent, mid door (m)", dent(616), ())]),
    ("pole", 32, 200, "Sideways into a pole, 32 km/h",
     front((0.511, 0.455), (112.1, 97.5), (0.195, 0.248), (15.9, 17.9)) + [("Hardest push (kN)", FORCE, (191, 197))]),
]


def named(args):
    return dict(a.split("=", 1) for a in args if "=" in a), [a for a in args if "=" not in a]


def run(out, only, cell="0.25", rate="16000", jobs="4"):
    for example in ("car", "crash"):
        subprocess.run([*LAB, example], cwd=ROOT, check=True)
    examples = ROOT / "target/release/examples"
    out.mkdir(parents=True, exist_ok=True)
    car = out / "car/kit.model.json"
    if not car.exists():
        with open(out / "car.txt", "w") as log:
            subprocess.run([examples / "car", cell, out / "car"], cwd=ROOT, stdout=log, check=True)

    def crash(test):
        name, speed, ms, _, _ = test
        with open(out / f"{name}-{speed}.log", "w") as log:
            subprocess.run(
                [examples / "crash", car, name, f"speed={speed}", f"ms={ms}", "frames=120", f"rate={rate}",
                 "cores=1", "check=160", f"out={out}"],
                cwd=ROOT, stdout=log, check=True)
        print(f"{name} {speed} km/h is done", flush=True)

    with ThreadPoolExecutor(int(jobs)) as pool:
        list(pool.map(crash, [t for t in TESTS if not only or t[0] in only]))


def read(out, test):
    """What the runner reported of a test, or None."""
    log = out / f"{test[0]}-{test[1]}.log"
    if not log.exists():
        return None
    text = log.read_text(errors="replace")
    found = [re.search(look, text, re.M) for _, look, _ in test[4]]
    laws = [re.findall(r"crossed (\d+), overlooked (\d+), through each other (\d+)", text)[-1],
            re.findall(r"energy off by ([\d.]+) %", text)[-1]]
    return [float(f[1]) if f else None for f in found], laws


def said(v):
    return "" if v is None else f"{v:.3f}" if v < 3 else f"{v:.1f}" if v < 100 else f"{v:.0f}"


def span(real):
    return " to ".join(said(v) for v in sorted(real))


def show(out, fine=None):
    print("| | Ours | Solved finer | Real cars | Ours, of real |\n|---|---|---|---|---|")
    laws = []
    for test in TESTS:
        got = read(out, test)
        if got is None:
            continue
        finer = fine and read(Path(fine), test)
        print(f"| **{test[3]}** | | | | |")
        for k, (name, _, real) in enumerate(test[4]):
            v = got[0][k]
            share = f"{v / (sum(real) / len(real)):.2f}" if real and v is not None else ""
            print(f"| {name} | {said(v)} | {said(finer[0][k]) if finer else ''} | {span(real)} | {share} |")
        laws.append((test[3], *got[1]))
    print()
    for name, crossed, off in laws:
        print(f"{name}: {' + '.join(crossed)} crossings, energy out by {off} % at worst")


def page(out, to, paint=None, more=None):
    to.mkdir(parents=True, exist_ok=True)
    for f in ("index.html", "scene.js"):
        shutil.copy(ROOT / "tools/crash-replay" / f, to / f)
    if paint:
        shutil.copy(paint, to / "car.json")
    listed = []
    if more:
        others = [(json.loads(f.read_text()), f) for f in Path(more).glob("*.json")]
        speed = lambda f: int(re.search(r"(\d+)$", f.stem)[1])
        for r, f in sorted(others, key=lambda o: speed(o[1])):
            shutil.copy(f, to / f.name)
            listed.append([f.name, r["title"]])
    for test in TESTS:
        got, name = read(out, test), f"{test[0]}-{test[1]}.json"
        if got is None or not (out / name).exists():
            continue
        r = json.loads((out / name).read_text())
        beside = [[what, said(v) + (f" (real {span(real)})" if real else "")]
                  for (what, _, real), v in zip(test[4], got[0]) if v is not None]
        r["facts"] = beside + r["facts"]
        (to / name).write_text(json.dumps(r, separators=(",", ":")))
        listed.append([name, test[3]])
    (to / "list.json").write_text(json.dumps(listed))
    print(f"{len(listed)} recordings in {to}")


def main():
    if len(sys.argv) < 3 or sys.argv[1] not in ("run", "show", "page"):
        sys.exit(__doc__)
    how, rest = named(sys.argv[2:])
    out = Path(rest[0]).resolve()
    if sys.argv[1] == "run":
        run(out, rest[1:], **how)
        show(out)
    elif sys.argv[1] == "show":
        show(out, **how)
    else:
        page(out, Path(rest[1]), **how)


main()
