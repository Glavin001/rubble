#!/usr/bin/env python3
"""The crash-test suite: every standard crash on the Kit's car, beside the real tests of it.

  python3 tools/crash-study/suite.py run  OUT [cell=0.25] [rate=16000] [calm=RATE] [jobs=4] [runs=1]
                                            [TEST ...]
  python3 tools/crash-study/suite.py show OUT [fine=OUT2]
  python3 tools/crash-study/suite.py page OUT FOLDER [paint=CAR.json] [more=RECORDINGS] [films=FILMS]

`run` builds what is missing (from `engine/`, with cargo), then crashes and films. No two real tests
are quite alike, and one crash can read well by luck: with `runs=8` each is done eight times, the car
a little to one side and askew every time but the first, and is given with its scatter. `show` prints a
table: our answer, the same car solved finer if there is one, the real cars, and how much ours is of
theirs. With `calm=2000` it takes that many steps a second while metal hardly bends. `page` puts the
recordings into the folder that the replay page is served from. FILMS is a folder of films (mp4) with a
`films.json`: the name of each, its title and a line about it.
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


def log_of(out, test, k):
    """The report of the k-th crash of a test."""
    return out / f"{test[0]}-{test[1]}{f'.run{k}' if k else ''}.log"


def run(out, only, cell="0.25", rate="16000", calm=None, jobs="4", runs="1"):
    for example in ("car", "crash"):
        subprocess.run([*LAB, example], cwd=ROOT, check=True)
    examples = ROOT / "target/release/examples"
    out.mkdir(parents=True, exist_ok=True)
    car = out / "car/kit.model.json"
    if not car.exists():
        with open(out / "car.txt", "w") as log:
            subprocess.run([examples / "car", cell, out / "car"], cwd=ROOT, stdout=log, check=True)

    def crash(one):
        k, test = one
        name, speed, ms, _, _ = test
        film = ["frames=120", f"out={out}"] if k == 0 else ["frames=2", f"run={k}"]
        with open(log_of(out, test, k), "w") as log:
            subprocess.run(
                [examples / "crash", car, name, f"speed={speed}", f"ms={ms}", f"rate={rate}",
                 f"calm={calm or rate}", "cores=1", "check=160", *film],
                cwd=ROOT, stdout=log, check=True)
        print(f"{name} {speed} km/h is done" + (f", run {k}" if k else ""), flush=True)

    todo = [(k, t) for k in range(int(runs)) for t in TESTS if not only or t[0] in only]
    with ThreadPoolExecutor(int(jobs)) as pool:
        list(pool.map(crash, todo))


def read_one(log, test):
    """What the runner reported of one crash: the numbers, and how well it kept the laws."""
    text = log.read_text(errors="replace")
    found = [re.search(look, text, re.M) for _, look, _ in test[4]]
    crossed = re.findall(r"crossed (\d+), overlooked (\d+), through each other (\d+)", text)[-1]
    off = re.findall(r"energy off by ([\d.]+) %", text)[-1]
    made = re.findall(r"contact made ([\d.]+) kJ", text)[-1]
    return [float(f[1]) if f else None for f in found], [*map(int, crossed), float(off), float(made)]


def read(out, test):
    """What the runner reported of every crash of a test, or None: each number's values, and the
    worst of how the laws were kept."""
    logs = [log for k in range(100) if (log := log_of(out, test, k)).exists()]
    if not logs:
        return None
    all_of = [read_one(log, test) for log in logs]
    return [list(v) for v in zip(*(v for v, _ in all_of))], [max(v) for v in zip(*(law for _, law in all_of))]


def said(v):
    return "" if v is None else f"{v:.3f}" if v < 3 else f"{v:.1f}" if v < 100 else f"{v:.0f}"


def mean(values):
    return sum(values) / len(values)


def scattered(values):
    """Their mean, and how far they scatter about it."""
    if None in values:
        return ""
    if len(values) < 2:
        return said(values[0])
    about = mean(values)
    off = (sum((v - about) ** 2 for v in values) / (len(values) - 1)) ** 0.5
    places = len(said(about).partition(".")[2])
    return f"{said(about)} ± {off:.{places}f}"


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
            share = f"{mean(v) / mean(real):.2f}" if real and None not in v else ""
            beside = scattered(finer[0][k]) if finer else ""
            print(f"| {name} | {scattered(v)} | {beside} | {span(real)} | {share} |")
        laws.append((test[3], len(got[0][0]), got[1]))
        if finer:
            laws.append((f"{test[3]}, finer", len(finer[0][0]), finer[1]))
    print()
    for name, runs, (crossed, missed, through, off, made) in laws:
        print(f"{name}, {runs} x: {crossed} + {missed} + {through} crossings, energy out by {off} %, "
              f"{made} kJ made by contact, at worst")


def page(out, to, paint=None, more=None, films=None):
    to.mkdir(parents=True, exist_ok=True)
    for f in ("index.html", "scene.js", "folds.js", "glass.js", "torn.js", "debris.js", "litter.js"):
        shutil.copy(ROOT / "tools/crash-replay" / f, to / f)
    if paint:
        shutil.copy(paint, to / "car.json")
    listed = []
    if more:
        others = [(json.loads(f.read_text()), f) for f in Path(more).glob("*.json")]
        # Each kind of crash by its speed.
        order = lambda f: (f.stem.rsplit("-", 1)[0], int(re.search(r"(\d+)$", f.stem)[1]))
        for r, f in sorted(others, key=lambda o: order(o[1])):
            shutil.copy(f, to / f.name)
            listed.append([f.name, r["title"]])
    for test in TESTS:
        got, name = read(out, test), f"{test[0]}-{test[1]}.json"
        if got is None or not (out / name).exists():
            continue
        r = json.loads((out / name).read_text())
        # The first crash is the one recorded.
        runs = len(got[0][0])
        columns = [("", [what for what, _, _ in test[4]]), ("This crash", [said(v[0]) for v in got[0]])]
        if runs > 1:
            columns.append((f"{runs} crashes", [scattered(v) for v in got[0]]))
        if any(real for _, _, real in test[4]):
            columns.append(("Real cars", [span(real) for _, _, real in test[4]]))
        r["heads"] = [head for head, _ in columns]
        r["facts"] = [*map(list, zip(*(cells for _, cells in columns)))] + r["facts"]
        (to / name).write_text(json.dumps(r, separators=(",", ":")))
        listed.append([name, test[3]])
    for name, title, note in json.loads((Path(films) / "films.json").read_text()) if films else ():
        shutil.copy(Path(films) / name, to / name)
        listed.append([name, title, note])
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


if __name__ == "__main__":
    main()
