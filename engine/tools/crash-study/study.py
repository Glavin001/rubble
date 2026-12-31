#!/usr/bin/env python3
"""The Kit car at a wall on several meshes and step rates, each a few slightly different ways,
beside real tests.

  python3 tools/crash-study/study.py run  OUT [speed=56,40] [runs=6] [jobs=4] [CELL:RATE ...]
  python3 tools/crash-study/study.py show OUT [speed=56,40]
  python3 tools/crash-study/study.py draw OUT CHART.svg [CELL:RATE]

`run` builds what is missing (from `engine/`, with cargo) and then shows it. The real tests are
those of `docs/crash-reference/nhtsa`: their own accelerometers, filtered alike.
"""
import json
import math
import re
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
REAL = {56: (7520, 8545), 40: (7793, 9692)}
CASES = ["0.3:16000", "0.25:8000", "0.25:16000", "0.25:48000", "0.2:16000", "0.15:16000", "0.15:48000"]
LAB = ["cargo", "build", "--release", "--locked", "-p", "engine-crash-lab", "--example"]
READS = [
    ("crush m", r"crush \(m\): ([\d.]+)", "{:.3f}"),
    ("stop ms", r"stops at \(ms\): ([\d.]+)", "{:.1f}"),
    ("back", r"share\): ([\d.]+)", "{:.3f}"),
    ("peak g", r"most \(g\): ([\d.]+)", "{:.1f}"),
    ("µs a step", r": (\d+) µs a step;", "{:.0f}"),
    ("energy off %", r"off by ([\d.]+) %", "{:.2f}"),
]


def mean(v):
    return sum(v) / len(v)


def spread(v):
    return math.sqrt(sum((x - mean(v)) ** 2 for x in v) / max(1, len(v) - 1))


def run(out, speeds, runs, jobs, cases):
    for example in ("car", "crash"):
        subprocess.run([*LAB, example], cwd=ROOT, check=True)
    examples = ROOT / "target/release/examples"

    def car(cell):
        if not (out / cell / "kit.model.json").exists():
            with open(out / f"car-{cell}.txt", "w") as log:
                subprocess.run([examples / "car", cell, out / cell], cwd=ROOT, stdout=log, check=True)

    def crash(speed, cell, rate, k):
        name = out / f"wall-{speed}-{cell}-{rate}-{k}"
        with open(f"{name}.txt", "w") as log:
            subprocess.run(
                [examples / "crash", out / cell / "kit.model.json", "wall", f"speed={speed}", "ms=160",
                 f"rate={rate}", f"run={k}", "frames=2", f"pulse={name}.pulse"],
                cwd=ROOT, stdout=log, check=True)

    with ThreadPoolExecutor(jobs) as pool:
        list(pool.map(car, sorted({c.split(":")[0] for c in cases})))
        work = [(s, *c.split(":"), k) for s in speeds for c in cases for k in range(runs)]
        list(pool.map(lambda w: crash(*w), work))


def show(out, speeds):
    for speed in speeds:
        found = {}
        for log in out.glob(f"wall-{speed}-*.txt"):
            _, _, cell, rate, _ = log.stem.split("-")
            text = log.read_text(errors="replace")
            found.setdefault((-float(cell), int(rate)), []).append(
                [float(re.search(p, text)[1]) for _, p, _ in READS])
        print(f"{speed} km/h     " + "".join(f"{n:>18}" for n, _, _ in READS))
        for (cell, rate), rows in sorted(found.items()):
            cells = (f"{f.format(mean(v))} ± {f.format(spread(v))}" for v, (_, _, f) in zip(zip(*rows), READS))
            print(f"{-cell:4} m {rate:6}" + "".join(f"{c:>18}" for c in cells))


def ours(out, speed, case):
    """Every run's slowing (g) in each ms from the first touch."""
    cell, rate = case.split(":")
    runs = []
    for f in sorted(out.glob(f"wall-{speed}-{cell}-{rate}-*.pulse")):
        rows = [tuple(map(float, line.split())) for line in f.read_text().splitlines()]
        runs.append({round(t): g for t, _, g, _ in rows})
    return runs


def real(test):
    c = json.loads((ROOT / f"docs/crash-reference/nhtsa/{test}.json").read_text())["curves"]
    return {round(t): -g for t, g in zip(c["t_ms"], c["ax_g"])}


W, H, LEFT, TOP, END, MOST = 420, 240, 46, 78, 140, 80


def draw(out, chart, case):
    """Two panels: the band the real tests fill, and the mean and band of our runs."""
    svg = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {2 * W + 90} {H + 140}" '
        'font-family="system-ui, sans-serif" font-size="12" fill="#666">',
        "<title>How a wall slows the car, against real tests</title>",
        f'<rect width="{2 * W + 90}" height="{H + 140}" fill="#fff"/>',
        '<text x="46" y="24" font-size="15" font-weight="600" fill="#191919">'
        "How hard a wall slows the car: solver against real tests</text>",
        '<rect x="46" y="38" width="16" height="10" fill="#191919" fill-opacity=".22"/>'
        '<text x="68" y="47">between two real tests</text>',
        '<rect x="216" y="38" width="16" height="10" fill="#257de0" fill-opacity=".25"/>'
        '<line x1="216" x2="232" y1="43" y2="43" stroke="#257de0" stroke-width="2"/>'
        '<text x="238" y="47">eight runs of the solver, and their mean</text>',
    ]
    for panel, (speed, tests) in enumerate(REAL.items()):
        x0 = LEFT + panel * (W + 30)
        x = lambda t: x0 + (W - 20) * t / END
        y = lambda g: TOP + H * (1 - (g + 5) / (MOST + 5))

        def band(rows, look):
            low = [min(r.get(t, 0) for r in rows) for t in range(END + 1)]
            high = [max(r.get(t, 0) for r in rows) for t in range(END + 1)]
            way = [(t, high[t]) for t in range(END + 1)] + [(t, low[t]) for t in range(END, -1, -1)]
            svg.append(f'<path d="M{" ".join(f"{x(t):.1f},{y(g):.1f}" for t, g in way)}Z" {look}/>')

        svg.append(f'<text x="{x0}" y="{TOP - 6}" font-weight="600" fill="#191919">{speed} km/h</text>')
        for g in range(0, MOST + 1, 20):
            svg.append(f'<line x1="{x0}" x2="{x(END)}" y1="{y(g):.1f}" y2="{y(g):.1f}" stroke="#e4e4e4"/>')
            svg.append(f'<text x="{x0 - 6}" y="{y(g) + 4:.1f}" text-anchor="end">{g}{" g" if g == MOST else ""}</text>')
        for t in range(0, END + 1, 20):
            svg.append(f'<text x="{x(t):.1f}" y="{TOP + H + 18}" text-anchor="middle">{t}</text>')
        svg.append(f'<text x="{x(END / 2):.1f}" y="{TOP + H + 38}" text-anchor="middle">ms from the first touch</text>')
        band([real(t) for t in tests], 'fill="#191919" fill-opacity=".22"')
        runs = ours(out, speed, case)
        band(runs, 'fill="#257de0" fill-opacity=".25"')
        line = " ".join(f"{x(t):.1f},{y(mean([r.get(t, 0) for r in runs])):.1f}" for t in range(END + 1))
        svg.append(f'<polyline points="{line}" fill="none" stroke="#257de0" stroke-width="2" stroke-linejoin="round"/>')
    svg.append("</svg>")
    Path(chart).write_text("\n".join(svg) + "\n")


def main():
    how, out, *rest = sys.argv[1:]
    named = dict(a.split("=", 1) for a in rest if "=" in a)
    plain = [a for a in rest if "=" not in a]
    out = Path(out).resolve()
    speeds = [int(s) for s in named.get("speed", "56,40").split(",")]
    if how == "run":
        out.mkdir(parents=True, exist_ok=True)
        run(out, speeds, int(named.get("runs", 6)), int(named.get("jobs", 4)), plain or CASES)
    if how in ("run", "show"):
        show(out, speeds)
    elif how == "draw":
        draw(out, plain[0], plain[1] if len(plain) > 1 else "0.25:16000")
    else:
        sys.exit(__doc__)


if __name__ == "__main__":
    main()
