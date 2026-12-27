#!/usr/bin/env python3
"""The older node-beam solver through the same crash tests, beside the new solver and real cars.

  python3 tools/crash-study/nodebeam.py CAR OUT [new=SUITE] [contact=edge,velocity,..] [runs=8]

CAR is a fresh export of the Kit's sedan (`vehicle_gen_rig kit_midsize --out CAR`), OUT a folder to
work in, SUITE what `suite.py run` wrote. The older car is empty, so it is first loaded like the new
one: two people and what is left in the boot, put on the nodes of the floor there. They are fixed to
it, without belts. CONTACT names the ways it may keep things apart, one
column each: `MODES`. A crash already in OUT is not run again.
Needs `cargo build --release -p engine-softbody-lab --example crash_ref`.
"""
import json
import os
import re
import shutil
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from statistics import mean, median

import suite

# Kilograms, and where in the car (m): the two in front, and the boot. 239 kg, as in the new one.
LOADS = [(78, 0.4, 1.4), (78, -0.4, 1.4), (41.5, 0.45, 3.5), (41.5, -0.45, 3.5)]
# What each is called for `crash_ref`, and in its environment. Discrete contact is what the game has.
# `velocity` is continuous contact that changes speeds only; `strictlaws` solves it by the laws of
# `strict`, which is the same without its last resort (parts moved rigidly) and stops if unsolved.
MODES = {"discrete": ("discrete", {}), "edge": ("edge", {}), "continuous": ("continuous", {}),
         "velocity": ("continuous", {"DAT_RESPONSE": "vel"}),
         "strictlaws": ("continuous", {"DAT_RESPONSE": "vel", "DAT_STRICT_LAWS": "1"}), "strict": ("strict", {})}
NODE = re.compile(r'\["(\w+)",(-?[\d.]+),(-?[\d.]+),(-?[\d.]+),\{[^}]*"nodeWeight":([\d.]+)')


def load(car, out):
    """A copy of the car with its riders and luggage on the four floor nodes nearest to each."""
    shutil.copytree(car, out, dirs_exist_ok=True)
    body = out / "kit_midsize/kit_midsize_body.jbeam"
    text = body.read_text()
    floor = [(m[1], float(m[2]), float(m[3])) for m in NODE.finditer(text) if float(m[4]) < 0.65]
    more = {}
    for kg, x, y in LOADS:
        for n in sorted(floor, key=lambda n: (n[1] - x) ** 2 + (n[2] - y) ** 2)[:4]:
            more[n[0]] = more.get(n[0], 0) + kg / 4
    body.write_text(NODE.sub(lambda m: m[0][:m.start(5) - m.start()] + f"{float(m[5]) + more.get(m[1], 0):.3f}", text))


def crash(out, test, mode, run):
    """One crash's report, or none if the solver stopped."""
    to = out / f"{test}-{mode}-{run}.json"
    if not to.exists():
        contact, more = MODES[mode]
        args = ["--run", str(run), "--contact", contact, "--json", "--set", "car=local:car/kit_midsize/kit_midsize.pc"]
        # It fails when a law is broken; what broke is in the table.
        r = subprocess.run([suite.ROOT / "target/release/examples/crash_ref", test, *args], capture_output=True, text=True,
                           env={**os.environ, "RUBBLE_LOCAL_MODS": str(out), **more})
        to.write_text(r.stdout)
        to.with_suffix(".err").write_text(r.stderr)
    return next((json.loads(line) for line in to.read_text().splitlines() if line.startswith("{")), None)


def first(t, late):
    """The time of the sample before the first after 0 ms for which `late` holds."""
    return t[next(i for i in range(len(t)) if t[i] > -1 and late(i)) - 1]


def near(t, ms):
    return min(range(len(t)), key=lambda i: abs(t[i] - ms))


def wall(r):
    m = r["metrics"]
    return [m["car.ref.dyn_crush"], m["car.ref.stop_ms"], m["car.ref.restitution"], m["car.ref.cfc60_peak_decel_g"],
            m["all.box_force_peak_n"] / 1e3]


def pole(r):
    # The test's clock starts early. It touches when it first pushes with 3 kN.
    s, m = r["series"], r["metrics"]
    t, c = s["t_ms"], s["bodies"][0]["com"]
    touch = first(t, lambda i: s["box_force_n"][i] > 3e3)
    i = next(i for i in range(len(t)) if t[i] > touch and c["vy"][i - 1] * c["vy"][i] <= 0)
    a, b = c["vy"][i - 1], c["vy"][i]
    stop = t[i - 1] + (t[i] - t[i - 1]) * a / (a - b)
    back = max(v * -c["vy"][0] for v, at in zip(c["vy"], t) if at <= 200) / c["vy"][0] ** 2
    return [abs(c["dy"][near(t, stop)] - c["dy"][near(t, touch)]), stop - touch, back, abs(m["car.com.cfc60_ay_peak_g"]),
            m["all.box_force_peak_n"] / 1e3]


def side(r):
    # From when the cart has lost 1 % of its speed.
    s, m = r["series"], r["metrics"]
    t, (car, cart) = s["t_ms"], (b["com"] for b in s["bodies"])
    fast = [(x * x + y * y) ** 0.5 for x, y in zip(cart["vx"], cart["vy"])]
    touch = first(t, lambda i: fast[i] < 0.99 * fast[near(t, 0)])
    gain = [car["vy"][near(t, touch + ms)] for ms in (50, 100)]
    return [*gain, m["car.com.cfc60_ay_peak_g"], None, None, m["car.side_crush_left_residual"], None, None]


TESTS = {("wall", 40): ("S12", wall), ("wall", 56): ("S11", wall), ("side", 62): ("S14", side), ("pole", 32): ("S13", pole)}


def main():
    o, (car, out) = suite.named(sys.argv[1:])
    out = Path(out).resolve()
    load(Path(car), out / "car")
    modes, runs = o.get("contact", "edge").split(","), int(o.get("runs", "8"))
    tests = [t for t in suite.TESTS if t[:2] in TESTS]
    jobs = [(t[:2], m, k) for t in tests for m in modes for k in range(runs)]
    with ThreadPoolExecutor(4) as pool:
        done = dict(zip(jobs, pool.map(lambda j: crash(out, TESTS[j[0]][0], *j[1:]), jobs)))
    whos = [*modes, *(["new"] if "new" in o else [])]
    off = {who: [] for who in whos}
    print(f"| Share of the real one | {' | '.join(whos)} |\n|---|{'---|' * len(whos)}")
    for test in tests:
        rs = {m: [r for k in range(runs) if (r := done[test[:2], m, k])] for m in modes}
        found = {m: list(zip(*map(TESTS[test[:2]][1], rs[m]))) or [(None,)] * len(test[4]) for m in modes}
        if "new" in o:
            found["new"] = suite.read(Path(o["new"]), test)[0]
        print(f"| **{test[3]}** |{' |' * len(whos)}")
        for i, (name, _, real) in enumerate(test[4]):
            if not real or all(found[m][i][0] is None for m in modes):
                continue
            cells = []
            for who in whos:
                v = found[who][i]
                share = mean(v) / mean(real) if v and v[0] is not None else None
                if share is not None:
                    off[who].append(abs(share - 1))
                cells.append("" if share is None else f"{share:.2f}")
            print(f"| {name} | {' | '.join(cells)} |")
        gain = [f"{max(100 * r['metrics']['all.energy_gain_frac'] for r in rs[m]):.2f} %" if rs[m] else "" for m in modes]
        print(f"| Energy made, at worst | {' | '.join(gain)} |{' |' * (len(whos) - len(modes))}")
        print(f"| Stopped before the end | {' | '.join(f'{runs - len(rs[m])} of {runs}' for m in modes)} |{' |' * (len(whos) - len(modes))}")
    for who, d in off.items():
        if d:
            print(f"\n{who}: {mean(d):.0%} off on average, {median(d):.0%} in the middle; "
                  f"{sum(x <= 0.1 for x in d)} of {len(d)} within 10 %", end="")
    print()


if __name__ == "__main__":
    main()
