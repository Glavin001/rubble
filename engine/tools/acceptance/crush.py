"""Extract the V2 component evidence from both rails at every solver tick."""
from copy import deepcopy
import json
from math import dist, sqrt
from pathlib import Path

from contracts import require
from evidence import grade


def measure(run, speed, phase, pair, near=0):
    require((run["speed"], run["phase"], run["pair"], run["near"]) ==
            (speed, phase, pair, near), "wrong experiment")
    frames = run["frames"]
    count = 2 if pair else 1
    require([f["step"] for f in frames] == list(range(401)), "missing step")
    for f in frames:
        require(len(f["cars"]) == count, "missing sled")
        require(-0.05 * count * 10.125 * speed ** 2 <= f["work"] <= 1e-5, "contact work")
        require(f["total"] <= 1e-4 * count * 10.125 * speed ** 2, "energy gain")
    # Two tips per sled at 125 g each, stopped against the symmetry plane.
    nose_loss = count * 0.125 * speed ** 2
    require(abs(frames[-1]["work"] + nose_loss) < nose_loss * .05, "nose stop")
    elastic_v = min(speed, sqrt(2.5))
    permanent = (speed ** 2 - elastic_v ** 2) / 100
    predicted = permanent + elastic_v / sqrt(1000)
    results = []
    first = []
    for i in range(count):
        cars = [f["cars"][i] for f in frames]
        sign = 1 - 2*i
        def outward(c):
            return sign * sum(m*v for m, v in zip([.125, 10, .125, 10], c["v"])) / 20.25
        require(abs(outward(cars[0]) + speed) < 1e-5, "launch speed")
        rebound = outward(cars[-1])
        require(abs(rebound - elastic_v * 80/81) < .05 * elastic_v * 80/81, "rebound")
        peaks, sets = [], []
        for lane, side in enumerate([-1, 1]):
            stop = -.03 if near == -side else 0
            strokes = []
            onset = None
            old_rest = 1
            for t, c in enumerate(cars):
                a, b = c["p"][2*lane:2*lane+2]
                require(sign*a[2] >= stop and sign*b[2] > sign*a[2], "crossing")
                length = dist(a, b)
                require(dist(a[:2], b[:2]) < .06 * length, "lateral buckling")
                # At each step the trial force uses the previous rest length.
                # Compression beyond 50 mm shifts rest by just the excess.
                # 1 micrometre in length translates to 0.01 N at this stiffness.
                trial = 10000 * (old_rest - length)
                require(abs(c["load"][lane] - trial) <= .01, "force history")
                old_rest = min(old_rest, length + .05)
                require(abs(c["rest"][lane] - old_rest) <= 1e-6, "yield history")
                strokes.append(1 - length)
                if onset is None and c["load"][lane] > 1:
                    onset = t
                if t >= 360:
                    require(sign*a[2] > stop and abs(outward(c)-rebound) < .001, "still loaded")
                    require(abs(1 - c["rest"][lane] - permanent) <= max(1e-5, .05*permanent),
                            "plastic set")
            # Nose arrives after free travel. Allow one step for beam response.
            arrival = 20 + phase - stop / (speed * .0005)
            require(onset is not None and 0 <= onset - arrival <= 2, "load onset")
            first.append(onset)
            peaks.append(max(strokes))
            sets.append(1 - cars[-1]["rest"][lane])
            require(abs(peaks[-1] - predicted) < .05 * predicted, "peak compression")
            require(abs(strokes[-1] - sets[-1]) < .01, "no springback")
        results.append([max(peaks), max(sets), rebound])
    return first if near else results


def check(runs):
    require(len(runs) == 12, "incomplete matrix")
    for n, (lo, hi, phase) in enumerate([(1, 3, 0), (1.5, 2.5, .375)]):
        light, mirror, heavy, pair, left, right = runs[6*n:6*n+6]
        peak, residual, _ = measure(light, lo, phase, False)[0]
        measure(mirror, lo, phase, True)
        grade("V2", dict(wall=measure(heavy, hi, phase, False)[0],
                         pair=measure(pair, hi, phase, True),
                         offsets=[measure(left, hi, phase, False, -1),
                                  measure(right, hi, phase, False, 1)]),
              dict(light_peak=peak, light_set=residual, resolution_m=1e-5))


def review(output):
    raw = (output / "crush.json").read_text()
    runs = json.loads(raw)
    check(runs)
    for run, frame, field, replacement in [
        (3, 105, "p", [[0, 0, -.02]]*4), (2, 400, "v", [0]*4),
        (0, 380, "rest", [.95]*2), (4, 15, "load", [0, 100]),
    ]:
        bad = deepcopy(runs)
        bad[run]["frames"][frame]["cars"][0][field] = replacement
        try:
            check(bad)
        except ValueError:
            continue
        raise AssertionError(f"accepted corrupt {field} at step {frame}")
    template = Path(__file__).parents[1] / "physics-lab/crush.html"
    (output / "index.html").write_text(template.read_text().replace("__RUNS__", raw))
