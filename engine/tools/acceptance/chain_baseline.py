"""Audit the recorded V8 continuation. Does not grade withdrawal or paint."""
import argparse
import json
import math
from pathlib import Path

from contracts import connected_impacts, require


def audit(header, rows):
    energy = header["incident"]
    require(header["hz"] == 2000 and header["end"] == 600, "need 300 ms at 2 kHz")
    require(math.isfinite(energy) and energy > 0, "invalid launch energy")
    seen = set()
    hits = []
    first_loss = None
    first_gain = None
    previous = peak = 0.
    prefix = True
    count = 0
    for row in rows:
        t = row["step"]
        require(t == count and len(row["cars"]) == 8, "missing step or car")
        count += 1
        require(row["crossings"] == row["unresolved"] == 0, f"contact geometry at {t}")
        observed = []
        for a, b, impulse in row["impulses"]:
            require(0 <= b < a < 8 and math.isfinite(impulse) and impulse > 0, "invalid pair")
            if (a, b) not in seen:
                seen.add((a, b))
                observed.append([a, b])
                hits.append([t, a, b, impulse])
            prefix &= a == 1
        require(row["new"] == observed, f"incorrect first hit labels at {t}")
        require(row["matches"] is (True if prefix else None), f"isolated comparison at {t}")
        work = row["work"]
        require(math.isfinite(work), f"non-finite work at step {t}")
        require(t != 0 or work == 0., "contact work before launch")
        gain = work - previous
        previous = work
        if gain > .0001 and first_gain is None:
            first_gain = t
        if gain > peak:
            peak, peak_step = gain, t
        require(work <= .001 * energy, f"cumulative contact gain at step {t}")
        if work < -.05 * energy and first_loss is None:
            first_loss = t
    require(count == 601, "incomplete recording")
    connected_impacts(hits)
    require(hits[0][0] == 4, "50 mm gap should close in step four")
    print("Connected impacts (ms)", [(t/2, a+1, b+1) for t, a, b, _ in hits])
    errors = []
    if first_loss is not None:
        print(f"Historical 5% marker at {first_loss/2:g} ms, final loss {-100*work/energy:.2f}%")
    if first_gain is not None:
        errors.append(f"step gain above 0.0001 J at {first_gain/2:g} ms, peak {peak:g} J at {peak_step/2:g} ms")
    if errors:
        raise ValueError(" · ".join(errors))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    args = parser.parse_args()
    with (args.folder / "chain.jsonl").open() as f:
        try:
            audit(json.loads(next(f)), map(json.loads, f))
        except ValueError as error:
            parser.exit(1, f"FAIL · {error}\n")
    parser.exit(2, "UNVERIFIED · chain controls passed, contact loss needs an independent prediction\n")
