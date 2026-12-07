#!/usr/bin/env python3
"""How close a twin crashes to its own reference, and whether that is close enough.

    python3 -I tools/vehicle-kit/twin_score.py TWIN_DIR[,TWIN_DIR...] REF_DIR OTHER_REF_DIR ...

Each DIR holds `<scenario>-<speed>.json` files from `crash_ref` (a `car.sh` or `floors.sh`
result; several of the twin's meshes joined by commas). REF_DIR is the car the twin recreates;
the others are the further reference cars. Prints one table and three verdicts.

The distance (the number to make smaller). For every crash and measure the twin has in common
with all the references: the gap |twin - reference| divided by the measure's scale (the widest
spread of all the reference cars on that row, at least the measure's `FLOOR`), the twin taken
as the median of its meshes. A gap no larger than the twin's own spread across its meshes is
noise and counts 0. The distance is the mean over rows; continuous, so a small real gain shows
and nothing flips at a threshold. The five worst rows are printed with it.

The bar (pass or fail, fixed before tuning): the twin must be nearer its reference than the
nearest other reference car is, measured the same way (each other car's distance to the
reference, no noise allowance). "Crashes like it" then means closer than any other real car,
which a twin can reach and a different car cannot.

The range check (a sanity check, not the target): rows inside the least and most of all the
references, beside how many each reference itself passes against the others (leave one out).
The bar for it is the best reference's own count: real cars fall outside each other's range on
many rows, so "every row inside" is not a fair demand.

Energy created is a hard rule (at most 0.1 % of the initial energy on every crash, every mesh)
and is not averaged. The fastening count is not a row: cars' sources count break groups
differently. Gauges must sit at the same places on both cars for the gauge rows to compare one
thing (`twin_gauges.py`; say which was used). The cabin pulse is rated last by ISO/TS 18571
(`iso18571.py`, the same directories). Standard library only; prints only differences
and ratios for committed reports, the cars' own numbers stay local.
"""
import json
import os
import sys

CRASHES = ("S11-56", "S01-64", "S13-32", "S11-80", "S01-80", "S13-80")
# (label, metric key, scale to the printed unit, FLOOR: the least scale a row is divided by)
ROWS = [("decel g", "car.decel_peak_g", 1, 2.0), ("crush mm", "car.crush_peak", 1000, 20.0),
        ("pitch deg", "car.pitch_peak_deg", 1, 1.0), ("door L mm", "car.gauge.door_left.change_peak", 1000, 10.0),
        ("door R mm", "car.gauge.door_right.change_peak", 1000, 10.0), ("roof mm", "car.gauge.roof_height.change_peak", 1000, 10.0),
        ("cabin width mm", "car.gauge.cabin_width.change_peak", 1000, 10.0), ("side crush mm", "car.side_crush_left_peak", 1000, 10.0),
        ("fastenings opened", "car.fastenings_opened", 1, 1.0), ("seam open p90 mm", "car.seam.open_p90", 1000, 10.0)]
# TWIN_SCORE_SKIP=label,label (off): rows left out of every verdict, said in the output. For a
# row that does not measure the reference's place on this twin (twin_gauges.py printed an end
# far from the reference's point): comparing it there compares two different places.
SKIP = [x for x in os.environ.get("TWIN_SCORE_SKIP", "").split(",") if x]
ROWS = [r for r in ROWS if r[0] not in SKIP]
ENERGY = ("all.energy_gain_frac", 0.001)


def load(d, c):
    f = os.path.join(d, c + ".json")
    return json.load(open(f))["metrics"] if os.path.exists(f) else None


def median(v):
    s = sorted(v)
    n = len(s)
    return s[n // 2] if n % 2 else 0.5 * (s[n // 2 - 1] + s[n // 2])


def main():
    if SKIP:
        print(f"rows left out (TWIN_SCORE_SKIP): {', '.join(SKIP)}")
    if len(sys.argv) < 4:
        sys.exit(__doc__)
    twins, ref, others = sys.argv[1].split(","), sys.argv[2], sys.argv[3:]
    cars = [ref] + others
    rows = []  # (crash, label, twin median, twin spread, {car: value}, scale)
    energy = []
    for c in CRASHES:
        T = [load(d, c) for d in twins]
        R = {d: load(d, c) for d in cars}
        if any(t is None for t in T) or any(r is None for r in R.values()):
            continue
        energy.append((c, max(t.get(ENERGY[0], 0.0) for t in T)))
        for lab, k, s, floor in ROWS:
            if any(k not in t for t in T) or any(k not in r for r in R.values()):
                continue
            tv = [t[k] * s for t in T]
            rv = {d: r[k] * s for d, r in R.items()}
            scale = max(max(rv.values()) - min(rv.values()), floor)
            rows.append((c, lab, median(tv), max(tv) - min(tv), rv, scale))
    if not rows:
        sys.exit("no crash common to the twin and every reference")

    def gap(v, r, spread, scale):
        g = abs(v - r)
        return 0.0 if g <= spread else g / scale

    tw = [gap(m, rv[ref], sp, sc) for _, _, m, sp, rv, sc in rows]
    dist = sum(tw) / len(tw)
    print(f"twin against its reference: {len(rows)} rows, {len(twins)} mesh(es)")
    print(f"  distance {dist:.3f}  (mean gap over rows, each in the references' spread on that row; 0 = equal)")
    print("  worst rows (gap, in the row's scale; sign: + twin above its reference):")
    for i in sorted(range(len(rows)), key=lambda i: -tw[i])[:5]:
        c, lab, m, sp, rv, sc = rows[i]
        print(f"    {c} {lab:18} {tw[i]:5.2f}  ({'+' if m > rv[ref] else '-'}{abs(m - rv[ref]) / sc:.2f})")
    near = {o: sum(gap(rv[o], rv[ref], 0.0, sc) for _, _, _, _, rv, sc in rows) / len(rows) for o in others}
    best = min(near.values())
    print(f"\nbar: nearer than the nearest other reference car ({best:.3f}; the others {', '.join(f'{v:.3f}' for v in sorted(near.values()))})")
    print(f"  {'PASS' if dist < best else 'FAIL'}: twin {dist:.3f}")
    raw = sum(gap(m, rv[ref], 0.0, sc) for _, _, m, _, rv, sc in rows) / len(rows)
    print(f"  without the noise allowance: twin {raw:.3f}")
    print("  per crash (twin / nearest other car; the bar holds only if it holds on every crash):")
    every = True
    for c in CRASHES:
        idx = [i for i, r in enumerate(rows) if r[0] == c]
        if not idx:
            continue
        t = sum(tw[i] for i in idx) / len(idx)
        o = min(sum(gap(rows[i][4][d], rows[i][4][ref], 0.0, rows[i][5]) for i in idx) / len(idx) for d in others)
        every &= t < o
        print(f"    {c}  {t:.3f} / {o:.3f}  {'pass' if t < o else 'FAIL'}")
    print(f"  {'PASS' if every else 'FAIL'}: on every crash")
    # TWIN_SCORE_ROWS=CRASH (off): every row of that crash, the twin's gap beside each other car's
    for c in [x for x in os.environ.get("TWIN_SCORE_ROWS", "").split(",") if x]:
        for i in [i for i, r in enumerate(rows) if r[0] == c]:
            _, lab, m, sp, rv, sc = rows[i]
            print(f"      {c} {lab:18} twin {m:9.1f} ref {rv[ref]:9.1f} gap {tw[i]:5.2f}  others "
                  + " ".join(f"{gap(rv[o], rv[ref], 0.0, sc):5.2f}" for o in others))
    per_row = sum(1 for i, r in enumerate(rows) if tw[i] <= min(gap(r[4][o], r[4][ref], 0.0, r[5]) for o in others))
    print(f"  rows where the twin is at least as near as every other car: {per_row} of {len(rows)}")

    inside = sum(1 for _, _, m, _, rv, _ in rows if min(rv.values()) <= m <= max(rv.values()))
    loo = {}
    for d in cars:
        loo[d] = sum(1 for _, _, _, _, rv, _ in rows
                     if min(v for e, v in rv.items() if e != d) <= rv[d] <= max(v for e, v in rv.items() if e != d))
    print(f"\nrange check: {inside} of {len(rows)} rows inside all the references' range")
    print(f"  each reference against the others: {', '.join(str(v) for v in sorted(loo.values(), reverse=True))} of {len(rows)}")
    print(f"  {'PASS' if inside >= max(loo.values()) else 'FAIL'}: at least the best reference's own count ({max(loo.values())})")

    bad = [(c, e) for c, e in energy if e > ENERGY[1]]
    print(f"\nenergy created: {'PASS' if not bad else 'FAIL'} (at most {100 * ENERGY[1]:.1f} % on every crash and mesh)"
          + ("" if not bad else "; " + ", ".join(f"{c} {100 * e:.2f} %" for c, e in bad)))

    print()
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import iso18571
    sys.argv = sys.argv[:1] + [",".join(twins), ref] + others
    iso18571.main()


if __name__ == "__main__":
    main()
