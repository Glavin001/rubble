#!/usr/bin/env python3
"""One table of fe_cabin runs: each run's summary (fe_cabin.py) in a row.

    python3 -I tools/fe-import/fe_cabin_table.py OUT [MODEL ...]      (from engine/)

Re-runs fe_cabin.py on every OUT/MODEL/runs/TAG and prints, per run: crush (COM), time of
maximum crush, restitution, peak force, cabin plastic work, cabin bent fraction, and the
driver's side (L) gauges as peak / residual (mm; angles mrad).
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import fe_cabin  # noqa: E402

COLS = [("door opening at belt (A-B) L", "belt A-B"), ("door opening at sill (A-B) L", "lower A-B"), ("sill length (A-C) L", "sill A-C"), ("roof rail length L", "roof"),
        ("toe pan: rearward", "toe back"), ("toe pan: upward", "toe up"), ("firewall: rearward", "firewall back"), ("dash (steering column proxy): rearward", "dash back"),
        ("A-pillar base: upward", "A base up"), ("B-pillar to sill angle (mrad) L", "B-pillar angle"), ("sill kink at B-pillar (mrad) L", "sill kink")]


def main():
    a = sys.argv[1:]
    out = a[0]
    models = a[1:] or ["camry", "yaris", "taurus", "rogue", "silverado", "sedan"]
    print("| model | run | crush m | t_m ms | e | peak kN | cabin plastic kJ (of all) | bent | " + " | ".join(c[1] for c in COLS) + " |")
    print("|" + "---|" * (8 + len(COLS)))
    for m in models:
        d = os.path.join(out, m, "runs")
        if not os.path.isdir(d):
            continue
        tags = sorted(os.listdir(d), key=lambda x: (x != "base", x))
        for tag in tags:
            try:
                r = fe_cabin.analyse(os.path.join(d, tag))
            except Exception as e:  # a run that did not finish
                print(f"| {m} | {tag} | {e} |")
                continue
            pz = r.get("plastic_by_zone_kj", {})
            gc = r.get("gauge_change", {})
            cell = lambda k: "-" if k not in gc else "%.0f / %.0f" % (gc[k]["peak_mm"], gc[k]["residual_mm"])
            print(f"| {m} | {tag} | {r['crush_com_m']:.3f} | {r['t_max_ms']:.0f} | {r['restitution']:.3f} | {r['peak_force_kn']:.0f} | {pz.get('cabin', 0):.1f} ({sum(pz.values()):.0f}) | {r.get('cabin_bent_frac', 0):.2f} | " + " | ".join(cell(k) for k, _ in COLS) + " |")


if __name__ == "__main__":
    main()
