#!/usr/bin/env python3
"""Whether two platforms give the same destruction, scene by scene, within each scene's own
run-to-run spread.

    platform_agreement.py --base BASE.jsonl --other OTHER.jsonl [--md OUT.md] [--json OUT.json]

Both files hold `stress_bench --repeats 5 --nudge` lines (crates/stress-rubble/examples/
stress_bench.rs) of the same scenes and configuration, each from one device. Repeat k starts
with the impactors' velocity and gravity k last bits higher, so a platform's repeats show how
far the scene moves on its own when nothing but rounding differs. That is all a change of
platform may do.

The rule, fixed before the first CUDA run (2026-12-30) and not to be fitted to one:

- outcome (destruction_score.py's class: through / stops with the damage class, breaks /
  stands, collapses / cracks / stands): each side's most common class occurs on the other;
- exit speed, broken bonds, fragments: with lo..hi the base's range over its repeats and
  w = max(hi - lo, floor), the other's median lies in lo - w .. hi + w;
- floors, for scenes that do not move at all: 0.5 % of the shot's initial speed (at least
  0.01 m/s), and 1 % of the count (at least 1).

A scene that ran on one side only, failed, or raised an error bit fails. Fewer than 5 repeats
or a file from more than one device is an error. Exit status 1 unless every scene agrees."""

from __future__ import annotations

import argparse
import json
import re
import statistics
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import destruction_score as ds  # noqa: E402

REPEATS = 5
SPEED_FLOOR = 0.005
SPEED_FLOOR_ABS = 0.01
COUNT_FLOOR = 0.01
COUNT_FLOOR_ABS = 1.0


def classes(lines: list[dict]) -> Counter:
    kind = ds.kind_of(lines[0], None)
    v0 = lines[0].get("shot_v0")
    return Counter(ds.classed(l, kind, v0, l) for l in lines)


def quantity(base: list[float], other: list[float], floor: float) -> dict:
    lo, hi = min(base), max(base)
    w = max(hi - lo, floor)
    m = statistics.median(other)
    return {"base": statistics.median(base), "base_range": [lo, hi], "other": m, "other_range": [min(other), max(other)], "allowed": [lo - w, hi + w], "agrees": lo - w <= m <= hi + w}


def scene(base: list[dict], other: list[dict]) -> dict:
    for side, lines in (("base", base), ("other", other)):
        why = "not run" if not lines else next((l["failed"] for l in lines if l.get("failed")), None) or next(filter(None, map(ds.raised, lines)), None)
        if why:
            return {"agrees": False, "why": f"{side}: {why}"}
        if len(lines) < REPEATS or not all(l.get("nudge") for l in lines):
            raise SystemExit(f"platform_agreement: {lines[0]['regime']}: {side} has {len(lines)} repeats (need {REPEATS}, with --nudge)")
    cb, co = classes(base), classes(other)
    s0 = ds.norm(base[0]["shot_v0"]) if base[0].get("shot_v0") else 0.0
    out = {"classes": {"base": dict(cb), "other": dict(co)}}
    same = cb.most_common(1)[0][0] in co and co.most_common(1)[0][0] in cb
    for key, name in (("ram", "exit_speed"), ("broken_bonds", "broken_bonds"), ("fragments", "fragments")):
        b, o = [l[key] for l in base], [l[key] for l in other]
        if any(x is None for x in b + o):
            same = same and all(x is None for x in b + o)
            continue
        floor = max(SPEED_FLOOR * s0, SPEED_FLOOR_ABS) if key == "ram" else max(COUNT_FLOOR * statistics.median(b), COUNT_FLOOR_ABS)
        out[name] = quantity(b, o, floor)
        same = same and out[name]["agrees"]
    return out | {"agrees": same}


def compare(base: list[dict], other: list[dict]) -> dict:
    b, o = ds.by_regime(base), ds.by_regime(other)
    scenes = {r: scene(b.get(r) or [], o.get(r) or []) for r in list(b) + [r for r in o if r not in b]}
    return {"base": ds.device_of("base", base), "other": ds.device_of("other", other), "agree": sum(s["agrees"] for s in scenes.values()), "scenes": scenes}


def markdown(r: dict) -> str:
    def cell(q):
        return "—" if q is None else f"{q['base']:.4g} ({q['base_range'][0]:.4g}..{q['base_range'][1]:.4g}) → {q['other']:.4g} ({q['other_range'][0]:.4g}..{q['other_range'][1]:.4g})" + ("" if q["agrees"] else " **outside**")

    out = [f"Base: {r['base']}. Other: {r['other']}. {r['agree']} of {len(r['scenes'])} scenes agree.", "", "| Scene | Agrees | Outcome | Exit m/s | Bonds | Fragments |", "|---|---|---|---|---|---|"]
    for name, s in r["scenes"].items():
        if "why" in s:
            out.append(f"| {name} | **no** | {s['why'][:100]} | | | |")
            continue
        c = s["classes"]
        words = lambda d: ", ".join(f"{k} ×{n}" for k, n in d.items())  # noqa: E731
        cls = words(c["base"]) if c["base"] == c["other"] else f"{words(c['base'])} → {words(c['other'])}"
        out.append(f"| {name} | {'yes' if s['agrees'] else '**no**'} | {cls} | {cell(s.get('exit_speed'))} | {cell(s.get('broken_bonds'))} | {cell(s.get('fragments'))} |")
    return "\n".join(out) + "\n"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--base", required=True, type=Path, nargs="+")
    ap.add_argument("--other", required=True, type=Path, nargs="+")
    ap.add_argument("--only", default=".", help="a regex of scenes")
    ap.add_argument("--md", type=Path)
    ap.add_argument("--json", type=Path)
    a = ap.parse_args(argv)
    r = compare(*([l for p in ps for l in ds.load_lines(p) if re.search(a.only, l["regime"])] for ps in (a.base, a.other)))
    md = markdown(r)
    sys.stdout.write(md)
    if a.md:
        a.md.write_text(md)
    if a.json:
        a.json.write_text(json.dumps(r, indent=1) + "\n")
    return 0 if r["agree"] == len(r["scenes"]) else 1


if __name__ == "__main__":
    sys.exit(main())
