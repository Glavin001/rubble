#!/usr/bin/env python3
"""The destruction scorecard: each real-time destruction model against the CPU reference,
scene by scene, in one markdown table and one JSON file.

    destruction_score.py --reference REF [REF ...] --run NAME=RUN.jsonl [--run ...] \
        --md OUT.md --json OUT.json [--kind REGIME=impact|standing ...]

Inputs (all `stress_bench` JSON lines, crates/stress-rubble/examples/stress_bench.rs):
- `--reference`: the reference's lines (`stress_bench --solver oracle`, or
  `stress_bench_oracle`): a `.jsonl` file, a `.json` record of `engine/tools/modal/cpu_run.py`
  bench runs (the line under `"line"`), or a directory of either.
- `--run NAME=FILE`: one real-time configuration's lines (`--solver fracture-gpu ...`), named
  NAME in the table. Repeatable. A line with `"failed"` scores 0 and is marked failed.

Per scene and configuration:
- outcome class, and whether it matches the reference's:
  - impact scenes (the shot starts at 1 m/s or more): **through** when the shot ended
    beyond every structure along its initial direction (`shot_depth` > 0: its centre past
    the structures' far side, each chunk bounded by its sphere where it started), else
    **stops**. Lines without `shot_depth` fall back to the shot's final velocity along its
    initial direction (`shot_v` on `shot_v0`) above max(5 % of its initial speed, 2 m/s),
    and lines without the vectors (older benches) to its exit speed `ram` (a ball that
    rebounds fast then counts as through): each less exact than the one before.
  - standing scenes (no shot, `shot_v0` null, or one at rest, such as a weight set on a
    plate; a line with no `shot_v0` at all needs `--kind`):
    **breaks** when at least one bond broke, else **stands**. (Not "collapse": a single
    cracked bond counts as breaking; the scenes so far either keep every bond or lose a
    load-bearing set.)
- exit-speed error: the shot's exit speed minus the reference's (m/s);
- bonds and fragments: log2((x + 1) / (x_ref + 1)) (0: the same; +1: twice the
  reference's; the +1 keeps a scene with no breaks finite);
- frame time when present: median, p95 (nearest rank) and worst over every frame of every
  repeat, and the worst after the first 5 frames (the first frames include pipeline
  creation).

Summary scores per configuration, 0 to 100, the mean over its scenes of that kind (a scene
the configuration lacks or failed scores 0):
- impact scene: 100 x (0.5 x class match + 0.25 x max(0, 1 - |exit-speed error| / initial
  speed) + 0.25 x max(0, 1 - |log2 bonds ratio| / 3));
- standing scene: 100 x (0.5 x class match + 0.5 x max(0, 1 - |log2 bonds ratio| / 3)).
A bond count 8 times off (or 1/8) gets no bond credit. Fragments and frame time are shown
but not scored. The formula is fixed here, not fitted to any model.
"""

import argparse
import json
import math
import statistics
import sys
from pathlib import Path

IMPACT_SPEED = 1.0  # m/s: a shot starting at least this fast makes the scene an impact
THROUGH_FRACTION = 0.05  # of the initial speed
THROUGH_FLOOR = 2.0  # m/s
BOND_SPAN = 3.0  # log2 units: |ratio| of 8 gets no bond credit
WARMUP = 5  # frames left out of "worst after warm-up"


def load_lines(path: Path) -> list[dict]:
    """Every bench line in `path` (a .jsonl, a cpu_run record .json, or a directory)."""
    if path.is_dir():
        out = []
        for p in sorted(path.iterdir()):
            if p.suffix in (".json", ".jsonl"):
                out += load_lines(p)
        return out
    text = path.read_text()
    if path.suffix == ".json":
        record = json.loads(text)
        if "line" not in record:
            raise SystemExit(f"destruction_score: {path}: not a cpu_run bench record (no 'line')")
        return [record["line"]]
    return [json.loads(l) for l in text.splitlines() if l.strip().startswith("{")]


def by_regime(lines: list[dict]) -> dict[str, list[dict]]:
    out: dict[str, list[dict]] = {}
    for l in lines:
        out.setdefault(l["regime"], []).append(l)
    return out


def norm(v) -> float:
    return math.sqrt(sum(x * x for x in v))


def kind_of(ref: dict, override: str | None) -> str:
    if override:
        return override
    if "shot_v0" in ref and ref["shot_v0"] is None:
        return "standing"  # no shot at all
    v0 = ref.get("shot_v0")
    if v0 is None:
        raise SystemExit(f"destruction_score: {ref['regime']}: the reference line has no shot_v0; pass --kind {ref['regime']}=impact|standing")
    return "impact" if norm(v0) >= IMPACT_SPEED else "standing"


def forward_speed(line: dict, v0) -> float:
    """The shot's final velocity along its initial direction (or its exit speed)."""
    v, s0 = line.get("shot_v"), norm(v0) if v0 else 0.0
    if v is None or s0 == 0.0:
        return line["ram"]
    return sum(a * b for a, b in zip(v, v0)) / s0


def outcome(line: dict, kind: str, v0) -> str:
    if kind == "impact" and line.get("shot_depth") is not None:
        return "through" if line["shot_depth"] > 0 else "stops"
    if kind == "impact":
        s0 = norm(v0) if v0 else 0.0
        return "through" if forward_speed(line, v0) > max(THROUGH_FRACTION * s0, THROUGH_FLOOR) else "stops"
    return "breaks" if line["broken_bonds"] >= 1 else "stands"


def log2_ratio(x: float, ref: float) -> float:
    return math.log2((x + 1.0) / (ref + 1.0))


def nearest_rank(xs: list[float], q: float) -> float:
    xs = sorted(xs)
    return xs[max(0, math.ceil(q * len(xs)) - 1)]


def frame_stats(lines: list[dict]) -> dict | None:
    runs = [l.get("frame_ms") or [] for l in lines]
    frames = [x for r in runs for x in r]
    if not frames:
        return None
    later = [x for r in runs for x in r[WARMUP:]]
    return {
        "frames": len(frames),
        "median_ms": statistics.median(frames),
        "p95_ms": nearest_rank(frames, 0.95),
        "worst_ms": max(frames),
        "worst_after_warmup_ms": max(later) if later else None,
    }


def score_scene(kind: str, match: bool, speed_err: float, s0: float, bonds_log2: float) -> float:
    bonds = max(0.0, 1.0 - abs(bonds_log2) / BOND_SPAN)
    if kind == "impact":
        speed = max(0.0, 1.0 - abs(speed_err) / s0) if s0 > 0 else 0.0
        return 100.0 * (0.5 * match + 0.25 * speed + 0.25 * bonds)
    return 100.0 * (0.5 * match + 0.5 * bonds)


def score(reference: list[dict], runs: dict[str, list[dict]], kinds: dict[str, str]) -> dict:
    refs = by_regime([l for l in reference if "failed" not in l])
    scenes = []
    for regime, rlines in refs.items():
        ref = rlines[0]
        kind = kind_of(ref, kinds.get(regime))
        v0 = ref.get("shot_v0")
        s0 = norm(v0) if v0 else 0.0
        scene = {
            "regime": regime,
            "kind": kind,
            "initial_speed": s0,
            "reference": {"outcome": outcome(ref, kind, v0), "exit_speed": ref["ram"], "broken_bonds": ref["broken_bonds"], "fragments": ref["fragments"], "digest": ref.get("digest"), "frames": frame_stats(rlines)},
            "configs": {},
        }
        for name, lines in runs.items():
            mine = by_regime(lines).get(regime)
            if not mine:
                scene["configs"][name] = {"missing": True, "score": 0.0}
                continue
            first = mine[0]
            if "failed" in first:
                scene["configs"][name] = {"failed": first["failed"], "score": 0.0}
                continue
            got = outcome(first, kind, v0)
            err = first["ram"] - ref["ram"]
            bonds = log2_ratio(first["broken_bonds"], ref["broken_bonds"])
            digests = sorted({l.get("digest") for l in mine if "failed" not in l})
            scene["configs"][name] = {
                "outcome": got,
                "match": got == scene["reference"]["outcome"],
                "exit_speed": first["ram"],
                "exit_speed_error": err,
                "broken_bonds": first["broken_bonds"],
                "bonds_log2": bonds,
                "fragments": first["fragments"],
                "fragments_log2": log2_ratio(first["fragments"], ref["fragments"]),
                "frames": frame_stats(mine),
                "repeats": len(mine),
                "repeats_agree": len(digests) <= 1,
                "score": score_scene(kind, got == scene["reference"]["outcome"], err, s0, bonds),
            }
        scenes.append(scene)
    # The scenes in the first run's order (the bench's set order), then the rest.
    order = [l["regime"] for lines in list(runs.values())[:1] for l in lines]
    scenes.sort(key=lambda s: order.index(s["regime"]) if s["regime"] in order else len(order))
    summary = {}
    for name in runs:
        summary[name] = {}
        for kind in ("standing", "impact"):
            xs = [s["configs"][name]["score"] for s in scenes if s["kind"] == kind]
            summary[name][kind] = {"score": sum(xs) / len(xs) if xs else None, "scenes": len(xs), "matches": sum(1 for s in scenes if s["kind"] == kind and s["configs"][name].get("match"))}
    return {"scenes": scenes, "summary": summary}


def fmt(x, digits=1):
    return "—" if x is None else f"{x:.{digits}f}"


def markdown(result: dict) -> str:
    names = list(result["summary"])
    out = ["| Scene | Model | Outcome | Exit m/s (error) | Bonds (log2) | Fragments (log2) | Frame ms median / p95 / worst after 5 | Score |", "|---|---|---|---|---|---|---|---|"]
    for s in result["scenes"]:
        r = s["reference"]
        exit_ref = fmt(r["exit_speed"]) if s["kind"] == "impact" else "—"
        rf = r["frames"]
        frames = f"{fmt(rf['median_ms'])} / {fmt(rf['p95_ms'])} / {fmt(rf['worst_after_warmup_ms'])}" if rf else "—"
        out.append(f"| {s['regime']} ({s['kind']}, {fmt(s['initial_speed'], 0)} m/s) | reference | {r['outcome']} | {exit_ref} | {r['broken_bonds']:.0f} | {r['fragments']:.0f} | {frames} | |")
        for n in names:
            c = s["configs"][n]
            if c.get("missing") or c.get("failed"):
                why = "not run" if c.get("missing") else f"failed: {c['failed'][:80]}"
                out.append(f"| | {n} | {why} | | | | | 0 |")
                continue
            mark = c["outcome"] if c["match"] else f"**{c['outcome']}**"
            exit_ = f"{fmt(c['exit_speed'])} ({c['exit_speed_error']:+.1f})" if s["kind"] == "impact" else "—"
            f = c["frames"]
            frames = f"{fmt(f['median_ms'])} / {fmt(f['p95_ms'])} / {fmt(f['worst_after_warmup_ms'])}" if f else "—"
            note = "" if c["repeats_agree"] else " (repeats differ)"
            out.append(f"| | {n} | {mark}{note} | {exit_} | {c['broken_bonds']:.0f} ({c['bonds_log2']:+.2f}) | {c['fragments']:.0f} ({c['fragments_log2']:+.2f}) | {frames} | {c['score']:.0f} |")
    out += ["", "| Model | Standing-load score | Impact score |", "|---|---|---|"]
    for n in names:
        sm = result["summary"][n]
        cell = lambda k: f"{fmt(sm[k]['score'], 0)} ({sm[k]['matches']}/{sm[k]['scenes']} outcomes)" if sm[k]["scenes"] else "—"
        out.append(f"| {n} | {cell('standing')} | {cell('impact')} |")
    return "\n".join(out) + "\n"


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--reference", nargs="+", required=True, type=Path)
    ap.add_argument("--run", action="append", required=True, help="NAME=FILE")
    ap.add_argument("--kind", action="append", default=[], help="REGIME=impact|standing")
    ap.add_argument("--md", type=Path)
    ap.add_argument("--json", type=Path)
    a = ap.parse_args(argv)
    reference = [l for p in a.reference for l in load_lines(p)]
    runs = {}
    for item in a.run:
        name, _, path = item.partition("=")
        if not path:
            raise SystemExit(f"destruction_score: --run {item}: NAME=FILE")
        runs[name] = load_lines(Path(path))
    kinds = dict(k.split("=", 1) for k in a.kind)
    result = score(reference, runs, kinds)
    md = markdown(result)
    if a.md:
        a.md.write_text(md)
    else:
        sys.stdout.write(md)
    if a.json:
        a.json.write_text(json.dumps(result, indent=1) + "\n")


if __name__ == "__main__":
    main()
