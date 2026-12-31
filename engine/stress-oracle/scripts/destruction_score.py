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
  NAME in the table. Repeatable. A line with `"failed"`, or a fracture that raised an
  error bit (`profile.error`), scores 0 and is marked failed.

Per scene and configuration:
- outcome class, and whether it matches the reference's:
  - impact scenes (the shot starts at 1 m/s or more): **through** when the shot ended
    beyond every structure along its initial direction (`shot_depth` > 0: its centre past
    the structures' far side, each chunk bounded by its sphere where it started), else
    **stops**. Lines without `shot_depth` fall back to the shot's final velocity along its
    initial direction (`shot_v` on `shot_v0`) above max(5 % of its initial speed, 2 m/s),
    and lines without the vectors (older benches) to its exit speed `ram` (a ball that
    rebounds fast then counts as through): each less exact than the one before.
    With a damage class on both lines (`damage.class`: held / holed / toppled per
    structure, joined by "+": crates/stress-rubble/src/bench_sets.rs `damage`, one function
    for the reference and the fracture world), the class is the pair, "through, holed",
    and both must match; a line without one (older benches) is classed by passage alone.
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

- lost-support scenes (the reference line carries a `lost` record: `stress_bench --set
  lost_supports`, crates/stress-rubble/src/lost_supports.rs, one function for the
  reference's chunks and the fracture world's): **collapses** when a chunk ended at least
  `fall_m` (0.1 m) below where it started, else **cracks** when a bond broke (a removal's
  own cut bonds are not counted, as the reference does not count them), else **stands**;
  its extent: the fallen chunks; its timing: from the scene's first event (0 without one)
  to the fall (`fall_half_s`: when half the chunks that end fallen were down `fall_m`; not
  the first chunk's, which a single chip knocked loose decides), or, when not both sides
  collapse, to the first break.

Summary scores per configuration, 0 to 100, the mean over its scenes of that kind (a scene
the configuration lacks or failed scores 0):
- impact scene: 100 x (0.5 x class match + 0.25 x max(0, 1 - |exit-speed error| / initial
  speed) + 0.25 x max(0, 1 - |log2 bonds ratio| / 3));
- standing scene: 100 x (0.5 x class match + 0.5 x max(0, 1 - |log2 bonds ratio| / 3));
- lost-support scene: 100 x (0.5 x class match + 0.25 x the fallen sets' Jaccard index (1
  when both are empty) + 0.25 x timing), timing max(0, 1 - |log2((t + dt) / (t_ref + dt))| /
  2) with t the time from the first event and dt the scene's frame (a factor of 4 gets no
  credit), 1 when neither side has the time, 0 when one side has it and the other not.
A bond count 8 times off (or 1/8) gets no bond credit. Fragments and frame time are shown
but not scored. The formula is fixed here, not fitted to any model.

Frame time per configuration (shown, not scored): its steady frame, the largest "worst after
the first 5 frames" over its scenes, and how many scenes' steady frame exceeds 8.33 ms
(120 Hz), 16.7 ms (60 Hz) and the scene's own frame (`frame_dt`; a scene stepped at
1 ms frames is real time only under 1 ms).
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
TIME_SPAN = 2.0  # log2 units: a lost-support time 4 times off gets no timing credit
WARMUP = 5  # frames left out of "worst after warm-up"
HZ120_MS = 1000.0 / 120.0
HZ60_MS = 1000.0 / 60.0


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
    if ref.get("lost") is not None:
        return "lost"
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


def lost_class(line: dict) -> str:
    lost = line.get("lost") or {}
    if lost.get("fallen"):
        return "collapses"
    return "cracks" if line["broken_bonds"] >= 1 else "stands"


def lost_time(line: dict, collapse: bool) -> float | None:
    """Seconds from the scene's first event to the fall (`collapse`: half the fallen chunks
    down) or to the first break, None without one."""
    lost = line.get("lost") or {}
    t = lost.get("fall_half_s") if collapse else lost.get("first_break_s")
    if t is None:
        return None
    return t - (lost.get("event_s") or 0.0)


def lost_scores(line: dict, ref: dict, dt: float) -> dict:
    """The lost-support scene's extent and timing credits (0 to 1) and their inputs."""
    mine, theirs = set((line.get("lost") or {}).get("fallen") or []), set((ref.get("lost") or {}).get("fallen") or [])
    union = mine | theirs
    extent = 1.0 if not union else len(mine & theirs) / len(union)
    collapse = lost_class(line) == "collapses" and lost_class(ref) == "collapses"
    t, t_ref = lost_time(line, collapse), lost_time(ref, collapse)
    if t is None and t_ref is None:
        timing = 1.0
    elif t is None or t_ref is None:
        timing = 0.0
    else:
        timing = max(0.0, 1.0 - abs(math.log2((max(t, 0.0) + dt) / (max(t_ref, 0.0) + dt))) / TIME_SPAN)
    return {"extent": extent, "timing": timing, "time": t, "reference_time": t_ref, "timed_by": "fall" if collapse else "first break"}


def outcome(line: dict, kind: str, v0) -> str:
    if kind == "lost":
        return lost_class(line)
    if kind == "impact" and line.get("shot_depth") is not None:
        return "through" if line["shot_depth"] > 0 else "stops"
    if kind == "impact":
        s0 = norm(v0) if v0 else 0.0
        return "through" if forward_speed(line, v0) > max(THROUGH_FRACTION * s0, THROUGH_FLOOR) else "stops"
    return "breaks" if line["broken_bonds"] >= 1 else "stands"


def damage_class(line: dict) -> str | None:
    """The line's damage class (held / holed / toppled per structure), if it has one."""
    return (line.get("damage") or {}).get("class")


def classed(line: dict, kind: str, v0, ref: dict) -> str:
    """The outcome class: passage (through / stops, or breaks / stands), and for an impact
    with a damage class on both `line` and the reference `ref`, the pair."""
    passage = outcome(line, kind, v0)
    if kind == "impact" and damage_class(line) and damage_class(ref):
        return f"{passage}, {damage_class(line)}"
    return passage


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


def score_scene(kind: str, match: bool, speed_err: float, s0: float, bonds_log2: float, lost: dict | None = None) -> float:
    if kind == "lost":
        return 100.0 * (0.5 * match + 0.25 * lost["extent"] + 0.25 * lost["timing"])
    bonds = max(0.0, 1.0 - abs(bonds_log2) / BOND_SPAN)
    if kind == "impact":
        speed = max(0.0, 1.0 - abs(speed_err) / s0) if s0 > 0 else 0.0
        return 100.0 * (0.5 * match + 0.25 * speed + 0.25 * bonds)
    return 100.0 * (0.5 * match + 0.5 * bonds)


def raised(line: dict) -> str | None:
    """Why a run that finished still says nothing: the fracture's error bits (`Counters::error`:
    something did not fit and was left undone)."""
    bits = (line.get("profile") or {}).get("error") if isinstance(line.get("profile"), dict) else None
    return f"error bits {bits}" if bits else None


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
            "frame_dt": ref.get("frame_dt"),
            "reference": {"lost": ({"fallen": len(ref["lost"].get("fallen") or []), "fallen_mass_fraction": ref["lost"].get("fallen_mass_fraction"), "fall": lost_time(ref, True), "first_break": lost_time(ref, False)} if kind == "lost" else None), "outcome": outcome(ref, kind, v0), "damage": damage_class(ref), "exit_speed": ref["ram"], "broken_bonds": ref["broken_bonds"], "fragments": ref["fragments"], "digest": ref.get("digest"), "frames": frame_stats(rlines)},
            "configs": {},
        }
        for name, lines in runs.items():
            mine = by_regime(lines).get(regime)
            if not mine:
                scene["configs"][name] = {"missing": True, "score": 0.0}
                continue
            first = mine[0]
            failed = first.get("failed") or raised(first)
            if failed:
                scene["configs"][name] = {"failed": failed, "score": 0.0}
                continue
            got = classed(first, kind, v0, ref)
            want = classed(ref, kind, v0, first)
            lost = lost_scores(first, ref, ref.get("frame_dt") or 1.0 / 60.0) if kind == "lost" else None
            err = first["ram"] - ref["ram"]
            bonds = log2_ratio(first["broken_bonds"], ref["broken_bonds"])
            digests = sorted({l.get("digest") for l in mine if "failed" not in l})
            scene["configs"][name] = {
                "outcome": got,
                "match": got == want,
                "reference_outcome": want,
                "exit_speed": first["ram"],
                "exit_speed_error": err,
                "broken_bonds": first["broken_bonds"],
                "bonds_log2": bonds,
                "fragments": first["fragments"],
                "fragments_log2": log2_ratio(first["fragments"], ref["fragments"]),
                "frames": frame_stats(mine),
                "repeats": len(mine),
                "repeats_agree": len(digests) <= 1,
                "score": score_scene(kind, got == want, err, s0, bonds, lost),
            }
            if lost is not None:
                scene["configs"][name]["lost"] = lost | {"fallen": len((first.get("lost") or {}).get("fallen") or []), "fallen_mass_fraction": (first.get("lost") or {}).get("fallen_mass_fraction")}
        scenes.append(scene)
    # The scenes in the first run's order (the bench's set order), then the rest.
    order = [l["regime"] for lines in list(runs.values())[:1] for l in lines]
    scenes.sort(key=lambda s: order.index(s["regime"]) if s["regime"] in order else len(order))
    summary = {}
    for name in runs:
        summary[name] = {}
        for kind in ("standing", "impact", "lost"):
            xs = [s["configs"][name]["score"] for s in scenes if s["kind"] == kind]
            summary[name][kind] = {"score": sum(xs) / len(xs) if xs else None, "scenes": len(xs), "matches": sum(1 for s in scenes if s["kind"] == kind and s["configs"][name].get("match"))}
        summary[name]["frames"] = frame_summary(scenes, name)
        summary[name]["device"] = device_of(name, runs[name])
    return {"scenes": scenes, "summary": summary}


def device_of(name: str, lines: list[dict]) -> str:
    """What `name` ran on (`stress_bench`'s `adapter`). One run is one device: a score never
    mixes a GPU's scenes with a software renderer's."""
    devices = sorted({l.get("adapter") or "not recorded" for l in lines})
    if len(devices) > 1:
        raise SystemExit(f"destruction_score: {name} ran on more than one device: {', '.join(devices)}")
    return devices[0] if devices else "not recorded"


def frame_summary(scenes: list[dict], name: str) -> dict:
    """`name`'s steady frame over the scenes (worst after warm-up), and the scenes past
    120 Hz, 60 Hz and their own frame."""
    steady = []
    for s in scenes:
        f = (s["configs"][name].get("frames") or {}).get("worst_after_warmup_ms")
        if f is not None:
            steady.append((f, s["regime"], s.get("frame_dt")))
    worst = max(steady) if steady else None
    return {
        "steady_worst_ms": worst[0] if worst else None,
        "steady_worst_scene": worst[1] if worst else None,
        "scenes_timed": len(steady),
        "over_120hz": sum(1 for f, _, _ in steady if f > HZ120_MS),
        "over_60hz": sum(1 for f, _, _ in steady if f > HZ60_MS),
        "over_own_frame": sum(1 for f, _, dt in steady if dt and f > 1000.0 * dt),
    }


def fmt(x, digits=1):
    return "—" if x is None else f"{x:.{digits}f}"


def lost_note(fallen: int, fraction, onset, first_break) -> str:
    """A lost-support outcome's extent and timing for the table."""
    out = f" ({fallen} fallen, {100 * (fraction or 0.0):.0f} % of the mass" if fallen else ""
    if onset is not None:
        out += f"; down at +{onset:.3f} s)"
    elif out:
        out += ")"
    if first_break is not None:
        out += f" (first break +{first_break:.3f} s)"
    return out


def markdown(result: dict) -> str:
    names = list(result["summary"])
    out = ["| Scene | Model | Outcome | Exit m/s (error) | Bonds (log2) | Fragments (log2) | Frame ms median / p95 / worst after 5 | Score |", "|---|---|---|---|---|---|---|---|"]
    for s in result["scenes"]:
        r = s["reference"]
        exit_ref = fmt(r["exit_speed"]) if s["kind"] == "impact" else "—"
        rf = r["frames"]
        frames = f"{fmt(rf['median_ms'])} / {fmt(rf['p95_ms'])} / {fmt(rf['worst_after_warmup_ms'])}" if rf else "—"
        dt = s.get("frame_dt")
        frame = f", {fmt(1000 * dt, 0)} ms frames" if dt and abs(dt - 1 / 60) > 1e-9 else ""
        rclass = f"{r['outcome']}, {r['damage']}" if r.get("damage") else r["outcome"]
        if s["kind"] == "lost":
            rl = r["lost"]
            rclass += lost_note(rl["fallen"], rl["fallen_mass_fraction"], rl["fall"], rl["first_break"])
        out.append(f"| {s['regime']} ({s['kind']}, {fmt(s['initial_speed'], 0)} m/s{frame}) | reference | {rclass} | {exit_ref} | {r['broken_bonds']:.0f} | {r['fragments']:.0f} | {frames} | |")
        for n in names:
            c = s["configs"][n]
            if c.get("missing") or c.get("failed"):
                why = "not run" if c.get("missing") else f"failed: {c['failed'][:80]}"
                out.append(f"| | {n} | {why} | | | | | 0 |")
                continue
            mark = c["outcome"] if c["match"] else f"**{c['outcome']}**"
            if s["kind"] == "lost":
                cl = c["lost"]
                mark += lost_note(cl["fallen"], cl["fallen_mass_fraction"], cl["time"] if cl["timed_by"] == "fall" else None, cl["time"] if cl["timed_by"] == "first break" else None)
            exit_ = f"{fmt(c['exit_speed'])} ({c['exit_speed_error']:+.1f})" if s["kind"] == "impact" else "—"
            f = c["frames"]
            frames = f"{fmt(f['median_ms'])} / {fmt(f['p95_ms'])} / {fmt(f['worst_after_warmup_ms'])}" if f else "—"
            note = "" if c["repeats_agree"] else " (repeats differ)"
            out.append(f"| | {n} | {mark}{note} | {exit_} | {c['broken_bonds']:.0f} ({c['bonds_log2']:+.2f}) | {c['fragments']:.0f} ({c['fragments_log2']:+.2f}) | {frames} | {c['score']:.0f} |")
    lost_on = any(s["kind"] == "lost" for s in result["scenes"])
    head = "| Model | Standing-load score | Impact score |" + (" Lost-support score |" if lost_on else "") + " Steady frame ms, worst (scene) | Scenes over 8.3 / 16.7 ms / own frame | Device |"
    out += ["", head, "|---|---|---|" + ("---|" if lost_on else "") + "---|---|---|"]
    for n in names:
        sm = result["summary"][n]
        cell = lambda k: f"{fmt(sm[k]['score'], 0)} ({sm[k]['matches']}/{sm[k]['scenes']} outcomes)" if sm[k]["scenes"] else "—"
        fr = sm["frames"]
        steady = f"{fmt(fr['steady_worst_ms'])} ({fr['steady_worst_scene']})" if fr["steady_worst_ms"] is not None else "—"
        lost = f" {cell('lost')} |" if lost_on else ""
        out.append(f"| {n} | {cell('standing')} | {cell('impact')} |{lost} {steady} | {fr['over_120hz']} / {fr['over_60hz']} / {fr['over_own_frame']} of {fr['scenes_timed']} | {sm['device']} |")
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
