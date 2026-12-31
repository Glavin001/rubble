"""Plain-assert checks of destruction_score.py on a small committed fixture (CPU only).

    python3 -I engine/stress-oracle/scripts/test_destruction_score.py

Each expected number is worked out by hand from the formulas in destruction_score.py's
docstring (comments below), not recorded from a run.
"""

import json
import math
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.dont_write_bytecode = True
sys.path.insert(0, str(HERE))
import destruction_score as ds  # noqa: E402

FIX = HERE / "fixtures" / "destruction_score"


def close(a, b, tol=1e-9):
    assert math.isclose(a, b, abs_tol=tol), (a, b)


def main():
    ref = ds.load_lines(FIX / "reference.jsonl")
    runs = {"a": ds.load_lines(FIX / "model_a.jsonl")}
    # The idle line has no shot vectors: without --kind the scorer refuses it.
    try:
        ds.score(ref, runs, {})
        raise AssertionError("expected a refusal for a reference line without shot_v0")
    except SystemExit as e:
        assert "idle" in str(e)
    # shot_v0 null (no shot in the scene): standing without --kind.
    assert ds.kind_of({"regime": "x", "shot_v0": None}, None) == "standing"
    r = ds.score(ref, runs, {"idle": "standing"})
    s = {x["regime"]: x for x in r["scenes"]}

    # shot: 100 m/s; reference forward 40 > max(5, 2): through. a: forward 20, through.
    shot = s["shot"]
    assert shot["kind"] == "impact" and shot["reference"]["outcome"] == "through"
    a = shot["configs"]["a"]
    assert a["outcome"] == "through" and a["match"]
    close(a["exit_speed_error"], -20.0)
    close(a["bonds_log2"], 1.0)  # (127 + 1) / (63 + 1) = 2
    # 100 x (0.5 + 0.25 x (1 - 20/100) + 0.25 x (1 - 1/3))
    close(a["score"], 100 * (0.5 + 0.25 * 0.8 + 0.25 * (2 / 3)))
    assert a["repeats"] == 2 and not a["repeats_agree"]  # digests a1, a2
    # 20 frames pooled: sorted 1,1,2,2,...,9,9,10,50,60.
    f = a["frames"]
    assert f["frames"] == 20
    close(f["median_ms"], 5.5)
    close(f["p95_ms"], 50.0)  # nearest rank 19 of 20
    close(f["worst_ms"], 60.0)
    close(f["worst_after_warmup_ms"], 10.0)

    # bounce: both rebound (negative forward speed): stops. The exit speed 15 alone would
    # read as through; the vectors decide.
    b = s["bounce"]["configs"]["a"]
    assert s["bounce"]["reference"]["outcome"] == "stops" and b["outcome"] == "stops" and b["match"]
    close(b["score"], 100 * (0.5 + 0.25 * (1 - 12 / 20) + 0.25 * 1.0))

    # plate: standing (the weight starts at rest). Reference breaks 3 bonds; a breaks none.
    p = s["plate"]
    assert p["kind"] == "standing" and p["reference"]["outcome"] == "breaks"
    pa = p["configs"]["a"]
    assert pa["outcome"] == "stands" and not pa["match"]
    close(pa["bonds_log2"], -2.0)  # 1 / 4
    close(pa["score"], 100 * 0.5 * (1 - 2 / 3))

    # idle: a failed line scores 0.
    i = s["idle"]["configs"]["a"]
    assert i["failed"].startswith("frame") and i["score"] == 0.0

    sm = r["summary"]["a"]
    close(sm["impact"]["score"], (shot["configs"]["a"]["score"] + b["score"]) / 2)
    assert sm["impact"]["matches"] == 2 and sm["impact"]["scenes"] == 2
    close(sm["standing"]["score"], pa["score"] / 2)
    assert sm["standing"]["matches"] == 0 and sm["standing"]["scenes"] == 2
    # Frame time: only "shot" has frames after the first 5 (6..10 and 5..10 over its two
    # repeats, worst 10 ms): one timed scene, past 120 Hz (8.33 ms), not 60 Hz (16.7 ms);
    # the fixture has no frame_dt, so no scene counts against its own frame.
    fr = sm["frames"]
    close(fr["steady_worst_ms"], 10.0)
    assert fr["steady_worst_scene"] == "shot" and fr["scenes_timed"] == 1
    assert (fr["over_120hz"], fr["over_60hz"], fr["over_own_frame"]) == (1, 0, 0)
    # A scene at 1 ms frames counts against its own frame past 1 ms.
    one = {"regime": "x", "frame_dt": 1e-3, "configs": {"m": {"frames": {"worst_after_warmup_ms": 1.5}}}}
    sixty = {"regime": "y", "frame_dt": 1 / 60, "configs": {"m": {"frames": {"worst_after_warmup_ms": 9.0}}}}
    f2 = ds.frame_summary([one, sixty], "m")
    assert (f2["over_120hz"], f2["over_60hz"], f2["over_own_frame"], f2["steady_worst_scene"]) == (1, 0, 1, "y")

    # shot_depth decides when present: beyond the structures is through, whatever the speed.
    assert ds.outcome({"shot_depth": 0.3, "ram": 1.0, "broken_bonds": 9}, "impact", [0, 250, 0]) == "through"
    assert ds.outcome({"shot_depth": -0.1, "ram": 90.0, "shot_v": [0, 90, 0], "broken_bonds": 9}, "impact", [0, 250, 0]) == "stops"
    # Without the vectors, the exit speed: 15 > max(1, 2) reads as through.
    assert ds.outcome({"ram": 15.0, "broken_bonds": 0}, "impact", [0, 20, 0]) == "through"

    # The damage class: with one on both lines the class is the pair, and both must match;
    # with one on either side only, passage alone (older lines carry none).
    holed = {"shot_depth": 0.5, "ram": 30.0, "broken_bonds": 40, "damage": {"class": "holed"}}
    toppled = dict(holed, damage={"class": "toppled"})
    bare = {k: v for k, v in holed.items() if k != "damage"}
    v0 = [0, 40, 0]
    assert ds.classed(holed, "impact", v0, toppled) == "through, holed"
    assert ds.classed(toppled, "impact", v0, holed) == "through, toppled"
    assert ds.classed(holed, "impact", v0, bare) == "through" and ds.classed(bare, "impact", v0, holed) == "through"
    assert ds.classed({"broken_bonds": 1, "damage": {"class": "held"}}, "standing", None, {"damage": {"class": "held"}}) == "breaks"
    # Scored: the same passage, another damage class, is a class miss (0 of the 50); the
    # same damage class with the same speed and bonds is 100.
    rl = dict(toppled, regime="ram", shot_v0=v0, fragments=3)
    run = dict(holed, regime="ram", fragments=3)
    r2 = ds.score([rl], {"m": [run], "n": [dict(run, damage={"class": "toppled"})], "o": [dict(run, damage=None)]}, {})
    c = r2["scenes"][0]["configs"]
    assert r2["scenes"][0]["reference"]["damage"] == "toppled"
    assert c["m"]["outcome"] == "through, holed" and not c["m"]["match"]
    close(c["m"]["score"], 100 * (0.25 + 0.25))
    assert c["n"]["match"] and c["n"]["score"] == 100.0
    # A line without a class (None): passage alone, so it matches.
    assert c["o"]["outcome"] == "through" and c["o"]["match"]
    md = ds.markdown(r2)
    assert "| reference | through, toppled |" in md and "**through, holed**" in md, md

    # The command line, and a cpu_run bench record as the reference.
    with tempfile.TemporaryDirectory() as d:
        d = Path(d)
        recs = d / "ref"
        recs.mkdir()
        for line in ref:
            (recs / f"{line['regime']}.json").write_text(json.dumps({"regime": line["regime"], "line": line}))
        ds.main(["--reference", str(recs), "--run", f"a={FIX / 'model_a.jsonl'}", "--kind", "idle=standing", "--md", str(d / "o.md"), "--json", str(d / "o.json")])
        md = (d / "o.md").read_text()
        assert "| a | 8 (0/2 outcomes) | 86 (2/2 outcomes) |" in md, md
        assert "| a | 8 (0/2 outcomes) | 86 (2/2 outcomes) | 10.0 (shot) | 1 / 0 / 0 of 1 |" in md, md
        assert "**stands**" in md and "failed: frame: out of contacts" in md
        close(json.loads((d / "o.json").read_text())["summary"]["a"]["impact"]["score"], sm["impact"]["score"])
    # Lost supports: the reference collapses (chunks 3, 4, 5 down, half of them 0.15 s after
    # the event at 0.05 s) with 10 bonds; frame 1 ms. Timing by the half, not the onset.
    lost = lambda fallen, onset, first, broken: {"regime": "loss", "shot_v0": None, "frame_dt": 1e-3, "ram": 0.0, "broken_bonds": broken, "fragments": 2, "lost": {"event_s": 0.05, "fallen": fallen, "fall_onset_s": None if onset is None else onset - 0.01, "fall_half_s": onset, "first_break_s": first, "fallen_mass_fraction": 0.3}}
    rl = lost([3, 4, 5], 0.20, 0.06, 10)
    runs = {
        "same": [lost([3, 4, 5], 0.20, 0.06, 10)],
        # Two of the three and one more: Jaccard 2 / 4; half down 0.35 s after: log2(0.351 / 0.151).
        "late": [lost([3, 4, 9], 0.40, 0.06, 40)],
        # Cracks, nothing falls: class wrong, extent 0; timing by the first break would not
        # apply (the reference collapses): first breaks 0.05 against 0.01 s after the event.
        "hangs": [lost([], None, 0.10, 4)],
        "stands": [lost([], None, None, 0)],
    }
    r3 = ds.score([rl], runs, {})
    sc = r3["scenes"][0]
    assert sc["kind"] == "lost" and sc["reference"]["outcome"] == "collapses"
    c = sc["configs"]
    assert c["same"]["match"] and c["same"]["score"] == 100.0
    assert c["late"]["match"]
    close(c["late"]["lost"]["extent"], 0.5)
    close(c["late"]["lost"]["timing"], 1 - abs(math.log2(0.351 / 0.151)) / 2)
    close(c["late"]["score"], 100 * (0.5 + 0.25 * 0.5 + 0.25 * (1 - math.log2(0.351 / 0.151) / 2)))
    assert c["hangs"]["outcome"] == "cracks" and not c["hangs"]["match"]
    # Neither collapses on both sides: timed by the first break, 0.05 against 0.01 s.
    assert c["hangs"]["lost"]["timed_by"] == "first break"
    close(c["hangs"]["lost"]["timing"], max(0.0, 1 - abs(math.log2(0.051 / 0.011)) / 2))
    close(c["hangs"]["score"], 100 * 0.25 * c["hangs"]["lost"]["timing"])
    # Stands: no break where the reference broke: timing 0.
    assert c["stands"]["outcome"] == "stands" and c["stands"]["score"] == 0.0
    sm3 = r3["summary"]["late"]["lost"]
    assert sm3["scenes"] == 1 and sm3["matches"] == 1
    md = ds.markdown(r3)
    assert "Lost-support score" in md and "collapses (3 fallen, 30 % of the mass; down at +0.150 s) (first break +0.010 s)" in md, md
    assert "| hangs | **cracks** (first break +0.050 s)" in md, md
    # A run whose fracture raised an error bit finished, and still scores nothing.
    bad = ds.score([rl], {"overflowed": [{**runs["same"][0], "profile": {"error": 512}}]}, {})["scenes"][0]["configs"]["overflowed"]
    assert bad == {"failed": "error bits 512", "score": 0.0}, bad
    print("test_destruction_score: ok")


if __name__ == "__main__":
    main()
