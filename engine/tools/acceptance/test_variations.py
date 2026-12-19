"""Exercise both sides of each contract. These inputs challenge graders only."""
from math import inf, nextafter
from pathlib import Path
import unittest

from contracts import CHECKS, validate
from cpu import LIMITS, TESTS
from replay import COMPONENTS
from roadmap import SCENES, NEEDS_ORACLE, coverage_rows
from test_contracts import trials
from test_integrity import faults as audit_faults


def variations():
    # Each entry has one other admissible observation and independent faults
    # applied to the original control. Keep these distinct from solver runs.
    yield "V1", dict(powered=[.6, .2, .3, 800, 900]), [
        dict(coast=[1, .05, .05]), dict(coast=[.5, .4, .05]), dict(coast=[.5, .05, .6])]
    yield "V2", dict(pair=[[.525, .42, .95], [.475, .42, 1.05]]), [
        dict(pair=[[nextafter(.525, inf), .42, 1], [.5, .42, 1]]),
        dict(pair=[[.5, .42, 1], [.5, .42, .94]]), dict(offsets=[[1, 2], [2, 1.5]])]
    yield "V3", dict(reactions=[[199.9, 200.1], [0, 799.5], [0, 0]]), [
        dict(reactions=[[1, 1], [0, 3], [0, 0]]),
        dict(reactions=[[100, 300], [0, 800], [0, 0]]),
        dict(links=[[["cover", "body"]], [["cover", "body"]], []])]
    yield "V4", dict(depth_mm=[10]*599 + [70, 30] + [0]*399), [
        dict(depth_mm=[70.001]+[0]*999), dict(live_crossings=None), dict(unbound_faces=None)]
    yield "V5", dict(tap=[1, 4], strike=[0, 3]), [
        dict(strike=[0, 0]), dict(tap=[0, 2]), dict(severed=[1])]
    yield "V6", dict(bare_work=.0001, backed_work=-.48005), [
        dict(bare_work=nextafter(.0001, inf)), dict(backed_work=nextafter(.0001, inf)),
        dict(backed_z=[.1]*4+[-.001]), dict(bare_z=[-.1]*4+[0])]
    yield "V7", dict(lost_area=.0012, later_work=-2.03421), [
        dict(lost_area=nextafter(.0012, inf)), dict(probe_z=[-.1, -.3, .15]),
        dict(probe_z=[.1, 0, .15]), dict(later_work=.001)]
    # Multiple impacts during one solver step have no guaranteed enumeration order.
    chain = [[i+1, i, i+1, 400] for i in range(7)]
    yield "V8", dict(hits=chain[:2]+[[3,6,7,400],[3,5,6,400],[3,4,5,400],
                                     [3,3,4,400],[3,2,3,400]]), [
        dict(hits=chain[:2]+[[3,6,7,400]]+chain[2:6]), dict(damage=[1, 1, .05, .08]),
        dict(hits=chain[:-1]+[[7,6,7,0]])]
    yield "B1", dict(critical=[[0,400],[.01,400],[.2,100]]), [
        dict(critical=[[0,400],[.03,400],[.2,-1]]), dict(infill=[[0,1]]*3),
        dict(critical=[[0,400],[.03,401],[.2,0]])]
    yield "B2", dict(weak=[-.5, -.05, -.03, 400]), [
        dict(weak=[.1,-.1,-.1,400]), dict(left=[.2,.02,.03,310]), dict(left=[.2,.02,-.03,400])]
    yield "B3", dict(weak=[3,3,200,80]), [
        dict(strong=[3,None,250,40]), dict(strong=[3,None,0,80]),
        dict(simultaneous=[[0,5,30],[0,5,40]])]
    yield "B4", dict(glass=1, infill=2), [
        dict(glass=1.5), dict(near=[]), dict(infill=2)]
    yield "B5", dict(xyz=[[0,0,0]]*300+[[.001,0,0]]), [
        dict(xyz=[[0,0,0]]*300+[[nextafter(.001,inf),0,0]]), dict(breaks=[250]),
        dict(wake_steps=[302])]
    yield "B6", dict(chips=[["joint",3]]), [
        dict(contacts={"joint":-1}), dict(chips=[["unknown",4]]), dict(off=[[1,0],[2,1],[3,1]])]
    yield "B7", dict(lean=[-.1,.01]), [
        dict(transfers=[[3,2,3,10],[2,1,5,0]]), dict(survivors=[5,3,1]),
        dict(chain=[[3,1,1,3],[2,2,4,5],[1,6,7,9]])]
    ids = list(range(10000))
    quiet = [[i,[],[]] for i in range(4,11)]
    yield "B8", dict(active=quiet+[[11,ids[5000:],ids[:5000]],[12,[],[]]]), [
        dict(active=quiet+[[11,ids[:5001],ids[5000:]],[12,[],[]]]), dict(storeys=[4,6]),
        dict(failed_b=["other",12]), dict(active=quiet+[[11,ids[:5000],ids[5000:]+[None]],[12,[],[]]])]
    yield "X1", dict(failure=[1,9,14]), [
        dict(landing=[2,14,2800]), dict(failure=[2,8,14]), dict(dent=[.06,.06])]
    words = [[0], [2**32-1], [0]]
    yield "G1", dict(cpu=words,gpu=words), [
        dict(gpu=[[1.,0],[2,0],[3,1]]), dict(cpu=[[1],[1],[1]],gpu=[[1],[1],[1]]),
        dict(cpu=[[0],[2**32],[0]],gpu=[[0],[2**32],[0]])]
    samples = [[i,8,2] for i in range(60)]
    run = ["a",1000,samples]
    yield "G2", dict(runs=[run,["b",1000,samples]]), [
        dict(runs=[run,["b",1000,[[0,8,0]]+samples[1:]]]),
        dict(runs=[run,["b",1000,samples[:59]+[samples[0]]]]),
        dict(runs=[run,[None,1000,samples]])]


class VariationTests(unittest.TestCase):
    def test_scorecard_tracks_real_rows_and_release_counts(self):
        root = Path(__file__).resolve().parents[3]
        board = (root / "ROADMAP.md").read_text()
        evidence = (root / "engine/docs/v1-evidence.md").read_text()
        section = board.split("### CPU scorecard")[1].split("\n### ")[0]
        rows = [line.strip("|").split("|") for line in section.splitlines()
                if line.startswith("| ")][1:]
        counts = {key: [0] * 5 for key in "VBXG"}
        for cols in rows:
            rank, title, cpu, assembly, release, action = map(str.strip, cols)
            row = rank.split(" · ")[1]
            self.assertTrue(all(c.strip() for c in cols))
            self.assertIn(f"(engine/docs/v1-evidence.md#{row.lower()})", action)
            self.assertEqual(evidence.count(f"\n### {row}\n"), 1)
            summary = evidence.split(f"\n### {row}\n")[1].strip().splitlines()[0]
            self.assertIn(title, summary)
            self.assertEqual("⚪ Work gap" in summary, row in NEEDS_ORACLE)
            self.assertIn("[Legend](#outcome-criteria)", summary)
            self.assertRegex(summary, r" · (?:📐 |⚪ Work gap).* · (?:🧪|🟢|🟡|⚪) ")
            self.assertRegex(action, r"^(?:🚨 P0|🟠 P1|🔵 P2|⏸️) ")
            for result in (cpu, assembly):
                self.assertRegex(result, r"^(?:🟢 Pass|🔴 Fail|⚪ Unverified|⏸️ Later)($| · )")
            self.assertIn(release, ("🟢 Accepted", "🟡 Partial", "🔴 Failing", "⚪ Unverified"))
            if assembly.startswith("🟢"):
                self.assertIn(row, SCENES)
                self.assertNotIn(row, NEEDS_ORACLE)
                counts[row[0]][0] += 1
            counts[row[0]][1 + "🟢🟡🔴⚪".index(release[0])] += 1
        total = list(map(sum, zip(*counts.values())))
        physical = sum(not row.startswith("G") for row in CHECKS)
        self.assertIn(f"{total[0]} of {physical} physical", board)
        self.assertIn(f"{len(NEEDS_ORACLE)} still need", board)
        for track, values in zip(["Vehicles", "Buildings", "Crossover", "GPU and timing", "Total"],
                                 [*counts.values(), total], strict=True):
            line, = [line for line in board.replace("**", "").splitlines()
                     if line.startswith(f"| {track} |")]
            passed, *statuses = [c.strip() for c in line.split("|")[2:-1]]
            self.assertEqual(list(map(int, statuses)), values[1:])
            n = sum(values[1:]) - (sum(counts["G"][1:]) if track == "Total" else 0)
            self.assertEqual(passed, "⏸️ Later" if track == "GPU and timing" else f"{values[0]} / {n}")

    def test_result_legend_covers_runner_and_queue(self):
        docs = Path(__file__).resolve().parents[2] / "docs"
        evidence = (docs / "v1-evidence.md").read_text()
        legend = evidence.split("## Result legend")[1].split("## Outcome criteria")[0]
        guide = (docs / "v1-acceptance.md").read_text()
        for name in ("PASS", "FAIL", "UNVERIFIED", "MISSING", "ERROR", "UNRUN", "RERUN"):
            line, = [line for line in legend.splitlines() if f"`{name}`" in line]
            badge = line.split("|")[1].strip()
            self.assertRegex(badge, r"^(?:🟢|🔴|⚪|🧩|🛠️|⏳|🔁) ")
            self.assertIn(badge, guide)

    def test_roadmap_reports_executable_coverage(self):
        records = [cols[1:-1] for cols in coverage_rows()]
        self.assertCountEqual([cols[0].strip() for cols in records], list(CHECKS))
        valid = {row: 0 for row in CHECKS}
        rejected = valid.copy()
        for row, _, faults in (*trials(), *variations()):
            valid[row] += 1
            rejected[row] += len(faults)
        for row, _ in audit_faults():
            rejected[row] += 1
        for cols in records:
            row, cpu, replay, graders, gap = (col.strip() for col in cols)
            with self.subTest(row=row):
                controls = str(len(TESTS.get(row, [])))
                self.assertEqual(cpu, " + ".join([controls, *LIMITS.get(row, {})]))
                expected = COMPONENTS[row].__name__.title() if row in COMPONENTS else "—"
                if row in SCENES:
                    expected = SCENES[row].__module__.split(".")[-1].replace("_", " ").title()
                self.assertEqual(replay, expected)
                self.assertEqual(graders, f"{valid[row]} / {rejected[row]}")
                self.assertTrue(gap)

    def test_each_row_accepts_a_variation_and_rejects_counterexamples(self):
        controls = {row: data for row, data, _ in trials()}
        self.assertCountEqual(list(controls), [row for row, _, _ in variations()])
        for row, valid, faults in variations():
            original = controls[row]
            with self.subTest(row=row, valid=True):
                self.assertNotEqual(original, {**original, **valid})
                validate(row, {**original, **valid})
            for i, fault in enumerate(faults):
                with self.subTest(row=row, fault=i):
                    with self.assertRaises(ValueError):
                        validate(row, {**original, **fault})
