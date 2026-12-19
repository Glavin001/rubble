"""The release command must distinguish missing experiments from failed physics."""
from contextlib import redirect_stdout
from io import StringIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import cpu
import replay
import roadmap
from test_contracts import trials
from test_evidence import companions


def isolated_observation(folder, target, name, label, settings):
    # Exclusive creation catches duplicate writers, even across processes.
    with (folder / (label + ".txt")).open("x") as f:
        f.write(name)
    return {"test": name, "log": label + ".log", "status": settings.get("result", "PASS")}


class RoadmapTests(unittest.TestCase):
    def test_parallel_controls_preserve_results_and_share_each_recording_once(self):
        plans = {"V1": [("host", "a", "V1-0", {"result": "ERROR"})],
                 "V7": [("host", "b", "V7-sheet", {"result": "FAIL"})]}
        with patch.object(roadmap, "execute", isolated_observation), TemporaryDirectory() as tmp:
            for rows in (plans, {"V1": plans["V1"]}):
                results = []
                for jobs in (1, 2):
                    folder = Path(tmp) / f"{len(rows)}-{jobs}"
                    folder.mkdir()
                    result = roadmap.collect(folder, rows, jobs)
                    self.assertEqual(list(result), ["V1-0", "V7-sheet", "standard"] if "V7" in rows
                                     else ["V1-0", "standard", "V7-sheet"])
                    for key, entry in result.items():
                        self.assertEqual((folder / (key+".txt")).read_text(), entry["test"])
                    results.append(result)
                self.assertEqual(results[0], results[1])
                self.assertEqual(result["V1-0"]["status"], "ERROR")
                self.assertEqual(result["V7-sheet"]["status"], "FAIL" if "V7" in rows else "PASS")

    def test_duplicate_labels_or_invalid_worker_counts_cannot_start_a_run(self):
        with patch.object(roadmap, "execute") as execute:
            with self.assertRaises(ValueError):
                roadmap.collect(None, {"V1": [("host", "a", "standard", {})]}, 2)
            with self.assertRaises(ValueError):
                roadmap.collect(None, {}, 0)
            execute.assert_not_called()


    def run_rows(self, folder, ids):
        with redirect_stdout(StringIO()):
            result = roadmap.run(ids, folder)
        return result, json.loads((folder / "results.json").read_text())

    def test_missing_scene_blocks_even_with_green_controls(self):
        with TemporaryDirectory() as root, patch.dict(roadmap.SCENES, clear=True), \
                patch.object(roadmap, "execute", return_value=dict(status="PASS")):
            code, checks = self.run_rows(Path(root), ["B3", "B6", "V8", "G2"])
            self.assertEqual(code, 2)
            self.assertEqual([r["status"] for r in checks["B3"]], ["PASS"] * len(cpu.TESTS["B3"]) + ["MISSING"])
            self.assertEqual([r["status"] for r in checks["B6"]], ["PASS"] * len(cpu.TESTS["B6"]) + ["MISSING"])
            self.assertEqual([r["status"] for r in checks["V8"]], ["PASS"] * len(cpu.TESTS["V8"]) + ["MISSING", "UNVERIFIED"])
            self.assertEqual(checks["G2"][0]["status"], "MISSING")
            for row, tests in checks.items():
                missing, = (t for t in tests if t["status"] == "MISSING")
                self.assertIn(roadmap.requirements()[row], missing["details"])

    def test_driver_must_satisfy_the_shared_rule(self):
        # Synthetic examples exercise the dispatch and grading, never a real driver.
        with TemporaryDirectory() as root, patch.dict(roadmap.SCENES, clear=True):
            extra = {r:(e,f) for r,e,_,f in companions()}
            for row, good, faults in trials():
                with self.subTest(row=row):
                    def evaluate(record):
                        roadmap.SCENES[row] = lambda folder: record
                        return roadmap.scene(row, Path(root), "")["status"]
                    evidence, altered = extra[row]
                    valid = dict(primary=good, companion=evidence)
                    self.assertEqual(evaluate(valid), "PASS")
                    self.assertEqual(evaluate(good), "ERROR")
                    self.assertEqual(evaluate(dict(valid, primary={**good, **faults[0]})), "FAIL")
                    self.assertEqual(evaluate(dict(valid, companion={**evidence, **altered[0]})), "FAIL")
                    self.assertEqual(evaluate({"pass": True}), "ERROR")

    def test_report_retains_missing_when_a_measurement_fails(self):
        failed = dict(status="FAIL", test="component", details=["measured failure"])
        with TemporaryDirectory() as root, patch.dict(roadmap.SCENES, clear=True), \
                patch.object(roadmap, "execute", return_value=failed):
            code, checks = self.run_rows(Path(root), ["B1", "V8", "G2"])
            self.assertEqual(code, 1)
            self.assertEqual([r["status"] for r in checks["B1"]], ["FAIL"] * len(cpu.TESTS["B1"]) + ["MISSING"])
            self.assertEqual([r["status"] for r in checks["V8"]], ["FAIL"] * len(cpu.TESTS["V8"]) + ["MISSING", "UNVERIFIED"])
            self.assertEqual(roadmap.status(checks["G2"]), "MISSING")

    def test_strict_crossing_of_finite_triangle(self):
        # Plane z=1, triangle x+y<2. Vary winding, segment direction,
        # translation and a one-ulp departure from its sloping boundary.
        from math import nextafter
        face = [(0,0,1), (2,0,1), (0,2,1)]
        for x, expected in [(0.5, True), (0, False), (1, False), (1.25, False),
                            (nextafter(1., 0.), True), (nextafter(1., 2.), False)]:
            a, b = (x,1,0), (x,1,2)
            self.assertEqual(cpu.strict_crossing([a,b]+face), expected)
            self.assertEqual(cpu.strict_crossing([b,a]+face[::-1]), expected)
        self.assertTrue(cpu.strict_crossing([(3,4,3),(4,5,5),(3,4,4),(5,4,4),(3,6,4)]))
        for ends in [[(.5,.5,1), (.5,.5,2)], [(.5,.5,2), (.5,.5,3)],
                     [(.5,.5,1), (.8,.8,1)]]:
            self.assertFalse(cpu.strict_crossing(ends+face))
        self.assertFalse(cpu.strict_crossing([(.5,.5,0),(.5,.5,2)]+[face[0]]*3))

    def test_incremental_work_is_independent_of_the_whole_step_grade(self):
        cars = [dict(nodes=[(0, 0)]) for _ in range(3)]
        v = [[0, s, 0] for s in (1, 5, 3, 0)]
        member = [2, 0, 2., v]
        cpu.check_projection(dict(work=3., members=[member]), cars)
        # Neither final work (-5 J) nor kinetic change (-9 J) is the increment.
        for wrong in (-5., -9., float("nan")):
            with self.assertRaisesRegex(ValueError, "projection work"):
                cpu.check_projection(dict(work=wrong, members=[member]), cars)
        for members in ([member, member], [[3,0,2.,v]], [[0,1,2.,v]], [[0,0,-1.,v]],
                        [[0,0,2.,v[:3]]], [[0,0,2.,v[:3]+[[0,float("nan"),0]]]]):
            with self.assertRaisesRegex(ValueError, "projection member"):
                cpu.check_projection(dict(work=3., members=members), cars)

    def test_follower_requires_all_mirrors_and_offset_samples(self):
        runs = [dict(side=i, gap=g, frames=[dict(step=t, hits=[], held_hits=[], front_hits=[], groups=[], work=0., ledger=0., moving_work=0.) for t in range(37)])
                for g in (.100, .150) for i in (0,1)]
        self.assertEqual(cpu.follower_issues(runs), [])
        samples = runs[0]["frames"]
        del samples[1]["groups"]
        with self.assertRaisesRegex(ValueError, "missing projection audit"):
            cpu.follower_issues(runs)
        samples[1]["groups"] = []
        samples[2].update(work=.0001, ledger=.0001)
        samples[-1].update(work=-1., ledger=-1.)
        self.assertEqual(cpu.follower_issues(runs), [])
        samples[2].update(work=.0002, ledger=.0002)
        self.assertIn("contact added 0.000200 J at 1 ms", cpu.follower_issues(runs)[0])
        samples[2]["ledger"] = -1.
        with self.assertRaisesRegex(ValueError, "inconsistent follower work"):
            cpu.follower_issues(runs)
        for f in (samples[2], samples[-1]):
            f.update(work=0., ledger=0.)
        last = runs[-1]["frames"][-1]
        last["held_hits"] = [dict(xyz_m=[(.5,.5,-1), (.5,.5,1), (0,0,0), (2,0,0), (0,2,0)])]
        self.assertEqual(cpu.follower_issues(runs), [])  # diagnostic only
        last["hits"] = [dict(xyz_m=[(5,5,-1), (5,5,1), (0,0,0), (2,0,0), (0,2,0)])]
        with self.assertRaisesRegex(ValueError, "misses the finite triangle"):
            cpu.follower_issues(runs)
        last["front_hits"] = last.pop("hits")
        last["hits"] = []
        with self.assertRaisesRegex(ValueError, "misses the finite triangle"):
            cpu.follower_issues(runs)
        last["front_hits"] = last["held_hits"]
        self.assertIn("front offset crossings in 1 of 37 samples, first at 18 ms", cpu.follower_issues(runs)[0])
        del last["front_hits"]
        with self.assertRaisesRegex(ValueError, "missing offset crossing audit"):
            cpu.follower_issues(runs)
        last["front_hits"] = []
        last["hits"] = last["held_hits"]
        self.assertIn("first at 18 ms", cpu.follower_issues(runs)[0])
        with self.assertRaises(ValueError):
            cpu.follower_issues(runs[:3] + runs[:1])
        runs[1]["frames"][0]["hits"] = None
        with self.assertRaises(ValueError):
            cpu.follower_issues(runs)
        runs[1]["frames"].pop(0)
        with self.assertRaises(ValueError):
            cpu.follower_issues(runs)

    def test_empty_cargo_selection_is_execution_error(self):
        def empty(folder, target, name, label, settings):
            (folder / (label+".log")).write_text("test result: ok. 0 passed; 0 failed;")
            return False
        with TemporaryDirectory() as root, patch.object(cpu, "run", empty):
            self.assertEqual(self.run_rows(Path(root), ["B1"])[0], 3)

    def test_single_control_cannot_clear_an_unknown_loss(self):
        with TemporaryDirectory() as root, patch.object(cpu, "output", return_value=Path(root)), \
                patch.object(cpu, "run", return_value=True), redirect_stdout(StringIO()):
            for row, label, code in (("V6", "V6-42", 2), ("V7", "V7-range", 2),
                                     ("V8", "V8-25", 2), ("V3", "V3-4", 0)):
                with patch("sys.argv", ["cpu.py", row, "--only", label]):
                    self.assertEqual(cpu.main(), code)

    def test_missing_work_prediction_blocks_even_an_otherwise_green_scene(self):
        ok = dict(test="control", status="PASS", details=[])
        with TemporaryDirectory() as root, patch.object(roadmap, "execute", return_value=ok), \
                patch.object(roadmap, "scene", return_value=ok):
            code, checks = self.run_rows(Path(root), ["V8"])
            self.assertEqual(code, 2)
            self.assertEqual(roadmap.status(checks["V8"]), "UNVERIFIED")
            for state in ("FAIL", "ERROR"):
                self.assertEqual(roadmap.status(checks["V8"]+[dict(status=state)]), state)

    def test_crash_budget_uses_only_the_pre_drive_interval(self):
        def entry(incident, work):
            return f"crash before reverse · incident_j={incident} signed_contact_j={work}\n"
        for work in (-5.001, -5, 0, .0001):
            self.assertFalse(roadmap.crash_budget(entry(100, work)))
        for work in (.0002,):
            self.assertTrue(roadmap.crash_budget(entry(100, work) + "later work 0"))
        for bad in ("", entry(0, 0), entry(100, "NaN"), entry(100, 0)*2):
            with self.assertRaises(ValueError):
                roadmap.crash_budget(bad)

    def test_intermediate_crossing_cannot_be_hidden_by_a_clear_final_pose(self):
        c = dict(links=[[3,4,"Probe"]], faces=[[0,1,2]] * 72)
        def frame(step, z):
            return dict(step=step, sheet=dict(contact=list(range(72))),
                        positions=[(0,0,0), (1,0,0), (0,1,0), (.25,.25,1), (.25,.25,z)])
        start, end = frame(0, 2), frame(2, .5)
        self.assertIsNone(replay.first_crossing(c, [start, frame(1, 0), end]))
        self.assertIn("step 1", replay.first_crossing(c, [start, frame(1, -.1), end]))
        start["sheet"]["contact"].pop()
        with self.assertRaises(ValueError):
            replay.first_crossing(c, [start, end])

    def test_post_break_crossing_uses_surviving_faces_despite_zero_display_count(self):
        c = dict(links=[[3,4,"Probe"]], faces=[[0,1,2], [0,1,5]])
        f = dict(step=62, sheet=dict(contact=[1]), contact=dict(intersections=0),
                 positions=[(0,0,0),(1,0,0),(0,1,0),(.25,.25,1),(.25,.25,-1),(0,-1,0)])
        self.assertIsNone(replay.first_crossing(c, [f], intact=False))
        f["sheet"]["contact"] = [0]
        self.assertIn("face 0", replay.first_crossing(c, [f], intact=False))

    def test_crossing_is_strict_and_order_independent(self):
        a,b,c = (0,0,0), (1,0,0), (0,1,0)
        for x,y,hit in [(.25,.25,True), (.5,.5,False), (.5,.6,False), (0,0,False)]:
            start, end = (x,y,1), (x,y,-1)
            self.assertEqual(replay.pierces(start,end,a,b,c), hit)
            self.assertEqual(replay.pierces(end,start,a,c,b), hit)
            self.assertFalse(replay.pierces(start,(x,y,0),a,b,c))
        self.assertFalse(replay.pierces(a,b,a,b,c))
