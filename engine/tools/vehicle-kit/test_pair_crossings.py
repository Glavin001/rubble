"""Two small vehicles with identical node names. No browser or downloaded files."""
import json
from pathlib import Path
import runpy
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest

script = Path(__file__).with_name("pair_crossings.py")
tool = runpy.run_path(str(script))
inspect = tool["inspect"]


class PairCrossings(unittest.TestCase):
    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.rig = Path(folder.name)
        car = self.rig / "kit_midsize"
        car.mkdir()
        parts = {"kit_midsize": {"slots": [[]]}}
        self.points = []
        for part, names, x in (("bumper", "abc", 0), ("body", "def", 4)):
            key = "kit_midsize_" + part
            parts["kit_midsize"]["slots"].append([part, key])
            pts = [(x, 0, 0), (x+1, 0, 0), (x, 1, 0)]
            self.points.extend(pts)
            parts[key] = dict(nodes=[[], *[[n, x, -z, y] for n, (x, y, z) in zip(names, pts)]],
                              triangles=[[], list(names)])
        (car / "parts.jbeam").write_text(json.dumps(parts))

    def vehicle(self, origin=(0, 0, 0), yaw=False, mask=range(6)):
        words = []
        for x, y, z in self.points:
            words.extend((z, y, -x) if yaw else (x, y, z))
            words.extend([0]*9)
        return dict(n=words + [*origin, 0], collisionFaces=list(mask))

    def sample(self, t, origin, mask=range(6)):
        return dict(t=t, cars=[self.vehicle(), self.vehicle(origin, yaw=True, mask=mask)])

    def test_same_names_on_opposite_cars_are_distinct_and_both_directions_count(self):
        before = self.sample(0, (10, .2, .5))
        strike = self.sample(.1, (.2, .2, .5))
        after = self.sample(.2, (-2, .2, .5))
        trace = dict(data=[before, strike, after])
        for i in (1, 0):
            result = inspect(self.rig, trace)
            self.assertEqual(result["samples_with_hits"], 1)
            self.assertEqual(result["first_crossing_s"], .1)
            self.assertEqual(result["last_crossing_s"], .1)
            self.assertEqual(result["final_gap_m"], 2)
            hit = next(h for h in result["frames"][1]["hits"] if h["edge"] == ("a", "b"))
            self.assertEqual(hit["edge_car"], i)
            self.assertEqual(hit["face_car"], 1-i)
            self.assertEqual(hit["edge_part"], "bumper")
            self.assertEqual(hit["point_m"], [.2, .2, 0])
            self.assertEqual(hit["face_component"], "unknown")
            for sample in trace["data"]:
                sample["cars"].reverse()

    def test_live_masks_and_boundary_contacts(self):
        trace = dict(data=[self.sample(0, (.2, .2, 0)), self.sample(.1, (.2, .2, .5), range(3, 6)),
                           self.sample(.2, (.2, .2, -.1))])
        report = inspect(self.rig, trace)
        self.assertEqual(report["samples_with_hits"], 0)
        self.assertAlmostEqual(report["final_all_gap_m"], .1)
        self.assertEqual(report["frames"][0]["gap_m"], 0)

    def test_detached_face_is_a_crossing_but_not_a_tether(self):
        sample = self.sample(0, (.2, .2, .5))
        sample["cars"][1]["retention"] = dict(bridgingTriangles=0, sampledAtS=0, outsideMainKg=1,
            fragments=[dict(nodeIds=[0, 1, 2], firstNode=0, kg=1, nodes=3)])
        result = inspect(self.rig, dict(data=[sample]))
        self.assertEqual(result["samples_with_hits"], 1)
        self.assertEqual(result["frames"][0]["hits"][0]["edge_component"], "fragment-0")
        self.assertEqual(result["gap_scope"], ["all", "main"])
        self.assertEqual(result["final_gap_m"], 3.5)
        self.assertEqual(result["final_all_gap_m"], 0.)
        sample["cars"][1]["retention"]["sampledAtS"] = .1
        with self.assertRaisesRegex(ValueError, "Stale"):
            inspect(self.rig, dict(data=[sample]))

    def test_missing_ambiguous_or_unmatched_evidence_rejected(self):
        sample = self.sample(0, (0, 0, 0))
        for data in ([], [sample, sample], [dict(t=0, cars=[self.vehicle()])],
                     [self.sample(0, (0, 0, 0), mask=[0, 1, 4])],
                     [self.sample(0, (0, 0, 0), mask=[])], [self.sample(0, (0, 0, 0), mask=[0, 1, 6])]):
            with self.assertRaises(ValueError):
                inspect(self.rig, dict(data=data))
        sample["cars"][1]["n"][0] += .1
        with self.assertRaisesRegex(ValueError, "rest"):
            inspect(self.rig, dict(data=[sample]))

    def test_report_before_failing_each_guard(self):
        file = self.rig / "trace.json"
        trace = dict(data=[self.sample(0, (.2, .2, .5)), self.sample(.1, (-2, 0, 0))])
        file.write_text(json.dumps(trace))
        cmd = [sys.executable, "-I", str(script), str(self.rig), str(file), "--json"]
        for args, code in [(["--fail-on-crossing"], 1), (["--min-gap-m", "1"], 0), (["--min-gap-m", "3"], 1)]:
            run = subprocess.run(cmd+args, capture_output=True, text=True)
            self.assertEqual(run.returncode, code, run.stderr)
            self.assertEqual(json.loads(run.stdout)["final_gap_m"], 2)


if __name__ == "__main__":
    unittest.main()
