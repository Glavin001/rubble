"""Synthetic pose and recording checks. No vehicle exports or browser required."""
import json
from pathlib import Path
import runpy
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

try:
    import numpy as np
except ImportError:
    raise unittest.SkipTest("The matched recording tools require NumPy")

tool = runpy.run_path(str(Path(__file__).with_name("prepare.py")))


class Paint(unittest.TestCase):
    def test_batched_packed_positions_match_kit_reader(self):
        packed = [([(0, .5, -1, -1), (1, .25, 1, 0), (2, .25, 0, 1)], [.1, .2, .3])]
        poses = np.array([[[0., 0, 0], [1, 0, 0], [0, 1, 0]], [[1., 0, 3], [1, 1, 4], [0, 1, 3]]])
        expected = [tool["skin"]["vertex"](p, *packed[0]) for p in poses]
        np.testing.assert_allclose(tool["draw"](poses, packed)[:, 0], expected)

    def test_camera_maps_initial_world_to_current_without_mirroring(self):
        xyz = np.array([[1., 2, -2], [0, 4, 1], [1, 3, 0], [2, 1, 0]])
        turn = np.array([[0., -1, 0], [1, 0, 0], [0, 0, 1]])
        poses = np.stack((xyz, xyz @ turn + [7, 3, 4]))
        anchors, _, _ = tool["cabin"](poses, list(range(4)))
        a = anchors[1]
        np.testing.assert_allclose(xyz @ [a["x"], a["y"], a["z"]] + a["origin"], poses[1])
        row = tool["measures"](poses[:1], poses[1:])[0]
        self.assertEqual(row["angle_deg"], 90)
        self.assertGreater(row["paint_p95_mm"], 0)
        self.assertEqual(row["shape_p95_mm"], 0)
        poses[1, 0, 0] += .1
        self.assertGreater(tool["measures"](poses[:1], poses[1:])[0]["shape_p95_mm"], 0)


class Recording(unittest.TestCase):
    def setUp(self):
        q = "car=kit_midsize&visual=full&continuous=1&kmh=50"
        self.trace = dict(query=q, rigDigest="rig", frames=[dict(frame=i, t=(i+1)/60) for i in range(48)])
        self.nodes = dict(query=q, rigDigest="rig", data=[dict(t=i/60) for i in range(49)])
        self.run = dict(name="corner50", query="kmh=50", stats=dict(
            t=.8, car=dict(nodes=3, nonFinite=False), bitExact=False, debris={}, ownTravel=True,
            pieceLabels=True, scene="flat", targetKmh=50, vehicleSleep={}, vvBandMm=None,
            wheelsHitBodies=False, wallContact=True, edgeContact=True, surfaceContact=True,
            seriesBar=True, continuousSchedule=dict(vehicles=1, requested=True, requestedSteps=1600,
                                                   scheduledSteps=1600, vehicleContactActive=True)))

    def test_require_matching_export_poses_ticks_and_schedule(self):
        def validate():
            return tool["validate"]("corner50", self.nodes, self.trace, self.run, "rig", 3, True)
        validate()
        for data, key, value in [(self.nodes, "rigDigest", "wrong"), (self.trace, "query", "wrong"),
                                 (self.nodes["data"][4], "t", .2), (self.trace, "frames", []),
                                 (self.run["stats"]["continuousSchedule"], "scheduledSteps", 1599)]:
            with patch.dict(data, {key: value}), self.assertRaises(ValueError):
                validate()

    def test_refuse_crossing_in_continuous_capture(self):
        with TemporaryDirectory() as tmp:
            folder = Path(tmp)
            for key, data in (("nodes", self.nodes), ("trace", self.trace), ("stats", self.run)):
                (folder / f"corner50.{key}.json").write_text(json.dumps(data))
            record = tool["record"]
            with patch.dict(record.__globals__, inspect=lambda *args: {"samples_with_hits": 1}):
                with self.assertRaisesRegex(ValueError, "crossings"):
                    record(folder, folder, "corner50", "rig", 3, True)

    def test_find_pairs_requires_the_same_rig_schedule_controls_and_rest(self):
        find = runpy.run_path(str(Path(__file__).with_name("find_pairs.py")))["discover"]
        with TemporaryDirectory() as tmp:
            root = Path(tmp)

            def save(name):
                folder = root / name
                folder.mkdir()
                for key, data in (("nodes", self.nodes), ("trace", self.trace), ("stats", self.run)):
                    (folder / f"corner50.{key}.json").write_text(json.dumps(data))
                (folder / "vehicle-lab-corner50.mp4").write_bytes(b"placeholder")

            for row in self.nodes["data"]:
                row.update(collisionFaces=[0, 1, 2], n=[0] * 40)
            save("continuous")
            schedule = self.run["stats"]["continuousSchedule"]
            with patch.dict(schedule, scheduledSteps=1599):
                save("partial")
            with patch.dict(self.trace, rigDigest="other"):
                save("stale")
            self.trace["query"] = self.nodes["query"] = self.nodes["query"].replace("continuous=1", "continuous=0")
            schedule.update(requested=False, requestedSteps=0, scheduledSteps=0, vehicleContactActive=False)
            with patch.dict(self.run["stats"], bitExact=True):
                save("different-default")
            with patch.dict(self.nodes["data"][0], n=[1] * 40):
                save("different-pose")
            save("ordinary")
            report = find([root, root], "corner50", "rig", 3)
            self.assertEqual(len(report["rejected"]), 2)
            self.assertEqual(len(report["unpaired"]), 2)
            self.assertEqual(report["candidates"], [
                {mode: [str((root / mode).resolve())] for mode in ("ordinary", "continuous")}])
