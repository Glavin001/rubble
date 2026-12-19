"""Verify packed drawing diagnostics on synthetic geometry with known crossings."""
import json
from pathlib import Path
import runpy
import tempfile
import unittest

try:
    import numpy as np
except ImportError:
    raise unittest.SkipTest("The wheel arch diagnostic requires NumPy")

tool = runpy.run_path(str(Path(__file__).with_name("wheel_arch.py")))


class WheelArch(unittest.TestCase):
    def setUp(self):
        self.liner = np.array([[0., 0, 0], [1., 0, 0], [0., 1, 0]])
        self.paint = np.array([[.25, .25, -1], [.25, .25, 1], [2., 2., 1], [3., 3., 1]])
        self.faces = np.array([[0, 1, 2]])

    def test_shared_edge_counted_once_and_recovered_in_rest_pose(self):
        paint_faces = np.array([[0, 1, 2], [1, 0, 3]])
        hit, = tool["crossings"]((self.liner, self.faces), (self.paint, paint_faces))
        self.assertEqual(hit["edge"], [0, 1])
        np.testing.assert_allclose(hit["point_m"], [.25, .25, 0])
        self.assertAlmostEqual(tool["rest_distance"](hit, self.liner, self.paint), 0.)
        original = self.paint.copy()
        original[0, 0] += .4
        self.assertAlmostEqual(tool["rest_distance"](hit, self.liner, original), .2)

    def test_coplanar_and_vertex_touches_do_not_count(self):
        for paint in (self.liner, self.paint + [0., 0., 1.], self.paint + [0., 0., 2.]):
            self.assertFalse(tool["crossings"]((self.liner, self.faces), (paint, self.faces)))

    def test_only_selected_axle_and_nonzero_gradients(self):
        binding = [([(0, 1., 0., 0.), (1, 0., 1., 0.), (2, 0., 0., 0.)], None)] * 3
        binding.append(([(2, 1., 0., 0.)], None))
        self.assertEqual(tool["influences"]({"a": 0, "b": 1, "c": 2}, binding, self.faces), ["a", "b"])

    def test_hub_supports_exclude_internal_and_normal_beams(self):
        parts = {"main": {"slotType": "main", "slots": [[], ["slot", "hub"]]},
                 "hub": {"nodes": [[], ["hub_fl_a"], ["hub_fl_b"], ["body"]],
                         "beams": [[], ["body", "hub_fl_a", {"beamType": "|SUPPORT"}],
                                   ["hub_fl_a", "hub_fl_b", {"beamType": "|SUPPORT"}],
                                   ["hub_fl_b", "body", {"beamType": "|NORMAL"}]]}}
        self.assertEqual(tool["hub_supports"](parts), [["body", "hub_fl_a"]])

    def test_projection_requires_matching_pose(self):
        with tempfile.TemporaryDirectory() as root:
            file = Path(root) / "frame.json"
            file.write_text(json.dumps(dict(vp=np.eye(4).flatten().tolist(), size=[100, 100],
                                            proj=[[51, 50, 1]])))
            with self.assertRaisesRegex(ValueError, "Stale camera"):
                tool["camera"](file, np.zeros((1, 3)), {})


if __name__ == "__main__":
    unittest.main()
