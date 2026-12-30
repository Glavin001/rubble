"""Offline pair witnesses in world space."""
from pathlib import Path
import runpy
import unittest

try:
    import numpy as np
except ImportError:
    raise unittest.SkipTest("Pair paint needs NumPy")

tool = runpy.run_path(str(Path(__file__).with_name("pair_paint.py")))


class PairPaint(unittest.TestCase):
    def test_both_cars_can_supply_the_edge(self):
        a = np.array([[0., 0, -1], [0., 0, 1], [0., .2, 1]])
        b = np.array([[-1., -1, 0], [1., -1, 0], [0., 1, 0]])
        faces = (np.array([[0, 1, 2]]),) * 2
        for i, panels in enumerate([(a, b), (b, a)]):
            rest = (panels[0] - [0, 0, 4], panels[1])
            self.assertIsNone(tool["overlap"](rest, faces, rest))
            crossing = tool["overlap"](panels, faces, rest)
            self.assertEqual(crossing["edge_hits_by_car"][i], 2)
            self.assertEqual(crossing["witness"]["edge_car"], i)
            self.assertEqual(crossing["max_rest_mm"], 4000)

    def test_bad_frames_fail_before_loading_the_export(self):
        for frames in ([], [0], [1, 2], [0, 1, 1], [0, 4]):
            with self.assertRaises(ValueError):
                tool["inspect"](None, dict(data=[{}, {}, {}]), frames, "l")
