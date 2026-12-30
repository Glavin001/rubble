import importlib.util
from pathlib import Path
import runpy
import unittest

if importlib.util.find_spec("numpy") and importlib.util.find_spec("PIL"):
    import numpy as np
    tool = runpy.run_path(str(Path(__file__).with_name("lump_fit.py")))
else:
    tool = None


@unittest.skipUnless(tool, "requires NumPy and Pillow")
class LumpFit(unittest.TestCase):
    def test_closest_triangle_covers_shared_edge(self):
        xs = np.array([.25, .5, .75])
        near = np.array([[0., 0., 7.], [1., 0., 8.], [1., 1., 8.]])
        far = near - [0, 0, 5]
        field = tool["depth"]([near, far], xs, xs)
        self.assertEqual(field[1, 1], 7.5)
        self.assertTrue(np.isneginf(field[-1, 0]))

    def test_far_face_does_not_count_as_a_near_panel(self):
        # A front triangle with a smaller drawing 75 mm behind it.
        surface = np.array([[[0, 0, 100], [100, 0, 100], [0, 100, 100]]])
        mesh = surface * .5 - [0, 0, 25]
        nodes = np.array([[0, 0, 0], [100, 100, 100]])
        rows = {n: s for n, s, _ in tool["views"](surface, mesh, nodes, 2)}
        self.assertEqual(rows["Front"]["medianMm"], 75)
        self.assertGreater(rows["Front"]["panelOnly"], 0)
        self.assertEqual(rows["Rear"]["panelSamples"], 0)
        self.assertGreater(rows["Rear"]["meshOnly"], 0)

    def test_projection_counts_missing_surfaces_separately(self):
        panel = np.array([0, -np.inf, 12, 20, 100])
        mesh = np.array([-np.inf, 35, 32, 13, 23])
        stats, img = tool["compare"](panel, mesh)
        self.assertEqual(img.tolist(), [2, 1, 4, 3, 6])
        self.assertEqual(stats["medianMm"], 7)
