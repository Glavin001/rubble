"""Analytic and brute-force controls for the packed arch intersection review."""
from pathlib import Path
import runpy
import unittest

try:
    import numpy as np
except ImportError:
    raise unittest.SkipTest("Arch comparison requires NumPy")

tool = runpy.run_path(str(Path(__file__).with_name("arch_review.py")))


class ArchReview(unittest.TestCase):
    tri = np.array([[0, 1, 2]])
    face = np.array([[0., 0., 0.], [1., 0., 0.], [0., 1., 0.]])

    def test_both_directions_and_shared_edge(self):
        edge = np.array([[.25, .25, -1], [.25, .25, 1], [2, 2, 1], [3, 2, 1]])
        pair = (edge, self.face)
        faces = (np.array([[0, 1, 2], [1, 0, 3]]), self.tri)
        rest = (edge + [.1, 0, 0], self.face)
        for step, side in [(1, "paint"), (-1, "liner")]:
            result, hits, distances = tool["measure"](pair[::step], faces[::step], rest[::step])
            self.assertEqual(result[side+"_edges"], 1)
            self.assertEqual(result["max_rest_mm"], 100.)
            np.testing.assert_allclose(distances, 100)
            self.assertTrue(np.any(np.isclose(hits, [.25, .25, 0.]).all(axis=1)))

    def test_contact_at_an_endpoint_or_in_plane(self):
        for other in (self.face, np.array([[.2, .3, 0], [.2, .3, 1], [.4, .3, 1]]),
                      self.face + [0, 0, .001]):
            pair = (self.face, other)
            row, _, _ = tool["measure"](pair, (self.tri, self.tri), pair)
            self.assertEqual(row["hits"], 0)
            self.assertIsNone(row["witness"])

    def test_grid_matches_scalar_brute_force_in_both_directions(self):
        rng = np.random.default_rng(30)
        for scale in [.03, 1.]:
            points = tuple(rng.random((12, 3))*scale for _ in range(2))
            faces = tuple(np.array([rng.choice(12, 3, replace=False) for _ in range(9)]) for _ in range(2))
            row, _, _ = tool["measure"](points, faces, points)
            for step, name in [(1, "paint_edges"), (-1, "liner_edges")]:
                a, b = points[::step]
                e, t = faces[::step]
                edges = {tuple(sorted((f[k], f[k-1]))) for f in e for k in range(3)}
                count = sum(tool["arch"]["panels"]["pierces"](a[i], a[j], *b[f]) is not None
                            for i, j in edges for f in t)
                self.assertEqual(row[name], count)

    def test_split_and_shared_liners(self):
        front, rear = np.zeros(3), np.array([0., 0., -3.])
        shared = np.vstack([self.face, self.face+rear])
        lt = np.vstack([self.tri, self.tri+3])
        for vertices, faces, separate in [(shared, lt, False), (self.face, self.tri, True)]:
            result = tool["front_faces"](vertices, faces, front, rear, separate)
            np.testing.assert_array_equal(result, self.tri)
        with self.assertRaises(ValueError):
            tool["front_faces"](shared, np.array([[0, 1, 3]]), front, rear, False)


if __name__ == "__main__":
    unittest.main()
