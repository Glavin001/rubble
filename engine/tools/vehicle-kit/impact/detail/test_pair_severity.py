"""Analytic controls for open sheet intersections, duration and packed ownership."""
from pathlib import Path
import runpy
import unittest

try:
    import numpy as np
except ImportError:
    raise unittest.SkipTest("Paired visual diagnostics need NumPy")

tool = runpy.run_path(str(Path(__file__).with_name("pair_severity.py")))


class PairSeverity(unittest.TestCase):
    def setUp(self):
        self.face = np.array([[0., 0, 0], [1., 0, 0], [0, 1., 0]])
        self.slice = np.array([[.25, .1, -1], [.25, .3, 1], [.25, .7, 1]])
        self.ids = np.array([[0, 1, 2]])

    def test_open_slice_two_strict_endpoints(self):
        # Intersects from (.25, .2, 0) to (.25, .4, 0).
        for first, second in ((self.face, self.slice), (self.slice, self.face)):
            h = tool["severity"]((first, self.ids), (second, self.ids))
            self.assertEqual((h["segments"], h["incomplete"]), (1, 0))
            self.assertAlmostEqual(h["length_mm"], 200)
            self.assertAlmostEqual(h["axis_span_mm"], 200)

    def test_span_includes_space_between_disconnected_patches(self):
        def two(vertices):
            return np.vstack((vertices, vertices+[3, 0, 0])), np.vstack((self.ids, self.ids+3))

        h = tool["severity"](two(self.face), two(self.slice))
        self.assertAlmostEqual(h["length_mm"], 400.)
        self.assertAlmostEqual(h["axis_span_mm"], 3000.)
        self.assertEqual(h["segments"], 2)

    def test_either_direction_matches_independent_scalar_edge_tests(self):
        rng = np.random.default_rng(323)
        pierces = tool["pair"]["panel"]["pierces"]
        for a, b in rng.normal(size=(80, 2, 3, 3)):
            segments = []
            for src, dst in ((a, b), (b, a)):
                for i in range(3):
                    x, y = src[i], src[(i+1) % 3]
                    hit = pierces(x, y, *dst)
                    if hit:
                        segments.append(x + (y-x)*hit["edge_fraction"])
            result = tool["severity"]((a, self.ids), (b, self.ids))
            self.assertEqual(result is not None, bool(segments))
            if len(segments) == 2:
                self.assertAlmostEqual(result["length_mm"],
                                       1000*np.linalg.norm(segments[0]-segments[1]))

    def test_coplanar_endpoint_and_one_sided_near_miss(self):
        for other in (self.face, self.slice+[0, 0, 1], self.slice+[0, 0, 1.001]):
            self.assertIsNone(tool["severity"]((self.face, self.ids), (other, self.ids)))
        # One endpoint falls on an edge, the other one strictly inside.
        other = self.slice.copy()
        other[1, 1] = -.1
        h = tool["severity"]((self.face, self.ids), (other, self.ids))
        self.assertEqual((h["segments"], h["incomplete"], h["length_mm"]), (0, 1, 0))

    def test_fragment_membership_and_mixed_support(self):
        classify = tool["owner"]
        loose = {"p": 12, "q": 12, "r": 77}
        self.assertEqual(classify(["p", "q"], loose), "fragment-12")
        self.assertEqual(classify(["p", "x"], loose), "mixed")
        self.assertEqual(classify(["p", "r"], loose), "mixed")
        self.assertEqual(classify(["x"], loose), "main")
        with self.assertRaises(ValueError):
            classify(["p"], None)

    def test_no_interpolation_across_missed_samples_or_release(self):
        rows = [dict(first="a", second="b", owners=["main", owner],
                     sample=i, length_mm=i, axis_span_mm=2*i)
                for i, owner in [(1, "main"), (3, "main"), (4, "main"), (5, "fragment-12")]]
        items = {s["owners"][1]: s for s in tool["summary"](rows)}
        self.assertEqual(items["main"]["sample_runs"], [[1, 1], [3, 4]])
        self.assertEqual(items["main"]["sampled_occupancy_ms"], 50.)
        self.assertEqual(items["main"]["longest_observed_span_ms"], 1000/60)
        self.assertEqual(items["fragment-12"]["longest_observed_span_ms"], 0)


if __name__ == "__main__":
    unittest.main()
