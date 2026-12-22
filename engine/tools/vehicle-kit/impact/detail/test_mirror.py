"""A post is a solid in world coordinates, not the pixels that hide a mirror."""
import math
from pathlib import Path
import runpy
import unittest

try:
    import numpy as np
except ImportError:
    raise unittest.SkipTest("The mirror diagnostic requires NumPy")

tool = runpy.run_path(str(Path(__file__).with_name("mirror.py")))


class Mirror(unittest.TestCase):
    def test_regular_prism_with_finite_height(self):
        # Halfway between two consecutive corners the radius exceeds the
        # distance to the flat. A circular cylinder would misclassify point 1.
        r = .127
        a = math.pi / 16
        x, z = math.cos(a), math.sin(a)
        points = np.array([[0, 1, 0], [.126*x, 1, .126*z], [r, 1, 0],
                           [0, -1, 0], [0, 3.2, 0], [0, .002, 0]])
        depth = tool["signed_depth"](points + [3, 0, 8], [3, 8])
        np.testing.assert_allclose(depth, [r*x, r*x-.126, 0, -1, -.2, .002], atol=1e-12)

    def test_world_not_screen_coordinates(self):
        # Both samples project to the same pixel. Only one is inside.
        points = np.array([[[0, 1, 0], [0, 1, .3]]])
        summary = tool["summarize"](points, [0, 0], [np.eye(4)])
        self.assertEqual(summary["vertices"], 2)
        self.assertEqual(summary["frames"][0]["count"], 1)

    def test_post_matches_lab_launch_gap(self):
        rest = np.array([[-1, 1, 1], [3, 2, 5]])
        query = "crashKind=pole&offset=0.82"
        np.testing.assert_allclose(tool["post_center"](rest, query), [1.82, 6.127])
        for invalid in ["crashKind=sidepole&offset=1", query+"&gap=2", query+"&offset=0"]:
            with self.assertRaises(ValueError):
                tool["post_center"](rest, invalid)


if __name__ == "__main__":
    unittest.main()
