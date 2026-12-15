import runpy
import unittest
from pathlib import Path

build = runpy.run_path(str(Path(__file__).with_name("build.py")))


class Witness(unittest.TestCase):
    def test_coincident_pixels_do_not_imply_a_crossing(self):
        # Use an orthographic camera looking down z. The projection is
        # identical, but in B the highlighted edge clears the face by 2 mm.
        points = [(0, 0, 1), (1, 0, 1), (0, 1, 1), (.25, .25, .9),
                  (.25, .25, 1.1), (1, 1, 1)]
        other = points[:3] + [(.25, .25, 1.002)] + points[4:]
        live = {"collisionFaces": [0, 1, 2, 3, 4, 5]}
        a, b = [dict(rows=[live], xyz=[vertices]) for vertices in (points, other)]
        hit = {"edge": ["d", "e"], "face": ["a", "b", "c"]}
        pixels = [list(map(lambda p: [*p, 1, 1], vertices)) for vertices in (points, other)]
        pixels[0].append([.25, .25, 1, 1, 1])

        def pick(events):
            return build["witness"](0, events, [a, b], dict(zip("abcdef", range(6))), pixels, 6)

        events = {0: [(0, hit)]}
        w = pick(events)
        self.assertEqual(w["xy"][0], w["xy"][1])
        self.assertAlmostEqual(w["gaps"][0], 0.)
        self.assertAlmostEqual(w["gaps"][1], 2.)
        self.assertIsNone(pick({0: []}))
        # No x-ray across a retired surface, even if the other run saw a hit.
        for mask in [[0, 1, 2], [3, 4, 5]]:
            b["rows"] = [{"collisionFaces": mask}]
            self.assertIsNone(pick(events))

    def test_depth_gate_excludes_hidden_or_offscreen_points(self):
        pixels = [[10, 20, 1, .998, .998], [10, 20, 1, .5, .5], [-1, 4, 1, 1, 1]]
        self.assertEqual(build["visible"](pixels, [0, 1, 2]), [[0, 10, 20]])


if __name__ == "__main__":
    unittest.main()
