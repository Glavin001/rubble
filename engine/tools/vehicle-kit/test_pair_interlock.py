"""Distinguish a sampled surface crossing from a blocked exit direction."""
from pathlib import Path
import runpy
import unittest

try:
    import numpy as np
except ImportError:
    raise unittest.SkipTest("Pair interlock diagnostics need NumPy")

tool = runpy.run_path(str(Path(__file__).with_name("pair_interlock.py")))


class Interlock(unittest.TestCase):
    def test_strict_segments_match_scalar_check_both_directions(self):
        rng = np.random.default_rng(0)
        p, q = rng.normal(size=(2, 60, 3))
        tris = rng.normal(size=(50, 3, 3))
        for start, end in ((p, q), (q, p)):
            expected = {}
            for i, (a, b) in enumerate(zip(start, end)):
                for j, triangle in enumerate(tris):
                    hit = tool["pair"]["panel"]["pierces"](a, b, *triangle)
                    if hit:
                        expected[i, j] = hit["edge_fraction"]
            found = {(i, j): t for i, j, t in tool["through"](start, end, tris)}
            self.assertEqual(expected.keys(), found.keys())
            for k in expected:
                self.assertAlmostEqual(expected[k], found[k])

    def test_interior_side_change_needs_a_surviving_face_and_two_interior_points(self):
        def frame(z, x=.25, live=True):
            triangle = np.array([[0., 0, 0], [1, 0, 0], [0, 1, 0]])
            point = np.array([[x, .25, z]])
            return [(point, np.ones(1, bool), np.empty((0, 3), int)),
                    (triangle, np.ones(3, bool), np.array([[0, 1, 2]] if live else [], int).reshape(-1, 3))]

        def events(state):
            return list(tool["side_changes"](frame(-.05), state, 0, np.ones(1, bool)))

        hit, = events(frame(.002))
        self.assertEqual(hit[2], [-50, 2])
        self.assertEqual(hit[3][0], [.5, .25, .25])
        for state in [frame(0), frame(.001, x=.9), frame(.03, live=False), frame(.000001)]:
            self.assertFalse(events(state))

    def test_clear_faces_with_a_faceless_node_blocked_from_reversing(self):
        # Both cars' live triangles are parallel. The first car has a
        # collision-enabled point on the far side of the second triangle.
        a = np.array([[0., 0, -1], [1, 0, -1], [0, 1, -1], [.2, .2, .02]])
        b = a[:3] + [0, 0, 1]
        faces = np.array([[0, 1, 2]])
        keep = np.ones(4, dtype=bool)
        collide = np.ones(4, dtype=bool)
        beam = np.array([[0, 3]])
        first = a, keep, faces
        second = b, keep[:3], faces
        paths, crossings, stats = tool["sample"](first, second, beam, collide, -1, True)
        self.assertEqual(crossings, 0)
        self.assertEqual(stats["unbreakable_beam_hits"], 1)
        self.assertEqual(stats["faceless_hits"], 1)
        self.assertAlmostEqual(paths[(3, (0, 1, 2))], 20.)
        self.assertFalse(tool["sample"](first, second, beam, collide, 1, True)[0])
        keep[3] = False
        paths, _, stats = tool["sample"](first, second, beam, collide, -1, True)
        self.assertFalse(paths)
        self.assertEqual(stats["unbreakable_beam_hits"], 0)


if __name__ == "__main__":
    unittest.main()
