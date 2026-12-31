import runpy
import unittest
from pathlib import Path

try:
    import numpy as np
except ImportError:
    raise unittest.SkipTest("Grille release measurements require NumPy")

check = runpy.run_path(str(Path(__file__).with_name("grille_release.py")))


class GrilleRelease(unittest.TestCase):
    def test_break_at_the_rim_can_leave_a_visible_bridge_around_the_tip(self):
        # abc has retired after ab broke. The two rim ends remain joined
        # by an alternate path through intact triangles behind c.
        faces = [('a', 'c', 'd'), ('c', 'd', 'e'), ('b', 'c', 'e')]
        connected = check['patch'](faces, 'a', 'b')
        self.assertEqual(connected, set('abcde'))
        self.assertFalse(check['patch']([faces[0], faces[2]], 'a', 'b'))
        # This trim strip sits forward of the original sheet. All votes
        # can still belong to one patch, including triangles crossing ab.
        points = np.array([[x, y, .1] for x in [-.8, 0., .8] for y in [.1, .35]])
        tris = np.array([[0, 1, 2], [1, 2, 3], [2, 3, 4], [3, 4, 5]])
        abc = np.array([[-1., 0, 0], [1., 0, 0], [0., 1., 0]])
        active = np.ones(len(points), dtype=bool)
        route = check['bridge'](points, tris, active, abc)
        self.assertLess(points[route[0], 0], 0)
        self.assertGreater(points[route[-1], 0], 0)
        for a, b in zip(route, route[1:]):
            self.assertTrue(any(a in t and b in t for t in tris))
        # A separate island, missing interior triangles, or a path passing
        # behind the tip must not be flagged as an intact local bridge.
        self.assertFalse(check['bridge'](points, tris, points[:, 0] > 0, abc))
        self.assertFalse(check['bridge'](points, tris[[0, 3]], active, abc))
        self.assertFalse(check['bridge'](points + [0, 1, 0], tris, active, abc))

    def test_only_independent_tensile_rim_edges_qualify(self):
        part = {
            'triangles': [[], ['a', 'b', 'c'], ['b', 'c', 'd']],
            'beams': [[], ['a', 'b', dict(rubbleBreakAtExpansion=True, breakGroup='rim')],
                      ['b', 'c', dict(rubbleBreakAtExpansion=True, breakGroup='internal')],
                      ['c', 'd', dict(rubbleBreakAtExpansion=True, breakGroup='passive', breakGroupType=1)],
                      ['d', 'b', dict(breakGroup='bracket')]],
        }
        self.assertEqual(check['rim'](part), {'rim': ('a', 'b', 'c')})

    def test_collision_face_connectivity_needs_real_shared_edges(self):
        # d and e occur in the same island but never on one edge.
        faces = [('a', 'c', 'd'), ('a', 'c', 'e'), ('b', 'd', 'e')]
        self.assertFalse(check['patch'](faces, 'a', 'b'))


if __name__ == '__main__':
    unittest.main()
