from itertools import permutations
from math import sqrt
from pathlib import Path
import runpy
import unittest

gap = runpy.run_path(str(Path(__file__).with_name("gap.py")))["gap"]


class TestGap(unittest.TestCase):
    face = ((0, 0, 0), (2, 0, 0), (0, 2, 0))

    def check(self, expected, p, q, face=None):
        for tri in permutations(face or self.face):
            for edge in ((p, q), (q, p)):
                self.assertEqual(gap(*edge, *tri), expected)

    def test_filled_face(self):
        self.check(0, (.5, .5, -1), (.5, .5, 2))
        self.check(0, (.5, .5, 0), (.5, .5, 1))
        self.check(.125, (.5, .5, .125), (.5, .5, 1))
        self.check(.125, (-1, .5, .125), (2, .5, .125))

    def test_coplanar_and_boundary(self):
        self.check(0, (-1, .5, 0), (3, .5, 0))
        self.check(0, (1, 0, 0), (3, 0, 0))
        self.check(0, (-1, 1, 0), (1, -1, 0))
        self.check(sqrt(2), (2, 2, 0), (3, 3, 0))

    def test_skew_edge_and_near_parallel(self):
        self.check(.5, (1, -.5, -1), (1, -.5, 1))
        self.check(1e-12, (-1, -1e-12, 0), (3, -1e-12, 0))
        self.check(0, (.25, .25, 1e-14), (.75, .25, -1e-14))

    def test_tilted_face_and_vertex(self):
        tri = ((7, 1, 1), (1, 7, 1), (1, 1, 7))
        self.check(sqrt(3), (4, 4, 4), (6, 6, 6), tri)
        self.check(0, (2, 2, 2), (5, 5, 5), tri)
        self.check(sqrt(2), (-1, -1, -2), (-1, -1, 1))

    def test_collapsed_features(self):
        self.check(2, (.5, .5, 2), (.5, .5, 2))
        line = ((0, 0, 0), (1, 0, 0), (2, 0, 0))
        self.check(0, (.5, -1, 0), (.5, 1, 0), line)
        self.check(3, (.5, -1, 3), (.5, 1, 3), line)
        self.check(5, (0, 3, 4), (0, 3, 4), ((0, 0, 0),)*3)


if __name__ == "__main__":
    unittest.main()
