"""A slit through a finite sheet is visible from one edge only."""
import unittest

from crossing import audit_surfaces


class SurfaceAuditTests(unittest.TestCase):
    def pair(self):
        # A vertical triangle intersects the XY plane along [0, 0.5] at y=0.
        # Only its left edge pierces the large face. Its other edge at x=0.5
        # lies outside. The right edge of the large face cuts back through it.
        return dict(step=1, xyz=[[[0,0,-1],[0,0,1],[1,0,-1]],
                                 [[-1,-1,0],[.25,-1,0],[.25,1,0]]],
                    faces=[[[0,1,2]],[[0,1,2]]],
                    hits=[dict(edge_car=0, edge=[0,1], face=[0,1,2]),
                          dict(edge_car=1, edge=[1,2], face=[0,1,2])])

    def test_both_directions_and_omissions(self):
        pair = self.pair()
        audit_surfaces(pair)
        for hits in ([], pair["hits"][:1], pair["hits"][1:], pair["hits"]*2):
            with self.assertRaises(ValueError):
                audit_surfaces(dict(pair, hits=hits))

    def test_miss_and_stale_hits(self):
        pair = self.pair()
        for p in pair["xyz"][0]:
            p[0] += 1
        with self.assertRaises(ValueError):
            audit_surfaces(pair)
        audit_surfaces(dict(pair, hits=[]))
        pair["faces"][0].clear()
        with self.assertRaises(ValueError):
            audit_surfaces(dict(pair, hits=[]))

    def test_overlay_must_match_actual_intersection(self):
        pair = self.pair()
        a, b = pair["hits"]
        a.update(point=[0,0,0], plane_mm=[-1000,1000], along=.5)
        b.update(point=[.25,0,0], plane_mm=[-1000,1000], along=.5)
        audit_surfaces(pair, verify_markers=True)
        for change in (dict(point=[0,0,.001]), dict(plane_mm=[1000,-1000]), dict(along=.51)):
            with self.assertRaisesRegex(ValueError, "marker"):
                audit_surfaces(dict(pair, hits=[dict(a, **change), b]), verify_markers=True)

    def test_invalid_input_cannot_look_clear(self):
        for bad in ([-1,1,2], [0,0,1], [0,1,3]):
            with self.assertRaises(ValueError):
                audit_surfaces(dict(self.pair(), faces=[[bad],[[0,1,2]]], hits=[]))
        pair = self.pair()
        pair["xyz"][0][1][2] = float("nan")
        with self.assertRaises(ValueError):
            audit_surfaces(dict(pair, hits=[]))
