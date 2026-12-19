"""Independent distances for the final punch-to-rim measurement."""
from itertools import combinations
import unittest

from punch_gap import clearance, measure


class PunchGapTests(unittest.TestCase):
    def test_plane_edge_vertex_and_piercing(self):
        a,b,c = (0,0,0), (4,0,0), (0,4,0)
        for p,q,expected in (
                ((1,1,2),(1,1,3),2),
                ((1,1,2),(1,1,-3),0),
                ((-1,1,0),(4,1,0),0),
                ((-1,1,1),(4,1,1),1),
                ((-1,1,0),(-1,1,0),1),
                ((-3,-4,-1),(-3,-4,1),5),
                ((2,-2,1),(2,-1,-1),3/5**.5),
                ((4,0,0),(5,0,0),0)):
            for triangle in ((a,b,c),(c,b,a),(b,c,a)):
                self.assertAlmostEqual(clearance(p,q,*triangle),expected)
                self.assertAlmostEqual(clearance(q,p,*triangle),expected)
        with self.assertRaises(ValueError):
            clearance(p,q,a,a,b)

    def test_negative_axial_margin_can_coexist_with_a_real_gap(self):
        # A frame around a 4 by 4 opening, a square-based punch
        # half as wide through it. Four closest edges are one unit away.
        points = [(x*r,y*r,0) for r in [3,2] for x,y in [(-1,-1),(1,-1),(1,1),(-1,1)]]
        faces = []
        for i in range(4):
            j = (i+1)%4
            faces.extend([[i,j,4+j],[i,4+j,4+i]])
        punch = [(0,0,-1),(-1,-1,0),(1,-1,0),(1,1,0),(-1,1,0)]
        frame = dict(step=180,positions=points+[(0,0,-2)]*4+punch,broken=[],
                     sheet=dict(contact=[*range(8),16,17]))
        c = dict(frames=[frame], faces=faces,links=[(a,b,"Probe") for a,b in combinations(range(12,17),2)])
        self.assertEqual(measure(c)["spatial_mm"],1000)
        frame["positions"][13] = (-1,-1,1)
        self.assertEqual(measure(c)["axial_mm"],-1000)
        self.assertEqual(measure(c)["spatial_mm"],1000)
        frame["broken"] = [3]
        with self.assertRaises(ValueError):
            measure(c)
        frame["broken"] = []
        frame["sheet"]["contact"].remove(4)
        with self.assertRaises(ValueError):
            measure(c)
