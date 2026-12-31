"""Independent geometry for the paired crossing page. No recordings required."""
from pathlib import Path
import runpy
import unittest

import numpy as np

page = runpy.run_path(str(Path(__file__).with_name("offset_crossing_path.py")))


class CrossingPath(unittest.TestCase):
    def test_turn_and_zero_of_finite_segments(self):
        # Fixed x-axis against a moving edge. At y=0 the latter's z
        # in mm is .1 + .5t - t². Its closest distance also turns.
        start = np.array([[-1,0,0], [1,0,0], [0,-1,.1], [0,1,.1]]) * .001
        end = np.array([[-1,0,0], [1,0,0], [0,-.5,-1.4], [0,1.5,2.6]]) * .001
        for order in ([0,1,2,3], [1,0,2,3]):
            data = page["trajectory"](start[order],end[order])
            self.assertEqual(data["path"][0][0],100.)
            self.assertGreater(data["path"][data["turn"]][0],100.)
            self.assertAlmostEqual(data["zero"],250 * (.5 + .65**.5), places=3)
            self.assertLess(data["path"][-1][0],0.)
        with self.assertRaisesRegex(ValueError,"initial separation"):
            page["trajectory"](start,start)
        start[2:,0] = 1
        with self.assertRaisesRegex(ValueError,"outside edge"):
            page["trajectory"](start,end)

    def test_require_matching_reciprocal_vertices(self):
        def hit(a, b):
            return dict(edge_car=a,face_car=b,edge=[0,1],face=[0,1,2],
                        before=dict(edge_m=[1,2],face_m=[1,2,3]),
                        after=dict(edge_m=[4,5],face_m=[4,5,6]))
        a,b = hit(0,1),hit(1,0)
        self.assertEqual(page["reciprocal"]([b,a]),(a,b))
        with self.assertRaisesRegex(ValueError,"reciprocal"):
            page["reciprocal"]([a,a])
        b["after"]["edge_m"][0] = 9
        with self.assertRaisesRegex(ValueError,"Inconsistent"):
            page["reciprocal"]([a,b])


if __name__=='__main__':
    unittest.main()
