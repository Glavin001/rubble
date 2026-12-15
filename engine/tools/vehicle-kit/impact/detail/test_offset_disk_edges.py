"""Controls for the C009 perspective and baseline-proportion checks."""
from pathlib import Path
import runpy
import unittest

import numpy as np

roof = runpy.run_path(str(Path(__file__).with_name('offset_disk_edges.py')))
observe = roof['observe']
summarize = roof['summarize']
reweight = roof['reweight']


def fixture(angle=0., scale=1., slide=0., blue=False, hidden=False):
    # A rigid roof between stations -50 and 150, with 150 px of
    # windshield to the disk. The sticker is 8 px forward of the paint edge.
    centre = np.array([393., 193.])
    heading = np.deg2rad(angle)
    axis = np.array([np.cos(heading),np.sin(heading)])
    y,x = np.indices((400,640))
    grid = np.stack([x,y],axis=-1)-centre
    d = grid @ axis / scale
    sticker = -200.+slide
    paint = (d>=-50) & (d<150)
    if not hidden:
        paint |= d < (sticker+8)
    img = np.zeros((400,640,3),np.uint8)
    img[paint] = [25,70,132] if blue else [155,45,33]
    # A centre stripe should not influence edge detection.
    img[np.abs(grid @ (axis[::-1]*[-1,1]))<5] = [250,240,120]
    return img, dict(roof=centre.tolist(),rear=(centre+axis*sticker*scale).tolist(),
                     angleDeg=angle), not blue


class RoofTest(unittest.TestCase):
    def test_uniform_scale_and_turn_do_not_look_like_setback(self):
        for blue in [False,True]:
            start = observe(*fixture(blue=blue))
            now = observe(*fixture(17,.9,blue=blue))
            result = summarize(now,start)
            self.assertAlmostEqual(result['roofSpanPct'],90,delta=1)
            self.assertAlmostEqual(result['scaledRetreatPct'],0,delta=1)
            self.assertAlmostEqual(result['initialGlassSharePct'],75,delta=1)
            self.assertAlmostEqual(result['upperToRearRetreatPct'],10,delta=1)
            self.assertLess(np.linalg.norm(np.array(result['upper'])-[350,180]),2)
            self.assertIsNotNone(result['hoodEdge'])

    def test_windshield_motion_does_not_require_a_visible_cowl(self):
        start = observe(*fixture())
        now = observe(*fixture(15,1,30,hidden=True))
        result = summarize(now,start)
        self.assertIsNone(result['hoodEdge'])
        self.assertAlmostEqual(result['upperToRearRetreatPct'],20,delta=1)
        self.assertAlmostEqual(result['scaledRetreatPct'],15,delta=1)
        low,high = result['upperToRearRangePx']
        self.assertLessEqual(low,result['upperToRearPx'])
        self.assertLessEqual(result['upperToRearPx'],high)

    def test_reweight_uses_each_intervals_own_ratio(self):
        start = dict(roofFrontPx=50,upperToRearPx=150)
        end = dict(roofFrontPx=45,upperToRearPx=120)
        sim = dict(roofFrontPx=100,upperToRearPx=100)
        self.assertEqual(reweight(end,start,sim),15)
        self.assertEqual(reweight(end,start,start),17.5)
        self.assertIsNone(reweight(end,None,sim))

    def test_no_scores_on_missing_or_clipped_roof_edges(self):
        img,row,real = fixture()
        self.assertIsNone(observe(img[:,:480],row,real))
        self.assertIsNone(observe(np.zeros_like(img),row,real))
        self.assertIsNone(summarize(None,{}))
        self.assertIsNone(summarize({},None))


if __name__ == '__main__':
    unittest.main()
