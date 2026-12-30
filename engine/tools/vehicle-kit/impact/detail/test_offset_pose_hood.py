import runpy
from pathlib import Path
import unittest

import numpy as np

screen = runpy.run_path(str(Path(__file__).with_name('offset_pose_hood.py')))


class PoseHoodTests(unittest.TestCase):
    def test_horizontal_projection_uses_polygon_edges_and_keeps_holes(self):
        pts = np.array([[.2,0],[.2,1],[.4,1],[.6,0],[.6,1],[.8,1]])
        width = screen['width']
        self.assertAlmostEqual(width(pts, [[0,1,2],[3,4,5]], .5), .5)
        self.assertAlmostEqual(width(pts, [[0,1,2]], .5), .1)
        self.assertIsNone(width(pts, [], .5))
        self.assertIsNone(width(pts, [[0,1,2]], 1.1))

    def test_broken_edge_only_removes_supported_faces(self):
        m = dict(count=4, hood=[0,1,2,3], lengths={1:.2, 2:.3}, tris=[([0,1,2],[1]),([1,2,3],[2])])
        pose = dict(after=list(range(12)), beams=[-1, .2, .3])
        self.assertEqual(len(screen['live'](m,pose,True)[1]),2)
        pose['beams'][1] = -.2
        self.assertEqual(screen['live'](m,pose,False)[1],[[1,2,3]])
        with self.assertRaisesRegex(ValueError, 'solver order'):
            screen['live'](m,pose,True)

    def test_near_side_depends_on_car_and_invalid_close_lip_does_not_score(self):
        view = np.array([[.1,.2],[.2,.7],[.5,.4],[.8,.6]])
        uv = dict.fromkeys(('004','009','010'),view)
        refs = dict.fromkeys(uv)
        m = dict(nose=3,cowl=2,lateral=np.array([.2,.1,0,-.2]))
        for car in (0,1):
            row = screen['measures'](uv, [[0,1,2],[1,2,3]], m, refs, car)
            self.assertAlmostEqual(row['sideSpanPct'][1],.7)
            self.assertAlmostEqual(row['sideNearSpanPct'][1],.4 if car==0 else .3)
            self.assertAlmostEqual(row['sideCrestRisePx'][1],-.2*768)
            self.assertEqual(row['closeLipTravelPx'][1],.8*960)
        self.assertIsNone(screen['measures'](uv, [[0,1,2]], m, refs, 0)['closeLipTravelPx'][1])

    def test_hand_keys_only_and_separate_normalization(self):
        def row(ms, state, film, cpu):
            return dict(ms=ms,film=dict.fromkeys(('004','009','010'),state),
                        sideSpanPct=(film,cpu), sideNearSpanPct=(film,cpu), topSpanPct=(film,cpu),
                        sideCrestRisePx=(film,cpu), closeLipTravelPx=(film,cpu))
        rows = [row(0,'key',10,20), row(20,'interpolated',1,18), row(42,'key',5,15),
                row(64,'key',3,None), row(94,'missing',None,10)]
        summary = screen['compare'](rows)
        self.assertEqual(summary['sideSpanPct']['keys'],[42])
        self.assertEqual(summary['sideSpanPct']['filmHalfByMs'],42)
        self.assertIsNone(summary['sideSpanPct']['cpuHalfByMs'])
        self.assertEqual(rows[2]['sideCrestRisePx']['delta'],0)
        self.assertEqual(rows[2]['topSpanPct']['delta'],25)
        self.assertIsNone(rows[-1]['topSpanPct']['delta'])
