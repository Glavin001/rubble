"""Analytic C009 face layering and instrument controls. No captures required."""
from pathlib import Path
import runpy
import unittest

import numpy as np

O = runpy.run_path(str(Path(__file__).with_name('offset_onset.py')))
W, H = O['W'], O['H']


def strip(x0, x1, depth):
    uv = np.array([[x0,0],[x1,0],[x0,1],[x1,1]])/[W,H]
    return uv, [depth]*4, [[0,1,2],[1,2,3]]


class Onset(unittest.TestCase):
    def test_nearest_surviving_face_uses_inverse_depth(self):
        uv = [[0,0],[0,1],[1,0]]*2
        depth = [1,2,2,1.4,1.4,1.4]
        faces = [[0,0,1],[3,5,4],[0,1,2]]
        rays = [[.25,.25],[.8,.8]]
        z = O['nearest'](uv,depth,faces,rays)
        self.assertAlmostEqual(z[0], 4/3)
        self.assertTrue(np.isinf(z[1]))
        self.assertAlmostEqual(O['nearest'](uv,depth,faces[:-1],rays)[0],1.4)

    def test_shared_pixels_are_counted_once_and_signed(self):
        a,b = strip(0,8,4),strip(1,6,3.8)
        self.assertEqual(O['overlap']([a,b]),dict(sharedPx=5,bNearerPx=5,bLeadMedianMm=200))
        self.assertEqual(O['overlap']([b,a]),dict(sharedPx=5,bNearerPx=0,bLeadMedianMm=-200))
        self.assertEqual(O['overlap']([a,strip(10,18,4)])['sharedPx'],0)

    def test_rival_paint_outside_own_faces_is_not_overlap(self):
        rgb = np.zeros((H,W,3),np.uint8)
        rgb[0,:5,0] = 255
        rgb[0,6:10,2] = 255
        section = dict(skin=[[0,0],[10/W,0]], visible=[[0,0],[5/W,0]])
        layers = O['layers'](section,rgb,0,[strip(0,5,4),strip(5,9,4)])
        self.assertEqual(layers,dict(y=0,clippedPx=5,rivalPaintPx=4,rivalPaintOnlyRivalFacePx=3,
                                     sharedFacePx=0,internalGapPx=0))

    def test_sill_lead_uses_the_kick_clock_and_reports_trigger_sensitivity(self):
        times = list(range(-1,100))
        ref = dict(m=[t/1000 for t in times])
        pulse = dict(ms=times,cars=[None,dict(sillMean=ref,cg=ref)])
        series = dict(sinceKickMs=times,sillM=[.05]*len(times),mountedM=ref['m'],massM=ref['m'])
        terms = dict(pair=[[0,1,2]]*len(times),continuous=[[0,-2,3]]*len(times))
        car = dict(series=series,impulses=dict(hood=terms,engine=terms))
        row = O['motion'](dict(cars=[car,car]),pulse)[4]
        self.assertEqual(row['ms'],42)
        self.assertEqual(row['sillLeadMm'],8)
        self.assertEqual(row['leadWithTriggerShiftMm'],[7,9])
        self.assertEqual(row['hoodVerticalNs'],[-1,-1])
        self.assertEqual(row['engineForwardNs'],5)
