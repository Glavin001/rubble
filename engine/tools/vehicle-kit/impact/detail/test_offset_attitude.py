"""Analytic controls for leading edge attitude, projection and impulse timing."""
from pathlib import Path
import runpy
import unittest

import numpy as np

P = runpy.run_path(str(Path(__file__).with_name('offset_attitude.py')))


class Attitude(unittest.TestCase):
    def test_opposing_edge_interpolation_and_no_extrapolation(self):
        a = np.array([[10,8,0], [30,6,10]])
        b = np.array([[40,10,15], [20,6,5]])
        row = P['common_edge'](a,b)
        self.assertEqual(row['x'], [20,25,30])
        self.assertEqual(row['heightBminusA'], [-1,.5,2])
        self.assertEqual(row['trackBminusA'], [0,0,0])
        self.assertIsNone(P['common_edge'](a,b+[11,0,0]))
        self.assertIsNone(P['common_edge'](a,b[::-1]))

    def test_depth_can_invert_apparent_height(self):
        camera = dict(eye=[10,2,0], at=[0,2,0], up=[0,1,0], fov=.5)
        h = np.zeros((2,7,3))
        h[:,:,1] = 1
        h[1,:,1] += .01
        h[1,4,0] = 1
        row = P['projection'](camera,h)
        self.assertLess(row['nearCorners']['bAboveAPx'], 0)
        self.assertGreater(row['centreTips']['bAboveAPx'], 0)
        self.assertGreater(row['bAboveARangePx'][1], 0)

    def test_ordinary_on_previous_row_and_continuous_on_current(self):
        rows = [dict(budget=dict(nextPairNs=[],ccDv=[])) for _ in range(6)]
        rows[2]['budget']['nextPairNs'] = [[2,[0,0,3]]]
        rows[4]['budget']['ccDv'] = [[2,[0,1,0]]]
        pair, cc = P['impulses'](rows,list('abcd'),[0,1,2,3])
        result = P['events'](2,np.stack([pair,-pair],1),np.stack([cc,-cc],1))
        self.assertEqual(result['firstOrdinary']['ms'], .5)
        self.assertEqual(result['firstVerticalContinuous']['ms'], 1)
        self.assertEqual(result['firstVerticalContinuous']['ccVerticalMps'][1], [0,-1,0])
