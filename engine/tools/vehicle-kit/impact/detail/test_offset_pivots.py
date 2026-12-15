from pathlib import Path
import runpy
import unittest
import numpy as np

mod = runpy.run_path(str(Path(__file__).with_name('offset_pivots.py')))


class Hinge(unittest.TestCase):
    def setUp(self):
        self.p = np.tile(np.array([[0,0,.2],[0,0,.18],[.3,0,0],[0,.3,0],[-.3,0,0]]),(4,1,1))
        self.t = np.arange(-1.,1.,.5)
        self.p[2,0,2] *= -1

    def test_reflected_solution_at_identical_link_lengths(self):
        np.testing.assert_allclose(np.ptp(np.linalg.norm(self.p[:,2:]-self.p[:,:1],axis=2),axis=0),0)
        for p in (self.p, self.p @ np.array([[0,1,0],[0,0,1],[1,0,0]])+4):
            report = mod['measure'](p,self.t,None)
            self.assertEqual(report['firstMs'],0.)
            self.assertEqual(report['peakMm'],380.)
            self.assertEqual(report['inverted'],[2])

    def test_ignore_release_and_moving_supports(self):
        self.assertEqual(mod['measure'](self.p,self.t,0.)['count'],0)
        self.p[2,1,2] *= -1
        self.assertEqual(mod['measure'](self.p,self.t,None)['count'],0)
        self.p[2,3] = self.p[2,4]
        with self.assertRaisesRegex(ValueError,'Collapsed'):
            mod['measure'](self.p,self.t,None)

    def test_unmatched_topology_cannot_pass_strict_gate(self):
        ids = ['hd0l','b6l','b0l','b26l','b47l']
        sites = dict(hood_hinge_l=[(0,2),(0,3),(0,4)])
        events = dict(hood_hinge_l=dict(first=None))
        self.assertEqual(mod['audit'](ids,sites,events,self.p,self.t)['l']['count'],1)
        sites['hood_hinge_l'].pop()
        self.assertEqual(mod['audit'](ids,sites,events,self.p,self.t),{})
