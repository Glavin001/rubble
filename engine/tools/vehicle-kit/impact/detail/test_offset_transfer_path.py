"""Small analytic controls for shared motion and projected part impulses."""
from pathlib import Path
import runpy
import unittest

import numpy as np

P = runpy.run_path(str(Path(__file__).with_name('offset_transfer_path.py')))


class TransferPath(unittest.TestCase):
    def setUp(self):
        rest = np.array([[0.,0.,0.],[1.,0.,0.],[0.,1.,0.],[0.,0.,1.]])
        moved = rest[:,[1,2,0]]+[.002,.003,.004]
        self.p = np.stack([rest,moved])
        self.v = np.diff(self.p,axis=0)*2000
        self.dv = np.array([[[2.,0,0],[1.,0,0],[0,1.,0],[0,0,1.]]])

    def hits(self):
        return P['shared_motion'](self.p,self.v,self.dv,(0,1))

    def test_active_rigid_transform_does_not_require_equal_velocities(self):
        match = self.hits()[0]
        self.assertEqual(match['maxErrorUm'],0)
        self.assertGreater(match['preCcDriftErrorMm'],.1)
        self.dv[0,0] = 0
        self.assertFalse(self.hits())

    def test_fixed_edge_distances_do_not_prove_rigidity(self):
        # Rotating a single vertex about B's axis keeps both its distances
        # intact. The fit across all six pair distances must still fail.
        a,b = self.p[1,2:]
        self.p[1,1] = 2*(a+b)/2-self.p[1,1]
        self.assertFalse(self.hits())

    def test_no_reflections_or_degenerate_fits(self):
        self.p[1,:,0] *= -1
        self.assertFalse(self.hits())
        self.p[:] = 0
        self.assertFalse(self.hits())

    def test_windows_include_first_kick_and_no_repeated_endpoints(self):
        signals = np.zeros((2,341,2,5))
        signals[1,[0,20,21],0,0] = [1.,2.,4.]
        signals[1,[20,21],0,1] = [8.,16.]
        signals[0] = -signals[1]
        groups = dict(engine=[0],body=[1])
        found = {20:dict(nodes=[0,1,2,3],maxErrorUm=.2,preCcDriftErrorMm=2.)}
        first,second,*_ = P['windows'](signals,found,groups,['e','b'])
        self.assertEqual(first['A']['total']['ordinary'],-3.)
        self.assertEqual(second['B']['parts']['engine']['ordinary'],4.)
        self.assertEqual(first['B']['engineCcDuringSharedStepsNs'],8.)
        self.assertEqual(second['B']['engineCcDuringSharedStepsNs'],0.)
        with self.assertRaisesRegex(ValueError,'partition'):
            P['windows'](signals,found,dict(engine=[0,1],body=[1]),['e','b'])
