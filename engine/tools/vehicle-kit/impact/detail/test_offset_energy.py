import runpy
import unittest
from pathlib import Path

try:
    import numpy as np
except ImportError:
    raise unittest.SkipTest('Energy checks need NumPy')

energy = runpy.run_path(str(Path(__file__).with_name('offset_energy.py')))


class OffsetEnergyTests(unittest.TestCase):
    def test_orthogonal_kinetic_split(self):
        # Six one-kilogram points translating at 4 m/s, rotating at 2 rad/s
        # and expanding radially at 3 m/s. Izz = 4 kg m².
        r = np.concatenate((np.eye(3), -np.eye(3)))
        p = r + np.array([2.,4.,-6.])
        v = np.array([0.,0.,4.]) + np.cross([0.,0.,2.],r) + 3*r
        ke = energy['kinetic'](p[None],v[None],np.ones(6))
        for key, joules in dict(total=83,translation=48,rotation=8,residual=27).items():
            self.assertAlmostEqual(ke[key][0]*1000,joules)
        with self.assertRaises(ValueError):
            energy['kinetic'](p[None],v[None],np.zeros(6))

    def test_rigid_yaw_cancels_and_crushed_nose_counts_by_mass(self):
        # Rigid cabin extrapolated to the original nose. The 2 kg front
        # point on a 5 kg body travels another 100 mm along world Z.
        ref = np.array([[0,0,2],[0,0,0],[1,0,0],[0,1,0]],float)
        yaw = np.array([[0,0,-1],[0,1,0],[1,0,0]])
        p = np.stack([ref,ref@yaw+[1,2,3],ref@yaw+[3,2,1]])
        p[2,0,2] += .1
        bins = energy['centroid_lead'](ref,p,np.array([2.,1.,1.,1.]),[1,2,3],0)
        expected = np.zeros((3,5))
        expected[2,0] = 40.
        np.testing.assert_allclose(bins,expected,atol=1e-9)

    def test_timing_uses_first_post_trigger_sample_and_no_extrapolation(self):
        clock = np.arange(-30,300.5,.5)
        mm = np.zeros_like(clock)
        mm[clock<0] = 190
        mm[clock==42.5] = 150
        mm[clock==44] = 151
        self.assertEqual(energy['crossing'](mm,clock,100),42.5)
        self.assertIsNone(energy['crossing'](mm,clock,160))

    def test_ignore_failed_instrument_and_reject_misregistered_frame(self):
        clock = np.arange(-30,300.5,.5)
        sim = {k:np.zeros_like(clock) for k in ['massM','sillM','mountedM']}
        source = dict(sillMean=dict(m=[0]*321),cg=None)
        bins = np.zeros((len(clock),5))
        result = energy['motion'](sim,source,clock,bins)
        self.assertNotIn('testMount',result['travelMm'][42])
        self.assertNotIn('testMount',result['firstSampleMs'][100])
        bins[144,2] = 1
        with self.assertRaisesRegex(ValueError,'Centroid'):
            energy['motion'](sim,source,clock,bins)

    def test_queued_force_and_immediate_correction_count_once(self):
        # A queued 8 Ns and an immediate -2 m/s at 2 kg give 2 m/s
        # at step end. The midpoint assigns +8 and -4 J respectively.
        rows = [dict(budget=dict(ccDv=[],nextPairNs=[])) for _ in range(602)]
        rows[0]['budget']['nextPairNs'] = [[0,[0,0,8]]]
        rows[1]['budget']['ccDv'] = [[0,[0,0,-2]]]
        v = np.zeros((602,1,3))
        v[1:,0,2] = 2
        s = dict(pairWorkKj=[0]+[.008]*601,workKj=[0]+[-.004]*601)
        run = energy['impulse_check'](rows,v,np.array([2.]),s,0)
        self.assertEqual(run[42]['delta'],[0,0,4])
        self.assertEqual(run[42]['other'],[0,0,0])
        rows[1]['budget']['nextPairNs'] = rows[0]['budget'].pop('nextPairNs')
        rows[0]['budget']['nextPairNs'] = []
        with self.assertRaisesRegex(ValueError,'timing'):
            energy['impulse_check'](rows,v,np.array([2.]),s,0)
