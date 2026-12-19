from pathlib import Path
import runpy
import unittest

try:
    import numpy as np
except ImportError:
    raise unittest.SkipTest('Engine load checks need NumPy')

path = runpy.run_path(str(Path(__file__).with_name('offset_mount_path.py')))


class MountPath(unittest.TestCase):
    def setUp(self):
        self.q = dict(beamType='|NORMAL',beamDamp=0.,beamSpring=100.,beamDeform=10.,
                      beamStrength=1000.,breakGroup='mount')
        self.ids = ['engine','rail']
        self.parts = dict(engine=dict(nodes=[[],['engine']],beams=[[]]),
                          body=dict(beams=[[],['rail','engine',self.q]]))

    def impulses(self, lengths, speeds=None):
        _,rows = path['links'](self.parts,self.ids,[])
        p = np.zeros((len(lengths),2,3))
        p[:,0,2] = lengths
        v = np.zeros_like(p)
        if speeds is not None:
            v[:,0,2] = speeds
        ref = np.array([[0.,0.,1.],[0.,0.,0.]])
        # Convert back to Newtons on the carrier. Positive pulls it forward.
        return path['reconstruct'](ref,p,v,rows)[:,0,2]/path['DT']

    def test_reversed_carrier_authored_link_and_dashpot(self):
        self.q['beamDamp'] = 2.
        np.testing.assert_allclose(self.impulses([1.,.95],[2.,0.]),[4.,-5.])

    def test_yield_then_unload_with_updated_rest_length(self):
        np.testing.assert_allclose(self.impulses([1.2,1.1,1.21]),[15.,0.,11.],atol=1e-10)
        np.testing.assert_allclose(self.impulses([.8,.9,.79]),[-15.,0.,-11.],atol=1e-10)

    def test_stop_is_slack_even_with_closing_velocity(self):
        self.q.update(beamType='|SUPPORT',beamPrecompression=.5,beamLongBound=100.,
                      beamDamp=10.,breakGroup='')
        np.testing.assert_allclose(self.impulses([.75,.45],[-2.,0.]),[0.,-5.])

    def test_broken_or_unsupported_link_fails_closed(self):
        with self.assertRaisesRegex(ValueError,'broke'):
            path['links'](self.parts,self.ids,[('rail','engine',42)])
        self.q.update(dampCutoffHz=10)
        with self.assertRaisesRegex(ValueError,'Unsupported'):
            self.impulses([1.])

    def test_no_error_cancellation_across_steps_or_axes(self):
        out = np.zeros((2,1,3))
        measured = np.array([[1.,-1.,0.],[-1.,1.,0.]])
        self.assertEqual(path['verify'](-measured[:,None],measured),0.)
        with self.assertRaisesRegex(ValueError,'mismatch'):
            path['verify'](out,measured)

    def test_window_excludes_opening_step_and_separates_correction(self):
        signal = np.zeros((85,2,5))
        signal[40:,0,2] = -1.25
        out = np.ones((85,1,3))
        row = path['window'](20,42,signal,[0],out,[(0,1,self.q)],np.full(85,-.25),
                             self.ids,dict(cabin=[1],sill=[1]))
        self.assertEqual(row['carrierNs'],dict(mount=44.))
        self.assertEqual(row['carrierCentredNs'],11.)
        self.assertEqual(row['engine']['beamsAndCentred'],-55.)


if __name__=='__main__':
    unittest.main()
