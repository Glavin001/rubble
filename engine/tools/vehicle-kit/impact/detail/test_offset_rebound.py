import runpy
import unittest
from pathlib import Path

import numpy as np

probe = runpy.run_path(str(Path(__file__).with_name('offset_rebound.py')))


class SpringbackTests(unittest.TestCase):
    def test_ec_before_rest_update_and_hardening(self):
        # A 1 m plain link has shortened 0.2 m and exceeded a 100 N threshold.
        state = probe['evolution'](*map(np.array, [
            [.8], [0.], [1.], [100.], [100.], [1000.], [0.], [False], [True], [105.]]))
        np.testing.assert_allclose(np.asarray(state).ravel(), [20., .9, 105., 100.])

    def test_broken_and_open_support_have_no_load(self):
        stored, rest, tc, tt = probe['evolution'](*map(np.array, [
            [1.2, .75, .02], [0.] * 3, [1., 1., .08], [10.] * 3, [10.] * 3, [1000.] * 3,
            [0.] * 3, [True, False, True], [True, False, True], [np.inf] * 3]))
        np.testing.assert_allclose(stored, [0., 0., 1.8])
        np.testing.assert_allclose(rest, [1., 1., .08])
        np.testing.assert_allclose(tc, [10.] * 3)
        np.testing.assert_allclose(tt, [10.] * 3)

    def test_two_steps_unload_and_bad_ledger_fails(self):
        beams = [(0, 1, 'body.nose', dict(beamType='|NORMAL', beamSpring=1000.,
                                        beamDamp=0., beamDeform=100.))]
        samples = [dict(budget=dict(broken=[], elasticJ=e)) for e in [20., 0.]]
        rest = np.array([[0., 0., 0.], [1., 0., 0.]])
        xyz = np.stack([.8 * rest, .9 * rest])
        args = samples, xyz, np.zeros_like(xyz), rest, beams
        energy, error = probe['reconstruct'](*args)
        np.testing.assert_allclose(error, 0., atol=1e-8)
        np.testing.assert_allclose(energy[:, 0], [20., 0.])
        samples[1]['budget']['elasticJ'] = 15.
        with self.assertRaisesRegex(ValueError, 'ledger'):
            probe['reconstruct'](*args)

    def test_cannot_attribute_duplicate_edges(self):
        beam = (0, 1, 'body.nose', dict(beamType='|NORMAL'))
        with self.assertRaisesRegex(ValueError, 'Duplicate'):
            probe['reconstruct']([], [], [], np.zeros((2, 3)), [beam, beam])


if __name__ == '__main__':
    unittest.main()
