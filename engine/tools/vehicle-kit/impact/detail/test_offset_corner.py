from pathlib import Path
import runpy
import unittest

import numpy as np


corner = runpy.run_path(str(Path(__file__).with_name('offset_corner.py')))


class Corner(unittest.TestCase):
    def test_lip_follows_a_sloped_real_section(self):
        triangle = np.array([[[0, 0, 1], [1, .5, 0], [0, 0, -1]]])
        np.testing.assert_allclose(corner['lip'](triangle, .6), [.6, .3, .4])
        with self.assertRaisesRegex(ValueError, 'does not reach'):
            corner['lip'](triangle, 1.1)

    def test_fit_checks_recessed_and_low_points_together(self):
        for x, y in [(31, 0), (-28, 15), (0, -31), (np.nan, 0)]:
            with self.assertRaisesRegex(ValueError, 'hd2r'):
                corner['require_fit']({'hd2r': dict(forwardMm=x, upMm=y)})
        corner['require_fit']({'hd2l': dict(forwardMm=18, upMm=-24)})

    def test_one_edge_does_not_extend_past_its_end(self):
        a, b = np.zeros(3), np.array([1., 0, 0])
        self.assertEqual(corner['witness'](b*1.2, a, b), dict(gapMm=200., fraction=1.))
        with self.assertRaisesRegex(ValueError, 'Collapsed'):
            corner['witness'](b, a, a)

    def test_integrates_pair_impulses_from_impact_along_the_initial_rearward_axis(self):
        ms = np.arange(-1., 94.5, .5)
        q = np.zeros((len(ms), 3))
        q[ms >= 20] = [0, .08, -.2]
        pair = np.zeros_like(q)
        pair[ms == -1, 0] = 10
        pair[ms == 12.5, 0] = 3
        correction = np.zeros_like(q)
        correction[ms == 20, 0] = -1
        path = corner['path'](ms, q, pair, correction, np.array([1, 0, 0]))
        self.assertEqual(path['pair1NsMs'], 12.5)
        self.assertEqual(path['pairRearwardNs'][0], 3)
        self.assertEqual(path['continuousRearwardNs'][0], -1)
        self.assertEqual(path['setbackMm'][0], 200)
        self.assertEqual(path['riseMm'][0], 80)


if __name__ == '__main__':
    unittest.main()
