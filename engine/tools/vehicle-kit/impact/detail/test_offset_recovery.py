"""Analytical bar-end motions, with independent vehicle and member rotation."""
from pathlib import Path
import runpy
import unittest

import numpy as np

probe = runpy.run_path(str(Path(__file__).with_name('offset_recovery.py')))


class RecoveryTests(unittest.TestCase):
    def test_rotation_extension_and_sign_reversal(self):
        v = np.array([[0., 30., 40.], [0., 60., 80.], [30., 0., -40.]])
        s = probe['segment'](v, 0)
        np.testing.assert_allclose(s['lengthMm'], [50, 100, 50])
        np.testing.assert_allclose(s['turnMm'], [0, 0, -80])
        np.testing.assert_allclose(s['stretchMm'], [0, 40, 0])
        self.assertGreater(s['angleDeg'][2], 90)

    def test_combined_change_splits_symmetrically(self):
        v = np.array([[0., 0., 100.], [0., -120., 160.]])
        result = probe['segment'](v, 0)
        self.assertAlmostEqual(result['stretchMm'][1], 90.)
        self.assertAlmostEqual(result['turnMm'][1], -30.)
        reverse = probe['segment'](v, 1)
        for term in ('stretchMm', 'turnMm', 'returnMm'):
            self.assertAlmostEqual(result[term][1], -reverse[term][0])
        with self.assertRaisesRegex(ValueError, 'collapsed'):
            probe['segment'](np.zeros((2, 3)), 0)

    def test_opposing_vehicle_uses_roof_frame_and_shared_interval(self):
        ids = 'r0 r1 r2 r3 tl rl bl tr rr br'.split()
        paths = {'left': ids[4:7], 'right': ids[7:]}
        rest = np.array([(x, 1., z) for x in (.4, -.4) for z in (-1., -2.)]
                        + [(x, .5, z) for x in (.5, -.5) for z in (0., .3, .6)])
        frames = np.stack([rest.copy() for _ in range(4)])
        frames[1, 4:7, 2] -= [.05, .10, .20]
        frames[2, 4:7, 2] -= [.02, .05, .09]
        # A later, deeper setback must not move either checkpoint.
        frames[3, 6, 2] -= .25
        yaw = np.radians([165., 170., 180., 190.])
        for i, a in enumerate(yaw):
            c, s = np.cos(a), np.sin(a)
            frames[i] = frames[i] @ [[c, 0., -s], [0., 1., 0.], [s, 0., c]] + i
        params = (ids, rest, frames, list(range(4)), paths)
        car = probe['car_path'](*params, [], 1, 2)
        left = car['left']
        self.assertEqual(left['setbackMm'][1], [50., 100., 200.])
        self.assertEqual(left['summary'], dict(towerMm=30., diagonalStretchMm=20.,
                                               diagonalTurnMm=0., supportStretchMm=60.,
                                               supportTurnMm=0., returnMm=110.))
        self.assertEqual(car['right']['returnMm'], [0.] * 4)
        self.assertAlmostEqual(car['barYawDeg'][1], np.degrees(np.arctan(.2)), places=3)
        with self.assertRaisesRegex(ValueError, 'Broken recovery path'):
            probe['car_path'](*params, [('bl', 'rl', 1.)], 1, 2)

    def test_missing_or_off_clock_sample(self):
        time = [-.5, 0, .5, 1.]
        self.assertEqual(probe['interval'](time, .5, 1.), (2, 3))
        for interval in [(-.5, .5), (1., 0.), (0., .75), (0., 0.)]:
            with self.assertRaises(ValueError):
                probe['interval'](time, *interval)

    def test_require_mirrored_sites_and_a_real_support(self):
        body, bar = ({'nodes': [[]], 'beams': [[]]} for _ in range(2))
        for prefix, point, part in [('t', probe['BODY']['tower'][2], body),
                                    ('r', probe['BODY']['rail'][2], body), ('b', probe['END'], bar)]:
            x, y, z = point
            for side, sign in zip('lr', (1, -1)):
                part['nodes'].append([prefix + side, sign*x, -z, y])
        for side in 'lr':
            body['beams'].append(['t'+side, 'r'+side, dict(beamType='|NORMAL')])
            bar['beams'].append(['b'+side, 'r'+side, dict(beamType='|SUPPORT')])
        declared = [dict(name=name, pos_m=p) for _, name, p in probe['BODY'].values()]
        paths, _ = probe['paths'](body, bar, declared)
        self.assertEqual(paths['right'], ['tr', 'rr', 'br'])
        bar['beams'][1][2]['beamType'] = '|NORMAL'
        with self.assertRaisesRegex(ValueError, 'SUPPORT'):
            probe['paths'](body, bar, declared)
        bar['nodes'][1][1] *= -1
        with self.assertRaisesRegex(ValueError, 'steel end'):
            probe['paths'](body, bar, declared)


if __name__ == '__main__':
    unittest.main()
