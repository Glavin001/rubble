"""Cases that differentiate a moving roof, a moving sill and a recycled node ID."""
from pathlib import Path
import runpy
import unittest

import numpy as np

probe = runpy.run_path(str(Path(__file__).with_name('offset_cabin.py')))


class CabinTests(unittest.TestCase):
    def setUp(self):
        self.rest = np.array([(x, 1., z) for z in (-1., -1.5, -2., -2.5) for x in (.5, -.5)]
                             + [(.5, 0., -1.), (-.5, 0., -1.)])
        self.roof = list(range(8))
        self.pair = [8, 9]

    def gauge(self, xyz):
        return probe['measure'](self.rest, xyz, self.roof, {'sill': self.pair}, 1)['gauges']['sill']

    def test_target_yaw_and_pitch_preserve_distances(self):
        a = np.radians(165.)
        y = np.array([[np.cos(a), 0., -np.sin(a)], [0., 1., 0.], [np.sin(a), 0., np.cos(a)]])
        pitch = np.array([[1., 0., 0.], [0., 0., 1.], [0., -1., 0.]])
        xyz = np.stack([self.rest @ y - 2., self.rest @ y, self.rest @ pitch @ y + 3.])
        g = self.gauge(xyz)
        for side in ('left', 'right', 'mean'):
            self.assertEqual(g[side]['travelMm'], g[side]['rigidMm'])
            for key in ('residualMm', 'frontChordChangeMm', 'rearChordChangeMm'):
                self.assertEqual(g[side][key], [0.] * 3)
        self.assertEqual(g['maxOmitShiftMm'], [0.] * 3)

    def test_uses_kick_and_same_side_front_and_rear(self):
        xyz = np.stack([self.rest.copy() for _ in range(3)])
        xyz[0] -= 2.
        xyz[2] += 1.
        xyz[2, 8, 1] -= .2
        xyz[2, 9, 2] += .3
        g = self.gauge(xyz)
        self.assertEqual(g['left']['frontChordChangeMm'], [0., 0., 200.])
        self.assertEqual(g['left']['rearChordChangeMm'][-1], round(1000*(np.hypot(1.2, 1.5)-np.hypot(1., 1.5)), 2))
        self.assertEqual(g['right']['travelMm'], [-2000., 0., 1300.])
        self.assertEqual(g['right']['residualMm'][-1], 300.)
        self.assertEqual(g['mean']['residualMm'][-1], 150.)
        xyz[2, 0, 2] += .1
        self.assertGreater(self.gauge(xyz)['maxOmitShiftMm'][-1], 0.)

    def test_reject_reversed_roof_side(self):
        self.roof[:2] = [1, 0]
        with self.assertRaisesRegex(ValueError, 'bilateral roof'):
            self.gauge(np.stack([self.rest, self.rest]))

    def test_reject_reassigned_body_or_wrong_hard_point(self):
        spec = probe['MIDSIZE']
        body = {p + side: (sign*x, y, z) for p, _, (x, y, z) in spec.values()
                for side, sign in [('l', 1), ('r', -1)]}
        hard = [dict(name=name, pos_m=point) for _, name, point in spec.values()]
        gauges = probe['gauges'](body, hard, spec)
        self.assertEqual(gauges['hingeFoot']['nodes'], ['b48l', 'b48r'])
        with self.assertRaisesRegex(ValueError, 'body station'):
            probe['gauges']({**body, 'b66r': body['b48r']}, hard, spec)
        hard[0]['name'] = 'declared_sill_l_0'
        with self.assertRaisesRegex(ValueError, 'hinge_pillar'):
            probe['gauges'](body, hard, spec)


if __name__ == '__main__':
    unittest.main()
