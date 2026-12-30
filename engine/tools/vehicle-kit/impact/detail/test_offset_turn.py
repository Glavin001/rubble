"""Mechanical fixtures for the offset turn audit, without saved rig files."""
from pathlib import Path
import runpy
import unittest

import numpy as np

probe = runpy.run_path(str(Path(__file__).with_name('offset_turn.py')))


class ForceTests(unittest.TestCase):
    def step(self, length, speed=0., support=False, live=True, rest=1.):
        values = [length, speed, rest, 20., 20., 100., 5., support, live]
        return [float(x[0]) for x in probe['force_step'](*(np.array([v]) for v in values))]

    def test_open_support_and_released_link(self):
        self.assertEqual(self.step(1.1, -.5, True)[:3], [0., 0., 0.])
        self.assertEqual(self.step(.8, -.5, True, False)[:3], [0., 0., 0.])
        self.assertAlmostEqual(self.step(.9, -.5, True)[0], 12.5)

    def test_two_yield_directions_include_half_force_and_rest_update(self):
        # Trial ±40 N. The 20 N yield point leaves 2 J stored from 8 J.
        for sign in (-1, 1):
            f, stored, loss, rest, *_ = self.step(1 + sign*.4)
            self.assertAlmostEqual(f, -sign*30)
            self.assertAlmostEqual(stored, 8)
            self.assertAlmostEqual(loss, 6)
            self.assertAlmostEqual(rest, 1 + sign*.2)

    def test_compression_floor_recomputes_force(self):
        values = [.04, 0., .2, 1., 1., 100., 5., False, True]
        f, _, _, rest, *_ = probe['force_step'](*(np.array([v]) for v in values))
        self.assertAlmostEqual(rest[0], .1)
        self.assertAlmostEqual(f[0], 6.)

    def test_rigid_acceleration_and_equal_opposite_forces(self):
        g = probe['generalized']
        self.assertEqual(g(6, 9, 2, 3), 0.)
        self.assertEqual(g(-15, 15, 2, 3), 15.)
        with self.assertRaises(ValueError):
            g(1, 1, 0, 1)

    def test_tangent_omits_axial_change_only(self):
        d = np.array([[0., 1., 0.], [0., 2., 0.], [1., 1., -1.]])
        np.testing.assert_allclose(probe['tangent'](d), [[0., 0., 0.], [1., 0., -1.]])
        with self.assertRaisesRegex(ValueError, 'Collapsed'):
            probe['tangent'](np.array([[1., 0., 0.], [-1., 0., 0.]]), midpoint=True)


class MotionTests(unittest.TestCase):
    def setUp(self):
        self.ids = ['tower', 'rail', 'hub', 'other']
        self.rest = np.array([[0., 0., 0.], [0., 1., 0.], [1., 1., 0.], [-1., 1., 0.]])
        self.points = np.stack([self.rest.copy() for _ in range(3)])
        self.points[1, 2, 0] += .1
        self.points[2, 1, 0] += .02
        # +10 N along X acts during 1→2. The rail has mass 3 kg.
        self.v = np.zeros_like(self.points)
        self.v[2, 1, 0] = 10 * probe['DT'] / 3
        self.mass = np.array([1., 3., 1., 1.])
        self.settings = dict(beamSpring=100., beamType='|NORMAL', beamDeform=50., beamDamp=0.)
        self.beams = [(2, 1, 'hub_fl', self.settings)]
        self.samples = [dict(budget=dict(broken=[], elasticJ=e)) for e in (0., .5, .02)]
        self.rotation = np.tile(np.eye(3), (3, 1, 1))

    def reconstruct(self):
        return probe['REBOUND']['reconstruct'](self.samples, self.points, self.v, self.rest, self.beams)[0]

    def run_motion(self):
        return probe['measure'](self.samples, self.points, self.v, self.rest, self.mass, self.beams,
                                self.reconstruct(), self.ids, self.ids[:2], self.rotation, 0, 2)

    def test_force_timing_and_mass_weighted_work(self):
        result = self.run_motion()
        self.assertEqual(result['series']['hubTurnJ'], [0., 0., .05])
        self.assertEqual(result['measuredTurnJ'], .05)
        self.assertEqual(result['residualTurnJ'], 0.)
        self.assertEqual(result['groups']['hub']['storedDropJ'], -.02)
        # Omitting a non-beam impulse must not credit it to the spring.
        self.v[2, 1, 0] *= 2
        self.assertEqual(self.run_motion()['residualTurnJ'], .05)

    def test_body_coordinates_and_endpoint_order(self):
        rot = np.array([[0., 0., 1.], [0., 1., 0.], [-1., 0., 0.]])
        self.points = self.points @ rot + 3.
        self.v = self.v @ rot
        self.rotation[:] = rot.T
        self.beams = [(1, 2, 'hub_fr', self.settings)]
        result = self.run_motion()
        self.assertEqual(result['beamTurnJ'], .05)
        self.assertEqual(result['residualTurnJ'], 0.)

    def test_cancellation_is_visible_in_group_totals(self):
        self.beams.append((3, 1, 'hub_fl', self.settings))
        self.points[1, 3, 0] -= .1
        self.samples[1]['budget']['elasticJ'] = 1.
        self.samples[2]['budget']['elasticJ'] = .04
        hub = self.run_motion()['groups']['hub']
        self.assertEqual((hub['count'], hub['turnJ']), (2, 0.))
        self.assertEqual((hub['assistingLinksJ'], hub['resistingLinksJ']), (.05, -.05))

    def test_yield_before_window_changes_starting_force(self):
        # The first point stretches by 300 mm and shifts rest by 100 mm.
        # The second holds the new rest length. Restarting from pristine
        # would incorrectly report a 10 N force in the selected window.
        self.settings['beamDeform'] = 20.
        self.points[0, 2, 0] = 1.30
        self.samples[0]['budget']['elasticJ'] = 4.5
        self.samples[1]['budget']['elasticJ'] = 0.
        stored = self.reconstruct()
        _, _, force, _ = probe['replay'](self.samples, self.points, self.v, self.rest,
                                          self.beams, stored, 1, 2)
        np.testing.assert_allclose(force, 0., atol=1.e-10)
        with self.assertRaisesRegex(ValueError, 'Selected member energy'):
            probe['replay'](self.samples, self.points, self.v, self.rest, self.beams, stored+1, 1, 2)

    def test_released_member_cannot_transmit_work(self):
        for sample in self.samples[1:]:
            sample['budget'].update(broken=[[1, 2]], elasticJ=0.)
        result = self.run_motion()
        self.assertEqual(result['beamTurnJ'], 0.)
        self.assertEqual(result['residualTurnJ'], .05)

    def test_fails_closed_on_unsupported_force_and_bad_ledger(self):
        self.settings['beamPlastic'] = .25
        with self.assertRaisesRegex(ValueError, 'Unsupported force'):
            self.run_motion()
        del self.settings['beamPlastic']
        self.samples[2]['budget']['elasticJ'] = 11.
        with self.assertRaisesRegex(ValueError, 'GPU ledger'):
            self.run_motion()


if __name__ == '__main__':
    unittest.main()
