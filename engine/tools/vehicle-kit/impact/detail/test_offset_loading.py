"""Synthetic checks for the loaded offset launch and CG measurement sensitivity."""
from pathlib import Path
import runpy
import unittest

import numpy as np

loading = runpy.run_path(str(Path(__file__).with_name('offset_loading.py')))
motion = runpy.run_path(str(Path(__file__).with_name('offset_loads.py')))['motion']


class LoadingTests(unittest.TestCase):
    def setUp(self):
        self.points = np.array([(x, .3, z) for z in (0., -2.5) for x in (.7, .8, -.7, -.8)]
                               + [(0., .8, -.5)])
        self.mass = np.array([25.] * 8 + [1000.])
        self.wheels = [(name, [i*2, i*2+1]) for i, name in enumerate(('FL', 'FR', 'RL', 'RR'))]

    def test_oblique_target_uses_both_hubs_and_own_axle_direction(self):
        expected = dict(mass_kg=1200., front_kg=900., rear_kg=300., cg_aft_mm=625.,
                        cg_height_mm=716.667, wheelbase_mm=2500.)
        self.assertEqual(loading['launch'](self.points, self.mass, self.wheels), expected)
        a = np.radians(165)
        c, s = np.cos(a), np.sin(a)
        turn = np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])
        parked = self.points @ turn + [4., 0., -8.]
        self.assertEqual(loading['launch'](parked, self.mass, self.wheels[::-1]), expected)

    def test_missing_hub_or_invalid_mass_rejected(self):
        with self.assertRaisesRegex(ValueError, 'wheel hubs'):
            loading['launch'](self.points, self.mass, self.wheels[:3] + [('RR', [0, 7])])
        self.mass[0] = np.nan
        with self.assertRaisesRegex(ValueError, 'loaded masses'):
            loading['launch'](self.points, self.mass, self.wheels)

    def test_yaw_and_pitch_shift_virtual_points_in_track_coordinates(self):
        # A reference points along +Z, B starts facing -Z and pitches up
        # until its local +Y points along world +Z.
        ref = np.array([[0., 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1]])
        target = ref @ np.diag([-1, 1, -1])
        moved = target @ np.array([[1,0,0], [0,0,1], [0,-1,0]]) + [2,0,4]
        result = motion(ref, np.ones(4), np.stack([target, moved]), [0,1,2,3], 0)
        np.testing.assert_allclose(result['upLever'], [0., 1.], atol=1e-10)
        np.testing.assert_allclose(result['aftLever'], [0., -1.], atol=1e-10)

    def test_matching_total_does_not_mask_different_cg(self):
        ms = [0, 20, 42, 64, 94, 134, 145, 170]
        car = dict(launchLoads=loading['launch'](self.points, self.mass, self.wheels),
                   series=dict(sinceKickMs=ms, aftLever=[0.] + [-.1]*7,
                               upLever=[0.]*8, mountedM=[0.] + [.5]*7))
        ref = dict(source='example', sha256='test', test_mass_kg=1200., cg_aft_mm=625.)
        self.assertEqual(loading['compare'](car, ref)['loadMismatch'], [])
        report = loading['compare'](car, dict(ref, cg_aft_mm=825.))
        self.assertEqual(report['loadMismatch'], ['cg_aft_mm'])
        self.assertEqual(report['mountedTravel'][94]['atTestStationMm'], 480.)
        self.assertEqual(report['mountedTravel'][94]['atSimCgMm'], 500.)


if __name__ == '__main__':
    unittest.main()
