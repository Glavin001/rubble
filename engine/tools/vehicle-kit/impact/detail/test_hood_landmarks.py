"""Image landmarks should distinguish turning, retreat and local lip bending."""
from pathlib import Path
import runpy
import unittest

import numpy as np

mod = runpy.run_path(str(Path(__file__).with_name('hood_landmarks.py')))


class LandmarkTests(unittest.TestCase):
    def test_turning_car_keeps_roof_relative_span(self):
        initial = np.array([[0., 1.], [3., 1.], [3., 2.], [3., 0.], [1., 1.5], [3., 1.5]])
        start = mod['overhead'](initial, dict(x=6., y=1., angle=0.))
        moved = initial @ np.array([[0., 1.], [-1., 0.]]) + [18., 31.]
        later = mod['overhead'](moved, dict(x=17., y=37., angle=90.))
        change = mod['change'](later, start, 10.)
        self.assertEqual(change['centreRemainingPct'], 100.)
        self.assertEqual(change['engagedRear']['approachPct'], 0.)
        self.assertNotEqual(change['engagedRear']['imageXPx'], 0.)

    def test_center_and_corners_independent_of_scan(self):
        start = np.array([8., 3., 3., 3., 8., 3.])
        current = start - [1., 1., 1.5, 0., 4., 1.]
        result = mod['change']((current, current), (start, start), 20.)
        self.assertEqual(result['centreRemainingPct'], 100.)
        self.assertEqual(result['engagedRear']['approachPct'], 7.5)
        self.assertEqual(result['scanFront']['approachPct'], 20.)
        self.assertEqual(result['oppositeRear']['retreatPx'], 0.)

    def test_open_lip_not_closed_by_an_imaginary_chord(self):
        lip = np.array([[100., 50.], [40., 20.], [20., 30.], [0., 0.]])
        self.assertEqual(mod['side'](lip, False)['rearDipPx'], 20.)
        silhouette = np.vstack([lip, [0., 80.], [100., 80.]])
        self.assertEqual(mod['side'](silhouette, True)['rearDipPx'], 20.)
        lip[:,1] += lip[:,0]*.5
        self.assertEqual(mod['side'](lip, False)['rearDipPx'], 20.)

    def test_reject_time_shift(self):
        with self.assertRaisesRegex(ValueError, 'Off-clock'):
            mod['rows'](dict(zero=718, frames=[dict(step=719, ms=0)]), {})


if __name__ == '__main__':
    unittest.main()
