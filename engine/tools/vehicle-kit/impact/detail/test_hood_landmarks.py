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

    def close(self, dy, impact=0, reverse=False):
        # B faces left. The leading seam changes slope at the tape.
        ref = np.array([[30., 60.], [20., 50.]])
        hull = np.array([[60., 10.], [20., 50.], [60., 90.], [90., 50.]])
        tape = np.array([[110., 65.], [20., 50.]])  # cowl outside crop
        return mod['close_stagger'](ref[::-1] if reverse else ref,
                                    hull + [0., dy], tape + [0., dy], [100, 100], impact)

    def test_close_zero_shift_is_the_raw_scan(self):
        row = self.close(0)
        for key in ('realStaggerPx', 'simStaggerPx', 'simTapeStaggerPx', 'simFixedStaggerPx'):
            self.assertEqual(row[key], 10.)
        self.assertEqual(row['tapeShiftPx'], 0.)

    def test_close_translation_and_fixed_impact_control(self):
        first = self.close(10, 10)
        self.assertEqual(first['simFixedStaggerPx'], first['simTapeStaggerPx'])
        moved = self.close(20, 10)
        self.assertEqual(moved['simStaggerPx'], -10.)
        self.assertEqual(moved['simFixedStaggerPx'], -10.)
        self.assertEqual(moved['simTapeStaggerPx'], 10.)
        self.assertEqual(moved['simTapePointsPx'], [[30., 80.], [20., 70.]])
        self.assertEqual(self.close(-15)['tapeShiftPx'], -15.)

    def test_close_cropped_translated_row_has_no_estimate(self):
        row = self.close(40)
        self.assertEqual(row['simStaggerPx'], -10.)
        self.assertIsNone(row['simTapePointsPx'])
        self.assertIsNone(row['simTapeStaggerPx'])
        with self.assertRaisesRegex(ValueError, 'leading seam'):
            self.close(0, reverse=True)


if __name__ == '__main__':
    unittest.main()
