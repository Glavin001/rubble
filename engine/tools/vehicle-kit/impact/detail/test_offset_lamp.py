"""Synthetic tests for the optional 7371 visual and physical evidence."""
from pathlib import Path
import runpy
import unittest

import numpy as np

lamp = runpy.run_path(str(Path(__file__).with_name('offset_lamp.py')))


class Lamp(unittest.TestCase):
    def setUp(self):
        self.ids = dict(pivot=0, top=1, side=2, cover=3)
        self.housing = ['pivot', 'top', 'side']
        self.tie = dict(cover='cover', other='pivot', lostMs=None)
        self.events = dict(tab=dict(lamp=True, links=[self.tie]),
                           bolt=dict(lamp=False, links=[]))
        self.times = np.arange(-.5, 2, .5)
        pose = [[0, 0, 0], [0, .2, 0], [0, 0, .1], [.1, 0, 0]]
        self.xyz = np.tile(pose, (len(self.times), 1, 1))
        # Everything rotates and translates. A release can occur mid-series.
        self.xyz[2:] = self.xyz[2:] @ [[0, 1, 0], [-1, 0, 0], [0, 0, 1]] + [5, -4, 3]

    def measure(self):
        return lamp['motion'](self.xyz, self.times, self.ids, self.housing,
                              self.events, [0, 1, 1.5])

    def test_common_rigid_motion_and_pure_swing(self):
        result = self.measure()
        self.assertEqual(result['maxHousingRmsMm'], 0)
        self.assertEqual(len(result['ties']), 1)
        self.assertEqual(result['ties'][0]['peakVectorChangeMm'], 0)
        self.xyz[2, 3] = [4.9, -4, 3]
        self.xyz[3, 3] = [5, -3.89, 3]
        link = self.measure()['ties'][0]
        self.assertEqual(link['peakMs'], .5)
        self.assertEqual(link['peakVectorChangeMm'], 141.4)
        self.assertEqual(link['maxExtensionMm'], 10)

    def test_only_intact_pre_release_samples(self):
        self.tie['lostMs'] = 1
        self.xyz[3:, 3] += 50
        row = self.measure()['ties'][0]
        self.assertEqual(row['liveSamples'], 2)
        self.assertEqual(row['vectorChangeMm'], {0: 0, 1: None, 1.5: None})
        self.assertEqual(row['peakVectorChangeMm'], 0)
        self.tie['lostMs'] = -.5
        self.assertNotIn('peakVectorChangeMm', self.measure()['ties'][0])

    def test_bad_housing_or_time_step(self):
        self.times[2] += .1
        with self.assertRaisesRegex(ValueError, 'clock'):
            self.measure()
        self.times[2] = .5
        self.xyz[2, 1] = self.xyz[2, 2]
        with self.assertRaisesRegex(ValueError, 'frame'):
            self.measure()

    def test_visible_edge_shift_moves_with_lamp_and_rejects_noise(self):
        image = np.zeros((110, 300, 3), np.uint8)
        image[:, 42:50, 0] = 255  # eight isolated pixels
        image[:, 80:175, 0] = 96
        scan = lamp['edge_samples']
        shift = lamp['edge_shift']
        baseline = scan(image, (120, 40), 0)
        self.assertEqual(baseline, [-40]*9)
        image[:] = 0
        image[:, 185:225, 2] = 65
        changed = scan(image, (135, 40), 2)
        self.assertEqual(shift(baseline, changed), dict(
            fromLampPx=50, shiftPx=90, valid=9, lowPx=90, highPx=90))
        self.assertIsNone(shift(baseline, scan(image, (135, 40), 0))['shiftPx'])
        self.assertEqual(scan(image, (5, 40), 2), [None]*9)
        image[:, 165:180, 2] = 16
        uncertain = shift(baseline, scan(image, (135, 40), 2))
        self.assertEqual((uncertain['lowPx'], uncertain['highPx']), (70, 90))


if __name__ == '__main__':
    unittest.main()
