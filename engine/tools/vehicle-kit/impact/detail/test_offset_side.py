"""Exercise B side labels without downloaded frames."""
from pathlib import Path
import runpy
import unittest

import numpy as np

side = runpy.run_path(str(Path(__file__).with_name('offset_side.py')))


def marker(image, x, y):
    image[y-5:y, x:x+5] = 255
    image[y:y+5, x-5:x] = 255


class SideMarkers(unittest.TestCase):
    def test_tracks_local_displacements_of_both_halves(self):
        frames = np.zeros((95, 96, 2304), dtype=np.uint8)
        for i, frame in enumerate(frames):
            for half, pair in enumerate(side['SEEDS'].values()):
                for j, (x, y) in enumerate(pair):
                    marker(frame, 1152*half+x-i, y-400+j*(i//10)*(1-2*half))
        result = side['follow'](frames)
        real, sim = result['reference'][-1], result['simulation'][-1]
        self.assertEqual(real['door']['leftPx'], 94)
        self.assertEqual(real['forward']['downPx'], 9)
        self.assertEqual(sim['forward']['downPx'], -9)
        self.assertGreater(real['tiltChangeDeg'], 0)
        self.assertLess(sim['tiltChangeDeg'], 0)

    def test_no_fallback_on_missing_or_clipped_quadrants(self):
        image = np.zeros((45, 45), dtype=np.uint8)
        with self.assertRaisesRegex(ValueError, 'Weak'):
            side['locate'](image, 20, 20)
        marker(image, 27, 20)
        with self.assertRaisesRegex(ValueError, 'clipped'):
            side['locate'](image, 20, 20)
        with self.assertRaisesRegex(ValueError, 'left'):
            side['locate'](image, 11, 20)
        with self.assertRaisesRegex(ValueError, 'both'):
            side['follow'](image[None])


if __name__ == '__main__':
    unittest.main()
