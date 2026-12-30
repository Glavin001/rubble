"""C004 fender controls on synthetic image pairs."""
from pathlib import Path
import runpy
import unittest
from unittest.mock import patch

import numpy as np

tool = runpy.run_path(str(Path(__file__).with_name('offset_fender_disk.py')))


def frame(*centres, angle=0):
    result = np.full((156, 208, 3), 110, np.uint8)
    y, x = np.indices(result.shape[:2]) + .5
    theta = np.deg2rad(angle)
    for cx, cy in centres:
        u, v = x-cx, y-cy
        a = u*np.cos(theta) + v*np.sin(theta)
        b = v*np.cos(theta) - u*np.sin(theta)
        disk = u*u+v*v <= 100
        result[disk & (a*b < 0)] = [234, 220, 110]
        result[disk & (a*b >= 0)] = 21
    return result


class FenderDisk(unittest.TestCase):
    def test_rotating_marker_and_clipped_region(self):
        for angle in (-30, 0, 30):
            image = frame((84, 63), angle=angle)
            hit = tool['locate'](image, (90, 75))
            self.assertEqual(hit['xy'], [84, 63])
            self.assertEqual(tool['locate'](image, (9, 60))['status'], 'clipped')

    def test_occlusion_and_duplicate_rejected(self):
        check = lambda f: tool['locate'](f, (100, 80))
        hidden = frame((100, 80))
        hidden[:, 100:] = 110
        for image in (hidden, frame(), frame((82, 80), (119, 80))):
            self.assertNotIn('xy', check(image))
        self.assertEqual(check(frame((82, 80), (119, 80)))['status'], 'ambiguous')

    def test_fender_origin_cancels_lamp_motion_and_tracks_only_current_trial(self):
        # Marker moved left by 20, lamp by 28 and edge by 11.
        # The lamp-relative signal is +17. Disk-relative motion is +9.
        track = tool['track']
        start = dict(lamp=[156, 80], edge=dict(shiftPx=0, fromLampPx=-14, lowPx=0, highPx=0))
        end = dict(lamp=[128, 80], edge=dict(shiftPx=17, fromLampPx=3, lowPx=14, highPx=23))
        images = [frame((100, 80)), frame((80, 84))]
        with patch.dict(tool['PEEL']['SIDE']['SEEDS'], simulation=[None, (100, 80)]):
            run = lambda frames: track(frames, [start, end], 'simulation')[1]
            row = run(images)
            self.assertEqual((row['diskDx'], row['diskDy']), (-20, 4))
            self.assertEqual((row['shiftPx'], row['lowPx'], row['highPx']), (9, 6, 15))
            self.assertEqual(run([images[0], frame((89, 84))])['shiftPx'], 0)
            self.assertIsNone(run([images[0], frame()])['shiftPx'])
            self.assertIsNone(run([frame(), images[1]])['shiftPx'])
            end['edge']['shiftPx'] = None
            self.assertIsNone(run(images)['shiftPx'])

    def test_mismatched_reference_fails(self):
        movie = dict(referenceMovie="a", rigDigest="rig", nodesHash="trace", clock="contact",
                     trialViews={}, zero=700, rows=[dict(ms=ms, reference={'lamp':[0,0]}, simulation={'lamp':[0,0]})
                                                  for ms in tool['PEEL']['SEEDS']])
        images = np.zeros((7, 1, 2, 3), np.uint8)
        build = tool['build']
        responses = [(movie, images), (movie, images+1)]
        with patch.dict(tool['PEEL'], build=lambda *a, **kw: responses.pop(0)), \
                patch.dict(build.__globals__, W=1, track=lambda *args: [{}]*7):
            with self.assertRaisesRegex(ValueError, 'Reference changed'):
                build(Path('folder'), [('A', 'rig', 'run'), ('B', 'rig2', 'run2')])


if __name__ == '__main__':
    unittest.main()
