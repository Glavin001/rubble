"""A different image cut and a torn edge must not masquerade as a material fold."""
from pathlib import Path
import runpy
import unittest

import numpy as np

mod = runpy.run_path(str(Path(__file__).with_name('offset_hood.py')))
NAMES = ['hd0l', 'hd5l', 'hd4l', 'hd7l', 'hd3l', 'hd6l']
TRIANGLES = [[0, 1, 2], [0, 2, 5], [2, 3, 4], [2, 4, 5]]
XY = np.array([[1., 1.], [1., 0.], [.5, 0.], [0., 0.], [.2, 1.], [.5, 1.]])
XYZ = np.column_stack((XY[:, 1], np.zeros(len(XY)), 1.-XY[:, 0]))


def shot(ms, tape, faces=TRIANGLES):
    def track(points):
        view = dict(nodes=points, tape=[[1., tape]])
        return dict(views={'009': view}, triangles=faces)
    return dict(ms=ms, tracks=[track(np.column_stack((1.-XY[:, 0], XY[:, 1]))), track(XY)])


class HoodTests(unittest.TestCase):
    def test_scan_migrates_while_material_stays_put(self):
        for car in [0, 1]:
            initial, after = mod['survey']([shot(0, 0.), shot(42, .5)], car, NAMES, [XYZ, XYZ])
            self.assertEqual(initial['scanPct'], 100.)
            self.assertEqual(after['scanPct'], 94.4)
            self.assertEqual(after['fixedImagePct'], 100.)
            self.assertEqual(after['fixedForeAftPct'], 100.)
            self.assertEqual(after['cuts'][0], ['hd7l', 'hd3l', .75])
            self.assertEqual(after['outer']['riseMm'], 0.)

    def test_camera_lines_stop_when_the_first_edge_is_lost(self):
        for car in [0,1]:
            frames = [shot(0,0.),shot(42,.5),shot(64,0.,[]),shot(94,0.)]
            base, moved, gone, after = mod['image_trace'](frames, car)
            self.assertEqual(base, moved)
            self.assertEqual(moved['pct'], 100.)
            self.assertIsNone(gone)
            self.assertIsNone(after)

    def test_measure_relative_motion_and_signed_fold(self):
        moved = XYZ.copy()
        moved[:, 2] -= .1
        moved[[3,4], 2] -= .18
        moved[2, 1], moved[5, 1] = .12, -.07
        _, after = mod['survey']([shot(0, 0.), shot(94, 0.)], 1, NAMES, [XYZ, moved])
        self.assertEqual(after['frontSetbackMm'], 280.)
        self.assertEqual(after['rearSetbackMm'], 100.)
        self.assertEqual(after['fixedForeAftPct'], 80.)
        self.assertEqual(after['inner']['riseMm'], 120.)
        self.assertEqual(after['outer']['riseMm'], -70.)

    def test_retired_face_stops_measurement_across_that_edge(self):
        remaining = [TRIANGLES[i] for i in [0, 1, 3]]
        _, after = mod['survey']([shot(0, 0.), shot(42, 0., remaining)], 1, NAMES, [XYZ, XYZ])
        self.assertIsNotNone(after['scanPct'])
        for key in ['fixedForeAftPct', 'fixedImagePct', 'frontSetbackMm', 'inner']:
            self.assertIsNone(after[key])
        self.assertIsNotNone(after['outer'])

    def test_offscreen_loses_the_image_but_keeps_material_coordinates(self):
        gone = shot(300, 0.)
        gone['tracks'][1]['views']['009']['nodes'] = XY + [1., 0.]
        _, after = mod['survey']([shot(0, 0.), gone], 1, NAMES, [XYZ, XYZ])
        self.assertIsNone(after['scanPct'])
        self.assertIsNone(after['fixedImagePct'])
        self.assertEqual(after['fixedForeAftPct'], 100.)

    def test_no_recovered_baseline_after_missing_impact(self):
        with self.assertRaisesRegex(ValueError, 'initial scan'):
            mod['survey']([shot(42, 0.)], 1, NAMES, [XYZ])
        with self.assertRaisesRegex(ValueError, 'Collapsed'):
            mod['bend'](np.zeros((3, 3)))


if __name__ == '__main__':
    unittest.main()
