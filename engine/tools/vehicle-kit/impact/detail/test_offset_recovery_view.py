"""Synthetic calibration and identity gates for the steel overlay."""
from pathlib import Path
import runpy
import unittest

import numpy as np

view = runpy.run_path(str(Path(__file__).with_name('offset_recovery_view.py')))


class ProjectionTests(unittest.TestCase):
    def setUp(self):
        self.camera = dict(eye=[0, 10, 0], at=[0, 0, 0], up=[1, 0, 0], fov=np.pi/2)
        self.xyz = np.array([[0., 1., 0.], [0., 2., 1.], [0., 0., 1.],
                             [0., 0., 0.], [2., 0., 0.], [0., 0., 3.]])
        self.expected = self.xyz[:3].copy()
        # Positive X projects upward. Z projects right. The same longitudinal
        # station appears farther right at greater height.
        self.marks = [[.5, .5], [.5, .4], [.6, .5]]

    def project(self):
        return view['project'](self.camera, self.xyz, [0, 1, 2],
                               self.expected, [3, 4, 5], self.marks)

    def test_corresponding_hood_and_depth(self):
        result = self.project()
        self.assertEqual(result['points'], [[576., 384.], [624., 384.], [614.4, 384.]])
        self.assertEqual(result['registrationPx'], 0.)

    def test_wrong_role_or_sample(self):
        self.expected[2, 2] += .001
        with self.assertRaisesRegex(ValueError, 'sample'):
            self.project()

    def test_different_camera(self):
        self.marks[2][0] -= .002
        with self.assertRaisesRegex(ValueError, 'recorded hood'):
            self.project()

    def test_clipped_tower(self):
        self.expected[0, 0] = self.xyz[0, 0] = 11.
        with self.assertRaisesRegex(ValueError, 'outside shot'):
            self.project()


if __name__ == '__main__':
    unittest.main()
