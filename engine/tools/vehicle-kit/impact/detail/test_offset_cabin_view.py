"""No browser or captures required to check C004 side and overlay registration."""
from pathlib import Path
import runpy
import unittest

import numpy as np

view = runpy.run_path(str(Path(__file__).with_name('offset_cabin_view.py')))


class ProjectionTests(unittest.TestCase):
    def setUp(self):
        self.camera = dict(eye=[10, 0, 0], at=[0, 0, 0], up=[0, 1, 0], fov=np.pi/2)
        self.xyz = np.array([[0., 1., 0.], [2., 1., 0.], [0., -1., 0.], [2., -1., 0.],
                             [0., 0., 0.], [0., 0., 3.], [0., 0., -3.]])
        self.rigid = self.xyz.copy()
        self.rigid[3, 2] = -1.
        # C004 looks down -X. Positive Z projects to the left.
        self.marks = [[.5, .5], [.4, .5], [.6, .5]]

    def frame(self):
        return view['project_frame'](self.camera, self.xyz, self.rigid, [0, 1],
                                     {'sill': [2, 3]}, [4, 5, 6], self.marks)

    def test_near_sill_uses_its_own_depth_and_position(self):
        shot = self.frame()
        self.assertEqual(shot['registrationPx'], 0.)
        self.assertEqual(shot['roof'][1], [576., 336.])
        self.assertEqual(shot['gauges']['sill']['seen'][1], [576., 432.])
        self.assertEqual(shot['gauges']['sill']['rigid'][1], [624., 432.])

    def test_stale_registration(self):
        self.marks[1][0] += .001
        with self.assertRaisesRegex(ValueError, 'recorded hood'):
            self.frame()

    def test_reversed_side_and_clipped_prediction(self):
        self.xyz[0, 0] = 3.
        with self.assertRaisesRegex(ValueError, 'passenger side'):
            self.frame()
        self.xyz[0, 0] = 0.
        self.rigid[3, 2] = 18.
        with self.assertRaisesRegex(ValueError, 'outside image'):
            self.frame()


if __name__ == '__main__':
    unittest.main()
