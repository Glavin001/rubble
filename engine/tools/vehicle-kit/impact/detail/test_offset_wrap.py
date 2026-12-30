from pathlib import Path
import runpy
import unittest

import numpy as np

distance = runpy.run_path(str(Path(__file__).with_name('offset_wrap.py')))['distance']


class Cover(unittest.TestCase):
    def test_finite_edges_and_nearest_sheet(self):
        tri = np.array([[0.,0.,0.],[1.,0.,0.],[0.,1.,0.]])
        points = np.array([[.25,.25,.5], [1.,1.,0.],[-3.,-4.,0.],[.3,.3,1.9]])
        faces = [tri,tri+[0.,0.,2.]]
        expected = [.5,.5**.5,5.,.1]
        np.testing.assert_allclose(distance(points,faces),expected)
        np.testing.assert_allclose(distance(points,[t[::-1] for t in faces[::-1]]),expected)

    def test_absent_or_flat_surface(self):
        for triangles in ([],np.zeros((1,3,3))):
            with self.assertRaises(ValueError):
                distance(np.zeros((1,3)),triangles)
