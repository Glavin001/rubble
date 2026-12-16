"""Geometric controls for shoulder fit and local packed-paint witnesses."""
from pathlib import Path
import runpy
import unittest

import numpy as np

P = runpy.run_path(str(Path(__file__).with_name('offset_lip.py')))


class Lip(unittest.TestCase):
    def test_well_fitted_nodes_can_miss_a_bowed_edge(self):
        tri = np.array([[[0.,0.,0.],[.5,0.,.08],[1.,0.,0.]]])
        fit = P['rim'](tri,tri[0,[0,2]])
        self.assertEqual(fit['start']['missMm'],0.)
        self.assertEqual(fit['end']['missMm'],0.)
        self.assertEqual(fit['worstMiss']['forwardMm'],-80.)

    def test_nearest_points_are_on_segments_not_extended_lines(self):
        a = np.array([[0.,0.,0.],[1.,0.,0.]])
        b = np.array([[2.,.1,-1.],[2.,.1,1.]])
        points, fractions = P['closest'](a,b)
        np.testing.assert_allclose(fractions,[1.,.5])
        np.testing.assert_allclose(points,[[1.,0.,0.],[2.,.1,0.]])
        with self.assertRaisesRegex(ValueError,'Collapsed'):
            P['closest'](a,a*0)

    def test_a_fold_has_no_unique_height(self):
        tri = np.array([[0.,0.,0.],[1.,0.,0.],[0.,0.,1.]])
        pt = np.array([.2,0.,.2])
        self.assertIsNone(P['height'](np.array([tri,tri+[0.,.1,0.]]),pt))
        self.assertIsNone(P['height'](tri[None],pt+1))

    def test_paint_can_cross_without_the_physical_edges_touching(self):
        a = np.array([[-.1,0,0],[.1,0,0]])
        b = np.array([[0,.005,-.1],[0,.005,.1]])
        flat = np.array([[-.1,0,-.1],[0,0,.1],[.1,0,-.1]])
        slope = np.array([[-.02,.01,-.02],[0,-.01,.03],[.02,.01,-.02]])
        row = P['contact']([a,b],np.array([flat,slope]),np.array([[0,1,2]]))
        self.assertEqual(row['gapMm'],5.)
        self.assertEqual(row['directionAtoB'],[0,1,0])
        self.assertIsNotNone(row['nearestPaintPierceMm'])
        self.assertEqual(row['nearestPaintPierceMm'][1],0.)
        self.assertEqual(P['normal'](flat[::-1]),[0,1,0])
