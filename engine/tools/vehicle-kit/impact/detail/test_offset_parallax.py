"""Independent camera and accounting tests for the 7371 roof analysis."""
from pathlib import Path
import runpy
import unittest

import numpy as np

P = runpy.run_path(str(Path(__file__).with_name('offset_parallax.py')))


class Parallax(unittest.TestCase):
    def test_approach_scale_is_refit_after_projective_correction(self):
        # A moves at the measured approach speed. B is further into the field.
        def camera(distance):
            x = 110+165*distance
            return x/(1+x/8000)
        a = camera(np.arange(14)*112.7/3600)
        b = camera(np.array([5.,6.25]))
        self.assertAlmostEqual(P['travel'](a,b,8000),1.25)
        self.assertLess(P['travel'](a,b),1.1)

    def test_line_intersection_and_invalid_convergence(self):
        x = P['X']
        lines = np.array([30+.05*x, 590-.02*x])
        self.assertAlmostEqual(P['vanishing'](lines),8000)
        with self.assertRaisesRegex(ValueError,'convergence'):
            P['vanishing'](lines[:,::-1])

    def test_floor_check_rejects_a_moved_seam(self):
        im = np.full((768,1152),255,np.uint8)
        for x in range(1152):
            for left,right in [(34,73),(602,594)]:
                y = round(left+(x-320)*(right-left)/680)
                im[y-1:y+2,x] = 64
        np.testing.assert_allclose(P['floor'](im),[[34,73],[602,594]],atol=.5)
        im[:,640:651] = 255
        with self.assertRaisesRegex(ValueError,'Indistinct'):
            P['floor'](im)

    def test_levers_sum_to_the_projected_lead(self):
        parts = P['lead'](1.4178,1.3025,1.4648,1.4431)
        self.assertAlmostEqual(parts['pointLeadMm'],21.7)
        self.assertAlmostEqual(sum(parts.values()),115.3)
