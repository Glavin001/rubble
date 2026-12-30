from pathlib import Path
import runpy
import unittest

import numpy as np

strip = runpy.run_path(str(Path(__file__).with_name('tunnel_strip.py')))


class TunnelStripTest(unittest.TestCase):
    def test_offsets_add_slack_but_no_load_bearing_material(self):
        beam = strip['strip'](['left', 'right'], .25, .35, .4, .00005, 210e9, 300e6)[2]
        self.assertAlmostEqual(beam['precompressionRange'], .15)
        self.assertAlmostEqual(beam['beamSpring'], 30e6)
        self.assertAlmostEqual(beam['beamDeform'], 15000.)
        self.assertTrue(beam['rubbleTensionOnly'])
        self.assertEqual(beam['beamDamp'], 0)
        for reach in (.1, float('nan')):
            with self.assertRaises(ValueError):
                strip['strip'](['a', 'b'], .25, .35, reach, .00005, 210e9, 300e6)

    def test_requires_local_neighbours_on_both_sides_of_same_flange(self):
        points = np.array([[.12, .28, z] for z in (-1.03, -1., -.98)])
        node = [.13, .28, -1.]
        pitch = strip['pitch']
        self.assertAlmostEqual(pitch(points[1], points, node)['tributaryWidthM'], .025)
        with self.assertRaisesRegex(ValueError, 'Missing adjacent'):
            pitch(points[1], points[1:], node)
        with self.assertRaisesRegex(ValueError, 'Nonlocal'):
            pitch(points[1], points, [-.13, .28, -1.])

    def test_incident_springs_count_toward_stability(self):
        beam = ['a', 'b', dict(beamSpring=30e6, beamDamp=0.)]
        self.assertLess(strip['stability']([beam], 'a', 10., 30e6)['omegaH'], 1.85)
        with self.assertRaises(ValueError):
            strip['stability']([beam], 'a', 6., 30e6)
