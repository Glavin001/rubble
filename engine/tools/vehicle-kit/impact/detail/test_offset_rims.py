import runpy
import unittest
from pathlib import Path
import numpy as np

mod=runpy.run_path(str(Path(__file__).with_name('offset_rims.py')))


class RimTests(unittest.TestCase):
    def test_tyre_travel_does_not_count_as_rim_overlap(self):
        parts={'body':dict(pressureWheels=[[],dict(hubRadius=.2,hubWidth=.2,radius=.32),
                                          ['FL','w','t','a','b',{}]])}
        wheels=list(mod['rims'](parts,['a','b']))
        p=np.array([[[0,.25,0],[.25,.25,0]],[[0,.16,0],[.2,.31,0]]])
        m=mod['survey'](p,[0,.5],wheels)['FL']
        self.assertEqual(m['minimumMm'],15.)
        self.assertEqual(m['belowSamples'],0)
        p[1,:,1]-=.05
        m=mod['survey'](p,[0,.5],wheels)['FL']
        self.assertEqual([m['minimumMm'], m['belowSamples'], m['atMs']],[-35.,1,.5])
        self.assertEqual(mod['launch'](p[0], wheels, False)['FL']['firstTreadMm'], -70)
        with self.assertRaisesRegex(ValueError, 'below the road'):
            mod['launch'](p[0], wheels, True)
        self.assertEqual(mod['launch'](p[0]+[0,.07,0], wheels, True)['FL']['firstTreadMm'], 0)
        p[1,1]=p[1,0]
        with self.assertRaisesRegex(ValueError,'Collapsed'):
            mod['survey'](p,[0,.5],wheels)
