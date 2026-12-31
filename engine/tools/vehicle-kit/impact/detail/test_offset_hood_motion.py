from pathlib import Path
import runpy
import unittest

import numpy as np

M = runpy.run_path(str(Path(__file__).with_name('offset_hood_motion.py')))


class HoodMotion(unittest.TestCase):
    def test_chord_station(self):
        p = np.zeros((7,3))
        p[:4,0] = [.74,-.74,.74,-.74]
        p[4:6,2] = [-.1,.1]
        self.assertAlmostEqual(M['station'](p), .075)
        for bad in (p[[1,0,2,3,4,5,6]], p[[0,1,2,3,5,4,6]], p+.05):
            with self.assertRaises(ValueError):
                M['station'](bad)

    def test_panel_returns_toward_the_front(self):
        p = np.zeros((2,7,3))
        p[1,:,2] = [-.12,-.08,-.14,-.10,-.06,-.10,-.28]
        p[1,4:6,1] = [.10,.14]
        a = M['split'](p,.25)
        for k,v in dict(receiverMm=100,pinRelativeMm=20,panelRelativeMm=-50,
                        proxyMm=70,proxyRiseMm=110,latchMm=280).items():
            np.testing.assert_allclose(a[k],[0,v])

    def test_camera_motion_separate_from_deformation(self):
        camera = dict(eye=[0,0,0], at=[0,0,-1], up=[0,1,0], fov=np.pi/2)
        frozen = np.array([[-1.,0,-4],[-1.,0,-8]])
        actual = np.array([[-1.,0,-4],[-.5,0,-8]])
        rows = [dict(angleDeg=0,roof=[576,384],rear=[x,384]) for x in [480,555]]
        a = M['project_motion'](rows,actual,frozen,camera)
        for k,v in dict(observedPct=78.125,rigidPct=50,deformationPct=25,residualPct=3.125,
                        diskErrorPx=3).items():
            np.testing.assert_allclose(a[k],[0,v],atol=1e-8)

    def test_reject_nonfinite_roof(self):
        camera = dict(eye=[0,0,0], at=[0,0,-1], up=[0,1,0], fov=np.pi/2)
        p = np.array([[0,0,-1]])
        with self.assertRaises(ValueError):
            M['project_motion']([dict(roof=[float('nan'),0],rear=[1,0],angleDeg=0)],p,p,camera)
