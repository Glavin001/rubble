"""Initial-pose survey tests. All fixtures analytic, no local movies."""
from pathlib import Path
import runpy
import unittest

import numpy as np

G = runpy.run_path(str(Path(__file__).with_name('offset_geometry.py')))
CAMERAS = {
    '009': dict(eye=[0,9,0], at=[0,0,0], up=[1,0,0], fov=.65),
    '010': dict(eye=[.7,6,0], at=[.7,0,0], up=[1,0,0], fov=.34),
    '004': dict(eye=[8,1,0], at=[0,1,0], up=[0,1,0], fov=.5),
}
COWL = [-.1,.96,-.65]
LIP = [-.1,.72,.25]
NOSE = [-.1,.5,.43]


def views():
    out = {}
    for cam, camera in CAMERAS.items():
        def uv(point):
            u, v = G['project'](camera, (1536,1024), point)
            return [(u-256)/1024 if cam=='010' else u/1536, v/1024]
        out[cam] = dict(tape=[uv(COWL),uv(LIP)], nodes=[uv(LIP)])
    return out


def target(img, x, y):
    j, i = np.mgrid[-7:8,-7:8]
    img[y-7:y+8,x-7:x+8] = 150 + np.sign(i*j)*95


class Geometry(unittest.TestCase):
    def test_triangulates_cropped_view_and_rejects_camera_swap(self):
        v = views()
        for i, p in enumerate([COWL,LIP]):
            np.testing.assert_allclose(G['triangulate'](CAMERAS,v,'tape',i),p,atol=1e-7)
        v['010']['tape'][0][0] += .004
        with self.assertRaisesRegex(ValueError,'rays'):
            G['triangulate'](CAMERAS,v,'tape',0)

    def test_horizontal_length_is_not_chord_and_setback_is_relative(self):
        v = views()
        nodes = np.array([LIP, NOSE, [.1,.44,.34]])
        s = G['survey'](CAMERAS,v,nodes,[1,2])
        self.assertEqual(s['coverNode'],1)
        self.assertEqual(s['mm'], [900,180])
        self.assertAlmostEqual(s['chordMm'], np.hypot(900,240), places=2)
        with self.assertRaisesRegex(ValueError, 'central'):
            G['survey'](CAMERAS,v,nodes,[2])
        with self.assertRaisesRegex(ValueError, 'trace'):
            G['survey'](CAMERAS,v,nodes+.01,[1])

    def test_stationary_or_reversed_clock_invalid(self):
        for movement, stamps in [(0,[-10,0]),(4,[0,-10])]:
            with self.assertRaisesRegex(ValueError, 'calibration'):
                G['scale'](np.zeros(2),np.array([0,movement]),stamps)

    def test_scale_uses_actual_stamp_interval_and_both_vehicles(self):
        earlier = np.zeros((240,500),np.uint8)
        now = np.zeros_like(earlier)
        key = dict(stamps=[-18.62,.38], lead=(60,160), radius=6, pickPx=3,
                   disks=[[(110,160),(160,160)],[(380,60),(330,60)]],
                   landmarks=[[(95,160),(195,160),(215,160)],
                              [(400,60),(300,60),(270,60)]])
        target(earlier,*key['lead'])
        for pair in key['disks']:
            for p in pair:
                target(now,*p)
        result = G['film_measure'](now,earlier,key)
        length = 112.7/3.6*19
        for i, car in enumerate(result['cars']):
            np.testing.assert_allclose(car['mm'], length*np.array([1,.2+.1*i,.5]),atol=.01)
            for value,(lo,hi) in zip(car['mm'], car['rangeMm']):
                self.assertLess(lo,value)
                self.assertGreater(hi,value)
        np.testing.assert_allclose(result['offsetsMm'], length*np.array([1.05,1]),atol=.01)
        key['landmarks'][1].reverse()
        with self.assertRaisesRegex(ValueError,'order'):
            G['film_measure'](now,earlier,key)


if __name__=='__main__':
    unittest.main()
