"""Synthetic roof markers and solver positions. No film or browser needed."""
from pathlib import Path
import runpy
import unittest

import numpy as np

motion = runpy.run_path(str(Path(__file__).with_name("impact") / "detail/offset_motion.py"))


class MarkerTest(unittest.TestCase):
    def test_counter_rotated_disks_and_track_loss(self):
        def images():
            v, u = np.mgrid[-25:26, -25:26]
            for i in range(23):
                image = np.full((768,2304), 124, dtype=np.uint8)
                for side, seeds in enumerate(motion["SEEDS"]):
                    for car, (x,y) in enumerate(seeds):
                        if i == 21 and car:
                            continue
                        x += 1152*side + (0 if car else 4*(i-20))
                        angle = np.deg2rad(car*15 + (i-20))
                        a, b = u*np.cos(angle)+v*np.sin(angle), v*np.cos(angle)-u*np.sin(angle)
                        q = np.sign(a*b) * (1-2*side)
                        image[y-25:y+26,x-25:x+26] = np.where(u*u+v*v<=24**2,124+95*q,124)
                yield image
        for side, tracks in enumerate(motion["follow"](images())):
            for car, samples in enumerate(tracks):
                x, y = motion["SEEDS"][side][car]
                self.assertEqual(len(samples),23)
                for i, p in enumerate(samples):
                    if i >= 21 and car:
                        self.assertIsNone(p)
                    else:
                        self.assertAlmostEqual(p["x"], x+(0 if car else 4*(i-20)), delta=.55)
                        self.assertAlmostEqual(p["y"], y, delta=.55)

    def test_known_camera_scale_and_velocity(self):
        row = [[dict(x=100+4*i) for i in range(80)],
               [dict(x=650+max(i-20,0)) for i in range(80)]]
        q = motion["quantify"](row,25)
        self.assertEqual(q["pxPerM"],160)
        self.assertEqual(q["targetCm"]["10"],16)
        self.assertIsNone(q["targetCm"]["50"])
        self.assertAlmostEqual(row[1][40]["mps"],6.25)
        self.assertIsNone(row[1][-1]["mps"])

    def test_node_mass_includes_origin_and_each_cars_own_velocity(self):
        def node(z, mass, speed):
            return [0,0,z,mass,0,0,speed,0,0,0,0,0]
        a = dict(n=node(2,3,4)+node(6,1,0)+[0,0,10,0])
        b = dict(n=node(0,1,-2)+[0,0,-1,0])
        result = motion["physical"]([dict(t=.37,cars=[a,b])],740)
        self.assertEqual(result,[dict(ms=0,cars=[dict(z=13,mps=3),dict(z=-1,mps=-2)])])
