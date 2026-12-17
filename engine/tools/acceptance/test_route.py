"""Known clearances and mutations independent of stress-ref."""
import json
from math import sqrt
import unittest

import route


def geometry(lane, speed):
    def box(body, index, x, y, z, held):
        return dict(id=[body,index], center=[x,y,z], anchored=held,
                    half=[.1]*3, rotation=route.AXES)
    boxes = []
    for i in (-1,0,1):
        hit = speed == 12 and lane == i
        boxes.append(box(0,len(boxes),.6*i,0,-.2,True))
        boxes.append(box(0,len(boxes),.6*i,.6 if hit else 0,0,not hit))
    boxes.append(box(1,0,lane*.6,.35 if speed == 12 else -.3,0,False))
    return dict(steps=600,dt=.0001,gap=.001,density=2400,lanes=[lane],speed=speed,boxes=boxes)


class RouteTests(unittest.TestCase):
    def test_projection_oracle(self):
        # Parallel boxes, nearest obstruction is the fixed foot 50 mm below
        # the swept section. The other lane still has a centred tile.
        r = geometry(-1,12)
        rear, left, right, mass = route.measure(r)
        for value, want in zip((rear,left,right,mass),(.15,.05,-.15,96)):
            self.assertAlmostEqual(value,want)
        # Turning the cube 45 degrees increases its Y half-width to sqrt(2)/10.
        b = r["boxes"][-1]
        c = sqrt(.5)
        b["rotation"] = [[c,c,0],[-c,c,0],[0,0,1]]
        b["center"][1] = .23
        self.assertAlmostEqual(route.lane_margin(b,-1),.13-.1*sqrt(2))

    def test_source_passes_but_loose_tile_blocks_route(self):
        shots = [geometry(i,s) for i in (-1,1) for s in (.1,12)]
        def log():
            return "\n".join("route "+json.dumps(r) for r in reversed(shots))
        self.assertFalse(route.check(log()))
        shots[1]["boxes"][1]["center"][1] = .17
        self.assertGreater(route.measure(shots[1])[0],0)
        self.assertTrue(route.check(log()))
        shots[1]["boxes"].pop(1)
        with self.assertRaises(ValueError):
            route.check(log())
        shots.pop(1)
        with self.assertRaises(ValueError):
            route.check(log())
