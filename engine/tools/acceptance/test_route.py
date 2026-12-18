"""Known clearances and mutations independent of stress-ref."""
import json
from math import cos, hypot, sin, sqrt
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

    def test_player_clearance_includes_rear_overhang_and_foot(self):
        import lanes
        obstacle = dict(center=[0,0,-.2], half=[.2,.1,.2], rotation=route.AXES)
        def margin():
            return route.sweep_margin(obstacle,(0,0,.92),lanes.PLAYER)
        self.assertAlmostEqual(margin(), .02)
        obstacle["center"][2] += .021
        self.assertAlmostEqual(margin(), -.001)
        # Ram trailing side at y=.55 has passed the wall at .1 but the
        # swept volume extends to .7, so it still blocks the exit.
        obstacle["center"] = [0,.65,.92]
        self.assertAlmostEqual(margin(), -.15)
        obstacle["center"][1] = .85
        self.assertAlmostEqual(margin(), .05)
        c = sqrt(.5)
        obstacle["rotation"] = [[c,c,0],[-c,c,0],[0,0,1]]
        self.assertAlmostEqual(margin(), .15-.3*c)

    def test_support_can_reach_jamb_after_foundation_cut(self):
        import lanes
        for braced in (False,True):
            centers, edges = lanes.stock(braced)
            n = len(centers)
            base = {(a,b) for a,b in edges if a < 6 <= b}
            jamb = {(a,b) for a,b in edges if a < 42 <= b}
            panel = set(range(6,42))
            self.assertEqual(lanes.supports(edges,base,n) & panel, panel if braced else set())
            self.assertFalse(lanes.supports(edges,base|jamb,n) & panel)
            self.assertEqual(lanes.supports(edges,base-{(0,6)}|jamb,n) & panel, panel)

    def test_exit_occupied_ahead_of_moving_player(self):
        import lanes
        from lintel import obstructions
        # The ram occupies the far exit for 70 ms. Once clear, a
        # stationary player path is clear too until a block drops in.
        frames = [dict(step=t, observed=[1,-.01,.01,90], occupied=[], certified=True,
                       blocked=[[[0,6]],[]]) for t in range(400,801)]
        for f in frames[:70]:
            f["observed"][2] = -.01
            f["blocked"][1] = [[1,0]]
        shot = dict(lane=1, frames=[dict(step=0,observed=[-1,-.1,-.1,100]),*frames])
        passage = lanes.passage(shot,400)
        self.assertEqual(passage["state"], "clear")
        self.assertEqual(lanes.verdict(passage,False), "struck lane lost clearance")
        expected = [dict(first_ms=400,last_ms=469,ids=[[1,0]])]
        self.assertEqual(obstructions(shot,400), expected)
        frames[-1]["blocked"][1] = [[0,36]]
        self.assertEqual(obstructions(shot,400),
                         expected + [dict(first_ms=800,last_ms=800,ids=[[0,36]])])

    def test_blocked_control_requires_actual_contact_with_loose_top(self):
        import lanes
        frames = [dict(step=step, observed=[1,.01,-.1,90], occupied=[], certified=True)
                  for step in range(400,801)]
        shot = dict(lane=-1, frames=[dict(step=0,observed=[-1,-.1,-.1,100]),*frames])
        def issue(control):
            return lanes.verdict(lanes.passage(shot,400),control)
        self.assertIsNone(issue(False))
        self.assertTrue(issue(True))
        f = frames[22]
        f.update(certified=False)
        self.assertTrue(issue(False))
        self.assertTrue(issue(True))
        f.update(observed=[1,-.01,-.1,90], occupied=[[0,36]],
                 boxes=[dict(id=[0,36],anchored=True)])
        self.assertTrue(issue(True))
        f["boxes"][0]["anchored"] = False
        self.assertIsNone(issue(True))
        self.assertTrue(issue(False))
        f["observed"][2] = .01
        self.assertTrue(issue(True))
        f.update(observed=[1,.01,.01,90],occupied=[],certified=True)
        self.assertTrue(issue(False))
        shot["frames"].pop()
        with self.assertRaises(ValueError):
            issue(False)

    def test_turning_box_needs_exact_axis_when_sphere_is_inconclusive(self):
        import lanes
        half = [.2,.1,.22]
        # Sphere has just 0.5 mm clearance. The 4 mrad turn bounds corner
        # travel by 1.25 mm, but the box clears by more than 100 mm on X.
        a = dict(center=[.3005+hypot(*half),0,0], half=half, rotation=route.AXES)
        c,s = cos(.004),sin(.004)
        b = dict(a,rotation=[[c,-s,0],[s,c,0],[0,0,1]])
        self.assertTrue(lanes.crossing(a,b,(0,0,0)))
        # Keep the very same rotation bound when the box itself only
        # clears by 0.5 mm. That interval cannot be certified.
        a["center"][0] = .5005
        self.assertFalse(lanes.crossing(a,b,(0,0,0)))
