"""Analytic SAT controls for the B2 loose-fragment reader."""
from math import sqrt
import unittest

from debris import audit, centre_depth, check_walk, loose_pairs, separation
from lanes import stock
from route import AXES


class DebrisTests(unittest.TestCase):
    def test_touch_clear_and_overlap(self):
        a = dict(center=[0,0,0], half=[.2,.1,.23], rotation=AXES)
        for distance, expected in ((.2,0),(.25,.05),(.19,-.01)):
            b = dict(a, center=[0,distance,0])
            self.assertAlmostEqual(separation(a,b), expected)
            self.assertAlmostEqual(separation(b,a), expected)

    def test_centre_uses_rotated_faces_and_excludes_touch(self):
        box = dict(center=[0,0,0], rotation=[[0,-1,0],[1,0,0],[0,0,1]], half=[.2,.1,.3])
        for x in [.09,.10,.11]:
            self.assertAlmostEqual(centre_depth(dict(center=[x,0,0]),box),.10-x)

    def test_skew_rods_need_edge_cross_product(self):
        # The first rod points along X, the second along (0,1,1).
        # Both cross-sections project a half diagonal onto the mutual
        # perpendicular. Every face normal still has overlapping intervals.
        c = 1/sqrt(2)
        a = dict(center=[0,0,0], half=[1,.1,.1], rotation=AXES)
        rotation = [[0,c,c],[c,-.5,.5],[c,.5,-.5]]
        for distance in (.32, .27):
            b = dict(a, center=[0,-distance*c,distance*c], rotation=rotation)
            self.assertAlmostEqual(separation(a,b), distance-.2*sqrt(2))

    def test_only_pairs_of_separate_unsupported_components(self):
        centers, edges = stock(True)
        boxes = {i:dict(anchored=i not in (6,7,8)) for i in range(len(centers))}
        broken = {e for e in edges if set(e) & {6,7,8}} - {(6,7)}
        self.assertEqual(list(loose_pairs(boxes,edges,broken)),[(6,8),(7,8)])
        boxes[6]["anchored"] = True
        with self.assertRaises(ValueError):
            list(loose_pairs(boxes,edges,broken))

    def test_reader_reconstructs_peak_from_geometry(self):
        centers, edges = stock(True)
        blocks = [dict(id=[0,i], anchored=i not in (6,7), center=c,
                       half=[.2,.1,.2], rotation=AXES) for i,c in enumerate(centers)]
        blocks.append(dict(id=[1,0]))
        broken = [e for e in edges if set(e) & {6,7}]
        def frame(t, d):
            boxes = blocks.copy()
            boxes[7] = dict(boxes[7], center=[-.6-d,0,.2])
            return dict(step=t, boxes=boxes, breaks=broken)
        shot = dict(height=.4, lane=-1, braced=True, ties=[],
                    frames=[frame(400,.01),frame(401,.02),frame(402,.005)])
        peak, = audit(shot)["peaks"]
        self.assertEqual((peak["pair"],peak["step_ms"]), ((6,7),401))
        self.assertAlmostEqual(peak["depth_mm"], 20)
        self.assertEqual(check_walk([shot]), [])
        self.assertIsNone(shot["debrisHit"])
        self.assertEqual(shot["debrisPeak"]["step_ms"], 401)
        self.assertEqual([round(x) for x in shot["debrisPeak"]["margin_mm"]], [-10,-20,-5])
        shot["frames"].append(frame(403,.25))
        self.assertEqual(len(check_walk([shot])),1)
        self.assertAlmostEqual(shot["debrisHit"]["inside_mm"], 50)
        self.assertEqual(shot["debrisHit"]["step_ms"],403)
        self.assertAlmostEqual(shot["debrisHit"]["margin_mm"][-1], -200)
        self.assertAlmostEqual(shot["debrisPeak"]["depth_mm"], 200)
        shot["frames"][-1]["boxes"].pop(6)
        with self.assertRaises(ValueError):
            audit(shot)


class HeldOutReaderTests(unittest.TestCase):
    def test_lintel_controls_cannot_be_substituted(self):
        from lintel import reports
        from lanes import TIES
        shot = dict(lane=-1, speed=24, braced=True, height=.46, ties=list(TIES), frames=[])
        for changes, message in [
            (dict(height=.4), "walk controls"), (dict(speed=.1), "walk controls"),
            (dict(lane=0), "walk controls"), (dict(braced=False), "walk controls"),
            (dict(ties=[]), "jamb tie"), (dict(), "wall frames"),
        ]:
            with self.subTest(changes=changes), self.assertRaisesRegex(ValueError, message):
                reports(dict(shot, **changes))
        with self.assertRaisesRegex(ValueError, "duplicate"):
            reports([shot, shot])
        with self.assertRaisesRegex(ValueError, "expected one"):
            reports([])
