from pathlib import Path
import runpy
import unittest

try:
    import numpy as np
except ImportError:
    np = None

if np is not None:
    road = runpy.run_path(str(Path(__file__).with_name("offset_road.py")))


@unittest.skipIf(np is None, "requires NumPy")
class RoadTests(unittest.TestCase):
    def test_closing_ground_impulse_and_slip(self):
        contact = road["ground"]
        v = np.array([4., -2., 0.])
        hit = contact(v, 2., np.array([0., -1., 0.]), .7)
        self.assertEqual(hit[1], 5.)
        self.assertLess(hit[0], 0.)
        self.assertEqual(hit[2], 0.)
        self.assertGreaterEqual(4.+hit[0]/2, 0.)
        self.assertTrue(np.all(contact(-v,2.,np.zeros(3),.7)==0.))
        tiny = np.array([.01, -2., 0.])
        self.assertGreaterEqual(contact(tiny,2.,np.zeros(3),.7)[0], -.02)

    def test_generated_axles_use_declared_endpoints(self):
        ids = list("abcdefghi")
        model = {"kit_midsize":{"slots":[[], ["slot", "body"]]},
                 "body":{"nodes":[[]]+[[name,0,0,0,dict(collision=i==8,frictionCoef=.7)]
                                       for i,name in enumerate(ids)],
                         "pressureWheels":[["name","node2:","node1:"],
                                           {"frictionCoef":1},["FL","b","a"],["FR","d","c"],
                                           ["RL","f","e"],["RR","h","g"]]}}
        eligible, _, wheels = road["vehicle"](model, ids)
        self.assertTrue(eligible[8])
        self.assertEqual(wheels["FL"], [0,1])
        model["body"]["pressureWheels"][-1][2] = "b"
        with self.assertRaisesRegex(ValueError,"distinct"):
            road["vehicle"](model,ids)

    def test_impact_interval_and_wrong_owner(self):
        masses = np.ones(9)
        masses[1] = 2.
        ids = list("abcdefghi")
        model = (np.arange(9)==8, np.ones(9), {"FL":[0,1], "FR":[2,3], "RL":[4,5], "RR":[6,7]})
        def sample(late):
            pos, vel = np.zeros((9,3)), np.zeros((9,3))
            if late:
                vel[:2,0] = 1.
            else:
                pos[8,1] = -.01
                vel[8,1] = -2.
            return dict(after=pos.ravel().tolist(),
                        budget=dict(velocity=vel.ravel().tolist(),beamNs=[0.]*27,
                                    restartNs=[0.]*27,nextPairNs=[],nextNonPairNs=[0.]*27,
                                    ccDv=[],centredDamping=False))
        rows = [sample(False)]*60+[sample(True)]*601
        result = road["ledger"](rows,masses,ids,model)
        self.assertAlmostEqual(result["predictedGroundKj"],-.002)
        self.assertAlmostEqual(result["measuredAxlesKj"],.0015)
        self.assertEqual(result["contacts"]["i"]["firstMs"],0.)
        self.assertEqual(result["discrepancyKj"],0.)
        rows[-1] = sample(True)
        rows[-1]["budget"]["velocity"][0] += .01
        with self.assertRaisesRegex(ValueError,"axle"):
            road["ledger"](rows,masses,ids,model)
        rows[-1] = sample(True)
        rows[-1]["budget"]["velocity"][25] = .1
        with self.assertRaisesRegex(ValueError,"body"):
            road["ledger"](rows,masses,ids,model)
