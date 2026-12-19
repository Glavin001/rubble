from pathlib import Path
import runpy
import unittest

try:
    import numpy as np
except ImportError:
    np = None

if np is not None:
    sink = runpy.run_path(str(Path(__file__).with_name("offset_sink.py")))


@unittest.skipIf(np is None,"requires NumPy")
class SinkTests(unittest.TestCase):
    def test_pre_cc_legacy_unchanged_and_sparse(self):
        pre = sink["pre_response"]
        end = np.array([[.5,.5],[.5,.4]])
        self.assertIsNone(pre([{},{}],end))
        rows = [{"ccBeforeY":[]},{"ccBeforeY":[[1,0.]]}]
        np.testing.assert_array_equal(pre(rows,end),[[.5,.5],[.5,0.]])
        self.assertEqual(end[1,1],.4)
        for bad in ({},{"ccBeforeY":[[1,.4]]},{"ccBeforeY":[[2,0]]},
                    {"ccBeforeY":[[0,1],[0,2]]},{"ccBeforeY":[[0,float("nan")]]}):
            with self.assertRaises(ValueError):
                pre([rows[0],bad],end)

    def test_budgeted_lift(self):
        lift = sink["lift"]
        self.assertAlmostEqual(lift(.005,-1.,1.,2.),.001)
        self.assertEqual(lift(.005,1.,-1.,2.),0.)
        self.assertAlmostEqual(lift(.02,-1.,-2.,2.),sink["H"])

    def test_first_crossing_then_cc_deepens_with_position_only_move(self):
        # Crossing from 1 to -1 mm at 4 m/s. The next step's positive
        # normal stops it, lift gives +0.2 mm, centred gives +0.1 mm.
        # CC then moves it to -2 mm without changing velocity.
        h=sink["H"]
        start=np.array([.001,-.001])
        end=np.array([-.001,-.002])
        pre=np.array([-.001,-.0007])
        v0=np.array([[0,-.002/h,0]]*2)
        v1=np.array([-.002/h,.0001/h])
        impulse=np.zeros((2,3))
        correction=np.array([0.,.0001/h])
        def check(before):
            return sink["breakdown"](start,end,before,v0,v1,1.,impulse,.7,correction,np.zeros(2))
        result=check(pre)
        self.assertEqual(result["entryMs"],0)
        self.assertEqual(result["firstForceMs"],.5)
        span=result["afterEntryToPeak"]
        self.assertEqual(span["ccIntroducedSteps"],1)
        self.assertEqual(span["velocityFormMm"]["ccVelocity"],0)
        self.assertEqual(span["preCCFormMm"]["ccTravel"],-1.3)
        self.assertEqual(span["preCCFormMm"]["roadLift"],.2)
        self.assertAlmostEqual(sum(span["velocityFormMm"].values()),span["deltaMm"])
        self.assertAlmostEqual(sum(span["preCCFormMm"].values()),span["deltaMm"])
        self.assertIsNone(check(None)["afterEntryToPeak"]["preCCFormMm"])
        v1[1]+=.01
        with self.assertRaisesRegex(ValueError,"vertical"):
            check(pre)

    def test_prevention_checks_both_stages_and_all_collision_nodes(self):
        a=np.array([[0.,0.,-.020]])
        b=np.array([[0.,-.001,-.020]])
        def evaluate(pre,after):
            status=sink["clearance"](a,after,pre,["i","j","skip"],np.array([True,True,False]))
            sink["require_clear"]({"cars":[dict(clearance=status)]})
        evaluate(a,a)
        with self.assertRaisesRegex(ValueError,"Missing"):
            evaluate(None,a)
        for pre,after in [(b,a),(a,b),(b,b)]:
            with self.assertRaisesRegex(ValueError,"road plane"):
                evaluate(pre,after)

    def test_one_step_entry_is_already_deepest(self):
        v=np.array([[0.,-2.,0.]])
        result=sink["breakdown"](np.array([.0001]),np.array([-.0009]),None,
                                 v,v[:,1],1.,np.zeros((1,3)),.7,np.zeros(1),np.zeros(1))
        self.assertIsNone(result["firstForceMs"])
        self.assertEqual(result["afterEntryToPeak"]["steps"],0)
        self.assertEqual(result["afterEntryToPeak"]["deltaMm"],0)
