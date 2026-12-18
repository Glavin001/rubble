"""Independent point impact and corruptions of its measured work."""
import unittest

from probe_work import impact


def fixture():
    # A 10 g tip arrives at 5 m/s and stops at a fixed face. Other
    # projectile nodes coast with zero Z momentum over this single kick.
    frames = [dict(positions=[[0,0,0]]*3 + [[0,0,z]] + [[0,0,.1]]*4)
              for z in (.0025,0.,0.)]
    frames[-1]["contact"] = dict(loss=dict(
        ids=[0,1,2,3], split=3, weights=[-.25,-.25,-.5,1.], normal=[0,0,1],
        impulse=.05, pre=-5., post=0., prior=0., work=-.125))
    return frames


class ProbeWorkTests(unittest.TestCase):
    def test_inelastic_stop(self):
        self.assertAlmostEqual(impact(fixture(), 2, 10), -.125)

    def test_reject_false_ledger(self):
        for field, value in (("work",0), ("pre",-4), ("impulse",.04), ("ids",[0,1,2,4]),
                             ("normal",[0,0,-1]), ("weights",[0,0,0,1])):
            with self.subTest(field=field), self.assertRaises(ValueError):
                frames = fixture()
                frames[2]["contact"]["loss"][field] = value
                impact(frames, 2, 10)

    def test_internal_force_cannot_hide_in_momentum(self):
        frames = fixture()
        frames[2]["positions"][-1] = [0,0,.101]
        with self.assertRaisesRegex(ValueError, "impulse"):
            impact(frames, 2, 10)
