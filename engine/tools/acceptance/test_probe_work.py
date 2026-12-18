"""Independent point impact and corruptions of its measured work."""
import unittest

from probe_work import impact, normal_balance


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

    def test_mobile_triangle_and_compressed_tip(self):
        # Three mobile 100 g nodes share a centred hit equally.
        # A 20 N spring force lasts 0.5 ms. Tip (10 g) and pane
        # approach at 5 m/s before that kick and 6 m/s afterwards.
        # Solve momentum directly. Sticking gives -.06/.31 m/s.
        common = -.06/.31

        def positions(centre, tip, gap):
            pane = [[x,y,centre] for x,y in ((-1,-1),(1,-1),(0,2))]
            anchors = [[0,0,0]]*3
            return pane+anchors+[[0,0,tip],[0,0,tip+gap]]+[[0,0,.1]]*3

        frames = [dict(positions=positions(0,.0025,.1)),
                  dict(positions=positions(0,0,.1-20/3750),broken=[]),
                  dict(positions=positions(common/2000,common/2000,.1))]
        frames[2]["contact"] = dict(loss=dict(ids=[0,1,2,6], weights=[-1/3]*3+[1],
                                              normal=[0,0,1], impulse=-.3*common))
        links = [(6,7,"Probe")]
        balance = normal_balance(frames,links,2,10)
        self.assertAlmostEqual(balance["mass_kg"], .01*.3/.31)
        self.assertAlmostEqual(balance["free"], -6.)
        self.assertAlmostEqual(balance["post"], 0.)
        self.assertAlmostEqual(balance["impulse_ns"], -.3*common)
        self.assertAlmostEqual(balance["stop_work_j"], 2.5*.3*common)
        # Keep positions, recorded impulse and work the same. A disconnected
        # spring could not have supplied the missing 1 m/s.
        frames[1]["broken"] = [0]
        with self.assertRaisesRegex(ValueError, "normal impulse"):
            normal_balance(frames,links,2,10)
