"""Analytical controls for the two-car contact recording, independent of Rust."""
import unittest

from projection import audit_contact


def samples():
    a = [[0,0,0], [1,0,0], [0,1,0]]
    b = [[x,y,1] for x,y,z in a]
    return [dict(step=i, xyz=[a,b], faces=[[[0,1,2]],[[0,1,2]]], hits=[],
                 retired=int(i == 15), jump_mm=0., incident=200., work=-10.,
                 contact=dict(groups=[], rows=-10. if i == 1 else 0., zones=0.))
            for i in range(1,37)]


class RecordedWork(unittest.TestCase):
    def test_loss_is_diagnostic_and_instantaneous_gain_fails(self):
        self.assertTrue(audit_contact(samples()))  # Ledger consistency only.
        for work in (-10.001, -9.999):
            frames = samples()
            frames[-1]["work"] = work
            frames[-1]["contact"]["rows"] = work + 10.
            self.assertEqual(audit_contact(frames), work < -10.)

    def test_sample_or_load_missing(self):
        with self.assertRaises(ValueError):
            audit_contact(samples()[1:])
        frames = samples()
        frames[0]["contact"]["rows"] = -8.
        with self.assertRaisesRegex(ValueError, "ledger"):
            audit_contact(frames)
        frames = samples()
        frames[14]["retired"] = 0
        self.assertFalse(audit_contact(frames))

    def test_work_is_incremental_even_if_one_node_appears_twice(self):
        # A 2 kg node goes from 3 to 2 to 1 m/s. Each projection removes
        # its own kinetic energy difference. There is no intervening kick.
        frames = samples()
        trace = frames[0]["contact"]
        trace.update(rows=-2., zones=-8.)
        for j, v in enumerate([3, 2]):
            velocities = [[0, 0, s] for s in [3, 3, v, v-1]]
            trace["groups"].append(dict(round=j, work=1-2*v, points=[[0,0,0]],
                                        members=[[1,0,2.,velocities]]))
        self.assertTrue(audit_contact(frames))
        trace["groups"][1]["members"][0][0] = 2
        with self.assertRaisesRegex(ValueError, "member"):
            audit_contact(frames)
