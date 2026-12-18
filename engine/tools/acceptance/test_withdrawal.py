"""Independent challenges for the low-speed drive comparison."""
import unittest

import withdrawal


def example():
    data = {"mass": [[1, 3], [1, 3]], "samples": []}
    for trial in ("powered", "coast"):
        samples, frames = [], []
        for j in range(1001):
            active = trial == "powered" and j > 0
            dz = j * .0001 if active else 0
            gap = .0005 + 2 * dz
            # Each motor supplies 1 N m at 2 rad/s through a single
            # loaded wheel. 0.5 seconds gives exactly one joule.
            wheel = [-2, -1 if active else 0, 200]
            wheels = [[wheel.copy()]+[[0, 0, 100] for _ in range(3)] for _ in range(2)]
            samples.append([j, gap, wheels, 0])
            if j % 40 == 0:
                cars = [[[0, 0, sign * (gap/2 + k)] for k in (0, 1)] for sign in (-1, 1)]
                frames.append(dict(step=j, gap=gap, contact=0, load=.01 if j == 0 else 0,
                                   cars=cars, travel=[dz, dz], reverse=[10*dz, 10*dz]))
        data[trial] = frames
        data["samples"].append(samples)
    return data


class WithdrawalTests(unittest.TestCase):
    def test_two_loaded_wheels(self):
        withdrawal.measure(example())

    def test_identical_poses_can_hide_different_initial_wheel_states(self):
        d = example()
        d["samples"][1][0][2][0][0][0] = 5
        with self.assertRaisesRegex(ValueError, "state at fork"):
            withdrawal.measure(d)

    def test_reverse_command_with_zero_work_is_still_not_coast(self):
        d = example()
        d["samples"][1][11][2][0][1][1] = -1
        with self.assertRaisesRegex(ValueError, "reverse command"):
            withdrawal.measure(d)

    def test_midstep_gap_power_and_replay_are_independent(self):
        for fault in ("gap", "motor", "air", "duration", "initial", "centre", "coast"):
            with self.subTest(fault=fault):
                d = example()
                if fault == "gap":
                    d["samples"][0][11][1] = -.001
                elif fault == "motor":
                    d["samples"][0][43][2][0][0][1] = 0
                elif fault == "air":
                    d["samples"][0][136][2][1][0][2] = 0
                elif fault == "duration":
                    d["samples"][0].pop()
                elif fault == "initial":
                    d["powered"][0]["cars"][0][1][1] += 1
                elif fault == "centre":
                    d["powered"][3]["cars"][0][1][2] += .01
                else:
                    d["coast"] = d["powered"]
                    d["samples"][1] = d["samples"][0]
                with self.assertRaises(ValueError):
                    withdrawal.measure(d)

    def test_net_gain_cannot_hide_behind_preload_or_other_car_trial(self):
        d = example()
        d["preload"] = -50
        d["coast"][-1]["contact"] = -.1
        d["powered"][-1]["contact"] = .0001
        self.assertEqual(withdrawal.gains(d), [])
        d["powered"][-1]["contact"] = .000101
        self.assertEqual(len(withdrawal.gains(d)), 1)

    def test_offset_contact_can_cross_with_separated_nodes(self):
        # Face 0 is horizontal in XY at z=0, face 1 has an edge that
        # straddles it strictly at (.25,.25,0). Raw nodes are apart.
        a = [[0,0,0],[1,0,0],[0,1,0]]
        b = [[.25,.25,-1],[.25,.25,1],[.5,.25,1]]
        raw = [a, [[x,y,z+2] for x,y,z in b]]
        f = dict(step=40, cars=raw, surface=[a,b], cuts=[])
        data = dict(outer=[[0],[0]], faces=[[[0,1,2]],[[0,1,2]]],
                    powered=[f],coast=[dict(f,surface=raw)])
        self.assertEqual(len(withdrawal.surfaces(data)),1)
        self.assertEqual(f["cuts"],[[0,0]])
        # Tangency, no interior cut.
        f["surface"] = [a, [[x,y,z+1] for x,y,z in b]]
        self.assertFalse(withdrawal.surfaces(data))
        # An overlap of axial extents alone does not prove a crossing.
        f["surface"] = [a, [[x+.6,y+.6,z] for x,y,z in b]]
        self.assertFalse(withdrawal.surfaces(data))
        data["outer"][1] = []
        with self.assertRaises(ValueError):
            withdrawal.surfaces(data)
