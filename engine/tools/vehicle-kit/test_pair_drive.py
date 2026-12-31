"""Synthetic withdrawal timelines. No GPU or exported vehicle required."""
from pathlib import Path
import runpy
import unittest
from unittest.mock import patch

try:
    import numpy as np
except ImportError:
    raise unittest.SkipTest("Pair withdrawal evidence needs NumPy")

tool = runpy.run_path(str(Path(__file__).with_name("pair_drive.py")))


class PairDrive(unittest.TestCase):
    def setUp(self):
        self.data = [dict(phase=p, t=i/60) for i, p in enumerate(
            ["approach"]*6 + ["brake"]*4 + ["power"]*60 + ["stop"]*3)]
        self.geometry = dict(frames=[dict(gap_m=g, hits=[]) for g in [.4, .25, .07] + [0]*7 + [2]*63],
                             samples_with_hits=0, samples=73, first_crossing_s=None, last_crossing_s=None,
                             gap_scope=["main", "main"], final_all_gap_m=1.3)
        self.a = self.car([0, 1], -1, 10)
        self.b = self.car([1, 0], 1, 0)

    def car(self, heading, sign, initial):
        direction = np.array(heading)
        velocity = np.zeros((73, 2))
        velocity[:4, 1] = initial
        velocity[4:7, 1] = 5
        velocity[10:70] = direction*sign*2
        controls = np.zeros((73, 2))
        controls[6:10, 1] = controls[70:, 1] = 1
        controls[10:70, 0] = sign
        return dict(pos=np.cumsum(velocity/60, axis=0), v=velocity, controls=controls,
                    heading=np.tile(direction, (73, 1)), damage=[0]*4+[3]*69)

    def run_check(self):
        return tool["evaluate"]("side", self.data, [self.a, self.b], self.geometry)

    def test_head_and_side_each_measure_two_independent_drives(self):
        for scene, b in [("side", self.b), ("head", self.car([0, -1], -1, -10))]:
            result = tool["evaluate"](scene, self.data, [self.a, b], self.geometry)
            self.assertTrue(result["powered_pass"], result)
            self.assertTrue(result["crossings_pass"])
            for car in result["cars"]:
                self.assertAlmostEqual(car["aligned_travel_m"], 2)

    def test_oblique_forward_and_offset_reverse(self):
        for scene, angle, sign in [("oblique", 63, 1), ("offset", 165, -1)]:
            theta = np.deg2rad(angle)
            b = self.car([np.sin(theta), np.cos(theta)], sign, 0)
            result = tool["evaluate"](scene, self.data, [self.a, b], self.geometry)
            self.assertTrue(result["powered_pass"], result)
            self.assertAlmostEqual(result["cars"][1]["launch_kmh"], 0)
            b["controls"][10:70, 0] = -sign
            failed = tool["evaluate"](scene, self.data, [self.a, b], self.geometry)
            self.assertFalse(failed["powered_pass"])
            self.assertTrue(failed["contact_inferred"])
            self.assertAlmostEqual(failed["cars"][0]["aligned_travel_m"], 2)
            self.assertTrue(failed["crossings_pass"])

    def test_crossed_then_released_is_reported_separately(self):
        self.geometry.update(samples_with_hits=1, first_crossing_s=.1, last_crossing_s=.1)
        hit = dict(edge_component="main", face_component="fragment-1")
        self.geometry["frames"][6]["hits"].append(hit)
        result = self.run_check()
        self.assertEqual(result["first_witness"], hit)
        self.assertEqual(result["samples_with_main_hits"], 0)
        hit["face_component"] = "main"
        self.assertEqual(self.run_check()["samples_with_main_hits"], 1)
        self.assertTrue(result["powered_pass"])
        self.assertFalse(result["crossings_pass"])

    def test_failed_contact_withdrawal_and_rebound_guards(self):
        for key, val in [("controls", np.zeros((73, 2))), ("v", np.zeros((73, 2))),
                         ("pos", np.zeros((73, 2))), ("heading", -self.b["heading"])]:
            with self.subTest(key=key), patch.dict(self.b, {key: val}):
                self.assertFalse(self.run_check()["powered_pass"])
        self.b["v"][9, 0] = 1  # still coasting when power is applied
        self.assertFalse(self.run_check()["powered_pass"])
        self.b["v"][9, 0] = 0
        self.geometry["frames"][-1]["gap_m"] = .02
        self.assertFalse(self.run_check()["powered_pass"])

    def test_close_pass_or_preexisting_damage_is_insufficient(self):
        self.b["v"][4:7, 1] = 0
        self.assertFalse(self.run_check()["contact_inferred"])
        self.b["v"][4:7, 1] = 5
        self.a["damage"] = self.b["damage"] = [5]*73
        self.assertFalse(self.run_check()["contact_inferred"])

    def test_pose_control_waits_for_a_settled_pair_and_uses_current_heading(self):
        a, b = [dict(pos=np.tile([0., z], (331, 1)), v=np.zeros((331, 2)),
                     heading=np.tile([0., 1.], (331, 1))) for z in (-3, 3)]
        self.assertEqual(tool["withdrawal"]([a, b]), (132, [-1, 1]))
        b["v"][132, 0] = .51
        b["heading"][139] *= -1
        self.assertEqual(tool["withdrawal"]([a, b]), (139, [-1, -1]))
        a["v"][120:205] = 1.
        self.assertEqual(tool["withdrawal"]([a, b]), (None, [0, 0]))

    def test_pose_control_verifies_input_against_the_decision_frame(self):
        # Both face +Z after a collision, A behind B. Only B should go forward.
        n = 331
        phases = ["approach"]*34 + ["brake"]*106 + ["power"]*114 + ["stop"]*77
        data = [dict(t=i/60, phase=phase) for i, phase in enumerate(phases)]
        cars = []
        for j, sign in enumerate((-1, 1)):
            v = np.zeros((n, 2))
            v[:20, 1] = 10 if j == 0 else 0
            v[20:30, 1] = 5
            v[132, 1] = .51
            v[140:254, 1] = sign*2
            controls = np.zeros((n, 2))
            controls[34:140, 1] = controls[254:, 1] = 1
            controls[140:254, 0] = sign
            heading = np.tile([0., 1.], (n, 1))
            if j:
                heading[:20] *= -1
            cars.append(dict(pos=np.cumsum(v/60, axis=0)+[0, sign*3], v=v,
                             controls=controls, heading=heading, damage=[0]*20+[3]*(n-20)))
        geometry = dict(self.geometry, frames=[dict(gap_m=g, hits=[]) for g in [2]*20+[0]*120+[3]*191], samples=n)
        def check():
            return tool["evaluate"]("head", data, cars, geometry, policy="pose")
        result = check()
        self.assertTrue(result["powered_pass"], result)
        self.assertEqual(result["throttle_signs"], [-1, 1])
        self.assertEqual(result["power_start_s"], 139/60)
        self.assertEqual(result["power_end_s"], 253/60)
        cars[1]["controls"][140, 0] = -1
        self.assertFalse(check()["powered_pass"])
        cars[1]["controls"][140, 0] = 1
        cars[1]["v"][132, 1] = cars[0]["v"][132, 1] = 0
        self.assertIn("unexpected pose withdrawal timing", check()["failures"])
        for i in range(140, n):
            data[i]["phase"] = "brake" if i < 206 else "stop"
        for car in cars:
            car["controls"][140:] = [0, 1]
            car["v"][132:] = 1.
        result = check()
        self.assertFalse(result["powered_pass"])
        self.assertIsNone(result["power_start_s"])
        self.assertEqual(result["throttle_signs"], [0, 0])

    def test_schedule_and_export_identity(self):
        trace = dict(query="mode=drive&cars=2&visual=full&car=kit_midsize&continuous=1&pairTest=side", rigDigest="rig", data=self.data)
        cc = dict(requestedSteps=2400, scheduledSteps=2400, requested=True, vehicleContactActive=True, vehicles=2)
        stats = dict(continuousSchedule=cc, t=1.2, car=dict(nonFinite=False, nodes=8), wallContact=True,
                     seriesBar=True, edgeContact=True, surfaceContact=True)
        run = dict(query="pairTest=side", stats=stats)
        self.assertEqual(tool["validate"](trace, run, "rig", 8), "side")
        for row, updates in [(cc, dict(vehicles=1)), (cc, dict(scheduledSteps=0)),
                             (cc, dict(requestedSteps=2399, scheduledSteps=2399)),
                             (trace, dict(rigDigest="other")), (stats, dict(surfaceContact=False)),
                             (self.data[-1], dict(t=.99)), (self.data[30], dict(phase="stop"))]:
            with patch.dict(row, updates), self.assertRaises(ValueError):
                tool["validate"](trace, run, "rig", 8)

    def test_permanent_set_without_separation(self):
        self.a["damage"] = self.b["damage"] = [0]*73
        for s, g in zip(self.data[10:25], self.geometry["frames"][10:25]):
            s["phase"] = "brake"
            g["gap_m"] = 0
        for car in (self.a, self.b):
            car["controls"][7:25] = [0, 1]
            car["v"][7:25] = 0
            car["pos"] = np.cumsum(car["v"]/60, axis=0)

        def check(counts):
            return tool["evaluate"]("side", self.data, [self.a, self.b], self.geometry, counts)

        permanent = [0, 4, 4, 4] + [20]*69
        result = check(permanent)
        self.assertTrue(result["powered_pass"], result)
        self.assertEqual(result["new_broken_links"], [0, 0])
        self.assertEqual(result["sustained_yield_excess_a"], 16)
        for counts in ([4]*73, permanent[:18]+[4]*55, [4]*18+[20]*55, [4]*4+[7]*69):
            self.assertFalse(check(counts)["contact_inferred"])
        self.b["v"][4:7, 1] = 0
        self.assertFalse(check(permanent)["contact_inferred"])

    def test_monitor_matches_pose_and_beam_counts(self):
        pose = dict(t=.1, cars=[dict(retention={})])
        frame = dict(frame=0, t=.1, retention={}, beams=dict(total=30, yielded=4, broken=1))
        trace = dict(rigDigest="abc", query="test", data=[{}, pose])
        monitor = dict(rigDigest="abc", query="test", frames=[frame])
        self.assertEqual(tool["yield_history"](trace, monitor), [0, 4])
        for row, change in [(monitor, dict(rigDigest="def")), (monitor, dict(query="other")),
                            (monitor, dict(frames=[])), (frame, dict(t=.2)), (frame, dict(frame=1)),
                            (frame, dict(retention={"released": 1})), (frame["beams"], dict(yielded=-1)),
                            (frame["beams"], dict(yielded=30))]:
            with patch.dict(row, change), self.assertRaises(ValueError):
                tool["yield_history"](trace, monitor)

    def test_roof_yaw_world_origin_and_velocity(self):
        rest = {n: [i % 2, 1, i//2] for i, n in enumerate(tool["ROOF"])}
        # +90 degree yaw of a +Z-facing vehicle.
        words = [w for x, y, z in rest.values() for w in (z, y, -x, 1, 2, 0, 0, 0, 0, 0, 0, 0)]
        car = dict(n=words+[1, 2, 3, 0], forward=1, brake=0, retention=dict(damaged=[]))
        result = tool["cabin"]([dict(cars=[car])], 0, rest)
        np.testing.assert_allclose(result["heading"], [[1, 0]])
        np.testing.assert_allclose(result["pos"], [[2.5, 2.5]])
        np.testing.assert_allclose(result["v"], [[2, 0]])


if __name__ == "__main__":
    unittest.main()
