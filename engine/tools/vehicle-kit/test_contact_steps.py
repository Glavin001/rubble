from pathlib import Path
import runpy
import unittest

import numpy as np


probe = runpy.run_path(str(Path(__file__).with_name("contact_steps.py")))


class ContactSteps(unittest.TestCase):
    def test_one_live_plane_change_around_an_edge_is_not_a_piercing(self):
        names = ["b11l", "lbattery1", "lbattery5", "lbattery7"]
        tri = [0, 0, 0, 1, 0, 0, 0, 1, 0]
        a = [.3, -.005, 1, *tri]
        b = [.3, -.005, -1, *tri]
        c = [.3, .2, -1, *tri]
        target = dict(start=a, before=a, after=a, faces=[2, 3, 1])
        source = dict(start=a, before=c, after=b, faces=[])
        rows = [dict(cars=[dict(target, faces=[]), source]), dict(cars=[target, source])]
        run = probe["plane_probe"]
        result = run(rows, [0, 1, 2, 3], names, 1, names[0], names[1:])
        self.assertEqual(result["live_steps"], 1)
        self.assertEqual(result["tentative_interior"], 1)
        hit, = result["plane_changes_after"]
        self.assertEqual((hit["step"], hit["side"]), (2, "outside"))
        self.assertEqual(hit["nearest_edge"], names[1:3])
        self.assertAlmostEqual(hit["time_ms"], .75)
        self.assertAlmostEqual(hit["edge_distance_mm"], 5.)
        self.assertFalse(list(probe["piercing"](np.array(a).reshape(1, 4, 3),
                                                np.array(b).reshape(1, 4, 3))))
        for selection, car in [([0, 1, 2], 1), ([0, 1, 2, 3], 0)]:
            with self.assertRaises(ValueError):
                run(rows, selection, names, car, names[0], names[1:])

    def test_power_projection_uses_current_heading_and_exact_substep_interval(self):
        impulses = np.zeros((101, 2, 3))
        # Outside power. Each of these would dominate the result if included.
        impulses[[32, 100], :, :] = 10000
        impulses[33:66, 0] = [0, 9, 1]
        impulses[66:100, 0] = [1, 9, 0]
        impulses[33:100, 1] = [-2, 0, 0]
        a = dict(heading=np.array([[1, 0], [0, 1], [1, 0], [0, 1]]),
                 controls=np.array([[0, 0], [0, 1], [-1, 0], [-1, 0]]))
        b = dict(heading=np.array([[1, 0]]*4), controls=-a["controls"])
        result = probe["powered_reaction"](impulses, [2, 3], [a, b])
        self.assertEqual((result["first_step"], result["last_step"]), (34, 100))
        self.assertEqual(result["cars"][0]["along_command_ns"], -67)
        self.assertAlmostEqual(result["cars"][1]["mean_along_command_n"], -4000)
        with self.assertRaises(ValueError):
            probe["powered_reaction"](impulses[:99], [2, 3], [a, b])

    def test_rail_point_vs_opposing_battery_and_legacy_subset(self):
        names = ["b11l", "lbattery1", "lbattery5", "lbattery7", "lbattery9", "b11r"]
        self.assertEqual(probe["pick"](names), [0, 1, 2, 3, 5])
        triangle = [0, 0, 0, 1, 0, 0, 0, 1, 0]
        a = [.3, .3, 1, *triangle]
        b = [.3, .3, -1, *triangle]
        target = dict(start=a, before=a, after=a, faces=[1, 2, 3])
        moving = dict(start=a, before=b, after=b, faces=[1, 2, 3])
        rows = [dict(cars=[moving, target])]
        hits = probe["changes"](rows, [0, 1, 2, 3], names)
        self.assertEqual([(h["point_car"], h["face_car"], h["stage"]) for h in hits],
                         [(0, 1, "before"), (0, 1, "after")])
        # An older recording contains only the indices it actually traced.
        old = dict(start=a[:3], before=b[:3], after=b[:3], faces=[])
        self.assertFalse(probe["changes"]([dict(cars=[old, old])], [0], names))

    def test_moving_plane_crossing_and_miss(self):
        # The triangle rises 2 units. Point at z=0 stays still.
        first = np.array([[[.2, .1, 0], [0, 0, -1], [1, 0, -1], [0, 1, -1]]]*3)
        first[1, 0, 0] = 2
        first[2, 0, 0] = 0
        last = first.copy()
        last[:, 1:, 2] = 1
        hits = list(probe["piercing"](first, last))
        self.assertEqual(len(hits), 1)
        self.assertEqual(hits[0][0], 0)
        self.assertAlmostEqual(hits[0][1]["fraction"], .5)
        np.testing.assert_allclose(hits[0][1]["weights"], [.7, .2, .1])

    def test_record_partial_selection_and_retired_faces(self):
        names = ["missing", "b22r", "bpfs2l", "bpfs3l", "bpfs4l"]
        triangle = [0, 0, 0, 1, 0, 0, 0, 1, 0]
        a = [.3, .3, 1, *triangle]
        b = [.3, .3, -1, *triangle]
        target = dict(start=a, before=a, after=a, faces=[2, 3, 4])
        moving = dict(start=a, before=b, after=a, faces=[])
        hits = probe["changes"]([dict(cars=[target, moving])], [1, 2, 3, 4], names)
        self.assertEqual([(h["point_car"], h["face_car"], h["stage"]) for h in hits], [(1, 0, "before")])
        target["faces"] = []
        self.assertFalse(probe["changes"]([dict(cars=[target, moving])], [1, 2, 3, 4], names))

    def test_cover_crosses_own_and_opposing_steel_after_response_only(self):
        names = ["bpfs0c", "bpbeam_f0r", "bpbeam_f1c", "bpbeam_f0l"]
        triangle = [0, 0, 0, 1, 0, 0, 0, 1, 0]
        a = [.3, .3, 1, *triangle]
        b = [.3, .3, -1, *triangle]
        idle = dict(start=a, before=a, after=a, faces=[1, 2, 3])
        moving = dict(start=a, before=a, after=b, faces=[1, 2, 3])
        steps = [dict(cars=[idle, idle]), dict(cars=[idle, moving])]
        hits = probe["changes"](steps, list(range(4)), names)
        self.assertEqual([(h["step"], h["point_car"], h["face_car"], h["stage"]) for h in hits],
                         [(2, 1, 0, "after"), (2, 1, 1, "after")])
