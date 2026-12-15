"""Synthetic profiles for the centre hood viewer."""
import runpy
import unittest
from pathlib import Path

view = runpy.run_path(str(Path(__file__).with_name("kit-hood-view.py")))


class ProfileTest(unittest.TestCase):
    def test_follows_the_outer_sheet_without_switching_at_the_return(self):
        # Two rows on the centre plane with similar positions but separate
        # topology. The outer row starts at the greatest forward coordinate.
        points = [(0, 0, 3), (0, 2, 1), (0, 2, -1), (0, 0, 2.9), (0, 1, -1), (1, 2, 0)]
        faces = [(5, 1, 0), (1, 2, 5), (3, 4, 5)]
        self.assertEqual(view["centre_strip"](points, faces), [0, 1, 2])
        with self.assertRaisesRegex(ValueError, "Ambiguous"):
            view["centre_strip"](points, faces + [(0, 4, 5)])

    def test_change_in_direction_is_projected_into_side_view(self):
        self.assertEqual(view["turn"]([(0, 0, 3), (1, 0, 1), (0, 0, 0)]), 0)
        self.assertEqual(view["turn"]([(0, 0, 3), (1, 0, 1), (0, 1, 1)]), 90)
        with self.assertRaisesRegex(ValueError, "Collapsed"):
            view["turn"]([(0, 0, 0), (0, 1, 1), (1, 1, 1)])

    def test_sheet_failures_are_mapped_by_name(self):
        sheet = dict(links=2, faces=1, broken=[["c", "b", 547]], unsupported=[["b", "c", "a"]])
        local = dict(a=0, b=1, c=2)
        check = lambda: view["sheet_mask"](sheet, local, [[0, 1], [1, 2]], [[0, 1, 2]])
        self.assertEqual(check(), dict(broken=[1], unsupported=[0]))
        sheet["broken"] = [["c", "a", 123]]
        with self.assertRaisesRegex(ValueError, "absent"):
            check()

    def test_cabin_registration_removes_pitch_roll_yaw_and_translation(self):
        # Include the original roof slope and rake. Axis permutation is a
        # rigid rotation, so even a point outside the anchors is recovered.
        rest = [(x, 1 + z/6, z) for z in (3, 2, 1, 0) for x in (1, -1)]
        def move(p):
            x, y, z = p
            return y + 8, z - 3, x + 1

        project, rms = view["cabin_transform"](rest, list(map(move, rest)))
        self.assertAlmostEqual(rms, 0)
        for v, want in zip(project(move((0, 3, 5))), (0, 3, 5)):
            self.assertAlmostEqual(v, want)

    def test_registration_exposes_distorted_or_collapsed_reference(self):
        rest = [(x, 1, z) for z in (3, 2, 1, 0) for x in (1, -1)]
        _, rms = view["cabin_transform"](rest, [(x*1.05, y, z) for x, y, z in rest])
        self.assertAlmostEqual(rms, 0.05)
        with self.assertRaisesRegex(ValueError, "Degenerate"):
            view["cabin_transform"](rest, [rest[0]]*8)
