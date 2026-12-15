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
