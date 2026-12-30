"""platform_agreement.py on made-up lines: `python3 scripts/test_platform_agreement.py`."""

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import platform_agreement as pa  # noqa: E402


def lines(device, bonds, ram=(20.0,) * 5, depth=1.0, regime="wall", **more):
    return [{"adapter": device, "nudge": True, "regime": regime, "repeat": k, "ram": r, "shot_v0": [40.0, 0.0, 0.0], "shot_v": [r, 0.0, 0.0], "shot_depth": depth, "broken_bonds": float(b), "fragments": 10.0, "profile": {"error": 0}} | more for k, (b, r) in enumerate(zip(bonds, ram))]


class Agreement(unittest.TestCase):
    def verdict(self, base, other):
        return pa.compare(base, other)["scenes"]["wall"]["agrees"]

    def test_inside_the_base_spread_agrees_and_past_it_does_not(self):
        base = lines("A", [100, 110, 105, 102, 108])
        self.assertTrue(self.verdict(base, lines("B", [119, 118, 119, 120, 117])))
        self.assertFalse(self.verdict(base, lines("B", [121, 122, 121, 123, 120])))

    def test_a_scene_that_does_not_move_allows_the_floor_only(self):
        base = lines("A", [300] * 5)
        self.assertTrue(self.verdict(base, lines("B", [303] * 5)))
        self.assertFalse(self.verdict(base, lines("B", [304] * 5)))
        self.assertFalse(self.verdict(base, lines("B", [300] * 5, ram=(20.3,) * 5)))

    def test_another_outcome_or_an_error_fails(self):
        base = lines("A", [100] * 5)
        self.assertFalse(self.verdict(base, lines("B", [100] * 5, depth=-1.0)))
        self.assertFalse(self.verdict(base, lines("B", [100] * 5, profile={"error": 4})))
        self.assertFalse(self.verdict(base, lines("B", [100] * 5, failed="lost")))
        self.assertFalse(pa.compare(base, lines("B", [100] * 5, regime="other"))["scenes"]["wall"]["agrees"])

    def test_too_few_repeats_or_two_devices_are_errors(self):
        base = lines("A", [100] * 5)
        with self.assertRaises(SystemExit):
            pa.compare(base, lines("B", [100] * 4))
        with self.assertRaises(SystemExit):
            pa.compare(base, lines("B", [100] * 5) + lines("C", [100] * 5))


if __name__ == "__main__":
    unittest.main()
