"""Synthetic coupon fits and mechanical invariants. No reference vehicle required."""
from copy import deepcopy
from pathlib import Path
import runpy
import unittest

probe = runpy.run_path(str(Path(__file__).with_name("hood_calibration.py")))


class Calibration(unittest.TestCase):
    def test_recover_uniform_and_local_with_repeats(self):
        lengths = [50, 80, 80, 180]
        series = {"source": "synthetic", "fracture_mm": [[g, g * .20 + 6] for g in lengths]}
        result = probe["fit_coupon"](series)
        self.assertAlmostEqual(result["uniform"], .20)
        self.assertAlmostEqual(result["local_mm"], 6)
        self.assertAlmostEqual(result["residual_rms"], 0)

    def test_inconsistent_and_unidentifiable_coupon_data_are_rejected(self):
        for series in ([[80, 18], [80, 19]], [[50, 10], [100, 30]], [[50, 25], [100, 20]],
                       [[50, float("inf")], [100, 30]], [[0, 11], [80, 20]]):
            with self.assertRaises(ValueError):
                probe["fit_coupon"]({"source": "synthetic", "fracture_mm": series})

    def test_only_ductile_links_change_and_gauge_anchor_is_fixed(self):
        model = {"parts": [{"name": name, "material": {"yield_pa": 240e6}, "thickness_m": t}
                           for name, t in [("hood_inner_c", .00065), ("hood_outer_c", .00090)]]}
        _, cases = probe["hypotheses"](model, None)
        beam = {"deformLimitExpansion": .32, "rubbleBreakAtExpansion": True, "beamSpring": 3000}
        hood = {"kit_midsize_hood": {
            "nodes": [[], ["a", 0, 0, 0, {"collision": True}], ["b", .08, 0, 0, {"collision": True}],
                      ["c", .16, 0, 0, {"collision": False}]],
            "beams": [[], ["a", "b", beam.copy()], ["b", "c", beam.copy()], ["a", "c", beam.copy()],
                      ["a", "hinge", {"beamStrength": 123}]],
        }}
        before = deepcopy(hood)
        changed, stats = probe["variant"](hood, cases["localized"])
        self.assertEqual(before, hood)
        after = changed["kit_midsize_hood"]["beams"]
        self.assertEqual(after[-1], before["kit_midsize_hood"]["beams"][-1])
        self.assertAlmostEqual(after[1][2]["deformLimitExpansion"], .32)
        self.assertAlmostEqual(after[2][2]["deformLimitExpansion"], .30)
        self.assertLess(after[3][2]["deformLimitExpansion"], .30)
        self.assertEqual(after[3][2]["beamSpring"], 3000)
        self.assertEqual(stats["frame"]["extrapolated"], 1)
        del hood["kit_midsize_hood"]["beams"][1][2]["rubbleBreakAtExpansion"]
        with self.assertRaisesRegex(ValueError, "rupture-enabled"):
            probe["variant"](hood, None)

    def test_a_surviving_face_cannot_bridge_the_split(self):
        trace = dict(side=[True, False, False], faces=[[0, 1, 2]], dead=[False])
        with self.assertRaisesRegex(ValueError, "bridges"):
            probe["summarize"](trace)
