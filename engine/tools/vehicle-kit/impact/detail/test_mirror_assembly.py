"""Synthetic mirror responses. No downloaded content, vehicle build or GPU required."""
from pathlib import Path
import runpy
import unittest
from unittest.mock import patch

try:
    import numpy as np
except ImportError:
    raise unittest.SkipTest("The mirror assembly diagnostic needs NumPy")

tool = runpy.run_path(str(Path(__file__).with_name("mirror_assembly.py")))


def snapshot(*fragments):
    pieces = [dict(nodeIds=ids, firstNode=ids[0], nodes=len(ids), kg=len(ids)) for ids in fragments]
    return dict(t=.1, retention=dict(bridgingTriangles=0, sampledAtS=.1, damaged=[],
                                     fragments=pieces, outsideMainKg=sum(map(len, fragments))))


class MirrorAssembly(unittest.TestCase):
    def setUp(self):
        # Four door hardpoints, a vertical hinge and a two-point housing.
        self.rest = np.array([[0., 0, 0], [0, 1, 0], [0, 0, 1], [0, 1, 1],
                              [.1, 0, 0], [.1, 1, 0], [.3, 0, 0], [.3, 1, 0]])
        self.rows = [[f"d{i}" if i < 4 else f"ml{i-4}", x, -z, y, dict(nodeWeight=.2, collision=True)]
                     for i, (x, y, z) in enumerate(self.rest)]
        self.parts = dict(kit_midsize_door_FL=dict(nodes=[[], *self.rows[:4]]),
                          kit_midsize_mirror_l=dict(nodes=[[], *self.rows[4:]], beams=[
                              [], ["ml0", "d0", dict(beamType="|NORMAL", breakGroup="lower")],
                              ["ml1", "d1", dict(beamType="|NORMAL", breakGroup="upper")],
                              ["ml1", "d3", dict(beamType="|NORMAL", breakGroup="upper")],
                              ["ml1", "d2", dict(beamType="|SUPPORT", breakGroup="lower")],
                              ["ml0", "ml1", dict(beamType="|NORMAL", breakGroup="bar")]]))

    def test_measure_swing_independently_of_vehicle_translation_and_yaw(self):
        folded = self.rest.copy()
        folded[6:] += [-.2, 0, -.2]
        yaw = np.array([[0, 0, -1], [0, 1, 0], [1, 0, 0]])
        poses = np.array([self.rest, self.rest @ yaw + [3, 4, -1], folded @ yaw + [3, 4, -1]])
        rms, shift, angle = tool["relative_motion"](poses, [0, 1, 2, 3], [4, 5], [6, 7])
        np.testing.assert_allclose(rms, 0, atol=1e-12)
        np.testing.assert_allclose(shift, 0, atol=1e-12)
        np.testing.assert_allclose(angle, [0, 0, 90], atol=1e-10)

    def test_only_release_from_door_counts_even_if_door_has_left_car(self):
        before, after = snapshot(list(range(8))), snapshot([0, 1, 2, 3], [4, 5, 6, 7])
        before["retention"]["damaged"] = [dict(name="upper", total=2, broken=1)]
        after["retention"]["damaged"] = [dict(name="upper", total=2, broken=2),
                                         dict(name="lower", total=1, broken=1)]
        after["t"] = after["retention"]["sampledAtS"] = .2
        frames = [before, after]
        fragments = [tool["pieces"](f, 9) for f in frames]

        def packed(path, index, mesh):
            i = 0 if mesh == "mirror_base_FL" else 6
            return [([(i, 1, 0, 0)], [0, 0, 0])]
        with patch.dict(tool["skin"], hood_skin=packed), patch.dict(
                tool["prep"]["view"], primitives=lambda *args: [("paint", [self.rest[6]], [])]):
            result = tool["side_report"]("L", Path("model"), self.parts, self.rows, self.rest,
                                         np.array([self.rest] * 3), frames, fragments,
                                         [[{4, 5, 6}, {0, 1, 2}]] * 3, None)
        self.assertEqual(result["first_mount_damage_ms"], 100)
        self.assertEqual(result["first_separated_ms"], 200)
        self.assertEqual(result["mount_links"], dict(upper=2, lower=1))
        self.assertEqual(result["samples"][0]["remaining"], dict(upper=1, lower=1))
        self.assertIsNone(result["samples"][1]["swing_deg"])
        self.assertEqual(result["samples"][1]["live_faces"], 1)
        self.assertEqual(result["samples"][1]["remaining"], dict(upper=0, lower=0))

    def test_fold_requires_live_pins_release_and_limited_swing(self):
        links = dict(mirror_r_lower=5, mirror_r_upper=4, mirror_r_detent=1)
        sample = dict(whole=True, detached_from_door=False, remaining=links.copy(), swing_deg=60)
        result = dict(samples=[sample], untracked_links=0, mount_links=links)
        self.assertFalse(tool["folded"]("R", result))
        sample["remaining"]["mirror_r_detent"] = 0
        self.assertTrue(tool["folded"]("R", result))
        for angle in [0, 90, -140, None]:
            self.assertFalse(tool["folded"]("R", dict(result, samples=[dict(sample, swing_deg=angle)])))
        # A large angle before the detent opens cannot count as a successful fold.
        result["samples"] = [dict(sample, remaining=links), dict(sample, swing_deg=5)]
        self.assertFalse(tool["folded"]("R", result))
        result["samples"] = [sample]
        sample["remaining"]["mirror_r_upper"] = 0
        self.assertFalse(tool["folded"]("R", result))

    def test_offset_checks_the_far_side_too(self):
        def report(s):
            groups = {f"mirror_{s}_{site}": 1 for site in ("lower", "upper", "detent")}
            live = {**groups, f"mirror_{s}_detent": 0}
            sample = dict(whole=True, detached_from_door=False, remaining=live, swing_deg=60)
            return dict(samples=[sample], untracked_links=0, mount_links=groups,
                        collidable=6, paint_post=None, node_post=None)
        pair = dict(L=report("l"), R=report("r"))
        with patch.dict(tool["main"].__globals__, inspect=lambda *a: dict(sides=pair)), \
                patch("sys.argv", ["mirror", "rig", "run", "half108", "--require-fold"]), \
                patch("builtins.print"):
            self.assertEqual(tool["main"](), 0)
            pair["R"]["samples"][0]["swing_deg"] = 178
            self.assertEqual(tool["main"](), 1)

    def test_stale_overlapping_or_partial_fragments_are_rejected(self):
        stale = snapshot([1])
        stale["t"] = 1.
        partial = snapshot([0])
        partial["retention"]["outsideMainKg"] = 2
        for frame in [stale, partial, snapshot([0, 1], [1, 2]), snapshot([-1]), snapshot([9])]:
            with self.assertRaises(ValueError):
                tool["pieces"](frame, 9)

    def test_report_post_overlap_separately_for_paint_and_collidable_nodes(self):
        poses = np.array([[[0., 1., -1.]], [[0., 1., -.5]], [[0., 1., 0.]]])
        self.assertIsNone(tool["overlap"](poses[:, :0], [0., 0.]))
        peak = tool["overlap"](poses, [0., 0.], ["ml3"])
        self.assertEqual((peak["samples"], peak["peak_sample"], peak["witness"]), (1, 2, "ml3"))
        self.assertAlmostEqual(peak["peak_mm"], 127 * np.cos(np.pi / 16))
        self.assertEqual(tool["overlap"](poses, [0., 0.])["witness"], 0)


if __name__ == "__main__":
    unittest.main()
