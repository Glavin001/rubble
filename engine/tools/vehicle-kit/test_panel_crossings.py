from pathlib import Path
import runpy
import unittest

tool = runpy.run_path(str(Path(__file__).with_name("panel_crossings.py")))
pierces = tool["pierces"]


class TestPanelCrossings(unittest.TestCase):
    face = ((0, 0, 0), (1, 0, 0), (0, 1, 0))

    def test_two_sided_and_world_location(self):
        p, q = (.2, .3, -2), (.2, .3, 1)
        for a, b, f in [(p, q, 2/3), (q, p, 1/3)]:
            hit = pierces(a, b, *self.face)
            self.assertAlmostEqual(hit["edge_fraction"], f)
            self.assertEqual(hit["point_m"], [.2, .3, 0])
            self.assertEqual(hit["endpoint_plane_m"], [a[2], b[2]])
            self.assertAlmostEqual(sum(hit["barycentrics"]), 1.)

    def test_projection_contact_and_degeneracy_are_not_piercings(self):
        p = (.2, .2, 1)
        for q in [(.2, .2, .5), (.2, .2, 0), (.8, .8, -1), (3, 3, -1)]:
            self.assertIsNone(pierces(p, q, *self.face))
        self.assertIsNone(pierces((0, 0, 0), (.2, .2, 0), *self.face))
        self.assertIsNone(pierces(p, (.2, .2, -1), *[(0, 0, 0)]*3))

    def test_shared_nodes_and_duplicate_edges(self):
        pairs = list(tool["candidates"](["abc", "bad"], ["aef"]))
        self.assertTrue(pairs)
        self.assertEqual(len(pairs), len(set(pairs)))
        self.assertTrue(all(set(e).isdisjoint(t) for e, t in pairs))

    def test_retiring_either_panel_removes_the_hit(self):
        parts = {"kit_midsize_" + k: {"triangles": [[], list(k)]} for k in ["abc", "pqr"]}
        points = dict(zip("abc", self.face), p=(.2, .2, 1), q=(.2, .2, -1), r=(2, 0, 1))
        a, b = tuple("abc"), tuple("pqr")
        rows = [(i, points, mask) for i, mask in enumerate([{a, b}, {a}, {b}, set()])]
        result = tool["inspect_pair"](parts, ["abc", "pqr"], rows, draw=True)
        self.assertEqual(result["samples_with_hits"], 1)
        self.assertEqual(result["events"][0]["sample"], 0)
        self.assertEqual(result["plots"][3]["points"], {})

    def test_headlamp_inner_walls_still_collide_after_aero_defaults(self):
        parts = {"kit_midsize_headlamp_l": {"triangles": [
            [], list("abd"), {"breakGroup": "", "dragCoef": 0, "liftCoef": 0}, list("abc")]},
            "kit_midsize_fender_L": {"triangles": [[], list("pqr")]}}
        points = dict(zip("abc", self.face), d=(0, -1, 0), p=(.2, .2, 1), q=(.2, .2, -1), r=(2, 0, 1))
        live = {tuple("abd"), tuple("pqr")}
        rows = [(0, points, live | {tuple("abc")}), (1, points, live)]
        result = tool["inspect_pair"](parts, ["headlamp_l", "fender_L"], rows, draw=True)
        self.assertEqual(result["plots"][0]["faces"][0], [list("abd"), list("abc")])
        self.assertEqual(result["plots"][1]["faces"][0], [list("abd")])
        self.assertEqual([e["sample"] for e in result["events"]], [0])

    def test_unknown_defaults_and_malformed_triangles_are_rejected(self):
        for row in [{}, {"collision": False}, "abc", list("ab"), list("aba"), ["a", "b", {}]]:
            with self.subTest(row=row), self.assertRaises(ValueError):
                tool["panel_faces"]({"kit_midsize_a": {"triangles": [[], row]}}, "a")

    def test_masks_require_complete_valid_triples(self):
        live = tool["surviving"]
        for sample in [{}, {"collisionFaces": [0, 2]}, {"collisionFaces": [-1, 0, 1]},
                       {"collisionFaces": [0, 1, 3]}]:
            with self.assertRaises(ValueError):
                live(sample, "abc")
        self.assertEqual(live({"collisionFaces": [0, 2, 1]}, "abc"), {tuple("abc")})
