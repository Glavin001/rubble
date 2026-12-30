"""Synthetic exported skins and poses for kit-hood.py, standard library only."""
import json
from pathlib import Path
import runpy
from struct import pack
import tempfile
import unittest

hood = runpy.run_path(str(Path(__file__).with_name("kit-hood.py")))
GAUGES = hood["GAUGES"]


def string(value):
    return pack("<H", len(value)) + value.encode()


def frame(points):
    return {"n": [n for p in points for n in (*p, *([0] * 9))] + [4, 5, 6, 0]}


class HoodTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        (self.root / "files.json").write_text(json.dumps(["test.jbeam", "test.rskin"]))
        self.rest = [(0, 0, z) for z in (3, 2, 1, 0)]
        car = {"main": {"slotType": "main", "slots": [[], ["panel", "hood"]]},
               "hood": {"nodes": [[]] + [[n, x, -z, y] for n, (x, y, z) in zip(GAUGES, self.rest)]}}
        (self.root / "test.jbeam").write_text(json.dumps(car))

        # RSKN node order reversed from the slot order. The second paint sample
        # interpolates the outer nodes and does not follow the second node.
        skin = pack("<4sII", b"RSKN", 2, 4) + b"".join(map(string, reversed(GAUGES)))
        skin += pack("<I", 2) + string("skip") + pack("<II33x", 1, 1)
        skin += string("hood_outer_c") + pack("<II", 4, 5)
        skin += b"".join(pack("<B24x", n) for n in (1, 2, 1, 1))
        skin += b"".join(pack("<Hhhh", n, a, 0, 0) for n, a in
                         [(3, 8192), (3, 4096), (1, 4096), (1, 8192), (0, 8192)])
        (self.root / "test.rskin").write_bytes(skin)

    def test_nearest_and_original_are_distinct(self):
        moved = [self.rest[0], (0, .1, 1.1), *self.rest[2:]]
        trace = {"data": [frame(self.rest), frame(moved)]}
        row, = hood["report"](self.root, trace, [1])
        self.assertEqual(row["bow_mm"], 100)
        self.assertEqual(row["chord_mm"], 3000)
        self.assertEqual(row["segments_mm"], [1902.63, 141.42, 1000])
        self.assertEqual(row["crest_above_rear_mm"], 100)
        self.assertEqual(row["paint_bow_mm"], 0)
        self.assertEqual(row["nearest_mm"]["hd8c"], 141.42)
        self.assertEqual(row["tracked_mm"]["hd8c"], 905.54)

        # CPU outlines has its own name order and the car can face another way.
        rotated = [(z, y, -x) for x, y, z in reversed(moved)]
        cpu = {"node_names": [list(reversed(GAUGES))],
               "moments": [{"positions": [rotated]}, {"positions": [rotated]}]}
        self.assertEqual(hood["report"](self.root, cpu, [1]), [row])

    def test_raised_rear_is_not_a_middle_crest(self):
        tilted = [(0, y, z) for y, z in zip([0, 1, 2, 3], [3, 2, 1, 0])]
        row, = hood["report"](self.root, {"data": [frame(self.rest), frame(tilted)]}, [1])
        self.assertAlmostEqual(row["bow_mm"], 0)
        self.assertEqual(row["crest_above_rear_mm"], -1000)
        self.assertEqual(row["segments_mm"], [1414.21] * 3)

    def test_signed_weights_rotate_detail_offset(self):
        nodes = [(4, 5, 6), (4, 7, 6), (4, 5, 9)]
        weights = [(0, 1.5, -1, -1), (1, -.5, 1, 0), (2, 0, 0, 1)]
        self.assertEqual(hood["vertex"](nodes, weights, (1, 2, 3)), (7, 5, 8))

    def test_bad_readbacks(self):
        with self.assertRaisesRegex(ValueError, "order"):
            hood["report"](self.root, {"data": [frame([self.rest[1], self.rest[0], *self.rest[2:]])]})
        with self.assertRaisesRegex(ValueError, "origin"):
            hood["report"](self.root, {"data": [frame(self.rest[:-1])]})
        with self.assertRaisesRegex(ValueError, "nonfinite"):
            hood["report"](self.root, {"data": [frame(self.rest), frame([(0, float("nan"), 1)]*4)]})
        with self.assertRaisesRegex(ValueError, "outside"):
            hood["report"](self.root, {"data": [frame(self.rest)]}, [-1])
