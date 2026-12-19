"""The door comparison may vary only the response to the same launches."""
import json
from pathlib import Path
import tempfile
import unittest

from glass_compare import paired


class DoorPair(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.a, self.b = [Path(temp.name) / d for d in ("a", "b")]
        self.a.mkdir()
        self.b.mkdir()
        self.rows = [
            dict(pane="glass_door_front_"+side, axis=[sign,0,0], miss=False,
                 spring=False, broken=None, original=[], origin=[0,0,0], target=[0,0,1],
                 frames=[dict(sample=True, particles=[dict(distance=d, speed=-5, outer_gap=.01)
                                                      for d in (.05,.4)]) for _ in range(181)])
            for side, sign in (("l",1),("r",-1))
        ]
        (self.a / "stock.json").write_text(json.dumps(self.rows))

    def compare(self):
        (self.b / "stock.json").write_text(json.dumps(self.rows))
        return json.loads(paired(self.a, self.b))

    def test_reorder_and_new_response(self):
        self.rows.reverse()
        self.rows[0]["frames"][20]["particles"][0]["speed"] = 2
        self.assertEqual(self.compare()[1][1]["frames"][20]["particles"][0]["speed"], 2)

    def test_reject_different_pane_or_shot(self):
        self.rows[1]["origin"][0] = .001
        with self.assertRaisesRegex(ValueError, "pane or launch"):
            self.compare()
        self.rows[1]["origin"][0] = 0
        self.rows[1]["frames"][0]["particles"][1]["speed"] = -6
        with self.assertRaisesRegex(ValueError, "standard"):
            self.compare()

    def test_missing_clearance(self):
        self.rows[0]["frames"][180]["particles"][1]["outer_gap"] = None
        with self.assertRaisesRegex(ValueError, "clearance"):
            self.compare()
