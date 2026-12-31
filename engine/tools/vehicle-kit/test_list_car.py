from pathlib import Path
import json
import runpy
import tempfile
import unittest

import numpy as np

tool = runpy.run_path(str(Path(__file__).with_name("list_car.py")))
STEEL = {"steel": 300e6}
TUBE = [[-0.03, -0.03], [0.03, -0.03], [0.03, 0.03], [-0.03, 0.03]]


def member(name, path, side):
    return {"name": name, "on": "body", "made": STEEL, "gauge": 0.002,
            "is": {"member": {"path": path, "side": side, "outline": TUBE, "closed": True}}}


def cart():
    """A flat floor, a tube across it, one along it, one ahead of the cabin, and an engine."""
    floor = {"x": [[-0.7, 0.2, -2.2], [0.7, 0.2, -2.2], [0.7, 0.2, -0.2], [-0.7, 0.2, -0.2]], "t": [[0, 1, 2], [0, 2, 3]]}
    axle = {"track": 1.5, "radius": 0.3, "wide": 0.2, "wheel": 15, "hub": 10}
    return {"parts": [{"name": "floor", "on": "body", "made": STEEL, "gauge": 0.001, "mass": 30, "is": {"sheet": floor}},
                      member("cross", [[-0.7, 0.23, -1.2], [0.7, 0.23, -1.2]], [0, 0, 1]),
                      member("rail_l", [[0.6, 0.23, -2], [0.6, 0.23, -0.5]], [1, 0, 0]),
                      member("nose", [[-0.7, 0.23, 0.5], [0.7, 0.23, 0.5]], [0, 0, 1]),
                      {"name": "engine", "on": "bolted", "made": STEEL, "mass": 150, "is": {"block": [[-0.3, 0.3, -0.2], [0.3, 0.7, 0.3]]}}],
            "joins": [{"parts": ["floor", "cross"], "how": "weld", "at": [[-0.5, 0.2, -1.2], [0.5, 0.2, -1.2]]}],
            "rides": [{"mass": 20, "on": [["cross", [0, 0.23, -1.2]]]}], "axles": [{"z": 0, **axle}, {"z": -2.5, **axle}]}


class ListCar(unittest.TestCase):
    def setUp(self):
        with tempfile.TemporaryDirectory() as d:
            self.model, self.nodes, self.tris = tool["summary"](cart(), "cart", [(75, 0.3, -1.5)], Path(d))
            self.assertEqual(json.loads((Path(d) / "model.json").read_text()), self.model)

    def test_everything_listed_is_weighed_once(self):
        tubes = 0.24 * 0.002 * 7850 * (1.4 + 1.5 + 1.4)
        kg = 30 + tubes + 150 + 20 + 75 + 2 * 2 * (15 + 10)
        self.assertAlmostEqual(self.model["mass"]["total_kg"], kg, places=6)
        self.assertAlmostEqual(sum(p["mass_kg"] + p["added_mass_kg"] for p in self.model["parts"]), kg, places=6)

    def test_only_what_crosses_the_cabin_asks_for_nodes(self):
        asked = self.model["hard_points"]
        name = {p["id"]: p["name"] for p in self.model["parts"]}
        self.assertEqual({name[h["part"]] for h in asked}, {"cross"})
        self.assertEqual(asked[0]["pos_m"][0], 0)
        self.assertTrue(all(h["pos_m"][0] >= 0 and h["name"].startswith("local_") for h in asked))

    def test_strength_across_is_the_steels(self):
        """1.5 m of the floor at 1 mm and all four of the tube's walls are cut by a plane along the car, and a
        beam at 45° counts for its part across."""
        steel = 300e6 * (0.001 * 1.5 + 0.24 * 0.002)
        car = {"nodes": [{"name": "a", "pos": [-0.5, 0.2, -1.5]}, {"name": "b", "pos": [0.5, 0.2, -0.8]}, {"name": "c", "pos": [0.5, 1.2, -1.5]}],
               "beams": [{"a": "a", "b": "c", "part": "body", "yield_n": 1e5}, {"a": "a", "b": "b", "part": "door", "yield_n": 1e9}]}
        for share in tool["across"](self.model, self.nodes, self.tris, car, ["floor", "cross"]):
            self.assertAlmostEqual(share * steel, 1e5 / np.sqrt(2), delta=0.005 * 1e5)


if __name__ == "__main__":
    unittest.main()
