"""Run with python3 -B tools/physics-lab/test_street_footprints.py."""
import unittest

from observe_street_cascade import check_footprints, check_transfer


def transfer():
    # Two independent donors share a downward 3 N s impulse.
    return dict(name="both_street", hit=[1, 5, 10, 20, 30, 40],
                release=[2, 6, 11, 21, 31, 0], moving=[0, 0, 12, 22, 32, 0],
                delivered=[0, 1, 3, 1, 1, 1], donors=[
                    [1, 5, [0, 15], [1, 15], [1, 0, 0]],
                    [2, 10, [1, 32], [1, 23], [0, 0, -1]],
                    [2, 10, [1, 33], [1, 23], [0, 0, -2]],
                    [3, 20, [1, 23], [1, 26], [0, 0, -1]],
                    [4, 30, [1, 26], [1, 29], [0, 0, -1]],
                    [5, 40, [1, 29], [1, 20], [0, 0, -1]]])


class FirstLoad(unittest.TestCase):
    def test_motion_on_release_step_is_inconclusive(self):
        run = transfer()
        self.assertEqual(check_transfer(run), [])
        run["moving"][2] = run["release"][2]
        self.assertEqual(check_transfer(run), [4])

    def test_missing_donor_wrong_building_wrong_step_and_wrong_direction(self):
        for column, value in [(2, [0, 32]), (1, 11), (3, [1, 26]), (4, [0, 0, 1])]:
            run = transfer()
            run["donors"][1][column] = value
            with self.assertRaises(ValueError):
                check_transfer(run)
        run = transfer()
        del run["donors"][2]
        with self.assertRaisesRegex(ValueError, "impulse"):
            check_transfer(run)


def trace(x):
    # One deck meets different partners. The same deck is first the
    # second body and later the first. Its local x interval moves by x.
    a, b, c = [[1, i] for i in (20, 23, 26)]
    boxes = [{"id": k, "half": [2, 1, 1]} for k in (a, b, c)]

    def patch(at):
        return [[at, 0, 1], [at + 0.5, 1, 1]]

    def event(pair, bounds, n):
        return {"pair": pair, "disjoint": True, "front": {
            "bounds": bounds, "work": 3, "peak_area": 0.5, "first": n}}

    return {"frames": [{"boxes": boxes, "n": n, "modelled_loss": m}
                       for n, m in [(0, 0), (10, 3), (20, 6)]],
            "footprints": {"total": 6, "disjoint": 6, "episodes": [
                event([a, b], [None, patch(0)], 1),
                event([b, c], [patch(x), None], 10)]}}


class Footprints(unittest.TestCase):
    def test_only_observed_poses_after_crush(self):
        self.assertEqual(check_footprints(trace(1)), [10, 20])
        self.assertEqual(check_footprints({}), [])

    def test_changed_partner_cannot_hide_possible_overlap(self):
        for x in (0, 0.25, 0.5):
            run = trace(x)
            with self.assertRaisesRegex(ValueError, "classification"):
                check_footprints(run)
            run["footprints"]["disjoint"] = 0
            for e in run["footprints"]["episodes"]:
                e["disjoint"] = False
            self.assertEqual(check_footprints(run), [10, 20])

    def test_bad_bounds_or_totals(self):
        with self.assertRaisesRegex(ValueError, "outside material"):
            check_footprints(trace(2))
        for key in ("disjoint", "total"):
            run = trace(1)
            run["footprints"][key] += 0.1
            with self.assertRaisesRegex(ValueError, "total"):
                check_footprints(run)


if __name__ == "__main__":
    unittest.main()
