"""Run with python3 -B tools/physics-lab/test_street_footprints.py."""
import unittest

from observe_street_cascade import check_footprints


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
