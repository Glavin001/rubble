from unittest import TestCase

from pane_work import audit


def trials():
    return [dict(pane=p, kmh=v, normal=n, incident=2.5*(v/3.6)**2, work=0, gain=0,
                 frames=[dict(work=0) for _ in range(181)], energy_ok=True)
            for p in ("glass_windshield_c", "glass_door_front_l", "glass_door_front_r")
            for v, n in ((50, True), (100, True), (100, False))]


class PaneWork(TestCase):
    def test_early_gain_cannot_be_masked_by_later_losses(self):
        rows = trials()
        self.assertFalse(audit(rows))
        shot = rows[0]
        shot["frames"][7]["work"] = .0002
        with self.assertRaisesRegex(ValueError, "ledger"):
            audit(rows)
        shot["gain"] = .0002
        with self.assertRaisesRegex(ValueError, "verdict"):
            audit(rows)
        shot["energy_ok"] = False
        self.assertEqual(len(audit(rows)), 1)

    def test_inflated_budget_incomplete_trace_and_duplicate(self):
        for mutate in (lambda r: r.pop(), lambda r: r.append(r[1]),
                       lambda r: r[1]["frames"].pop(), lambda r: r[1].update(incident=1e5)):
            rows = trials()
            mutate(rows)
            with self.assertRaises(ValueError):
                audit(rows)
