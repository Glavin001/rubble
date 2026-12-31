import unittest
from chain_baseline import audit


class ChainAudit(unittest.TestCase):
    def setUp(self):
        self.header = dict(hz=2000, end=600, incident=100.)
        self.rows = [dict(step=t, cars=[{}]*8, new=[], impulses=[], crossings=0,
                          unresolved=0, matches=True if t < 5 else None, work=0.)
                     for t in range(601)]
        for i in range(1, 8):
            self.hit(3+i, i, i-1)

    def hit(self, t, a, b):
        self.rows[t].update(new=[[a, b]], impulses=[[a, b, 1.]])

    def test_boundary(self):
        self.rows[-1]["work"] = -5.
        audit(self.header, self.rows)

    def test_early_independent_pair(self):
        self.hit(5, 7, 6)
        self.hit(10, 2, 1)
        with self.assertRaisesRegex(ValueError, "independent collision"):
            audit(self.header, self.rows)

    def test_step_gain_after_large_loss(self):
        self.rows[40]["work"] = -5.01
        with self.assertRaisesRegex(ValueError, "20.5 ms"):
            audit(self.header, self.rows)

    def test_missing_prefix(self):
        self.rows[4]["matches"] = None
        with self.assertRaisesRegex(ValueError, "isolated comparison"):
            audit(self.header, self.rows)

    def test_step_gain_hidden_by_net_loss(self):
        self.rows[-3]["work"] = -4.
        self.rows[-2]["work"] = -3.9998
        self.rows[-1]["work"] = -4.5
        with self.assertRaisesRegex(ValueError, "peak 0.0002 J at 299.5 ms"):
            audit(self.header, self.rows)

    def test_historical_loss_marker_is_diagnostic_only(self):
        self.rows[40]["work"] = -5.01
        for row in self.rows[41:]:
            row["work"] = -5.01
        audit(self.header, self.rows)

    def test_initial_work_offset(self):
        self.rows[0]["work"] = -1.
        with self.assertRaisesRegex(ValueError, "before launch"):
            audit(self.header, self.rows)
