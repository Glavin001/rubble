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

    def test_hidden_loss(self):
        self.rows[40]["work"] = -5.01
        with self.assertRaisesRegex(ValueError, "20 ms"):
            audit(self.header, self.rows)

    def test_missing_prefix(self):
        self.rows[4]["matches"] = None
        with self.assertRaisesRegex(ValueError, "isolated comparison"):
            audit(self.header, self.rows)
