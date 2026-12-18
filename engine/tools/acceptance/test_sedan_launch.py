import unittest

from sedan_crush import launch


def shot(gaps, first, kmh=50):
    frames = [dict(step=i, load=float(i == first)) for i in range(8)]
    return dict(pair=len(gaps) == 2, side=0, kmh=kmh, gaps=gaps, frames=frames)


class LaunchTests(unittest.TestCase):
    def test_wall_and_pair_arrive_on_same_step(self):
        for gaps in ([.025], [.025, .025]):
            self.assertEqual(launch(shot(gaps, 4)), 4)
            for bad in (None, 1, 3, 5):
                with self.assertRaisesRegex(ValueError, "loaded step"):
                    launch(shot(gaps, bad))

    def test_node_clearance_cannot_substitute_for_skin(self):
        with self.assertRaisesRegex(ValueError, "skin clearance"):
            launch(shot([.025, .00477], 4))

    def test_settling_cannot_push_on_wall(self):
        self.assertIsNone(launch(shot([.025], None, 0)))
        with self.assertRaisesRegex(ValueError, "settling contacts"):
            launch(shot([.025], 2, 0))
