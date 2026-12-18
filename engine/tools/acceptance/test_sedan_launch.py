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


class EnergyTests(unittest.TestCase):
    def test_step_losses_cannot_hide_gains(self):
        from sedan_crush import phase_work
        from copy import deepcopy
        frames = [dict(step=0, work=0, response=dict(rows=0, zones=0, zone_nodes=0)),
                  dict(step=1, work=-8, response=dict(rows=-11, zones=3, zone_nodes=4)),
                  dict(step=2, work=-12, response=dict(rows=-1, zones=-3, zone_nodes=4))]
        phases = phase_work(frames, 16)
        self.assertEqual(phases["zones"], dict(added_J=3, removed_J=3, gain_step=1, loss_step=2))
        self.assertEqual(phases["rows"]["removed_J"], 12)
        self.assertIsNone(phases["rows"]["gain_step"])
        for key, value in (("zones", 2), ("rows", float("nan")), ("zone_nodes", 0)):
            bad = deepcopy(frames)
            bad[1]["response"][key] = value
            with self.assertRaises(ValueError):
                phase_work(bad, 16)
        del frames[1]["response"]
        with self.assertRaises(ValueError):
            phase_work(frames, 16)

    def test_world_work_and_compression_row_are_separate(self):
        from sedan_crush import budget
        from copy import deepcopy

        # A 2 kg mass decelerates from 4 m/s to 2 m/s. A 4 N s
        # impulse does -12 J, with one -6 J compression row.
        frame = dict(work=-12, loss=dict(pre=-4, post=-2, prior=0, impulse=2, work=-6),
                     energy=dict(kinetic=4, continuous=-12, air=0, gravity=0, ground=0,
                                 beam=0, slides=0, contact=0, self=0, discretisation=0))
        self.assertEqual(budget(frame,16),0)
        for key, field in (("energy","kinetic"), ("energy","beam"),
                           ("energy","continuous"), ("loss","work"), ("loss","impulse")):
            edited = deepcopy(frame)
            edited[key][field] += .01
            with self.assertRaises(ValueError):
                budget(edited,16)
        frame["work"] = 0
        with self.assertRaisesRegex(ValueError,"contact work"):
            budget(frame,16)


class OrientationTests(unittest.TestCase):
    def test_turn_is_not_reflection(self):
        from sedan_crush import check_pair

        for mirror, x in ((True,1), (False,-1)):
            a = dict(p=[[1,2,3]], mass=2)
            b = dict(p=[[x,2,-3]], mass=2)
            check_pair(dict(mirror=mirror, frames=[dict(cars=[a,b])]))
            with self.assertRaisesRegex(ValueError, "orientation"):
                check_pair(dict(mirror=not mirror,frames=[dict(cars=[a,b])]))


class SupplementaryTests(unittest.TestCase):
    def test_zero_retained_impulse_alone_cannot_establish_unload(self):
        from sedan_crush import controls

        car = dict(rail=dict(peak=.2, residual=.1), rebound=2)
        window = dict(load=0, core_gap_m=.02, cars=[car])
        rows = [dict(audit=dict(follow_up=window), cars=[car]),
                dict(audit=dict(follow_up=dict(window, cars=[car,car]))),
                {}, {}, {}, {},
                dict(cars=[dict(rail=dict(peak=.002, residual=.0001))],
                     late_impulse=0, unresolved=0),
                dict(cars=[car,car])]
        self.assertTrue(controls(rows)["core_separated"])
        self.assertTrue(controls(rows)["light_resolved"])
        rows[6]["late_impulse"] = .5
        self.assertFalse(controls(rows)["light_resolved"])
        for gap,load in ((-.02, 0), (.02, .1)):
            window.update(core_gap_m=gap, load=load)
            self.assertFalse(controls(rows)["core_separated"])
            self.assertEqual(controls(rows)["follow_up"], [])
