from pathlib import Path
import runpy
import unittest

tool = runpy.run_path(str(Path(__file__).with_name("pull_check.py")))
progressive = tool["progressive"]


def pull(second="bumper_F_bolt_1", step=8, side=.4):
    return dict(initialLinks=6, remainingLinks=3, node="bpf3l", events=[
        dict(group="headlamp_l_bond_3", step=1, restSideM=.5),
        dict(group="bumper_F_bolt_2", step=3, restSideM=.8),
        dict(group=second, step=step, restSideM=side)])


class CoverPull(unittest.TestCase):
    def test_direct_clips_are_progressive(self):
        self.assertTrue(progressive([pull()]))
        self.assertFalse(progressive([pull(step=3)]))
        self.assertIn("far-side", tool["check"](pull(side=-.6), "partial"))

    def test_lamp_release_and_duplicate_links_cannot_replace_a_clip(self):
        for second in ("headlamp_l_bond_5", "bumper_F_bolt_2"):
            self.assertFalse(progressive([pull(second)]))

    def test_peel_extends_all_local_controls_and_requires_two_sites_per_side(self):
        local = dict(tool["cases"](False, front_sites=True))
        peel = dict(tool["cases"](False, front_peel=True))
        self.assertTrue(local.items() <= peel.items())
        self.assertEqual(peel.keys() - local.keys(), {"bpf3l+bpf1l", "bpf3r+bpf1r"})
        for node in peel.keys() - local.keys():
            self.assertEqual(peel[node], local["bpf1l"])
            self.assertIsNone(tool["check"](dict(pull(), node=node), "partial"))
            for row in (pull(step=3), pull(second="bumper_F_bolt_2")):
                self.assertIn("two-point", tool["check"](dict(row, node=node), "partial"))
