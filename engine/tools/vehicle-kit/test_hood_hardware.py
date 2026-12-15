from pathlib import Path
import runpy
import unittest

check = runpy.run_path(str(Path(__file__).with_name("hood_hardware.py")))["check_brace"]


class Receiver(unittest.TestCase):
    def test_receiver_identity_changes_but_geometry_and_strength_must_hold(self):
        nodes = dict(hd0l=(0, 0, 0), b0l=(0, 0, -.3), b26l=(-.2, 0, -.3),
                     b47l=(0, .2, -.3), extra=(.1, -.2, .3))
        support = dict(beamType='|NORMAL')
        body = dict(beams=[[], ('b6l', 'extra', support)])
        hinge = [('hd0l', b, dict(beamDeform=12000, beamStrength=30000))
                 for b in ('b0l', 'b26l', 'b47l', 'extra')]
        check(nodes, body, hinge, 'l')
        with self.assertRaisesRegex(ValueError, 'bracket'):
            check(dict(nodes, extra=(.1, -.2, -.3)), body, hinge, 'l')
        support['beamType'] = '|SUPPORT'
        with self.assertRaisesRegex(ValueError, 'unsupported'):
            check(nodes, body, hinge, 'l')
        support['beamType'] = '|NORMAL'
        hinge[-1][2]['beamStrength'] = 40000
        with self.assertRaisesRegex(ValueError, 'rating'):
            check(nodes, body, hinge, 'l')


if __name__ == '__main__':
    unittest.main()
