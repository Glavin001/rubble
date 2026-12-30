from pathlib import Path
import runpy
import unittest

hardware = runpy.run_path(str(Path(__file__).with_name("hood_hardware.py")))
check = hardware["check_brace"]


class Receiver(unittest.TestCase):
    def test_export_rejects_missing_or_flat_seats_after_web_alignment(self):
        verify = hardware['check_seals']
        stops = {str(i): dict(vertical_cosine=.78) for i in range(7)}
        with self.assertRaisesRegex(ValueError, 'eight'):
            verify(stops)
        for slope in [.451, -.201, float('nan')]:
            with self.assertRaisesRegex(ValueError, 'hd8c-b7c'):
                verify({**stops, 'hd8c-b7c': dict(vertical_cosine=slope)})
        verify({**stops, 'hd8c-b7c': dict(vertical_cosine=.5)})

    def test_local_link_requires_mirrored_braces_and_one_site_budget(self):
        check_receiver = hardware['check_receiver']
        nodes = dict(hd1c=(0, 0, 0), b7c=(0, -.10, -.08), b10l=(-.52, .08, -.34),
                     b10r=(.52, .08, -.34), b11l=(-.49, -.07, -.07), b11r=(.49, -.07, -.07),
                     b22l=(-.47, -.34, -.28), b22r=(.47, -.34, -.28))
        links = [('hd1c', k, dict(beamDeform=2100, beamStrength=5300))
                 for k in nodes if k != 'hd1c']
        check_receiver(nodes, links)
        with self.assertRaisesRegex(ValueError, 'direct striker'):
            check_receiver(nodes, links[1:])
        with self.assertRaisesRegex(ValueError, 'stable link'):
            check_receiver(dict(nodes, b7c=(0, 0, -.09)), links)
        with self.assertRaisesRegex(ValueError, 'centred receiver'):
            check_receiver(dict(nodes, b7c=(0, 0, .14)), links)
        links[-1][2]['beamStrength'] = 14000
        with self.assertRaisesRegex(ValueError, 'aggregate'):
            check_receiver(nodes, links)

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
