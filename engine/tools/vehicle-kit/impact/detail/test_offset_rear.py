import copy
from pathlib import Path
import runpy
import unittest

gate = runpy.run_path(str(Path(__file__).with_name('offset_rear.py')))


def pair():
    part = dict(beams=[[]], nodes=[[]])
    base = {'kit_midsize': {'slots': [[], ['bar', 'bar']]}, 'bar': part}
    for group, side in gate['SITES'].items():
        for i, y in enumerate([-.65, -.4]):
            node = f'bpbeam_f{i}{side}'
            part['nodes'].append([node, 0, y, .4, {}])
            part['beams'].append([node, 'rail'+side, dict(
                breakGroup=group, beamType='|NORMAL', beamDeform=16000, beamStrength=20000)])
        part['nodes'].append(['rail'+side, 0, 0, .4, {}])
    part['beams'].append(['raill', 'railr', dict(
        beamType='|SUPPORT', breakGroup='', beamPrecompression=.6)])
    trial = copy.deepcopy(base)
    ties = trial['bar']['beams']
    del ties[1:4:2]
    for _, _, spec in ties[1:3]:
        spec.update(beamDeform=32000, beamStrength=40000)
    return base, trial


class RearFlange(unittest.TestCase):
    def test_identical_stops_and_conserved_proof(self):
        base, trial = pair()
        self.assertTrue(gate['check'](base, trial)['passed'])
        self.assertFalse(gate['check'](base, base)['passed'])

    def test_reject_collateral_stop_or_site_drift(self):
        for i, field, value in [(3, 'beamPrecompression', .5), (1, 'beamStrength', 40100),
                                (2, 'beamDeform', 31000)]:
            base, trial = pair()
            trial['bar']['beams'][i][2][field] = value
            self.assertFalse(gate['check'](base, trial)['passed'])


if __name__ == '__main__':
    unittest.main()
