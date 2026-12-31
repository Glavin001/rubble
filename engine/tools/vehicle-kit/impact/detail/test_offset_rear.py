import copy
from pathlib import Path
import runpy
import unittest

gate = runpy.run_path(str(Path(__file__).with_name('offset_rear.py')))
BAR, BODY = gate['BAR'], gate['BODY']


def pair():
    bar = dict(beams=[[]], nodes=[[]])
    body = dict(beams=[[]], nodes=[[]])
    base = {'kit_midsize': {'slots': [[], [BAR, BAR], [BODY, BODY]]}, BAR: bar, BODY: body}
    sites = []
    for side, x, ids in [('l', .5, [4, 2]), ('r', -.5, [1, 3])]:
        body['nodes'].append(['rail'+side, x, 0, .4, {}])
        for i, y in enumerate([-.65, -.4]):
            name = f'bpbeam_f{i}{side}'
            bar['nodes'].append([name, x, y, .4, {}])
            sites.append(dict(name=f'bumper_beam_F_bolt_{ids[i]}', at=[x, .4, -y]))
            bar['beams'].append([name, 'rail'+side, dict(beamSpring=1e5, beamType='|NORMAL',
                breakGroup=f'bumper_beam_F_bolt_{ids[1-i]}', beamDeform=16000, beamStrength=20000)])
    bar['beams'].append(['raill', 'railr', dict(
        beamType='|SUPPORT', breakGroup='', beamPrecompression=.6)])
    trial = copy.deepcopy(base)
    for (_, _, spec), s in zip(trial[BAR]['beams'][1:], sites):
        spec['breakGroup'] = s['name']
    return base, trial, sites


class RearFlange(unittest.TestCase):
    def test_read_physical_sites_instead_of_assuming_number_order(self):
        base, trial, sites = pair()
        report = gate['check'](base, trial, sites[::-1])
        self.assertTrue(report['passed'])
        self.assertEqual(len(report['before']['crossed']), 4)
        self.assertFalse(report['after']['crossed'])
        self.assertFalse(gate['check'](base, base, sites)['passed'])

    def test_reorder_only_within_the_reassigned_fixings(self):
        base, trial, sites = pair()
        rows = trial[BAR]['beams']
        rows[1], rows[2] = rows[2], rows[1]
        report = gate['check'](base, trial, sites)
        self.assertTrue(report['passed'])
        self.assertEqual(report['reordered_rows'], 2)
        rows[1], rows[5] = rows[5], rows[1]
        self.assertFalse(gate['check'](base, trial, sites)['passed'])

    def test_reject_collateral_drift(self):
        for i, field, value in [(5, 'beamPrecompression', .5), (1, 'beamStrength', 20500),
                                (2, 'beamDeform', 15000), (2, 'beamSpring', 1e6)]:
            base, trial, sites = pair()
            trial[BAR]['beams'][i][2][field] = value
            self.assertFalse(gate['check'](base, trial, sites)['passed'])

    def test_permanent_path_through_another_part(self):
        base, trial, sites = pair()
        for rig in [base, trial]:
            rig['kit_midsize']['slots'].append(['panel', 'panel'])
            rig['panel'] = dict(nodes=[[], ['panel1', .5, -.4, .6, {}]],
                beams=[[], ['panel1', 'bpbeam_f0l', dict(
                    beamType='|NORMAL', beamStrength='FLT_MAX', breakGroup='')]])
        report = gate['check'](base, trial, sites)
        self.assertFalse(report['passed'])
        self.assertEqual(report['after']['permanent'], [['panel1', 'bpbeam_f0l']])


if __name__ == '__main__':
    unittest.main()
