"""No film or local launch required."""
import json
from pathlib import Path
import runpy
import unittest

tab = runpy.run_path(str(Path(__file__).with_name('offset_tabs.py')))


class Fasteners(unittest.TestCase):
    def setUp(self):
        self.site = dict(peakGapM=.025, travelM=.02, ultimateN=2000, stiffnessNPerM=1e5,
                         lostStep=None, failedSupport=False)
        car = dict(forceSamples=1318, sites=[dict(name=k) for k in tab['SITES']])
        row = dict(kick=718, throughMs=300, steps=1318, contactWorkJ=-10, rig='rig',
                   peakCrossings=0, unresolved=0, velocityOnly=False,
                   ordinaryPairJ=-20,ordinarySelfJ=-5,contactShiftJ=2)
        self.a = dict(row, tabs=False, attachments=[])
        self.b = dict(row, tabs=True, attachments=[car,car])

    def read(self):
        return tab['read_pair'](map(json.dumps,[self.a,self.b]),'rig',718)

    def test_reject_partial_or_misaligned_pair(self):
        self.assertEqual(len(self.read()),2)
        for field in ['kick','throughMs','steps','peakCrossings','unresolved','rig','tabs']:
            with self.subTest(field=field), self.assertRaises(ValueError):
                tab['read_pair'](map(json.dumps,[self.a,dict(self.b,**{field:-1})]),'rig',718)
        self.b['attachments'][1]['sites'].reverse()
        with self.assertRaisesRegex(ValueError,'order'):
            self.read()

    def test_velocity_run_has_its_own_clock(self):
        a,b=[dict(r,velocityOnly=True,kick=720,steps=1320) for r in [self.a,self.b]]
        for c in b['attachments']:
            c['forceSamples']=1320
        tab['read_pair'](map(json.dumps,[a,b]),'rig',718,True)
        with self.assertRaisesRegex(ValueError,'Mixed responses'):
            tab['read_pair'](map(json.dumps,[self.a,b]),'rig',718,True)

    def test_opening_includes_elastic_stretch(self):
        self.assertIn('25.0 / 40.0 mm',tab['cell'](self.site,718))
        with self.assertRaises(ValueError):
            tab['cell'](dict(self.site,peakGapM=.045),718)

    def test_support_loss_distinct_from_rupture(self):
        self.site.update(lostStep=741)
        with self.assertRaises(ValueError):
            tab['cell'](self.site,718)
        self.assertIn('Support lost',tab['cell'](dict(self.site,failedSupport=True),718))
        self.assertIn('Tab released · +11.5 ms',tab['cell'](dict(self.site,peakGapM=.046),718))
