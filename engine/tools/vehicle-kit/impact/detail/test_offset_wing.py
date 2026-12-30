"""Outer mount isolation must preserve every unrelated part and property."""
from copy import deepcopy
import json
from pathlib import Path
import runpy
from tempfile import TemporaryDirectory
import unittest

wing = runpy.run_path(str(Path(__file__).with_name('offset_wing.py')))


class Wing(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.base, self.case = (Path(tmp.name)/k for k in ('base','case'))
        for folder in (self.base,self.case):
            folder.mkdir()
            (folder/'files.json').write_text('["vehicle.jbeam","paint.glb"]')
            (folder/'paint.glb').write_bytes(b'glb')
        self.parts = {}
        for owner,a,b,group in wing['expected_links']('both'):
            part = self.parts.setdefault('kit_midsize_'+owner,dict(beams=[['from','to','spec']]))
            part['beams'].append([a,b,dict(beamType='|NORMAL',breakGroup=group)])
        self.parts['kit_midsize_bumper_F']['beams'].append(['corner','support',dict(beamStrength=100)])
        self.save(self.base,self.parts)

    def save(self, folder, parts):
        (folder/'vehicle.jbeam').write_text(json.dumps(parts))

    def remove(self, case):
        candidate = deepcopy(self.parts)
        for owner,a,b,group in wing['expected_links'](case):
            candidate['kit_midsize_'+owner]['beams'].remove([a,b,dict(beamType='|NORMAL',breakGroup=group)])
        self.save(self.case,candidate)
        return candidate

    def test_exact_bilateral_deletions(self):
        for name,n in zip(('base','body','lamp','both'),(0,6,4,10)):
            self.remove(name)
            deleted = wing['verify_rig'](self.base,self.case,name)
            self.assertEqual(len(deleted),n)
            for side in 'lr':
                self.assertEqual(sum(b.endswith(side) for _,a,b,_ in deleted),n//2)
        with self.assertRaises(ValueError):
            wing['verify_rig'](self.base,self.case,'body')

    def test_no_one_sided_removal_or_collateral_changes(self):
        data = self.remove('both')
        key = 'kit_midsize_headlamp_l'
        data[key] = self.parts[key]
        self.save(self.case,data)
        with self.assertRaises(ValueError):
            wing['verify_rig'](self.base,self.case,'both')
        data = self.remove('lamp')
        data['kit_midsize_bumper_F']['beams'][-1][-1]['beamStrength'] = 99
        self.save(self.case,data)
        with self.assertRaises(ValueError):
            wing['verify_rig'](self.base,self.case,'lamp')
        self.remove('lamp')
        (self.case/'paint.glb').write_bytes(b'changed')
        with self.assertRaisesRegex(ValueError,'asset'):
            wing['verify_rig'](self.base,self.case,'lamp')

    def test_original_must_contain_exactly_one_of_each_expected_link(self):
        self.remove('both')
        rows = self.parts['kit_midsize_bumper_F']['beams']
        rows.insert(1,rows[1])
        self.save(self.base,self.parts)
        with self.assertRaisesRegex(ValueError,'Ambiguous'):
            wing['verify_rig'](self.base,self.case,'both')
        del rows[1:3]
        self.save(self.base,self.parts)
        with self.assertRaisesRegex(ValueError,'Missing'):
            wing['verify_rig'](self.base,self.case,'both')

    def test_launch_camera_and_render_controls_match(self):
        settings = dict(query='sheetFracture=1',rimTear=False,cameras={'004':1})
        wing['matching']([settings,settings])
        for change in [dict(rimTear=True),dict(query='sheetFracture=1&speed=1'),dict(cameras={})]:
            with self.assertRaises(ValueError):
                wing['matching']([settings,dict(settings,**change)])
        del settings['rimTear']
        with self.assertRaises(ValueError):
            wing['matching']([settings,settings])

    def test_attached_pin_issue_in_the_other_car_also_counts(self):
        cars = [dict(pivots={s:dict(count=0) for s in 'lr'}) for _ in 'AB']
        self.assertEqual(wing['pivot_flags'](cars),[])
        cars[0]['pivots']['l'].update(firstMs=63.5,count=15)
        self.assertEqual(wing['pivot_flags'](cars),[dict(role='A',side='l',firstMs=63.5,samples=15)])
        del cars[1]['pivots']['r']
        with self.assertRaises(ValueError):
            wing['pivot_flags'](cars)
