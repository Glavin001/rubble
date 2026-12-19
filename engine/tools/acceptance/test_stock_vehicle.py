from pathlib import Path
from tempfile import TemporaryDirectory
import json
import unittest
from stock_vehicle import verify


class StockVehicle(unittest.TestCase):
    def test_missing_asset_stale_model_and_ambiguous_pc(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root/'kit_midsize').mkdir()
            files = ['kit_midsize/kit_midsize.'+ext for ext in ('jbeam', 'glb', 'rskin', 'pc')]
            files.insert(0, 'kit_midsize/kit_midsize_body.jbeam')
            for f in files:
                (root/f).write_bytes(b'fixture')
            manifest = root/'files.json'
            manifest.write_text(json.dumps(files))
            pc = root/files[-1]
            pc.write_text(json.dumps(dict(mainPartName='kit_midsize', model='sedan')))
            with self.assertRaisesRegex(ValueError, 'mismatched'):
                verify(root)
            pc.write_text(json.dumps(dict(mainPartName='kit_midsize', model='kit_midsize')))
            with self.assertRaisesRegex(ValueError, 'body'):
                verify(root)
            pc.write_text(json.dumps(dict(mainPartName='kit_midsize', model='kit_midsize',
                                          parts={'kit_midsize_body': 'kit_midsize_body'})))
            verify(root)
            manifest.write_text(json.dumps(files+['other.pc']))
            with self.assertRaisesRegex(ValueError, 'only'):
                verify(root)
            manifest.write_text(json.dumps(files))
            (root/files[2]).unlink()
            with self.assertRaisesRegex(ValueError, 'incomplete'):
                verify(root)
