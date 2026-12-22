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
            parts = {'kit_midsize_body': 'kit_midsize_body'}
            config = dict(mainPartName='kit_midsize', model='kit_midsize', parts=parts)
            for part in ('kit_midsize_mirror_l', 'kit_midsize_mirror_r'):
                pc.write_text(json.dumps(config))
                with self.assertRaisesRegex(ValueError, part):
                    verify(root)
                parts[part] = part
                files.append(f'kit_midsize/{part}.jbeam')
                (root/files[-1]).write_bytes(b'fixture')
                manifest.write_text(json.dumps(files))
            pc.write_text(json.dumps(config))
            verify(root)
            manifest.write_text(json.dumps(files+['other.pc']))
            with self.assertRaisesRegex(ValueError, 'only'):
                verify(root)
            manifest.write_text(json.dumps(files))
            (root/files[2]).unlink()
            with self.assertRaisesRegex(ValueError, 'incomplete'):
                verify(root)
