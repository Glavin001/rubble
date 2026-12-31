import json
from pathlib import Path
import runpy
from tempfile import TemporaryDirectory
import unittest

HERE = Path(__file__).parent
screen = runpy.run_path(str(HERE/"offset_road_screen.py"))
fixture = runpy.run_path(str(HERE/"test_offset_rim_guard.py"))["fixture"]


def history(on):
    lines = []
    for line in fixture(on).splitlines():
        if line.startswith("{"):
            row = json.loads(line)
            if "motion_mm" in row:
                t = row["ms"]
                row.update(body_clearance_mm=2 if t==0 else 0 if on else -4,
                           rim_clearance_mm=-.00003 if on and t==4 else 5)
                if row["car"]==0:
                    row["pair_ledger_j"] = dict(road_local_ke_j=-500 if on and t else 0)
            if "beam_dissipation_j" in row:
                row.update(trial="compact",work_j=dict(pair_normal=-350,pair_friction=-150,continuous=-750))
            line = json.dumps(row)
        lines.append(line)
    return "\n".join(lines)


class RoadScreen(unittest.TestCase):
    def test_pair_and_measurements(self):
        with TemporaryDirectory() as folder:
            a,b = Path(folder)/"off.log",Path(folder)/"on.log"
            a.write_text(history(False))
            data = history(True)
            b.write_text(data)
            text = screen["build"](a,b)
            self.assertEqual(text.count("<polyline"),8)
            self.assertIn("−4.00 mm at +0.5 ms",text)
            self.assertIn("−0.000030 mm at +4 ms",text)
            self.assertIn("continuous -0.75",text)
            self.assertIn("-0.50 kJ",text)
            for bad in [data.replace("startKmh=115","startKmh=116"),
                        data.replace("road_local_ke_j\": -500","road_local_ke_j\": 10"),
                        data.replace("body_clearance_mm\": 2","body_clearance_mm\": null")]:
                b.write_text(bad)
                with self.assertRaises(ValueError):
                    screen["build"](a,b)
