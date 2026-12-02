"""profile_viz.py's parser and checks, on a small written-out profile (no profile run needed).

    python3 -m unittest tools/modal/test_profile_viz.py     (from engine/)
"""
import os
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import profile_viz as pv  # noqa: E402

KERNELS = """# Kernels: demo (--ab-switch x)

Side profiled: switch on. Times from Nsight Systems, the timed frame (10 launches, kernels 1000 µs, GPU busy 1000 µs of a 1250 µs span: 20 % of the span the GPU is idle between launches).

Both halves' timed frames (Nsight Systems): on 1250 µs span, 1000 µs kernels, 10 launches; off 1000 µs span, 900 µs kernels, 8 launches.

| kernel | time µs | share | launches | regs | occ % (theory) | SM % | mem % | DRAM % | L1/L2 hit | bound by | top NVIDIA rule (its est. speedup) | NVIDIA rule estimate, recoverable µs (not a ranking) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---|---:|
| `explicit_beams_split_member_gs` | 600.0 | 60.0 % | 4 | 128 | 49 (50) | 1 | 2 | 2 | 34/92 | latency, top stall long_scoreboard | TheoreticalOccupancy 50 % global | 300.0 |
| `explicit_beams_wide_list` | 300.0 | 30.0 % | 4 | 128 | 44 (50) | 1 | 2 | 0 | 38/99 | too few blocks (0.07 waves): launch/latency, top stall barrier | LaunchConfiguration 93 % global | 279.0 |
| `explicit_surface_find_gs` | 100.0 | 10.0 % | 2 | 149 | 17 (32) | 0 | 1 | 0 | 66/100 | latency, low occupancy (17 %), top stall long_scoreboard | TheoreticalOccupancy 68 % global | 68.0 |

NVIDIA rule estimate, recoverable µs (not a ranking): text.
"""
HOT = """# Hot lines: demo

## `explicit_beams_split_member_gs` (150.0 µs this launch)

| file:line | samples | inst | top stall here |
|---|---:|---:|---|
| `engine/crates/engine-cuda/kernels/explicit_beams.slang:438` | 30.0 % | 0.2 % | barrier |
| `engine/crates/engine-cuda/kernels/explicit_beams_split.slang:791` | 10.0 % | 0.5 % | long_scoreboard |
| `/opt/slang/include/slang-cuda-prelude.h:650` | 5.0 % | 3.6 % | lg_throttle |

200 samples in all.
"""


class ProfileViz(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        d = os.path.join(self.tmp.name, "tag", "demo")
        os.makedirs(d)
        open(os.path.join(d, "kernels.md"), "w", encoding="utf-8").write(KERNELS)
        open(os.path.join(d, "hot-lines.md"), "w", encoding="utf-8").write(HOT)
        self.tag = os.path.join(self.tmp.name, "tag")

    def tearDown(self):
        self.tmp.cleanup()

    def test_row_summary(self):
        r = pv.load(self.tag)["rows"][0]
        self.assertEqual((r["row"], r["launches"], r["kernel_us"], r["span_us"]), ("demo", 10, 1000, 1250))
        self.assertEqual(r["idle_pct"], 20.0)
        self.assertEqual(r["halves"]["off"], {"span_us": 1000, "kernel_us": 900, "launches": 8})
        self.assertEqual(r["side"], "switch on")

    def test_kernels(self):
        k = pv.load(self.tag)["rows"][0]["kernels"]
        self.assertEqual([x["name"] for x in k], ["split_member_gs", "wide_list", "surface_find_gs"])
        self.assertEqual([x["family"] for x in k], ["Split-group frame", "Self-collision", "Surface contact"])
        self.assertEqual((k[0]["regs"], k[0]["occ"], k[0]["occ_theory"], k[0]["l1_hit"], k[0]["l2_hit"]), (128, 49.0, 50.0, 34.0, 92.0))
        self.assertEqual((k[1]["waves"], k[1]["stall"], k[1]["us_per_launch"]), (0.07, "barrier", 75.0))
        self.assertEqual(k[2]["stall"], "long_scoreboard")

    def test_families_and_stalls(self):
        r = pv.load(self.tag)["rows"][0]
        self.assertEqual(r["families"]["Split-group frame"], 60.0)
        self.assertEqual(r["dominant"], "Split-group frame")
        # 60 % of the frame, of which 30 % / 10 % / 5 % of samples.
        self.assertEqual((r["stalls"]["barrier"], r["stalls"]["long_scoreboard"], r["stalls"]["other"]), (18.0, 6.0, 3.0))
        self.assertEqual(r["hot_cover"], 60.0)
        self.assertEqual(r["hot"][0]["lines"][0]["file"], "explicit_beams.slang")
        self.assertEqual(r["hot"][0]["lines"][0]["line"], 438)
        self.assertEqual(r["hot"][0]["samples"], 200)

    def test_check_passes_then_catches_a_fault(self):
        d = pv.load(self.tag)
        self.assertEqual(pv.check(d), [])
        d["rows"][0]["kernels"][0]["us"] = 100.0
        self.assertTrue(any("sum to" in b for b in pv.check(d)))

    def test_render_is_repeatable_and_self_contained(self):
        a = pv.render(pv.load(self.tag))
        b = pv.render(pv.load(self.tag))
        self.assertEqual(a, b)
        self.assertIn("split_member_gs", a)
        self.assertNotIn("/*__DATA__*/null", a)
        self.assertNotIn("<script src", a)
        self.assertFalse(pv.render(pv.load(self.tag), fragment=True).startswith("<!doctype"))


if __name__ == "__main__":
    unittest.main()
