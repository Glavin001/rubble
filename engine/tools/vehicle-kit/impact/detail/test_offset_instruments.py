"""Synthetic UDS fixtures only. The NHTSA files remain in local evidence folders."""
import math
from pathlib import Path
import runpy
import struct
import unittest

p = runpy.run_path(str(Path(__file__).with_name('offset_instruments.py')))


def fixture(channel=275):
    """A 12.5 kHz test record with 4,126 samples and unused padding."""
    raw = bytearray(36 * 512)
    struct.pack_into('>12si18s', raw, 0, b'UDS-1992    ', 1, b'Y         SUN  MET')
    struct.pack_into('>i', raw, 49, 7371)
    struck = channel == 275
    struct.pack_into('>i', raw, 181, 2 if struck else 1)
    struct.pack_into('>12s', raw, 512, b'CURVE HDR   ')
    struct.pack_into('>i', raw, 538, channel)
    raw[554:584] = b'VEHICLE CG'.ljust(30)
    raw[598:600] = b'XG'
    status = b'AS MEASURED' if struck else b'CHANNEL FAILED'
    raw[600:700] = b''.join(t.ljust(20) for t in
                            [b'ACCELERATION', b"G'S", b'TIME', b'SECONDS', status])
    struct.pack_into('>iifff', raw, 790, -250, 3875, .00008, 0 if struck else 113, 1650.)
    for block in range(34):
        start = block * 125
        struct.pack_into('>12s125f', raw, 1024 + 512 * block, b'Y DATA      ',
                         *range(start, start + 125))
    return raw


class InstrumentTests(unittest.TestCase):
    def test_uds_big_endian_blocks_and_last_sample(self):
        result = p['decode'](275, p['identity'](275), fixture())
        self.assertEqual(result, list(range(4126)))

    def test_wrong_channel_units_axis_clock_or_payload_rejected(self):
        meta = p['identity'](275)
        for offset in (181, 538, 598, 620, 790, 798, 1536):
            with self.subTest(offset=offset):
                raw = fixture()
                raw[offset] ^= 1
                with self.assertRaises(ValueError):
                    p['decode'](275, meta, raw)
        for raw in (fixture()[:-1], b'0.00\t0.5'):
            with self.assertRaises(ValueError):
                p['decode'](275, meta, raw)
        with self.assertRaises(ValueError):
            p['decode'](275, dict(meta, vehicleNo=1), fixture())
        raw = fixture()
        struct.pack_into('>f', raw, 1036, math.nan)
        with self.assertRaises(ValueError):
            p['decode'](275, meta, raw)

    def test_striker_cg_is_never_used_even_early(self):
        self.assertIsNone(p['decode'](149, p['identity'](149), fixture(149)))
        with self.assertRaises(ValueError):
            p['decode'](149, p['identity'](149), fixture(275))

    def test_trigger_zero_preload_speed_and_odd_millisecond_interpolation(self):
        bias, d, v = p['pulse']([.75] * 250 + [1.75] * 3876, 36.)
        self.assertAlmostEqual(bias, .75)
        self.assertAlmostEqual(d[20], 0.)
        self.assertAlmostEqual(v[20], 10.)
        self.assertAlmostEqual(v[21], 10. + .001 * 9.80665)
        self.assertAlmostEqual(d[114], .94 + .5 * .094**2 * 9.80665)

    def test_struck_car_points_left_and_up(self):
        x = ([-1., 0.], [-2., 0.])
        y = ([0., 1.], [0., 2.])
        self.assertEqual(p['pair'](x, y, 1)['m'], x[0])
        pair = p['pair'](x, y, 2)
        self.assertAlmostEqual(pair['m'][0], .965925826)
        self.assertAlmostEqual(pair['m'][1], .258819045)
        self.assertAlmostEqual(pair['mps'][0], 1.931851653)


if __name__ == '__main__':
    unittest.main()
