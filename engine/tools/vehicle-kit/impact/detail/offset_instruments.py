"""NHTSA 7371 only. Recover the two cabin pulses independently of the C009 film.

In a local evidence directory, fetch the public channel metadata and UDS binaries.
Use the original binary files since some TSV responses repeated an unrelated trace.

    base=https://nrd.api.nhtsa.dot.gov/nhtsa/vehicle/api/v1/vehicle-database-test-results
    curl -fsSL "$base/get-instrumentation-detail-info/{145,146,147,148,149,150,271,272,273,274,275,276}/7371" -o 'ch#1.json'
    raw=https://nrd-static.nhtsa.dot.gov/uds/vehdb/v00000/v07300/v07371
    curl -fsSL "$raw/v07371_{145aa0,146aa0,147aa0,148aa0,149af0,150aa0,271aa0,272aa0,273aa0,274aa0,275aa0,276aa0}.uds" -o 'v07371_#1.uds'
    python3 /path/to/offset_instruments.py .

No internet or film needed to analyse the saved data. These are accelerometers
attached to physical locations, including one labelled CG. Pitch, yaw and local
deformation can move them differently from the instantaneous mass centre.
"""
import argparse
import hashlib
import json
import math
from pathlib import Path
import struct

API = 'https://nrd.api.nhtsa.dot.gov/nhtsa/vehicle/api/v1/vehicle-database-test-results'
RAW = 'https://nrd-static.nhtsa.dot.gov/uds/vehdb/v00000/v07300/v07371'
SOURCES = {
    'matrix': 'https://www.nhtsa.gov/sites/nhtsa.gov/files/smalloverlapobliquetestmatrix9-10-13.pdf',
    'axes': ('https://static.nhtsa.gov/nhtsa/downloads/NRD/Research/pre-2026/'
             'Volume%20I%20-%20Vehicle%20-%20Version%205%20%28Revision%29.pdf#page=82'),
    'striker': API + '/get-vehicle-detail-info/1/7371',
    'target': API + '/get-vehicle-detail-info/2/7371',
}
SITES = ('SILL - LEFT FRONT', 'SILL - RIGHT FRONT', 'VEHICLE CG')
MS = list(range(-20, 301))
FIRST, LAST, DT_US = -250, 3875, 80
DT = DT_US * 1e-6


def identity(curve):
    """Require the actual test, vehicle, site and sign frame, independent of the filename."""
    car = 1 if curve < 200 else 2
    i = curve - (145 if car == 1 else 271)
    if not 0 <= i < 6:
        raise ValueError(f'Unrecognised curve {curve}')
    axis = 'XY'[i % 2]
    failed = curve == 149
    return dict(testNo=7371, curveNo=curve, vehicleNo=car, sensorType='ACCELEROMETER',
                axisDirofSensor=axis + ' - GLOBAL', sensorAttachment=SITES[i // 2],
                dataMeasurementUnits="G'S", dataStatus='CHANNEL FAILED' if failed else 'AS MEASURED',
                numberofFirstPoint=FIRST, numberofLastPoint=LAST, timeIncrement=DT_US,
                prefilterFrequency=1650, initialVelocity='113.00' if car == 1 and axis == 'X' else '0.00',
                udsFile=f"{RAW}/v07371_{curve}{'af0' if failed else 'aa0'}.uds")


def decode(curve, metadata, raw):
    """Read just the single-channel SUN big-endian UDS-1992 layout used here."""
    for key, value in identity(curve).items():
        if metadata.get(key) != value:
            raise ValueError(f'Channel {curve} mismatched API {key}')
    n = LAST - FIRST + 1
    blocks = (n + 124) // 125
    if len(raw) != 512 * (2 + blocks):
        raise ValueError(f'Channel {curve} wrong UDS length')
    headers = {
        0: b'UDS-1992    ', 12: struct.pack('>i', 1), 16: b'Y         SUN  MET',
        49: struct.pack('>i', 7371), 181: struct.pack('>i', metadata['vehicleNo']),
        512: b'CURVE HDR   ', 538: struct.pack('>i', curve),
        554: metadata['sensorAttachment'].encode().ljust(30),
        598: metadata['axisDirofSensor'][0].encode() + b'G',
        600: b'ACCELERATION'.ljust(20) + b"G'S".ljust(20) + b'TIME'.ljust(20) + b'SECONDS'.ljust(20),
        680: metadata['dataStatus'].encode().ljust(20),
        790: struct.pack('>iifff', FIRST, LAST, DT, float(metadata['initialVelocity']), 1650.),
    }
    for offset, expected in headers.items():
        if not raw.startswith(expected, offset):
            raise ValueError(f'Channel {curve} wrong UDS header at byte {offset}')
    samples = []
    for offset in range(1024, len(raw), 512):
        if not raw.startswith(b'Y DATA      ', offset):
            raise ValueError(f'Channel {curve} missing data block at {offset}')
        samples.extend(struct.unpack_from('>125f', raw, offset + 12))
    # The entire failed channel is unsuitable, even before the reported cutoff.
    if metadata['dataStatus'] == 'CHANNEL FAILED':
        return None
    if not all(map(math.isfinite, samples[:n])):
        raise ValueError(f'Channel {curve} non-finite accelerometer value')
    return samples[:n]


def integrate(values):
    """Trapezoids at 80 us. The UDS zero sample is the integration origin."""
    out = [0.]
    for a, b in zip(values, values[1:]):
        out.append(out[-1] + .5 * DT * (a + b))
    return [v - out[-FIRST] for v in out]


def resample(values):
    # Odd millisecond ticks fall between UDS samples. Interpolate only after
    # integrating at native cadence. Keep the same signed clock as the film.
    out = []
    for ms in MS:
        i, us = divmod(ms * 1000, DT_US)
        i -= FIRST
        out.append(values[i] + (values[i + 1] - values[i]) * us / DT_US)
    return out


def pulse(samples, initial_kmh):
    pre = samples[:-FIRST - 2000 // DT_US]  # [-20,-2) ms
    bias = math.fsum(pre) / len(pre)
    v = [dv + initial_kmh / 3.6 for dv in integrate([(a - bias) * 9.80665 for a in samples])]
    return bias, resample(integrate(v)), resample(v)


def pair(x, y, car):
    # In C009, B's nose points left and up. Its vehicle +X projects
    # leftward by cos(15°), its passenger-right +Y rightward by sin(15°).
    # Use initial axes once. The inputs are sensor-axis integrals.
    angle = math.radians(15)
    fx, fy = (1., 0.) if car == 1 else (-math.cos(angle), math.sin(angle))
    def project(a, b):
        return [fx * p + fy * q for p, q in zip(a, b)]
    return dict(xM=x[0], yM=y[0], xMps=x[1], yMps=y[1],
                m=project(x[0], y[0]), mps=project(x[1], y[1]))


def build(folder):
    channels, traces = {}, {}
    for first in (145, 271):
        for c in range(first, first + 6):
            meta, = json.loads((folder / f'ch{c}.json').read_text())['results']
            filename = identity(c)['udsFile'].rsplit('/', 1)[1]
            raw = (folder / filename).read_bytes()
            samples = decode(c, meta, raw)
            item = dict(url=meta['udsFile'], api=f'{API}/get-instrumentation-detail-info/{c}/7371',
                        sha256=hashlib.sha256(raw).hexdigest(), status=meta['dataStatus'],
                        location=meta['sensorAttachment'], vehicle=meta['vehicleNo'],
                        axis=meta['axisDirofSensor'], note=meta['instrumentationCommentary'])
            if samples is not None:
                bias, m, v = pulse(samples, float(meta['initialVelocity']))
                item['biasG'] = round(bias, 7)
                traces[c] = m, v
            channels[str(c)] = item

    cars = []
    for car, first in enumerate((145, 271), start=1):
        left = pair(traces[first], traces[first + 1], car)
        right = pair(traces[first + 2], traces[first + 3], car)
        mean = {k: [(a + b) / 2 for a, b in zip(left[k], right[k])] for k in left}
        cg = pair(traces[275], traces[276], car) if car == 2 else None
        for site in (left, right, mean, cg):
            if site:
                for key, row in site.items():
                    site[key] = [round(v, 6) for v in row]
        selected = cg or mean
        cars.append(dict(label='CG sensor' if cg else 'front sill mean', left=left, right=right,
                         sillMean=mean, cg=cg, m=selected['m'], mps=selected['mps']))
    return dict(ms=MS, cars=cars, channels=channels, sources=SOURCES, test=7371,
                method='UDS trigger zero. Subtract the mean from −20 to −2 ms (end excluded). '
                       'Integrate g × 9.80665 twice by trapezoids at 80 µs, then sample every ms. '
                       'Use 113 km/h from the A headers (film uses nominal 70 mph) and B at rest. '
                       'A CG X failed, use the front sill mean. B uses CG channels 275 and 276. '
                       'Track projection uses initial vehicle axes, A +X and B −X cos 15° + Y sin 15°. '
                       'No dynamic pitch or yaw correction. These are sensor estimates of cabin motion.')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('folder', type=Path)
    args = parser.parse_args()
    data = build(args.folder)
    output = args.folder / 'instruments.json'
    output.write_text(json.dumps(data, allow_nan=False))
    print(output)
