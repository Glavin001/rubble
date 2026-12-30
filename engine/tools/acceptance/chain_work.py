"""Independent work-only audit of the 300 ms V8 recording.

Optional pair phase logs are usable only during the exact isolated prefix.
The row and zone columns are phase totals per step. A zone may undo row
losses. Neither phase is an individual contact or a whole-step verdict.
"""
import argparse
import json
import math
from pathlib import Path

from contracts import require

GAIN_J = .0001


def split(steps):
    positive = [(t, w) for t, w in steps if w > 0]
    return dict(net_J=math.fsum(w for _, w in steps),
                positive_J=math.fsum(w for _, w in positive),
                negative_J=math.fsum(w for _, w in steps if w < 0),
                positive_count=len(positive), first_positive=next(iter(positive), None),
                peak_positive=max(positive, key=lambda x: x[1], default=None))


def audit(header, records, phases=None, *, full=False, strict=False):
    if strict:
        require(full and phases is not None and header.get("require_deformable") is True,
                "need strict recording and full phases")
    energy = header['incident']
    require(header['hz'] == 2000 and header['end'] == 600, 'need 300 ms at 2 kHz')
    require(math.isfinite(energy) and energy > 0, 'invalid launch energy')
    steps, cumulative = [], []
    end = 0
    isolated = True
    previous = 0.
    for t, row in enumerate(records):
        require(row['step'] == t and len(row['cars']) == 8, 'missing step or car')
        work = row['work']
        delta = work - previous
        require(math.isfinite(delta) and delta == row['delta'], f'bad delta at {t}')
        require(t or work == 0, 'initial work must be zero')
        previous = work
        isolated &= all(a == 1 and b == 0 for a, b, _ in row['impulses'])
        require(row['matches'] is (True if isolated else None), f'bad isolation at {t}')
        if isolated:
            end = t
        if t:
            steps.append((t, delta))
            cumulative.append((t, work))
    require(len(steps) == 600, 'incomplete recording')
    require(0 < end < 600, 'need isolated pair then followers')
    gains = [(t, w) for t, w in steps if w > GAIN_J]
    loss = next(((t, w) for t, w in cumulative if w < -.05 * energy), None)
    gain = next(((t, w) for t, w in cumulative if w > .001 * energy), None)
    result = dict(incident_J=energy, hz=2000, whole_step=split(steps),
                  prefix_end_step=end, isolated=split(steps[:end]), followers=split(steps[end:]),
                  final_J=previous, final_pct=100 * previous / energy,
                  steps_above_1e_4_J=gains, first_loss_over_5_pct=loss,
                  first_gain_over_0_1_pct=gain, work_status="FAIL" if gains or gain else "UNVERIFIED")
    if phases is not None:
        if full:
            require(len(phases) == len(steps), 'need all 600 phases')
            require(header.get('design') == 'kit_midsize', 'wrong vehicle')
        else:
            require(len(phases) == end, 'need exactly the isolated phase prefix')
        residuals = []
        for ((t, delta), (_, work), phase) in zip(steps, cumulative, phases):
            require((phase['step'], phase['delta'], phase['work']) == (t, delta, work),
                    f'different run at {t}')
            if full:
                count = phase.get("rigid_count")
                require(type(count) is int and count >= 0, f'invalid rigid count at {t}')
                if strict:
                    require(count == 0, f'nonzero rigid count at {t}')
                    require(delta <= GAIN_J, f'positive work at {t}')
            # Same independent phase reconciliation as projection.py.
            # Never substitute rounded phase sums for actual step work.
            residual = abs(delta - phase['rows'] - phase['zones'])
            require(residual < .01, f'unbalanced phase totals at {t}')
            if full:
                require(abs(phase['independent'] - work) < 1.e-6, f'ledger mismatch at {t}')
            residuals.append(residual)
        result['full_phases' if full else 'isolated_phases'] = {
            key: split([(p['step'], p[key]) for p in phases]) for key in ('rows', 'zones')
        }
        if full:
            result['rigid_projections'] = sum(p['rigid_count'] for p in phases)
            if result['rigid_projections']:
                result['work_status'] = 'FAIL'
            result['max_ledger_residual_J'] = max(abs(p['independent'] - p['work']) for p in phases)
            result['peak_step_phases'] = max(phases, key=lambda p: p['delta'])
        result['max_phase_residual_J'] = max(residuals)
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folder', type=Path)
    group = parser.add_mutually_exclusive_group()
    group.add_argument('--full-phases', type=Path, help='stock eight-car recorder log with 600 phases')
    group.add_argument('--phases', type=Path, help='pair_work log with phase JSON lines')
    args = parser.parse_args()
    phases = None
    if args.phases or args.full_phases:
        with (args.phases or args.full_phases).open() as log:
            phases = [json.loads(line[6:]) for line in log if line.startswith('phase ')]
    with (args.folder / 'chain.jsonl').open() as recording:
        report = audit(json.loads(next(recording)), map(json.loads, recording), phases, full=bool(args.full_phases))
    print(json.dumps(report, indent=2, allow_nan=False))
    raise SystemExit(1 if report['work_status'] == 'FAIL' else 2)
