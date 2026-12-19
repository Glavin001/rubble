"""Pair the CPU attachment test with the *original* WebGPU and film views.

Python with NumPy and ffmpeg. From engine/, pass the same trial that supplied
KIT_PAIR_TRACE and the complete --nocapture log of offset::offset_launch.
"""
import argparse
import json
import math
from pathlib import Path
import runpy

SITES = ['bumper_F_bolt_2','headlamp_l_bond_3','headlamp_l_bond_5',
         'bumper_F_bolt_3','headlamp_r_bond_3','headlamp_r_bond_5']


def read_pair(lines, digest, kick, velocity=False):
    rows = [json.loads(s) for s in lines if s.startswith('{')]
    if len(rows) != 2 or [r['tabs'] for r in rows] != [False, True]:
        raise ValueError('Need the original and tab runs in the same test')
    if velocity:
        # Different responses can change the first 5 Ns kick. Keep both clocks.
        kick = rows[0]['kick']
    for row in rows:
        if row['velocityOnly'] is not velocity or not all(math.isfinite(row[k]) for k in
                ('ordinaryPairJ', 'ordinarySelfJ', 'contactShiftJ')):
            raise ValueError('Mixed responses or invalid energy')
        if (row['rig'] != digest or row['kick'] != kick or row['throughMs'] != 300
                or row['steps'] != kick+600 or not math.isfinite(row['contactWorkJ'])):
            raise ValueError('Mismatched rig, time or contact measurement')
        if row['peakCrossings'] or row['unresolved']:
            raise ValueError('Resolve continuous contact before comparing attachment loads')
    cars = rows[1]['attachments']
    if len(cars) != 2 or rows[0]['attachments']:
        raise ValueError('Expected two assemblies')
    for car in cars:
        if car['forceSamples'] != rows[1]['steps'] or [s['name'] for s in car['sites']] != SITES:
            raise ValueError('Review attachment order and timing')
    return rows


def cell(s,kick):
    peak = s['peakGapM']*1000
    limit = (s['travelM'] + s['ultimateN']/s['stiffnessNPerM'])*1000
    if not (math.isfinite(peak) and peak >= 0 and math.isfinite(limit) and limit > 0):
        raise ValueError('Invalid gap')
    lost = s['lostStep']
    if lost is None:
        if s['failedSupport'] or peak >= limit:
            raise ValueError('Inconsistent live joint')
        state = 'Held'
        colour = '#86ead9'
    else:
        if not 1 <= lost <= kick+600 or (not s['failedSupport'] and peak < limit):
            raise ValueError('Inconsistent release')
        state = ('Support lost' if s['failedSupport'] else 'Tab released') + f' · {(lost-kick)/2:+g} ms'
        colour = '#ffbf74'
    return f'''<div><b style="color:{colour}">{state}</b>
    <div class="bar"><i style="background:{colour};width:{min(100,100*peak/limit):.2f}%"></i></div>
    {peak:.1f} / {limit:.1f} mm</div>'''


def page(results,images,pair, other=None):
    i = next(i for i,r in enumerate(results['rows']) if r['ms']==134)
    article = runpy.run_path(str(Path(__file__).with_name('offset_peel.py')))['article']
    photos = ''.join(article(results['rows'][i],images[i],k,label)
                     for k,label in enumerate(['NHTSA 7371 · target B', 'WebGPU · original rig']))
    original,trial = pair
    controls = ''
    if other:
        controls = '''<nav><a href="index.html">Standard contact</a> &nbsp; <a href="velocity.html">Velocity only</a></nav>'''
    mode = 'Velocity only' if trial['velocityOnly'] else 'Standard contact'
    table = []
    residual = 0.
    for name,car in zip(['A · Striker','B · Target'],trial['attachments']):
        for j,side in enumerate(['Left','Right']):
            sites = car['sites'][3*j:3*j+3]
            for s in sites:
                energy = s['energyJ']
                if abs(energy['accountingError']) > 1.e-7 or not all(map(math.isfinite,energy.values())):
                    raise ValueError('Unbalanced work diagnostic')
                residual = max(residual,abs(energy['impulseResidual']))
            table.append(f'<section><h3>{name}<small>{side}</small></h3>'+
                         ''.join(cell(s,trial['kick']) for s in sites)+'</section>')
    return f'''<!doctype html><meta charset="utf-8"><meta name="viewport" content="width=device-width">
<title>7371 · Bumper fasteners</title>
<style>
body{{background:#0a131e;color:#eaf3ff;max-width:1300px;margin:26px auto;padding:0 22px;font:16px/1.4 system-ui}}
a{{color:#92e6d9}}nav{{float:right}}h1,h2,h3,p{{margin:0 0 9px}}h1{{font-size:30px}}h2{{font-size:23px}}small,p,section{{color:#bbccdd}}
main{{display:grid;grid-template-columns:1fr 1fr 1fr;gap:16px;margin:18px 0 24px}}article,aside,section{{background:#152334;border-radius:12px;overflow:hidden}}
header,footer{{display:flex;justify-content:space-between;padding:10px;gap:6px;font-size:14px;flex-wrap:wrap}}
svg{{width:100%;display:block}}g{{stroke:currentColor;stroke-width:1.5;fill:none;filter:drop-shadow(0 1px 1px #000)}}
aside{{padding:20px}}aside p{{margin-bottom:14px}}strong{{color:#ffbf74}}small{{display:block;font-weight:500}}
section{{display:grid;grid-template-columns:1fr repeat(3,1.3fr);gap:22px;padding:12px 20px;margin:5px 0;font-size:15px}}
section:first-of-type{{background:none;color:#c9d9ed;padding-block:0}}h3{{color:white}}section:last-of-type{{outline:2px solid #7adfca}}
.bar{{height:5px;background:#35475a;margin:5px 0}}i{{display:block;height:100%}}footer+p,section+p{{margin-top:16px}}
@media(max-width:840px){{main{{grid-template-columns:1fr}}section{{font-size:12px;padding:10px 6px;gap:6px}}}}
</style>
<h1>Does the bumper release on the side we can see?</h1>
<p>Camera 004 · Target B’s right front corner · 15° offset · 112.7 km/h film versus 115 km/h launch</p>
<main>{photos}<aside><h2>Follow the lamp</h2>
<p>The box sits below the lamp. Compare how much paint remains inside it. The white tick shows where the painted edge began relative to the lamp.</p>
<p>These are the original images. The film shows exposed structure. The image alone cannot tell us which fastener released.</p>
<p>Rig <b>{results['rigDigest'][:12]}</b><br>First opposed impulse<br>WebGPU step {results["zero"]} · CPU step {trial["kick"]}</p></aside></main>
{controls}<h2>CPU experiment · {mode}</h2>
<p>Peak opening / release threshold through +300 ms. Each bar shows how much of the available opening the joint used.</p>
<section><b>Vehicle</b><b>Arch bolt</b><b>Lamp grip 3</b><b>Lamp grip 5</b></section>
{''.join(table)}
<p><strong>Experimental · largest absolute work discrepancy {residual:.1f} J at one joint.</strong> Check the energy balance before trusting release times.
Continuous contact work on both cars including self-contact was {original['contactWorkJ']/1000:+.2f} kJ with standard links and {trial['contactWorkJ']/1000:+.2f} kJ with tabs. The pictures above show the original WebGPU links.</p>
<p>With tabs, ordinary pair and self-contact work was {trial['ordinaryPairJ']/1000:+.2f} and {trial['ordinarySelfJ']/1000:+.2f} kJ respectively. The contact position adjustment estimate was {trial['contactShiftJ']/1000:+.2f} kJ. The tabs have a separate work budget. Each CPU run uses its own first opposed impulse as time zero.</p>'''


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    for k in ['rig','run','fast','log','html']:
        p.add_argument(k,type=Path)
    p.add_argument('--velocity',type=Path,help='second log with DAT_RESPONSE=vel')
    args = p.parse_args()
    peel = runpy.run_path(str(Path(__file__).with_name('offset_peel.py')))
    result,images = peel['build'](args.rig,args.run,args.fast,trial=True)
    pair = read_pair(args.log.read_text().splitlines(),result['rigDigest'],result['zero'])
    other = None
    if args.velocity:
        if args.html.name != 'index.html':
            p.error('Use index.html for paired reports')
        other = read_pair(args.velocity.read_text().splitlines(),result['rigDigest'],result['zero'],True)
        args.html.with_name('velocity.html').write_text(page(result,images,other,pair))
    args.html.write_text(page(result,images,pair,other))
