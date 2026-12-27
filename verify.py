#!/usr/bin/env python3
"""Check a finished run against the centres' own ensemble products (means and 24 h rain probabilities).
  python verify.py out/gefs/2026122700      python verify.py out/eps/2026122700"""
import gzip, json, sys
from datetime import datetime
import numpy as np
from build import GEFS, EC, fetch, decode, ec_index
from grid import NY, NX

def load(d, pid, w, prec):
    b = np.frombuffer(gzip.decompress(open(f'{d}/{pid}-{w}.bin', 'rb').read()), 'u1').astype('u2'); n = len(b) // 2
    q = np.cumsum((b[:n] | (b[n:] << 8)).reshape(-1, NY, NX), axis=-1, dtype='u2').view('i2')
    return np.where(q == -32768, np.nan, q * prec)

d = sys.argv[1].rstrip('/'); m = json.load(open(f'{d}/meta.json')); run = datetime.strptime(m['run'], '%Y%m%d%H'); f = m['fields']
def report(name, mine, theirs, tol):
    e = np.abs(mine - theirs); ok = np.nanmean(e) <= tol
    print(f"{'ok ' if ok else 'BAD'} {name}: average difference {np.nanmean(e):.3f}, 99th pct {np.nanpercentile(e, 99):.3f}  (theirs {np.nanmin(theirs):.2f} to {np.nanmax(theirs):.2f})")
    return ok
good = []
for day in sorted({2, min(m['days'], 6), m['days']}):
    late = 4 if day > 10 and m['model'] == 'gefs' else 1  # NOAA's mean is the 30 perturbed members; ours adds the control, which shows late in the run
    s = [24 * day - 12, 24 * day]
    if m['model'] == 'gefs':
        def avg(step, var, lev):
            p = f'gefs.{run:%Y%m%d}/{run:%H}/atmos/pgrb2ap5/geavg.t{run:%H}z.pgrb2a.0p50.f{step:03d}'
            r = [l.split(':') for l in fetch(GEFS, p + '.idx').decode().strip().splitlines()]
            i = next(i for i, x in enumerate(r) if x[3] == var and x[4] == lev)
            return decode(fetch(GEFS, p, (int(r[i][1]), int(r[i + 1][1]) - 1)))
        q = [24 * day - 18, 24 * day - 12, 24 * day - 6, 24 * day]
        good.append(report(f'day {day} 500 mb height, dam', load(d, 'z500', 1, f['z500'])[day - 1], sum(avg(x, 'HGT', '500 mb') for x in s) / 20, .1 * late))
        good.append(report(f'day {day} temperature, F', load(d, 't2', 1, f['t2'])[day - 1], (sum(avg(x, 'TMP', '2 m above ground') for x in q) / 4 - 273.15) * 1.8 + 32, .1 * late))
        good.append(report(f'day {day} precipitation, in', load(d, 'pr', 1, f['pr'])[day - 1], sum(avg(x, 'APCP', 'surface') for x in q) / 25.4, .01))
    else:
        if run.hour % 12: sys.exit('ECMWF posts ready-made products for 00Z and 12Z only')
        path, rows = ec_index(run, 240 if day <= 10 else 360, 'ep')
        def ep(step, param, typ, lev=None):
            r = next(r for r in rows if r['param'] == param and r['type'] == typ and r.get('levelist') == lev and r['step'] == step)
            return decode(fetch(EC, path, (r['_offset'], r['_offset'] + r['_length'] - 1)))
        good.append(report(f'day {day} 500 mb height, dam', load(d, 'z500', 1, f['z500'])[day - 1], sum(ep(str(x), 'gh', 'em', '500') for x in s) / 20, .15))
        good.append(report(f'day {day} 850 mb temp, C', load(d, 't850', 1, f['t850'])[day - 1], sum(ep(str(x), 't', 'em', '850') for x in s) / 2 - 273.15, .1))
        good.append(report(f'day {day} chance of 1 in vs their 25 mm, %', load(d, 'pp1', 1, 1)[day - 1], ep(f'{24 * day - 24}-{24 * day}', 'tpg25', 'ep'), 1.5))
sys.exit(0 if all(good) else 1)
