#!/usr/bin/env python3
"""Turn one GEFS or EPS run into small map files for the Forecast Viewer's Models tab.

  python build.py --auto                      build whatever new runs are posted, prune old ones, write index.json
  python build.py --model gefs --run 2026122700   build one run

A "day" is 24 hours counted from the run time (Day 1 = F000-F024). For each day and member we keep: mean, highest and
lowest 2 m temperature, precipitation, 10:1 snow, and means of 500 mb height, 850 mb temperature, sea-level pressure,
precipitable water and 250 mb wind speed. Every map is then made over rolling windows of 1, 3, 5, 7, 10 and 15 days,
one map per possible last day. Probabilities are the share of members, counted member by member.
Normals: climo.npz (ERA5, 1990-2019; see make_climo.py).
"""
import argparse, gzip, json, os, shutil, sys, time
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, as_completed
from datetime import datetime, timedelta, timezone
import numpy as np, urllib3
from grid import LAT, LON, NY, NX, to_half

WINDOWS = (1, 3, 5, 7, 10, 15)
KEEP = 4          # runs kept per model
GEFS = ['https://noaa-gefs-pds.s3.amazonaws.com']
EC = ['https://storage.googleapis.com/ecmwf-open-data', 'https://ecmwf-forecasts.s3.eu-central-1.amazonaws.com']
_http = None

def http():
    global _http
    if _http is None: _http = urllib3.PoolManager(maxsize=16, timeout=urllib3.Timeout(20, read=60))
    return _http

def fetch(hosts, path, rng=None, tries=7):
    """GET with retries, switching copies when a server is busy. None if the file isn't there (404)."""
    err = None
    for k in range(tries):
        host = hosts[k % len(hosts)]
        try:
            r = http().request('GET', f'{host}/{path}', headers={'Range': f'bytes={rng[0]}-{rng[1]}'} if rng else {}, retries=False)
            if r.status in (200, 206) and (not rng or len(r.data) == rng[1] - rng[0] + 1): return r.data
            if r.status == 404 and k % len(hosts) == len(hosts) - 1: return None
            err = f'HTTP {r.status}, {len(r.data)} bytes'
        except urllib3.exceptions.HTTPError as e: err = repr(e)
        time.sleep(min(20, 0.5 * 2 ** k))
    raise RuntimeError(f'{path}: {err}')

# ── decoding ─────────────────────────────────────────────────────────────────
def decode(buf):
    """One GRIB2 message -> our 0.5-degree grid (float32)."""
    import eccodes as ec
    h = ec.codes_new_from_message(buf)
    try:
        nx, ny = ec.codes_get(h, 'Ni'), ec.codes_get(h, 'Nj')
        la1, lo1 = ec.codes_get(h, 'latitudeOfFirstGridPointInDegrees'), ec.codes_get(h, 'longitudeOfFirstGridPointInDegrees')
        la2 = ec.codes_get(h, 'latitudeOfLastGridPointInDegrees')
        ec.codes_set(h, 'missingValue', 1e20)
        v = ec.codes_get_values(h).reshape(ny, nx)
    finally: ec.codes_release(h)
    v = np.where(v > 1e19, np.nan, v)
    return to_half(v, np.linspace(la1, la2, ny), lo1 + np.arange(nx) * 360 / nx).astype('f4')

# ── what to read ─────────────────────────────────────────────────────────────
# A task is (variable, step) and returns {name: array[member, y, x]}
def gefs_member(run, m, step):
    """Everything we need from one GEFS member at one step (one file, so one index read)."""
    tag = 'gec00' if m == 0 else f'gep{m:02d}'
    p = f'gefs.{run:%Y%m%d}/{run:%H}/atmos/pgrb2ap5/{tag}.t{run:%H}z.pgrb2a.0p50.f{step:03d}'
    idx = fetch(GEFS, p + '.idx')
    if idx is None: raise RuntimeError(f'missing {p}')
    rows = [l.split(':') for l in idx.decode().strip().splitlines()]
    want = {'t2': ('TMP', '2 m above ground'), 'tx': ('TMAX', '2 m above ground'), 'tn': ('TMIN', '2 m above ground'), 'pr': ('APCP', 'surface'), 'cs': ('CSNOW', 'surface')}
    if step % 12 == 0:
        want.update(z500=('HGT', '500 mb'), t850=('TMP', '850 mb'), msl=('PRMSL', 'mean sea level'), u250=('UGRD', '250 mb'), v250=('VGRD', '250 mb'),
                    pwat=('PWAT', 'entire atmosphere (considered as a single layer)'))
    out = {}
    for name, (var, lev) in want.items():
        i = next((i for i, r in enumerate(rows) if r[3] == var and r[4] == lev), None)
        if i is None: raise RuntimeError(f'{var} {lev} not in {p}')
        a = int(rows[i][1])
        b = int(rows[i + 1][1]) - 1 if i + 1 < len(rows) else a + 5_000_000
        if i + 1 >= len(rows): # last field in the file: read to the end
            r = http().request('GET', f'{GEFS[0]}/{p}', headers={'Range': f'bytes={a}-'}); out[name] = r.data
        else: out[name] = fetch(GEFS, p, (a, b))
    return out

def gefs_task(run, step):
    with ThreadPoolExecutor(12) as ex: got = list(ex.map(lambda m: gefs_member(run, m, step), range(31)))
    d = {k: np.stack([decode(g[k]) for g in got]) for k in got[0]}
    d['sn'] = d['pr'] * np.clip(d.pop('cs'), 0, 1)
    if 'u250' in d: d['w250'] = np.hypot(d.pop('u250'), d.pop('v250'))
    return d

EC_VARS = {'t2': ('2t', None), 'pr': ('tp', None), 'sn': ('sf', None), 'z500': ('gh', '500'), 't850': ('t', '850'), 'msl': ('msl', None), 'pwat': ('tcwv', None)}
def ec_index(run, step, kind='ef'):
    p = f'{run:%Y%m%d}/{run:%H}z/ifs/0p25/enfo/{run:%Y%m%d%H}0000-{step}h-enfo-{kind}'
    t = fetch(EC, p + '.index')
    return p + '.grib2', None if t is None else [json.loads(l) for l in t.decode().strip().splitlines()]

def ec_task(run, step, names):
    path, rows = ec_index(run, step)
    if rows is None: raise RuntimeError(f'missing {path}')
    out = {}
    for name in names:
        if name in ('tx', 'tn'):
            want = {f"{'mx' if name == 'tx' else 'mn'}2t{n}" for n in (3, 6)}; lev = None
        else: want, lev = {EC_VARS[name][0]}, EC_VARS[name][1]
        sel = sorted((r for r in rows if r['param'] in want and r['type'] == 'pf' and (r.get('levelist') == lev)), key=lambda r: int(r['number']))
        if len(sel) != 50: raise RuntimeError(f'{name} F{step}: {len(sel)} members')
        with ThreadPoolExecutor(12) as ex: bufs = list(ex.map(lambda r: fetch(EC, path, (r['_offset'], r['_offset'] + r['_length'] - 1)), sel))
        out[name] = np.stack([decode(b) for b in bufs])
    return out

def ec_w250(run, days):
    """ECMWF's own ensemble-mean 250 mb wind speed (00Z/12Z runs only; members would be 2 GB more)."""
    got = {}
    for last in (240, 360):
        path, rows = ec_index(run, last, 'ep')
        if rows is None: return None
        for r in rows:
            if r['param'] == 'ws' and r['type'] == 'em' and r.get('levelist') == '250' and int(r['step']) % 12 == 0:
                got[int(r['step'])] = decode(fetch(EC, path, (r['_offset'], r['_offset'] + r['_length'] - 1)))
    need = [12 * k for k in range(1, days * 2 + 1)]
    return np.stack([(got[24 * d + 12] + got[24 * d + 24]) / 2 for d in range(days)])[None] if all(s in got for s in need) else None

def read(model, run, days, jobs):
    """-> {name: array[member, day, y, x]} in map units (deg F, inches, dam, deg C, mb, kt)."""
    n = 31 if model == 'gefs' else 50
    A = {}
    def slot(k, fill): return A.setdefault(k, np.full((n, days, NY, NX), fill, 'f4'))
    def put(step, d):
        day = (step - 1) // 24
        for k, v in d.items():
            if k == 'tx': a = slot(k, -999); np.fmax(a[:, day], v, out=a[:, day])
            elif k == 'tn': a = slot(k, 999); np.fmin(a[:, day], v, out=a[:, day])
            elif model == 'eps' and k in ('pr', 'sn'): slot(k, 0)[:, day] = v          # run totals; differenced below
            elif k in ('pr', 'sn'): slot(k, 0)[:, day] += v
            else: slot(k, 0)[:, day] += v / (4 if k == 't2' else 2)                    # 4 temps a day; 2 of the rest
    tasks = []
    with ProcessPoolExecutor(jobs) as ex:
        if model == 'gefs': tasks = {ex.submit(gefs_task, run, s): s for s in range(6, days * 24 + 1, 6)}
        else:
            tasks = {}
            for s in [*range(3, min(144, days * 24) + 1, 3), *range(150, days * 24 + 1, 6)]:
                names = ['tx', 'tn'] + (['t2'] if s % 6 == 0 else []) + (['z500', 't850', 'msl', 'pwat'] if s % 12 == 0 else []) + (['pr', 'sn'] if s % 24 == 0 else [])
                tasks[ex.submit(ec_task, run, s, names)] = s
        t0, total = time.time(), len(tasks)
        for i, f in enumerate(as_completed(list(tasks)), 1):
            put(tasks.pop(f), f.result()); f._result = None      # let each step's members go once they're added in
            if i % 10 == 0 or i == total: print(f'  {model} {run:%Y%m%d%H} read {i}/{total} steps, {time.time() - t0:.0f}s', flush=True)
    if model == 'eps':
        for k in ('pr', 'sn'): A[k][:, 1:] = np.maximum(np.diff(A[k], axis=1), 0)
        w = ec_w250(run, days) if days == 15 else None
        if w is not None: A['w250'] = w * 1.943844
    else: A['w250'] *= 1.943844
    for k in ('t2', 'tx', 'tn'): A[k] = (A[k] - 273.15) * 1.8 + 32
    mm = 39.3701 if model == 'eps' else 1 / 25.4       # ECMWF: metres of water; GEFS: mm
    A['pr'] *= mm; A['sn'] *= mm * 10                  # snow at a flat 10:1
    A['z500'] /= 10; A['t850'] -= 273.15; A['msl'] /= 100; A['pwat'] /= 25.4
    return A

# ── normals ──────────────────────────────────────────────────────────────────
_clim = None
def normal(name, run, days):
    """Daily normals [day, y, x] for each forecast day (interpolated between the 12-day samples, around the year)."""
    global _clim
    if _clim is None: _clim = dict(np.load(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'climo.npz')))
    c, doy = _clim[name].astype('f4'), _clim['doy'].astype(float)
    out = []
    for d in range(days):
        t = run + timedelta(hours=24 * d + 12); x = t.timetuple().tm_yday + t.hour / 24 - 0.5
        i = np.searchsorted(doy, x) - 1; j = (i + 1) % len(doy)
        a = doy[i] - (366 if i < 0 else 0); b = doy[j] + (366 if i == len(doy) - 1 else 0)
        f = (x - a) / (b - a)
        out.append(c[i] * (1 - f) + c[j] * f)
    return np.stack(out)

# ── maps ─────────────────────────────────────────────────────────────────────
def roll(a, w, how='mean', ax=1):
    """Rolling window over the day axis: one result per possible last day."""
    n = a.shape[ax]; ends = range(w, n + 1)
    f = {'mean': np.mean, 'sum': np.sum, 'max': np.max, 'min': np.min}[how]
    return np.stack([f(np.take(a, range(e - w, e), axis=ax), axis=ax) for e in ends], axis=ax)

def products(A, run, days, w):
    """Yield (id, precision, maps[last day, y, x]) for one window length."""
    pc = lambda cond: cond.mean(0, dtype='f4') * 100
    N = lambda k, how='mean': roll(normal(k, run, days), w, how, 0)
    z, ms, t8, pw = (roll(A[k], w) for k in ('z500', 'msl', 't850', 'pwat'))
    yield 'z500', .1, z.mean(0); yield 'z500a', .1, z.mean(0) - N('z500'); yield 'z500s', .1, z.std(0, ddof=1)
    yield 'z500pa', 1, pc(z > N('z500'))
    yield 'msl', .1, ms.mean(0); yield 'msla', .1, ms.mean(0) - N('msl')
    if 'w250' in A: j = roll(A['w250'], w).mean(0); yield 'w250', 1, j; yield 'w250a', 1, j - N('w250')
    yield 't850', .1, t8.mean(0); yield 't850a', .1, t8.mean(0) - N('t850')
    yield 'pwat', .01, pw.mean(0); yield 'pwata', .01, pw.mean(0) - N('pwat')
    t, tn = roll(A['t2'], w), N('t2'); an = t - tn
    yield 't2', .1, t.mean(0); yield 't2a', .1, an.mean(0); yield 't2s', .1, t.std(0, ddof=1)
    yield 'tx', .1, roll(A['tx'], w).mean(0); yield 'tn', .1, roll(A['tn'], w).mean(0)
    yield 'pt0', 1, pc(an > 0)
    for k in (5, 10, 15): yield f'ptw{k}', 1, pc(an >= k); yield f'ptc{k}', 1, pc(an <= -k)
    hi, lo = roll(A['tx'], w, 'max'), roll(A['tn'], w, 'min')
    for k in (80, 90, 100): yield f'phi{k}', 1, pc(hi >= k)
    for k in (32, 20, 0): yield f'plo{k}', 1, pc(lo <= k)
    yield 'phx32', 1, pc(roll(A['tx'], w, 'min') <= 32)
    p, pn = roll(A['pr'], w, 'sum'), N('pr', 'sum')
    yield 'pr', .01, p.mean(0); yield 'pra', .01, p.mean(0) - pn
    yield 'prn', 1, np.where(pn >= .02, np.minimum(100 * p.mean(0) / np.maximum(pn, .01), 2000), np.nan)
    for q, a in zip((10, 50, 90), np.percentile(p, (10, 50, 90), axis=0)): yield f'pr{q}', .01, a
    for k in (.01, .1, .25, .5, 1, 2, 3, 5): yield f"pp{str(k).replace('0.', '').replace('.', '')}" if k >= 1 else f"pp0{str(k)[2:]}", 1, pc(p >= k)
    yield 'ppa', 1, pc(p > pn); yield 'pph', 1, pc(p < .5 * pn); yield 'ppd', 1, pc(p > 2 * pn)
    s = roll(A['sn'], w, 'sum')
    yield 'sn', .1, s.mean(0)
    for k in (1, 3, 6, 12): yield f'ps{k}', 1, pc(s >= k)

def pack(a, prec):
    """int16 steps of `prec`, west-to-east differences, low bytes then high bytes, gzip. Missing = -32768."""
    q = np.where(np.isfinite(a), np.clip(np.rint(a / prec), -32000, 32000), -32768).astype('<i2')
    d = q.copy(); d[..., 1:] = q[..., 1:] - q[..., :-1]          # wraps, and unwraps the same way in the browser
    b = d.astype('<i2').view('u1').reshape(-1, 2)
    return gzip.compress(b[:, 0].tobytes() + b[:, 1].tobytes(), 7, mtime=0)

def write_window(args):
    A, run, days, w, dst = args
    size, have = 0, {}
    for pid, prec, maps in products(A, run, days, w):
        if maps.shape != (days - w + 1, NY, NX): raise RuntimeError(f'{pid}: shape {maps.shape}')
        buf = pack(maps, prec); size += len(buf); have[pid] = prec
        with open(f'{dst}/{pid}-{w}.bin', 'wb') as f: f.write(buf)
    return have, size

def build(model, run, out, jobs, days=None):
    days = days or (16 if model == 'gefs' else 15 if run.hour % 12 == 0 else 6)
    t0 = time.time(); print(f'{model} {run:%Y-%m-%d %HZ}: {days} days', flush=True)
    A = read(model, run, days, jobs)
    for k, v in A.items():
        if not np.isfinite(v).all(): print(f'  warning: {k} has {int((~np.isfinite(v)).sum())} missing values')
    key = f'{run:%Y%m%d%H}'; tmp, dst = f'{out}/{model}/.{key}', f'{out}/{model}/{key}'
    shutil.rmtree(tmp, ignore_errors=True); os.makedirs(tmp)
    have, size = {}, 0
    with ThreadPoolExecutor(2) as ex:
        for h, s in ex.map(write_window, [(A, run, days, w, tmp) for w in WINDOWS if w <= days]): have.update(h); size += s
    import resource; print(f'  peak memory {resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1e9 if sys.platform == "darwin" else 1e6):.1f} GB', flush=True)
    json.dump({'model': model, 'run': key, 'days': days, 'members': 31 if model == 'gefs' else 50, 'windows': [w for w in WINDOWS if w <= days],
               'fields': have, 'made': datetime.now(timezone.utc).isoformat(timespec='seconds')}, open(f'{tmp}/meta.json', 'w'))
    shutil.rmtree(dst, ignore_errors=True); os.rename(tmp, dst)
    print(f'  wrote {len(have)} maps x windows, {size / 1e6:.1f} MB, {time.time() - t0:.0f}s total', flush=True)

# ── which runs ───────────────────────────────────────────────────────────────
def posted(model, run):
    if model == 'gefs':
        p = lambda t: f'gefs.{run:%Y%m%d}/{run:%H}/atmos/pgrb2ap5/{t}.t{run:%H}z.pgrb2a.0p50.f384.idx'
        with ThreadPoolExecutor(8) as ex: return all(x is not None for x in ex.map(lambda t: fetch(GEFS, p(t)), ['gec00'] + [f'gep{m:02d}' for m in range(1, 31)]))
    if ec_index(run, 360 if run.hour % 12 == 0 else 144)[1] is None: return False
    return run.hour % 12 != 0 or ec_index(run, 360, 'ep')[1] is not None

def write_index(out):
    idx = {'grid': {'nx': NX, 'ny': NY, 'la1': float(LAT[0]), 'lo1': float(LON[0]), 'd': 0.5}, 'normals': 'ERA5 1990-2019', 'models': {}}
    for m in ('gefs', 'eps'):
        d = f'{out}/{m}'
        runs = sorted((r for r in os.listdir(d) if r.isdigit()), reverse=True) if os.path.isdir(d) else []
        for r in runs[KEEP:]: shutil.rmtree(f'{d}/{r}')
        idx['models'][m] = [json.load(open(f'{d}/{r}/meta.json')) for r in runs[:KEEP]]
    json.dump(idx, open(f'{out}/index.json', 'w'), separators=(',', ':'))

if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--auto', action='store_true'); ap.add_argument('--model', choices=('gefs', 'eps')); ap.add_argument('--run')
    ap.add_argument('--out', default='out'); ap.add_argument('--jobs', type=int, default=(os.cpu_count() or 4) + 2); ap.add_argument('--days', type=int)
    a = ap.parse_args(); os.makedirs(a.out, exist_ok=True); made = 0; failed = 0
    if a.auto:
        now = datetime.now(timezone.utc).replace(minute=0, second=0, microsecond=0, tzinfo=None); now -= timedelta(hours=now.hour % 6)
        t0 = time.time()
        for model in ('gefs', 'eps'):                  # the newest KEEP posted runs, newest first; whatever is missing
            seen = 0
            for k in range(8):
                run = now - timedelta(hours=6 * k)
                if seen >= KEEP or time.time() - t0 > 45 * 60: break
                if os.path.exists(f'{a.out}/{model}/{run:%Y%m%d%H}/meta.json'): seen += 1; continue
                try:
                    if not posted(model, run): continue
                    seen += 1; build(model, run, a.out, a.jobs); made += 1
                except Exception as e: failed += 1; print(f'  {model} {run} failed: {e}', file=sys.stderr)
    else: build(a.model, datetime.strptime(a.run, '%Y%m%d%H'), a.out, a.jobs, a.days); made = 1
    write_index(a.out)
    if os.environ.get('GITHUB_OUTPUT'): open(os.environ['GITHUB_OUTPUT'], 'a').write(f'made={made}\n')
    sys.exit(1 if failed and not made else 0)
