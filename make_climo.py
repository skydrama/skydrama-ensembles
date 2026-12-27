#!/usr/bin/env python3
"""One-time: build climo.npz, the 1990-2019 normals every anomaly is measured against.

Source: ERA5 climatology from WeatherBench 2 (Google Research, public bucket gs://weatherbench2), which smooths
each day of the year over a window of neighbouring days. Sampled every 12 days (the annual cycle is smooth; build.py
interpolates between samples), cut to North America on the same 0.5-degree grid as the ensemble maps.
Needs: numpy, urllib3, numcodecs. About 3 GB of downloads. Not part of the scheduled job.
"""
import json, sys
from concurrent.futures import ThreadPoolExecutor
import numpy as np, urllib3
from numcodecs.blosc import Blosc
from grid import LAT, LON, to_half

ROOT = 'https://storage.googleapis.com/weatherbench2/datasets/era5-hourly-climatology'
FINE, COARSE = f'{ROOT}/1990-2019_6h_1440x721.zarr', f'{ROOT}/1990-2019_6h_240x121_equiangular_with_poles_conservative.zarr'
http = urllib3.PoolManager(maxsize=12, retries=urllib3.Retry(5, backoff_factor=1))
get = lambda u: http.request('GET', u, timeout=120).data
meta = {r: json.loads(get(f'{r}/.zmetadata'))['metadata'] for r in (FINE, COARSE)}

def arr(root, var, *idx):
    z = meta[root][f'{var}/.zarray']
    a = np.frombuffer(Blosc().decode(get(f"{root}/{var}/{'.'.join(map(str, idx))}")), dtype=z['dtype'])
    return a.reshape(z['chunks'])

def axis(root, var): return np.concatenate([arr(root, var, 0)])

DOYS = np.arange(0, 121, 4) * 3 + 2  # centre day of every 4th 3-day chunk

def fine(var, hours_chunks):
    lat, lon = axis(FINE, 'latitude'), axis(FINE, 'longitude')
    def one(c):
        parts = []
        for h in hours_chunks:
            a = arr(FINE, var, h, c, 0, 0).astype('f4').mean(axis=1)     # 3 days -> centre day
            parts.append(a if h == 0 else a[:1])                         # hour chunk 1 holds only 18Z
        a = np.concatenate(parts)                                        # hours x lat x lon
        return np.stack([to_half(x, lat, lon) for x in a])
    with ThreadPoolExecutor(6) as ex: return np.stack(list(ex.map(one, range(0, 121, 4))))   # doy x hour x lat x lon

def coarse(var, level=None):
    z = meta[COARSE][f'{var}/.zarray']; dims = meta[COARSE][f'{var}/.zattrs']['_ARRAY_DIMENSIONS']
    lat, lon = axis(COARSE, 'latitude'), axis(COARSE, 'longitude'); lev = list(axis(COARSE, 'level'))
    H, Dn = z['shape'][0], z['shape'][1]; out = {}
    ch, cd = z['chunks'][0], z['chunks'][1]
    from scipy.interpolate import RegularGridInterpolator as RGI
    for d in DOYS - 1:
        acc = []
        for hc in range(-(-H // ch)):
            idx = [hc, d // cd] + ([lev.index(level) // z['chunks'][2]] if level else []) + [0, 0]
            key = tuple(idx)
            if key not in out: out[key] = arr(COARSE, var, *idx).astype('f4')
            a = out[key][:min(ch, H - hc * ch), d % cd]
            if level: a = a[:, lev.index(level) % z['chunks'][2]]
            acc.append(a)
        a = np.concatenate(acc).mean(0)
        if dims[-2:] == ['longitude', 'latitude']: a = a.T
        la, order = np.sort(lat), np.argsort(lat); a = a[order]
        a = np.concatenate([a, a[:, :1]], 1); lo = np.append(lon, 360.0)
        yy, xx = np.meshgrid(LAT, LON % 360, indexing='ij')
        yield RGI((la, lo), a)(np.stack([yy, xx], -1)).astype('f4')

if __name__ == '__main__':
    o = {'doy': DOYS}
    t = fine('2m_temperature', (0, 1)); o['t2'] = (t.mean(1) - 273.15) * 1.8 + 32; print('t2', o['t2'].shape, flush=True)
    p = fine('total_precipitation_24hr', (0,)); o['pr'] = np.maximum(p.mean(1), 0) * 39.3701; print('pr', flush=True)
    o['pwat'] = fine('total_column_water_vapour', (0,)).mean(1) / 25.4; print('pwat', flush=True)
    o['msl'] = fine('mean_sea_level_pressure', (0,)).mean(1) / 100; print('msl', flush=True)
    o['z500'] = np.stack(list(coarse('geopotential', 500))) / 98.0665
    o['t850'] = np.stack(list(coarse('temperature', 850))) - 273.15
    o['w250'] = np.stack(list(coarse('wind_speed', 250))) * 1.943844
    for k, v in o.items():
        if k != 'doy': o[k] = v.astype('f2' if k not in ('z500', 'msl') else 'f4'); print(k, v.shape, float(np.nanmin(v)), float(np.nanmax(v)), 'nan', int(np.isnan(v).sum()))
    np.savez_compressed('climo.npz', **o)
