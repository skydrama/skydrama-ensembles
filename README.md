# SKYDRAMA ensembles

Makes the GEFS and EPS maps shown on the Models tab of forecast.skydrama.net.

One EPS run is about 7 GB of what these maps need, far too much for a web page. So a free GitHub job runs every hour, checks whether NOAA or ECMWF has finished a new run, downloads every member, works out the maps, and publishes them as small files (about 40 MB a run) on GitHub Pages. The Forecast Viewer reads them from `https://skydrama.github.io/skydrama-ensembles/`.

## What it makes

| | GEFS | EPS |
|---|---|---|
| Members | 31 | 50 |
| 00Z, 12Z | 16 days | 15 days |
| 06Z, 18Z | 16 days | 6 days (all ECMWF runs) |

A day is 24 hours counted from the run time. Every map comes in rolling windows of 1, 3, 5, 7, 10 and 15 days, with one map for each possible last day.

- **Heights and pattern:** 500 mb mean, anomaly, spread and chance above normal; sea-level pressure; 250 mb jet; precipitable water
- **Temperature:** mean, anomaly, spread, average high and low, 850 mb
- **Temperature chances:** warmer than normal, 5 / 10 / 15 °F above or below, highs of 80 / 90 / 100+, lows of 32 / 20 / 0 or less
- **Precipitation:** mean, anomaly, percent of normal, 10th / 50th / 90th percentile, 10:1 snow
- **Precipitation chances:** 0.01" to 5", above / double / half of normal, snow of 1 / 3 / 6 / 12"

Normals are ERA5 1990–2019 (`climo.npz`), built once by `make_climo.py` from Google's WeatherBench 2 copy. NWS normals are 1991–2020, so small differences are expected. Anomalies include each model's own bias.

GEFS maps use all 31 members. NOAA's own ensemble mean leaves out the control run, so late in the period the two can differ by a few meters at 500 mb.

## One-time setup on GitHub

1. Publish this folder as a **public** repository named `skydrama-ensembles` (public repositories get free unlimited job time; nothing here is secret).
2. On github.com: Settings → Pages → Source: **GitHub Actions**.
3. Actions tab → **Ensemble maps** → **Run workflow**. The first one builds the last four runs of each model.

GitHub pauses scheduled jobs in a repository with no commits for 60 days and emails you first; one click turns it back on.

## By hand

    pip install -r requirements.txt
    python build.py --auto                          # new runs into out/
    python build.py --model gefs --run 2026122700   # one run
    python verify.py out/gefs/2026122700            # compare with NOAA's / ECMWF's own ensemble products

The Forecast Viewer's dev server shows `out/` at `/ens`, so new maps can be tried locally before anything is pushed.

## Credit

GEFS: NOAA. EPS: contains modified ECMWF open data (CC BY 4.0). Normals: contains modified Copernicus Climate Change Service information.
