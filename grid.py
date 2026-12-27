"""The shared map grid: 0.5 degrees, 80N to 5N, 180W to 30W (row 0 = north, column 0 = west)."""
import numpy as np
LAT = np.arange(80, 4.9, -0.5)          # 151 rows
LON = np.arange(-180, -29.9, 0.5)       # 301 columns
NY, NX = len(LAT), len(LON)

def to_half(a, lat, lon):
    """Global lat x lon array on a 0.25 or 0.5 degree grid -> our grid. 0.25 is averaged (1-2-1 both ways) first."""
    if lat[0] < lat[-1]: a, lat = a[::-1], lat[::-1]
    d = abs(float(lon[1] - lon[0])); f = round(0.5 / d)
    rows = np.rint((lat[0] - LAT) / d).astype(int)
    cols = np.rint(((LON - lon[0]) % 360) / d).astype(int) % a.shape[1]
    if f == 1: return a[np.ix_(rows, cols)]
    n = a.shape[1]
    b = 0.25 * a[np.ix_(rows - 1, np.arange(n))] + 0.5 * a[rows] + 0.25 * a[np.ix_(rows + 1, np.arange(n))]
    return 0.25 * b[:, (cols - 1) % n] + 0.5 * b[:, cols] + 0.25 * b[:, (cols + 1) % n]
