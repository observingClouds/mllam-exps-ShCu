"""
Advection oracle at +10 min: how sharp/accurate can a model be that predicts by moving
(and MSE-damping) the initial structure? Per ~20 km tile, the initial field is shifted
by the integer displacement that best matches the true +10 min field and scaled by the
MSE-optimal regression coefficient (both taken from the truth: an optimistic bound).
Scores are for the within-tile anomalies (tile means removed from every field), on a
regular ~0.35 km grid (nearest cell), for several test forecasts and variables.
"""
import sys

import numpy as np
import xarray as xr
from scipy.signal import fftconvolve
from scipy.spatial import cKDTree

DS = "data/experiment/data/datastore.interior.l7_domain23.zarr"
MODELS = {
    "base 10 ep": "logs/l7d23_unroll/pred_l7d23-icon-ext.test10.zarr",
    "base 4 ep": "logs/l7d23_reach/pred_l7d23-icon-ext.ep4.test5.zarr",
    "6 layers 4 ep": "logs/l7d23_reach/pred_l7d23-icon-ext-pl6.ep4.test5.zarr",
}
VARS = ["qv_2m", "t_2m", "u_10m"]
DX = 0.35  # km
TILE = 20.0  # km
MAXS = 12.0  # km, shift search radius

ds = xr.open_zarr(DS)
lat, lon = np.rad2deg(ds.clat.values), np.rad2deg(ds.clon.values)
coslat = np.cos(np.deg2rad(lat.mean()))
x, y = (lon - lon.mean()) * 111.2 * coslat, (lat - lat.mean()) * 111.2  # km
tree = cKDTree(np.c_[x, y])
# inner rectangle of the parallelogram domain, away from the edges by the shift radius
nt, ms = int(round(TILE / DX)), int(round(MAXS / DX))
xs = np.arange(np.percentile(x, 20), np.percentile(x, 80), DX)
ys = np.arange(np.percentile(y, 20), np.percentile(y, 80), DX)
X, Y = np.meshgrid(xs, ys)
dist, idx = tree.query(np.c_[X.ravel(), Y.ravel()])
assert dist.max() < 0.5, dist.max()
idx = idx.reshape(X.shape)
ny, nx = idx.shape
tiles = [(j, i) for j in range(ms, ny - nt - ms, nt) for i in range(ms, nx - nt - ms, nt)]
print(f"grid {ny}x{nx} at {DX} km, {len(tiles)} tiles of {TILE:.0f} km, shifts up to {MAXS:.0f} km",
      flush=True)

preds = {k: xr.open_zarr(v).state for k, v in MODELS.items()}
common = set(preds["base 10 ep"].start_time.values)
for p in preds.values():
    common &= set(p.start_time.values)
starts = sorted(common)[::60]
lead = preds["base 10 ep"].elapsed_forecast_duration.values[0]
print(f"{len(starts)} forecasts, lead {lead.astype('timedelta64[m]')}", flush=True)


def best_shift(t, big):
    """Integer shift of `big` (tile + margin ms) that maximizes the correlation with t."""
    t = t - t.mean()
    num = fftconvolve(big, t[::-1, ::-1], mode="valid")  # sum over tile of big_shift * t
    ones = np.ones_like(t)
    s1 = fftconvolve(big, ones, mode="valid")
    s2 = fftconvolve(big ** 2, ones, mode="valid")
    var = s2 - s1 ** 2 / t.size
    corr = num / np.sqrt(np.maximum(var, 1e-30) * (t ** 2).sum())
    j, i = np.unravel_index(np.argmax(corr), corr.shape)
    return j, i, corr[j, i]


names = ["persistence", "oracle", *MODELS]
sse = {v: {n: 0.0 for n in names} for v in VARS}
var_pred = {v: {n: 0.0 for n in names} for v in VARS}
var_true = {v: 0.0 for v in VARS}
corrs = {v: [] for v in VARS}
for k, t0 in enumerate(starts):
    x0 = ds.state.sel(time=t0, state_feature=VARS).transpose("grid_index", "state_feature").values
    x1 = ds.state.sel(time=t0 + lead, state_feature=VARS).transpose("grid_index", "state_feature").values
    fc = {n: p.sel(start_time=t0, state_feature=VARS).isel(elapsed_forecast_duration=0)
          .transpose("grid_index", "state_feature").values for n, p in preds.items()}
    for jv, v in enumerate(VARS):
        g0, g1 = x0[idx, jv], x1[idx, jv]
        gm = {n: f[idx, jv] for n, f in fc.items()}
        for (j, i) in tiles:
            sl = (slice(j, j + nt), slice(i, i + nt))
            t = g1[sl] - g1[sl].mean()
            big = g0[j - ms:j + nt + ms, i - ms:i + nt + ms]
            sj, si, c = best_shift(g1[sl], big)
            a0 = big[sj:sj + nt, si:si + nt]
            a0 = a0 - a0.mean()
            coef = (a0 * t).sum() / max((a0 ** 2).sum(), 1e-30)  # MSE-optimal damping
            fields = {"persistence": g0[sl] - g0[sl].mean(), "oracle": coef * a0}
            fields.update({n: g[sl] - g[sl].mean() for n, g in gm.items()})
            for n, f in fields.items():
                sse[v][n] += ((f - t) ** 2).sum()
                var_pred[v][n] += (f ** 2).sum()
            var_true[v] += (t ** 2).sum()
            corrs[v].append(c)
    print(f"  forecast {k + 1}/{len(starts)} done", flush=True)

print("\n+10 min, within-tile anomalies: RMSE relative to the truth's anomaly std "
      "(1 = no skill) | spread ratio (pred/truth std)")
print(f"{'':16s}" + "".join(f"{v:>22s}" for v in VARS))
for n in names:
    row = f"{n:16s}"
    for v in VARS:
        rel = np.sqrt(sse[v][n] / var_true[v])
        ratio = np.sqrt(var_pred[v][n] / var_true[v])
        row += f"{rel:14.3f} | {ratio:5.2f}"
    print(row)
print("median best-shift correlation per tile:", {v: round(float(np.median(corrs[v])), 3) for v in VARS})
