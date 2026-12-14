"""
Check of neural_lam.warp on l7_domain23: the truth-free advection with the torch module
(displacement estimated from X_{t-1}, X_t over interior + boundary band, then X_t
warped by it) should reproduce the "past d, global a" rows of
analysis/advection_oracle_scales.py, which does the same with numpy per 20 km tile.

Scores: within-20-km-tile anomalies at +10 min, relative RMSE with one damping factor
per variable over all tiles (the same tiles, regular grid and forecasts as
advection_oracle_scales.py), for the warped field and for its part above 3 km. Also the
whole-interior RMSE in standard deviations, warped vs persistence, and the
displacement statistics.

usage: uv run python analysis/warp_advection_check.py [n_forecast_stride] [cpu|cuda]
"""
import sys
import time

import numpy as np
import torch
import xarray as xr
from scipy.ndimage import gaussian_filter
from scipy.spatial import cKDTree

from neural_lam.warp import DisplacementEstimator, GridRaster

DS_I = "data/experiment/data/datastore.interior.l7_domain23.zarr"
DS_B = "data/experiment/data/datastore.boundary.l7_domain23.zarr"
MODEL = "logs/l7d23_unroll/pred_l7d23-icon-ext.test10.zarr"  # only for the forecast starts
VARS = ["qv_2m", "t_2m", "u_10m"]
EST_VARS = ["qv_2m", "u_10m", "v_10m", "t_2m"]  # correlated for the displacement
DX, TILE, MAXS, LAM = 0.35, 20.0, 12.0, 3.0
STRIDE = int(sys.argv[1]) if len(sys.argv) > 1 else 60
DEVICE = sys.argv[2] if len(sys.argv) > 2 else ("cuda" if torch.cuda.is_available() else "cpu")

di, db = xr.open_zarr(DS_I), xr.open_zarr(DS_B)
allvars = sorted(set(VARS + EST_VARS), key=(VARS + EST_VARS).index)
mean = di.state__train__mean.sel(state_feature=allvars).values
std = di.state__train__std.sel(state_feature=allvars).values
n_int = di.sizes["grid_index"]
lon_lat = np.rad2deg(np.r_[np.c_[di.clon.values, di.clat.values], np.c_[db.clon.values, db.clat.values]])

t0 = time.perf_counter()
raster = GridRaster(lon_lat, n_int).to(DEVICE)
est = DisplacementEstimator(raster).to(DEVICE)
print(f"raster {raster.shape} at {raster.dx_km} km, {raster.valid.mean().item():.0%} valid, "
      f"built in {time.perf_counter() - t0:.1f} s; device {DEVICE}", flush=True)
est_ch = [allvars.index(v) for v in EST_VARS]

# regular evaluation grid and tiles, as advection_oracle_scales.py
lat, lon = np.rad2deg(di.clat.values), np.rad2deg(di.clon.values)
coslat = np.cos(np.deg2rad(lat.mean()))
x, y = (lon - lon.mean()) * 111.2 * coslat, (lat - lat.mean()) * 111.2
nt, ms = int(round(TILE / DX)), int(round(MAXS / DX))
xs = np.arange(np.percentile(x, 20), np.percentile(x, 80), DX)
ys = np.arange(np.percentile(y, 20), np.percentile(y, 80), DX)
X, Y = np.meshgrid(xs, ys)
_, idx = cKDTree(np.c_[x, y]).query(np.c_[X.ravel(), Y.ravel()])
idx = idx.reshape(X.shape)
ny, nx = idx.shape
tiles = [(j, i) for j in range(ms, ny - nt - ms, nt) for i in range(ms, nx - nt - ms, nt)]
sig = LAM / 5.34 / DX

starts = xr.open_zarr(MODEL).start_time.values[::STRIDE]
lead = np.timedelta64(10, "m")


def state(t):
    """(N_all, C) standardized state at time t, interior + band."""
    a = di.state.sel(time=t, state_feature=allvars).transpose("grid_index", "state_feature").values
    b = db.forcing.sel(time=t, forcing_feature=allvars).transpose("grid_index", "forcing_feature").values
    return (np.r_[a, b] - mean) / std


names = ["persistence", "warped", f"warped > {LAM:g} km"]
acc = {v: {n: np.zeros(3) for n in names} for v in VARS}  # sum f*t, f*f, t*t
rmse = {v: {"persistence": 0.0, "warped": 0.0} for v in VARS}
dmag, nvalid, t_est = [], [], 0.0
for k, t in enumerate(starts):
    xm1, x0, x1 = (torch.tensor(state(tt), dtype=torch.float32, device=DEVICE)[None]
                   for tt in (t - lead, t, t + lead))
    tic = time.perf_counter()
    disp = est(xm1, x0, channels=est_ch)
    warped, ok = raster.warp(x0, disp, return_valid=True)
    if DEVICE == "cuda":
        torch.cuda.synchronize()
    t_est += time.perf_counter() - tic
    dmag.append(disp[0].norm(dim=1).cpu().numpy())
    nvalid.append(ok.float().mean().item())
    w, p, tr = warped[0].cpu().numpy(), x0[0, :n_int].cpu().numpy(), x1[0, :n_int].cpu().numpy()
    for jv, v in enumerate(VARS):
        c = allvars.index(v)
        rmse[v]["persistence"] += ((p[:, c] - tr[:, c]) ** 2).mean()
        rmse[v]["warped"] += ((w[:, c] - tr[:, c]) ** 2).mean()
        gw, gp, gt = w[idx, c], p[idx, c], tr[idx, c]
        gl = gaussian_filter(gw, sig, mode="nearest")
        for (j, i) in tiles:
            sl = (slice(j, j + nt), slice(i, i + nt))
            tt_ = gt[sl] - gt[sl].mean()
            for n, f in (("persistence", gp[sl]), ("warped", gw[sl]), (names[2], gl[sl])):
                f = f - f.mean()
                acc[v][n] += [(f * tt_).sum(), (f * f).sum(), (tt_ * tt_).sum()]
    print(f"  forecast {k + 1}/{len(starts)}", flush=True)

print(f"\n{len(starts)} forecasts; displacement + warp {1000 * t_est / len(starts):.0f} ms per step "
      f"on {DEVICE}; departure points inside the valid raster: {np.mean(nvalid):.1%}")
m = np.concatenate(dmag)
print(f"displacement (km / 10 min): median {np.median(m):.1f}, p90 {np.percentile(m, 90):.1f}, "
      f"p99 {np.percentile(m, 99):.1f}")
print("\n+10 min, within-tile anomalies, one damping factor per variable: relative RMSE (a)")
print(f"{'':20s}" + "".join(f"{v:>18s}" for v in VARS))
for n in names:
    row = f"{n:20s}"
    for v in VARS:
        ft, ff, tt_ = acc[v][n]
        a = ft / ff
        row += f"{np.sqrt((tt_ - 2 * a * ft + a * a * ff) / tt_):10.3f} ({a:.2f})"
    print(row)
print("\nwhole interior, undamped, RMSE in standard deviations:")
for v in VARS:
    print(f"  {v:8s} persistence {np.sqrt(rmse[v]['persistence'] / len(starts)):.3f}   "
          f"warped {np.sqrt(rmse[v]['warped'] / len(starts)):.3f}")
