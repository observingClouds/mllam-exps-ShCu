"""
Fair-CRPS ensemble (members = separate prediction zarrs) vs the deterministic model on the
same forecast starts: fair CRPS (deterministic: MAE), RMSE of the ensemble mean, spread,
and the sharpness of single members at +10 min (field std and small-scale std ratios).
All errors are in units of the training std of each variable.

usage: compare_crps.py <interior ds zarr> <deterministic pred zarr> member.zarr [member.zarr ...]
"""
import sys

import numpy as np
import xarray as xr
from scipy.spatial import cKDTree

ds_path, det_path, *mem_paths = sys.argv[1:]
VARS = ["qv_2m", "t_2m", "u_10m"]
ds = xr.open_zarr(ds_path)
std = ds.state__train__std.sel(state_feature=VARS).values
mem = [xr.open_zarr(p).state for p in mem_paths]
det = xr.open_zarr(det_path).state
starts = mem[0].start_time.values
for m in mem[1:]:
    assert np.array_equal(m.start_time.values, starts)
leads = mem[0].elapsed_forecast_duration.values
M = len(mem)
lat, lon = ds.clat.values, ds.clon.values
xyz = np.c_[np.cos(lat) * np.cos(lon), np.cos(lat) * np.sin(lon), np.sin(lat)]
_, nb = cKDTree(xyz).query(xyz, k=7)


def small(a):
    return a - a[nb[:, 1:]].mean(1)


nL = len(leads)
acc = {k: np.zeros((nL, len(VARS))) for k in ["crps", "mae_det", "se_mean", "se_det", "spread2"]}
sharp = {k: [] for k in ["member", "ens mean", "deterministic"]}
n = 0
for t0 in starts:
    truth = ds.state.sel(time=t0 + leads, state_feature=VARS).transpose("time", "grid_index", "state_feature").values / std
    f = np.stack([m.sel(start_time=t0, state_feature=VARS).transpose(
        "elapsed_forecast_duration", "grid_index", "state_feature").values for m in mem]) / std  # (M, L, N, V)
    d = det.sel(start_time=t0, state_feature=VARS).isel(elapsed_forecast_duration=slice(0, nL)).transpose(
        "elapsed_forecast_duration", "grid_index", "state_feature").values / std
    skill = np.abs(f - truth).mean(0)
    pair = np.abs(f[:, None] - f[None]).sum((0, 1)) / (2 * M * (M - 1))
    acc["crps"] += (skill - pair).mean(1)
    acc["mae_det"] += np.abs(d - truth).mean(1)
    acc["se_mean"] += ((f.mean(0) - truth) ** 2).mean(1)
    acc["se_det"] += ((d - truth) ** 2).mean(1)
    acc["spread2"] += f.var(0, ddof=1).mean(1)
    for j in range(len(VARS)):
        tr = truth[0, :, j]
        st, ss = tr.std(), small(tr).std()
        for name, fld in [("member", f[0, 0, :, j]), ("ens mean", f[:, 0, :, j].mean(0)), ("deterministic", d[0, :, j])]:
            sharp[name].append((j, fld.std() / st, small(fld).std() / ss))
    n += 1

print(f"{n} forecasts, {M} members; errors in units of the training std")
for j, v in enumerate(VARS):
    print(f"\n{v}")
    print(f"  {'lead':>6s} {'CRPS ens':>9s} {'MAE det':>8s} {'RMSE mean':>10s} {'RMSE det':>9s} {'spread':>7s} {'spread/RMSE':>11s}")
    for i, lt in enumerate(leads):
        rm = np.sqrt(acc["se_mean"][i, j] / n)
        sp = np.sqrt(acc["spread2"][i, j] / n)
        print(f"  {int(lt / np.timedelta64(1, 'm')):4d}min {acc['crps'][i, j] / n:9.3f} {acc['mae_det'][i, j] / n:8.3f} "
              f"{rm:10.3f} {np.sqrt(acc['se_det'][i, j] / n):9.3f} {sp:7.3f} {sp / rm:11.2f}")
print("\n+10 min sharpness, prediction/truth: field std | small-scale std")
for name, rows in sharp.items():
    print(f"  {name:14s}", "  ".join(
        f"{v}: {np.mean([r[1] for r in rows if r[0] == j]):.2f} | {np.mean([r[2] for r in rows if r[0] == j]):.2f}"
        for j, v in enumerate(VARS)))
