"""
Scores in convective cells (docs/l7d23_next_experiments.md, 2p), for comparing models
trained on different variable sets: the RMSE of the variables all sets share (--vars,
default those of V0) over all interior cells, over the cells near rain and over the rest.

"Near rain" (subset conv): within --radius_km of a cell with rain_gsp_rate above --rain_thr
(0.1 mm/h) in the truth, at the valid time or at the start of the forecast. The distance is
taken on the 0.25 km raster of the interior (each pixel gets the value of its nearest cell).
Subset dry is the rest, subset all every interior cell.

Comparison by paired bootstrap over the forecasts: each run's RMSE minus that of --ref on
the same starts, with a 90 % interval from --n_boot resamples of the starts. The squared
errors are summed per start, so a resample weights the starts like the full sample.

Writes a CSV (--out: run, lead_min, var, subset, rmse, diff_ref, diff_lo, diff_hi, frac)
and prints the tables.

usage:
  uv run python analysis/convective_scores.py logs/l7d23_phase2/pred_p2-v0-ar4.test6.zarr \\
      logs/l7d23_phase2/pred_p2-ewcgw-ar4.test6.zarr --ref p2-v0-ar4
"""
import argparse
import os
import re
import time

import numpy as np
import pandas as pd
import scipy.ndimage as ndi
import xarray as xr

from neural_lam.warp import GridRaster

DS_I = "data/experiment/data/datastore.interior.l7_domain23.zarr"
SUBSETS = ["all", "conv", "dry"]

p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
p.add_argument("preds", nargs="+", help="prediction zarrs (pred_<run>.<tag>.zarr)")
p.add_argument("--vars", nargs="+",
               default=["u_10m", "v_10m", "qv_2m", "t_2m", "lhfl_s", "pres_sfc"])
p.add_argument("--ref", default=None, help="run the others are compared to (default: first)")
p.add_argument("--radius_km", type=float, default=5.0)
p.add_argument("--rain_thr", type=float, default=2.8e-5, help="kg m-2 s-1 (0.1 mm/h)")
p.add_argument("--stride", type=int, default=1, help="every n-th common start")
p.add_argument("--n_boot", type=int, default=2000)
p.add_argument("--seed", type=int, default=0)
p.add_argument("--out", default="logs/l7d23_phase2/convective_scores.csv")
args = p.parse_args()

names = [re.sub(r"^pred_", "", os.path.basename(f.rstrip("/")).split(".")[0]) for f in args.preds]
ref = args.ref or names[0]
assert ref in names, f"--ref {ref} is not among {names}"
preds = {n: xr.open_zarr(f).state for n, f in zip(names, args.preds)}
starts = sorted(set.intersection(*(set(p.start_time.values) for p in preds.values())))
starts = starts[:: args.stride]
efd = preds[names[0]].elapsed_forecast_duration.values
L = len(efd)
grid_index = preds[names[0]].grid_index.values
for n, pr in preds.items():
    assert np.array_equal(pr.grid_index.values, grid_index), f"{n}: other grid"
    assert np.array_equal(pr.elapsed_forecast_duration.values, efd), f"{n}: other leads"
print(f"{len(names)} runs, {len(starts)} starts, {L} leads", flush=True)

di = xr.open_zarr(DS_I)
truth = di.state.sel(grid_index=grid_index)
V = args.vars

# --- raster for the distance to rain ------------------------------------------------------
t0 = time.perf_counter()
ll = np.rad2deg(np.c_[di.clon.sel(grid_index=grid_index).values,
                      di.clat.sel(grid_index=grid_index).values])
r = GridRaster(ll, len(ll))
ny, nx = r.shape
pix_node = r.pix_near4[:, 0].numpy()  # nearest cell of each pixel
valid = (r.valid > 0.5).numpy().reshape(ny, nx)
xy = r.node_xy.numpy()
cx = np.clip(np.round((xy[:, 0] - r.origin[0]) / r.dx_km).astype(int), 0, nx - 1)
cy = np.clip(np.round((xy[:, 1] - r.origin[1]) / r.dx_km).astype(int), 0, ny - 1)
print(f"raster {ny} x {nx} at {r.dx_km:g} km in {time.perf_counter() - t0:.0f} s", flush=True)


def near_rain(rainy):
    """(N,) bool: cells within radius_km of a rainy cell (rainy: (N,) bool)."""
    if not rainy.any():
        return np.zeros_like(rainy)
    m = rainy[pix_node].reshape(ny, nx) & valid
    dist = ndi.distance_transform_edt(~m) * r.dx_km
    return dist[cy, cx] <= args.radius_km


def tvals(t, var):
    return truth.sel(time=t, state_feature=var).values


# --- squared errors per start --------------------------------------------------------------
# sse[run]: (S, L, V, 3) sums of squared errors; cnt: (S, L, 3) cells per subset
S = len(starts)
sse = {n: np.zeros((S, L, len(V), 3)) for n in names}
cnt = np.zeros((S, L, 3))
t0 = time.perf_counter()
for i, s in enumerate(starts):
    rain0 = tvals(s, "rain_gsp_rate") > args.rain_thr
    for k in range(L):
        t = s + efd[k]
        tr = truth.sel(time=t, state_feature=V).transpose("grid_index", "state_feature").values
        conv = near_rain(rain0 | (tvals(t, "rain_gsp_rate") > args.rain_thr))
        masks = [np.ones_like(conv), conv, ~conv]
        cnt[i, k] = [m.sum() for m in masks]
        for n in names:
            f = preds[n].sel(start_time=s, state_feature=V).isel(elapsed_forecast_duration=k)
            e2 = (f.transpose("grid_index", "state_feature").values - tr) ** 2
            for j, m in enumerate(masks):
                sse[n][i, k, :, j] = e2[m].sum(0)
    if i % 20 == 0:
        print(f"  start {i + 1}/{S} ({time.perf_counter() - t0:.0f} s)", flush=True)


# --- RMSE and paired bootstrap ----------------------------------------------------------------
def rmse(e, c):
    """e: (..., S, L, V, 3), c: (..., S, L, 3) -> (..., L, V, 3)"""
    return np.sqrt(e.sum(-4) / np.maximum(c.sum(-3), 1)[..., None, :])


rng = np.random.default_rng(args.seed)
boot = rng.integers(0, S, size=(args.n_boot, S))
cb = cnt[boot]  # (B, S, L, 3)
r_ref, rb_ref = rmse(sse[ref], cnt), rmse(sse[ref][boot], cb)
rows = []
frac = cnt.sum(0) / np.maximum(cnt[..., 0].sum(0), 1)[:, None]  # (L, 3) share of cells
for n in names:
    rr = rmse(sse[n], cnt)
    d = rmse(sse[n][boot], cb) - rb_ref  # (B, L, V, 3)
    lo, hi = np.quantile(d, [0.05, 0.95], axis=0)
    for k in range(L):
        for j, v in enumerate(V):
            for q, sub in enumerate(SUBSETS):
                rows.append(dict(run=n, lead_min=int(efd[k] / np.timedelta64(1, "m")), var=v,
                                 subset=sub, rmse=rr[k, j, q], diff_ref=rr[k, j, q] - r_ref[k, j, q],
                                 diff_lo=lo[k, j, q], diff_hi=hi[k, j, q], frac=frac[k, q]))
df = pd.DataFrame(rows)
os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
df.to_csv(args.out, index=False)
print(f"wrote {args.out}")

pd.set_option("display.width", 200)
show = [m for m in (10, 30, 60) if m in df.lead_min.values]
print(f"\ncells near rain: " + ", ".join(
    f"+{int(efd[k] / np.timedelta64(1, 'm'))} min {frac[k, 1]:.2f}" for k in range(L)))
for sub in SUBSETS:
    t = df[(df.subset == sub) & df.lead_min.isin(show)]
    print(f"\nRMSE, subset {sub}")
    print(t.pivot_table(index=["var", "lead_min"], columns="run", values="rmse")[names]
          .round(4).to_string())
    t = t.assign(rel=lambda x: 100 * x.diff_ref / (x.rmse - x.diff_ref),
                 sig=lambda x: (x.diff_lo > 0) | (x.diff_hi < 0))
    t = t.assign(cell=lambda x: x.rel.map("{:+.1f}".format) + np.where(x.sig, "*", " "))
    print(f"\nRMSE minus {ref}, % ( * : 90 % interval excludes 0), subset {sub}")
    print(t.pivot_table(index=["var", "lead_min"], columns="run", values="cell",
                        aggfunc="first")[names].to_string())
