"""
Power spectra of forecasts against the truth in fine wavelength bands near the grid
scale, to find lattice imprints (docs/l7d23_next_experiments.md, 2n): the level-0 mesh of
G0 has 0.95 km edges and 0.82 km between rows, so an imprint shows as a peak at
0.7-1 km in the ratio forecast / truth.

As E0.5 of analysis/coldpool_metrics.py: 0.25 km raster of the interior
(neural_lam.warp.GridRaster), square windows of 40 km every 20 km fully inside the
interior, mean removed, 2-D Hann window, mean power per wavelength band, mean over
windows and forecasts. Physical units, as stored in the prediction zarrs.

usage:
  uv run python analysis/fine_spectra.py logs/l7d23_phase2/pred_p2-ew-ar4.test6.zarr \\
      logs/l7d23_phase2/pred_p2-ewi-ar4.test6.zarr [--vars u_10m t_2m qv_2m] [--stride 20]
"""
import argparse
import os
import re

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
import xarray as xr

from neural_lam.warp import GridRaster

DS_I = "data/experiment/data/datastore.interior.l7_domain23.zarr"
EDGES = [0.5, 0.6, 0.7, 0.8, 0.9, 1.0, 1.1, 1.25, 1.5, 2.0, 3.0, 5.0]

p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
p.add_argument("preds", nargs="+")
p.add_argument("--vars", nargs="+", default=["u_10m", "v_10m", "t_2m", "qv_2m"])
p.add_argument("--leads", type=int, nargs="+", default=[1, 3, 6], help="steps of 10 min")
p.add_argument("--stride", type=int, default=20, help="every n-th common start")
p.add_argument("--win_km", type=float, default=40.0)
p.add_argument("--out", default="logs/l7d23_phase2/fine_spectra.csv")
args = p.parse_args()

di = xr.open_zarr(DS_I)
ll = np.rad2deg(np.c_[di.clon.values, di.clat.values])
R = GridRaster(ll, len(ll)).cuda()
valid = R.valid > 0.5
ny, nx = R.shape
dx = R.dx_km
nw = int(round(args.win_km / dx))
inside = -F.max_pool2d(-valid.float()[None, None], 3, 1, 1)[0, 0] > 0.5
wins = [(j, i) for j in range(0, ny - nw + 1, nw // 2) for i in range(0, nx - nw + 1, nw // 2)
        if inside[j : j + nw, i : i + nw].all()]
hann = torch.hann_window(nw, periodic=False, device="cuda")
h2 = hann[:, None] * hann[None]
kf = torch.fft.fftfreq(nw, d=dx, device="cuda")
kr = torch.sqrt(kf[:, None] ** 2 + kf[None] ** 2)
wl = torch.where(kr > 0, 1 / kr.clamp(min=1e-9), torch.inf)
masks = [(wl >= a) & (wl < b) for a, b in zip(EDGES[:-1], EDGES[1:])]
bands = [f"{a:g}-{b:g}" for a, b in zip(EDGES[:-1], EDGES[1:])]


def spec(f):
    """f (N, V) interior fields -> (V, nbands) power."""
    r = R.to_raster(torch.tensor(np.asarray(f), device="cuda", dtype=torch.float32)[None])[0]
    w = torch.stack([r[:, j : j + nw, i : i + nw] for j, i in wins], 1)  # (V, W, n, n)
    w = (w - w.mean((-1, -2), keepdim=True)) * h2
    pw = torch.fft.fft2(w).abs() ** 2
    return torch.stack([pw[..., m].mean(-1).mean(1) for m in masks], -1).cpu().numpy()


names = [re.sub(r"^pred_", "", os.path.basename(f).split(".")[0]) for f in args.preds]
preds = {n: xr.open_zarr(f).state.sel(state_feature=args.vars) for n, f in zip(names, args.preds)}
common = sorted(set.intersection(*(set(s.start_time.values) for s in preds.values())))
starts = np.array(common)[:: args.stride]
print(f"{len(names)} runs, {len(starts)} forecasts, {len(wins)} windows of {args.win_km:g} km", flush=True)

acc = {}
for s in starts:
    for k in args.leads:
        t = di.state.sel(time=s + np.timedelta64(600 * k, "s"), state_feature=args.vars)
        acc.setdefault(("truth", k), []).append(spec(t.transpose("grid_index", "state_feature").values))
        for n in names:
            f = preds[n].sel(start_time=s).isel(elapsed_forecast_duration=k - 1)
            acc.setdefault((n, k), []).append(spec(f.transpose("grid_index", "state_feature").values))

rows = []
for (n, k), v in acc.items():
    pw = np.mean(v, 0)
    tr = np.mean(acc[("truth", k)], 0)
    for iv, var in enumerate(args.vars):
        for ib, b in enumerate(bands):
            rows.append((n, k * 10, var, b, pw[iv, ib], pw[iv, ib] / tr[iv, ib]))
df = pd.DataFrame(rows, columns=["run", "lead_min", "var", "band_km", "power", "ratio"])
df.to_csv(args.out, index=False)
pd.set_option("display.width", 250)
for var in args.vars:
    for k in args.leads:
        t = df[(df["var"] == var) & (df.lead_min == k * 10)].pivot(index="run", columns="band_km", values="ratio")
        t = t.reindex(index=["truth"] + names, columns=bands)
        print(f"\n{var} +{k * 10} min: power ratio forecast / truth per wavelength band (km)")
        print(t.round(2).to_string())
print(f"\nwritten {args.out}")
