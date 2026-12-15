"""
A2 of docs/l7d23_next_experiments.md: how steady is the displacement d over a rollout,
and does it matter for the forecast?

d_k is the displacement per step estimated (neural_lam.warp.DisplacementEstimator, as
--advect) from the truth X_{t+k-1} -> X_{t+k} over interior + boundary band, k = 0..K;
d_0 (X_{t-1} -> X_t) is what the forecast knows at its start. Three parts:

1. Steadiness of the truth d_k against d_0, per lead k: vector difference per cell, the
   difference of the domain means, and the departure-point error of keeping d_0 fixed,
   |sum_{j<=k} d_j - k d_0|, which is what moves a structure to the wrong place.
2. The displacement a forecast uses at step k, against the truth d_k:
     fixed          d_0
     online warp    estimated from the two previous states of the warp-only chain below
     online P-G4    estimated from the two previous states of a P-G4 forecast (its own
                    predictions, band from the boundary; what --advect online does)
3. Forecasts made only by moving X_t, step by step (interior warped, band at each step
   from the boundary data, as --advect does), with the displacement at step k:
     fixed          d_0 at every step
     online         re-estimated from the chain's own two previous states
     oracle d       the truth d_k (uses the truth: an upper bound for a better d)
   against persistence and the P-G4 forecast (up to its last lead). Scores: interior
   RMSE in training std, and relative RMSE and std ratio of the > 6 km and 3-6 km
   bands on 20 km tiles (as analysis/score_phase2.py).

If the oracle-d chain keeps its skill where the fixed one loses it, d changes in a way
that matters, and a better d (online, or a learned correction) is worth having. If both
lose skill alike, the structures themselves change, which no displacement can follow.

usage: uv run python analysis/displacement_steadiness.py [--stride 10] [--leads 10]
           [--model logs/l7d23_phase2/pred_p2-g4-ar4.test6.zarr]
"""
import argparse
import time

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
import xarray as xr

from neural_lam.warp import DisplacementEstimator, GridRaster

DS_I = "data/experiment/data/datastore.interior.l7_domain23.zarr"
DS_B = "data/experiment/data/datastore.boundary.l7_domain23.zarr"
VARS = ["qv_2m", "t_2m", "u_10m"]
EST_VARS = ["qv_2m", "u_10m", "v_10m", "t_2m"]  # as the default --advect_vars
ALLVARS = list(dict.fromkeys(VARS + EST_VARS))
BANDS = ["> 6 km", "3-6 km"]
TILE_KM, MARGIN_KM = 20.0, 5.0

p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
p.add_argument("--stride", type=int, default=10, help="every n-th start of the model zarr")
p.add_argument("--leads", type=int, default=10, help="K, steps of 10 min")
p.add_argument("--model", default="logs/l7d23_phase2/pred_p2-g4-ar4.test6.zarr")
p.add_argument("--out", default="logs/l7d23_phase2/displacement_steadiness.csv")
p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
args = p.parse_args()
dev, K = args.device, args.leads

di, db = xr.open_zarr(DS_I), xr.open_zarr(DS_B)
mean = di.state__train__mean.sel(state_feature=ALLVARS).values
std = di.state__train__std.sel(state_feature=ALLVARS).values
iv = [ALLVARS.index(v) for v in VARS]
est_ch = [ALLVARS.index(v) for v in EST_VARS]
n_int = di.sizes["grid_index"]
ll_i = np.rad2deg(np.c_[di.clon.values, di.clat.values])
ll_b = np.rad2deg(np.c_[db.clon.values, db.clat.values])
full = GridRaster(np.r_[ll_i, ll_b], n_int).to(dev)
inner = GridRaster(ll_i, n_int).to(dev)
est = DisplacementEstimator(full).to(dev)

# tiles as analysis/score_phase2.py: 20 km, every 10 km, >= 5 km inside the interior
ny, nx = inner.shape
m = int(round(MARGIN_KM / inner.dx_km))
eroded = -F.max_pool2d(-inner.valid[None, None], 2 * m + 1, 1, m)[0, 0] > 0.5
nt = int(round(TILE_KM / inner.dx_km))
tiles = []
for j in range(0, ny - nt + 1, nt // 2):
    for i in range(0, nx - nt + 1, nt // 2):
        if eroded[j : j + nt, i : i + nt].all():
            jj, ii = np.meshgrid(np.arange(j, j + nt), np.arange(i, i + nt), indexing="ij")
            tiles.append((jj * nx + ii).ravel())
tidx = torch.tensor(np.stack(tiles), device=dev)


def bands(x):
    """x (L, N, V) -> (2, L, V, T, P) anomalies from the tile mean, > 6 km and 3-6 km."""
    r = inner.to_raster(x)
    l6, l3 = inner.lowpass(r, 6.0), inner.lowpass(r, 3.0)
    b = torch.stack([l6, l3 - l6]).flatten(-2)[..., tidx]
    return b - b.mean(-1, keepdim=True)


step = np.timedelta64(10, "m")
pred = xr.open_zarr(args.model).state
L_model = pred.sizes["elapsed_forecast_duration"]
t_last = di.time.values[-1] - K * step
starts = [s for s in pred.start_time.values[:: args.stride] if s <= t_last]
print(f"{len(starts)} forecasts, {K} leads, {len(tiles)} tiles; model {args.model} "
      f"({L_model} leads)", flush=True)


def state_full(t):
    """(1, N_all, len(ALLVARS)) standardized interior + band state at time t."""
    a = di.state.sel(time=t, state_feature=ALLVARS).transpose("grid_index", "state_feature").values
    b = db.forcing.sel(time=t, forcing_feature=ALLVARS).transpose("grid_index", "forcing_feature").values
    return torch.tensor((np.r_[a, b] - mean) / std, dtype=torch.float32, device=dev)[None]


acc = {}


def add(key, val):
    acc[key] = acc.get(key, 0.0) + float(val)


samples = {k: [] for k in ("dd", "pos", "mean_dd")}  # per lead, for medians
t0 = time.perf_counter()
with torch.no_grad():
    for i, s in enumerate(starts):
        X = [state_full(s + j * step) for j in range(-1, K + 1)]  # X[j + 1] = X_{t+j}
        band = [x[:, n_int:] for x in X]
        d = [est(X[j], X[j + 1], channels=est_ch) for j in range(K + 1)]  # d[k] = d_k
        d0 = d[0]
        add(("d0_sq",), (d0 ** 2).sum(-1).mean())
        cum = torch.zeros_like(d0)
        for k in range(1, K + 1):
            cum = cum + d[k]
            diff = (d[k] - d0).norm(dim=-1)[0]
            pos = (cum - k * d0).norm(dim=-1)[0]
            add(("dd_sq", k), (diff ** 2).mean())
            add(("pos_sq", k), (pos ** 2).mean())
            sub = slice(None, None, 64)  # a subsample of cells for the medians
            samples["dd"].append((k, diff[sub].cpu().numpy()))
            samples["pos"].append((k, pos[sub].cpu().numpy()))
            samples["mean_dd"].append((k, float((d[k].mean(1) - d0.mean(1)).norm())))

        # forecasts by moving X_t step by step; the band at each step from the boundary
        def chain(disp_of):
            fields, cur, ds_used = [], X[1][:, :n_int], []
            prev_full = X[0]
            for k in range(1, K + 1):
                cur_full = torch.cat([cur, band[k]], 1)  # state at t+k-1
                dk = disp_of(k, prev_full, cur_full)
                ds_used.append(dk)
                cur = full.warp(cur_full, dk)
                fields.append(cur)
                prev_full = cur_full
            return torch.cat(fields), ds_used

        fc = {
            "persistence": (X[1][:, :n_int].expand(K, -1, -1), None),
            "fixed": chain(lambda k, a, b: d0),
            "online": chain(lambda k, a, b: d0 if k == 1 else est(a, b, channels=est_ch)),
            "oracle d": chain(lambda k, a, b: d[k]),
        }
        # P-G4: d it re-estimates from its own states (band from the boundary)
        f_m = pred.sel(start_time=s, state_feature=ALLVARS).transpose(
            "elapsed_forecast_duration", "grid_index", "state_feature").values
        f_m = torch.tensor((f_m - mean) / std, dtype=torch.float32, device=dev)
        m_full = [X[0], X[1]] + [torch.cat([f_m[k - 1 : k], band[k]], 1) for k in range(1, L_model + 1)]
        d_model = [est(m_full[k - 1], m_full[k], channels=est_ch) for k in range(1, L_model + 1)]
        used = {"fixed": [d0] * K, "online warp": fc["online"][1], "online P-G4": d_model}
        for name, dl in used.items():
            for k, dk in enumerate(dl, start=1):
                add(("est_sq", name, k), ((dk - d[k]) ** 2).sum(-1).mean())
                add(("est_n", name, k), 1)

        truth = torch.cat([X[k + 1][:, :n_int] for k in range(1, K + 1)])[..., iv]
        tb = bands(truth)
        fc_fields = {n: f[..., iv] for n, (f, _) in fc.items()}
        fc_fields["P-G4"] = f_m[..., iv]
        for name, f in fc_fields.items():
            L = f.shape[0]
            fb = bands(f)
            se = ((f - truth[:L]) ** 2).mean(1)  # (L, V)
            ft, ff, tt = ((fb * tb[:, :L]).sum((-1, -2)), (fb * fb).sum((-1, -2)),
                          (tb[:, :L] ** 2).sum((-1, -2)))  # (2, L, V)
            for k in range(L):
                for j, v in enumerate(VARS):
                    add(("se", name, k + 1, v), se[k, j])
                    add(("n", name, k + 1, v), 1)
                    for ib, b in enumerate(BANDS):
                        for x, arr in (("ft", ft), ("ff", ff), ("tt", tt)):
                            add((x, name, k + 1, v, b), arr[ib, k, j])
        if (i + 1) % 10 == 0 or i + 1 == len(starts):
            el = time.perf_counter() - t0
            print(f"  {i + 1}/{len(starts)} forecasts, {el / (i + 1):.1f} s each", flush=True)

# --- results --------------------------------------------------------------------------------
nf = len(starts)
rows = []
rms_d0 = np.sqrt(acc[("d0_sq",)] / nf)
for k in range(1, K + 1):
    dd = np.concatenate([a for kk, a in samples["dd"] if kk == k])
    pos = np.concatenate([a for kk, a in samples["pos"] if kk == k])
    mdd = np.array([a for kk, a in samples["mean_dd"] if kk == k])
    rows += [
        ("steadiness", "", k * 10, "", "median |d_k - d_0| (km/step)", np.median(dd)),
        ("steadiness", "", k * 10, "", "rms |d_k - d_0| / rms |d_0|", np.sqrt(acc[("dd_sq", k)] / nf) / rms_d0),
        ("steadiness", "", k * 10, "", "median |mean d_k - mean d_0| (km/step)", np.median(mdd)),
        ("steadiness", "", k * 10, "", "median position error, fixed d_0 (km)", np.median(pos)),
        ("steadiness", "", k * 10, "", "p90 position error, fixed d_0 (km)", np.percentile(pos, 90)),
    ]
for key, val in acc.items():
    if key[0] == "est_sq":
        _, name, k = key
        rows.append(("d error", name, k * 10, "", "rms |d_used - d_k| (km/step)",
                     np.sqrt(val / acc[("est_n", name, k)])))
    if key[0] == "se":
        _, name, k, v = key
        n = acc[("n", name, k, v)]
        rows.append(("forecast", name, k * 10, v, "rmse", np.sqrt(val / n)))
        for b in BANDS:
            ft, ff, tt = (acc[(x, name, k, v, b)] for x in ("ft", "ff", "tt"))
            rows.append(("forecast", name, k * 10, v, f"rel_rmse {b}", np.sqrt(max(tt - 2 * ft + ff, 0) / tt)))
            rows.append(("forecast", name, k * 10, v, f"std_ratio {b}", np.sqrt(ff / tt)))
df = pd.DataFrame(rows, columns=["part", "run", "lead_min", "var", "metric", "value"])
df.to_csv(args.out, index=False)

pd.set_option("display.width", 220)
pd.set_option("display.max_columns", 40)
print(f"\n{nf} forecasts; rms |d_0| = {rms_d0:.2f} km per 10 min")
print("\n1. steadiness of the truth displacement d_k against d_0")
t = df[df.part == "steadiness"].pivot_table(index="metric", columns="lead_min", values="value", sort=False)
print(t.round(2).to_string())
print("\n2. displacement used at step k against the truth d_k: rms vector error (km per 10 min)")
t = df[df.part == "d error"].pivot_table(index="run", columns="lead_min", values="value", sort=False)
print(t.round(2).to_string())
order = ["persistence", "fixed", "online", "oracle d", "P-G4"]
for metric in ["rmse", "rel_rmse > 6 km", "std_ratio > 6 km", "rel_rmse 3-6 km", "std_ratio 3-6 km"]:
    t = df[(df.part == "forecast") & (df.metric == metric)]
    t = t.pivot_table(index="run", columns=["var", "lead_min"], values="value", sort=False)
    t = t.reindex(order).reindex(columns=sorted(t.columns, key=lambda c: (VARS.index(c[0]), c[1])))
    print(f"\n3. forecasts by moving X_t: {metric}")
    print(t.round(3).to_string())
print(f"\nwritten {args.out}")
