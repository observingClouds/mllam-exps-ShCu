"""
Phase-2 scores of rollout predictions (docs/l7d23_next_experiments.md, 2b and 2c):
whole-field RMSE and scale-band scores per lead, for model runs and reference forecasts.

Two modes:

  real       truth from the interior datastore. References:
               persistence   X_t
               A1            X_t low-passed above 3 km and moved by k * d at lead k, with d
                             estimated from X_{t-1} -> X_t (interior + boundary band) by
                             neural_lam.warp.DisplacementEstimator, kept fixed over the
                             rollout. Truth-free. In the band table also "A1 damped": one
                             factor per lead and variable, fitted on the scored forecasts
                             (optimistic, as the "global a" of advection_oracle_scales.py).
               warp          X_t at all scales moved by k * d (as A1, not low-passed).
  synthetic  truth from SyntheticShiftDataset (seed 0, as the evaluation of the T0 runs):
             X_t low-passed above 3 km and moved by k * d with a known d. Reference:
             persistence (X_t). Also scores by displacement magnitude.

Scores, in units of the training std of each variable:

- RMSE over the interior, all cells ("all") and over "known" cells only: cells whose
  departure point at lead k lies inside the interior + band raster. Real: moved by the
  mean truth 10 m wind over the interior between t and t + k (inflow mask, E0.1).
  Synthetic: moved by k * d; outside, the target keeps the undisplaced value, which no
  model can know.
- Scale bands on the 0.25 km raster of the interior (neural_lam.warp.GridRaster),
  Gaussian low-pass as GridRaster.lowpass: > 6 km, 3-6 km, < 3 km, and > 3 km. Anomalies
  from the tile mean, per 20 km tile; tiles every 10 km (overlapping), at least 5 km
  inside the interior. Relative
  RMSE = RMSE / std of the truth's band, and std ratio = std(forecast band) / std(truth
  band), each pooled over all tiles and forecasts. Synthetic: only tiles whose cells are
  all "known" at that lead, and no < 3 km band (the target has none).
- The multiple s of d (in SHIFT_S) for which X_t > 3 km moved by s * k * d is closest
  (RMSE, known cells) to the forecast: s = 1 means the model executes the shift, s = 0
  that it smooths in place. Synthetic: d is the known shift, and s = 1 is checked to
  reproduce the target. Real: d is the displacement estimated from X_{t-1} -> X_t (as
  for A1), and the truth gets the same fit (row "truth"), as the reference for how far
  structures really move by k * d.

Writes a CSV with all scores (--out) and prints the tables.

usage:
  uv run python analysis/score_phase2.py real logs/l7d23_phase2/pred_p2-g0.test6.zarr \\
      logs/l7d23_phase2/pred_p2-g4.test6.zarr [--stride 10]
  uv run python analysis/score_phase2.py synthetic logs/l7d23_phase2/pred_t0-*.test3.zarr
"""
import argparse
import os
import re
import time

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
import xarray as xr

from neural_lam.warp import DisplacementEstimator, GridRaster

CONFIG = "data/experiment/config/config.l7_domain23.yaml"
DS_I = "data/experiment/data/datastore.interior.l7_domain23.zarr"
DS_B = "data/experiment/data/datastore.boundary.l7_domain23.zarr"
VARS = ["qv_2m", "t_2m", "u_10m"]
EST_VARS = ["qv_2m", "u_10m", "v_10m", "t_2m"]  # as the default --advect_vars
ALLVARS = list(dict.fromkeys(VARS + EST_VARS))
BANDS = ["> 6 km", "3-6 km", "< 3 km", "> 3 km"]
TILE_KM, MARGIN_KM, STEP_S = 20.0, 5.0, 600.0
D_BINS = [3.0, 5.0, 7.0, 9.0]  # km per step, synthetic displacement magnitude
SHIFT_S = np.arange(-1.0, 2.01, 0.25)  # multiples s of d fitted to the forecasts

p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
p.add_argument("mode", choices=["real", "synthetic"])
p.add_argument("preds", nargs="+", help="prediction zarrs (pred_<run>.<tag>.zarr)")
p.add_argument("--stride", type=int, default=10, help="every n-th common start")
p.add_argument("--out", default=None, help="CSV (default logs/l7d23_phase2/scores_<mode>.csv)")
p.add_argument("--synthetic_shift", type=float, nargs=2, default=[3.0, 9.0])
p.add_argument("--synthetic_lowpass_km", type=float, default=3.0)
p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
args = p.parse_args()
dev = args.device
out_csv = args.out or f"logs/l7d23_phase2/scores_{args.mode}.csv"

# --- data and grids -------------------------------------------------------------------
di, db = xr.open_zarr(DS_I), xr.open_zarr(DS_B)
mean = di.state__train__mean.sel(state_feature=ALLVARS).values
std = di.state__train__std.sel(state_feature=ALLVARS).values
iv = [ALLVARS.index(v) for v in VARS]
n_int = di.sizes["grid_index"]
ll_i = np.rad2deg(np.c_[di.clon.values, di.clat.values])
ll_b = np.rad2deg(np.c_[db.clon.values, db.clat.values])

t0 = time.perf_counter()
full = GridRaster(np.r_[ll_i, ll_b], n_int).to(dev)  # warps: interior + band
inner = GridRaster(ll_i, n_int).to(dev)  # scale bands: interior only
est = DisplacementEstimator(full).to(dev)
est_ch = [ALLVARS.index(v) for v in EST_VARS]
print(f"rasters built in {time.perf_counter() - t0:.0f} s on {dev}", flush=True)

# tiles: 20 km squares of the interior raster, all pixels >= MARGIN_KM inside valid ones
ny, nx = inner.shape
m = int(round(MARGIN_KM / inner.dx_km))
eroded = -F.max_pool2d(-inner.valid[None, None], 2 * m + 1, 1, m)[0, 0] > 0.5
nt = int(round(TILE_KM / inner.dx_km))
tiles = []
for j in range(0, ny - nt + 1, nt // 2):  # overlapping tiles, 10 km apart: the
    for i in range(0, nx - nt + 1, nt // 2):  # interior is a parallelogram
        if eroded[j : j + nt, i : i + nt].all():
            jj, ii = np.meshgrid(np.arange(j, j + nt), np.arange(i, i + nt), indexing="ij")
            tiles.append((jj * nx + ii).ravel())
tidx = torch.tensor(np.stack(tiles), device=dev)  # (T, P) flat pixel indices
print(f"{len(tiles)} tiles of {TILE_KM:g} km", flush=True)


def bands(x):
    """x (L, N, V) interior fields -> (4, L, V, T, P) band anomalies from the tile mean."""
    r = inner.to_raster(x)  # (L, V, ny, nx)
    l6, l3 = inner.lowpass(r, 6.0), inner.lowpass(r, 3.0)
    b = torch.stack([l6, l3 - l6, r - l3, l3]).flatten(-2)[..., tidx]
    return b - b.mean(-1, keepdim=True)


def tile_ok(known):
    """known (L, N) bool at interior nodes -> (L, T) tiles whose pixels are all known."""
    r = inner.to_raster(known.float()[..., None])[:, 0].flatten(-2)  # (L, ny*nx)
    return (r[:, tidx] > 0.999).all(-1)


# --- predictions and forecast starts ----------------------------------------------------
names = [re.sub(r"^pred_", "", os.path.basename(f).split(".")[0]) for f in args.preds]
preds = {n: xr.open_zarr(f).state for n, f in zip(names, args.preds)}
starts_all = {n: s.start_time.values for n, s in preds.items()}
common = sorted(set.intersection(*(set(s) for s in starts_all.values())))
starts = np.array(common)[:: args.stride]
L = min(s.sizes["elapsed_forecast_duration"] for s in preds.values())
leads = np.arange(1, L + 1)
lead_td = np.timedelta64(int(STEP_S), "s")
print(f"{len(names)} runs, {len(starts)} forecasts (stride {args.stride}), {L} leads", flush=True)


def load_pred(n, s):
    a = preds[n].sel(start_time=s, state_feature=VARS).isel(elapsed_forecast_duration=slice(0, L))
    a = a.transpose("elapsed_forecast_duration", "grid_index", "state_feature").values
    return torch.tensor((a - mean[iv]) / std[iv], dtype=torch.float32, device=dev)


def state_full(t):
    """(1, N_all, len(ALLVARS)) standardized interior + band state at time t."""
    a = di.state.sel(time=t, state_feature=ALLVARS).transpose("grid_index", "state_feature").values
    b = db.forcing.sel(time=t, forcing_feature=ALLVARS).transpose("grid_index", "forcing_feature").values
    return torch.tensor((np.r_[a, b] - mean) / std, dtype=torch.float32, device=dev)[None]


# --- synthetic truth ----------------------------------------------------------------------
if args.mode == "synthetic":
    from neural_lam.config import load_config_and_datastores
    from neural_lam.weather_dataset import SyntheticShiftDataset, WeatherDataset

    _, ds, dsb = load_config_and_datastores(CONFIG)
    wds = WeatherDataset(ds, dsb, split="test", ar_steps=L, num_past_boundary_steps=2,
                         num_future_boundary_steps=0, standardize=True)
    syn = SyntheticShiftDataset(wds, *args.synthetic_shift,
                                lowpass_km=args.synthetic_lowpass_km, seed=0)
    order = {n: {t: k for k, t in enumerate(s)} for n, s in starts_all.items()}
    ref_order = order[names[0]]
    assert len(syn) == len(ref_order), f"dataset has {len(syn)} samples, zarr {len(ref_order)}"
    sv = [ds.get_vars_names("state").index(v) for v in VARS]

# --- accumulation -------------------------------------------------------------------------
acc = {}  # (name, lead, var, key) -> float


def add(key, val):
    acc[key] = acc.get(key, 0.0) + float(val)


def score(name, f, truth, tb, known, tmask, dbin=None):
    """f, truth (L, N, V); tb truth bands; known (L, N) bool; tmask (L, T) bool."""
    fb = bands(f)
    se = (f - truth) ** 2
    w_t = tmask[None, :, None, :, None].float()  # (1, L, 1, T, 1)
    ft = (fb * tb * w_t).sum((-1, -2))  # (4, L, V)
    ff = (fb * fb * w_t).sum((-1, -2))
    tt = (tb * tb * w_t).sum((-1, -2))
    for k in range(L):
        kn = known[k][:, None].float()
        for j, v in enumerate(VARS):
            key = (name, int(leads[k]), v)
            add(key + ("se_all",), se[k, :, j].mean())
            add(key + ("se_known",), (se[k, :, j] * kn[:, 0]).sum() / kn.sum().clamp(min=1))
            for ib, b in enumerate(BANDS):
                add(key + (f"ft|{b}",), ft[ib, k, j])
                add(key + (f"ff|{b}",), ff[ib, k, j])
                add(key + (f"tt|{b}",), tt[ib, k, j])
            if dbin is not None:
                ib = BANDS.index("> 3 km")
                for part, arr in (("ft", ft), ("ff", ff), ("tt", tt)):
                    add(key + (f"{part}|d{dbin}",), arr[ib, k, j])
    add((name, 0, "", "n"), 1)
    if dbin is not None:
        add((name, 0, "", f"n|d{dbin}"), 1)


zero_r = torch.zeros(1, 1, *full.shape, device=dev)
d_mag = []
t0 = time.perf_counter()
with torch.no_grad():
    for i, s in enumerate(starts):
        if args.mode == "real":
            xm1, x0 = state_full(s - lead_td), state_full(s)
            truth_all = torch.cat([state_full(s + k * lead_td)[:, :n_int] for k in leads])
            truth = truth_all[..., iv]  # (L, N, V)
            disp = est(xm1, x0, channels=est_ch)  # (1, N_int, 2) km per step
            d_mag.append(disp[0].norm(dim=1).median().item())
            # inflow mask: departure point by the mean truth 10 m wind from t to t + k
            u_i, v_i = ALLVARS.index("u_10m"), ALLVARS.index("v_10m")
            wind = torch.cat([x0[:, :n_int], truth_all])[..., [u_i, v_i]]
            wind = wind * torch.tensor(std[[u_i, v_i]], device=dev) + torch.tensor(mean[[u_i, v_i]], device=dev)
            wbar = torch.cumsum(wind.mean(1), 0)[1:] / torch.arange(2, L + 2, device=dev)[:, None]
            known = torch.stack([
                full.warp_raster(zero_r, (k * wbar[k - 1] * STEP_S / 1000).expand(1, n_int, 2))[1][0]
                for k in leads])
            tmask = torch.ones(L, len(tiles), dtype=torch.bool, device=dev)
            r_raw = full.to_raster(x0[..., iv])
            r_low = full.lowpass(r_raw, 3.0)
            here = x0[:, :n_int, iv]
            # X_t > 3 km moved by s * k * d, for each s in SHIFT_S (shift fit)
            cand = torch.stack([
                torch.cat([full.warp_raster(r_low, sc * k * disp)[0] for k in leads])
                for sc in SHIFT_S])  # (S, L, N, V)
            refs = {
                "persistence": here[0].expand(L, -1, -1),
                "A1": torch.cat([full.warp_raster(r_low, k * disp)[0] for k in leads]),
                "warp": torch.cat([full.warp_raster(r_raw, k * disp, here)[0] for k in leads]),
            }
            dbin = None
        else:
            idx = ref_order[s]
            smp = syn[idx]
            truth = smp["target_states"][:L, :, sv].to(dev)
            x0 = smp["init_states"][1][:, sv].to(dev)
            if i == 0:  # zarr order == dataset order: S_0 is X_t of this start
                xt = di.state.sel(time=s, state_feature=VARS).transpose("grid_index", "state_feature").values
                err = np.abs((xt - mean[iv]) / std[iv] - x0.cpu().numpy()).max()
                assert err < 1e-3, f"start {s} does not match sample {idx} ({err})"
            d = torch.tensor(syn.displacement(idx), dtype=torch.float32, device=dev)
            d_mag.append(float(d.norm()))
            # X_t (interior + band) low-passed and moved by s * k * d, for each s in SHIFT_S
            r_low = full.lowpass(full.to_raster(state_full(s)[..., iv]), args.synthetic_lowpass_km)
            cand = torch.stack([
                torch.cat([full.warp_raster(r_low, (sc * k * d).expand(1, n_int, 2))[0] for k in leads])
                for sc in SHIFT_S])  # (S, L, N, V)
            if i == 0:  # the exact shift (s = 1) reproduces the target
                err = (cand[list(SHIFT_S).index(1.0)] - truth).abs().max().item()
                assert err < 1e-3, f"exact shift differs from the synthetic target by {err}"
                print(f"check: exact shift = synthetic target (max diff {err:.1e})", flush=True)
            known = torch.stack([full.warp_raster(zero_r, (k * d).expand(1, n_int, 2))[1][0]
                                 for k in leads])
            tmask = tile_ok(known)
            refs = {"persistence": x0[None].expand(L, -1, -1)}
            dbin = int(np.clip(np.digitize(d_mag[-1], D_BINS) - 1, 0, len(D_BINS) - 2))
        tb = bands(truth)

        def shift_fit(n, f):  # which shift explains the field, known cells
            kn = known.float()[None, :, :, None]
            se = (((f[None] - cand) ** 2) * kn).sum(2) / kn.sum(2)  # (S, L, V)
            for js in range(len(SHIFT_S)):
                for k in range(L):
                    for j, v in enumerate(VARS):
                        add((n, int(leads[k]), v, f"shift|{js}"), se[js, k, j])

        if args.mode == "real":
            shift_fit("truth", truth)
            add(("truth", 0, "", "n"), 1)
        for n, f in refs.items():
            score(n, f, truth, tb, known, tmask, dbin)
        for n in names:
            f = load_pred(n, s)
            score(n, f, truth, tb, known, tmask, dbin)
            shift_fit(n, f)
        if (i + 1) % 10 == 0 or i + 1 == len(starts):
            el = time.perf_counter() - t0
            print(f"  {i + 1}/{len(starts)} forecasts, {el / (i + 1):.1f} s each", flush=True)

# --- results ------------------------------------------------------------------------------
rows = []
runs = list(dict.fromkeys(k[0] for k in acc))
for n in runs:
    nf = acc[(n, 0, "", "n")]
    for k in leads:
        for v in VARS:
            key = (n, int(k), v)
            for msk in ("all", "known") if key + ("se_all",) in acc else ():
                rows.append((n, k * 10, v, "rmse", msk, np.sqrt(acc[key + (f"se_{msk}",)] / nf)))
            groups = [(b, b) for b in BANDS] + [(f"d{q}", f"|d| {D_BINS[q]:g}-{D_BINS[q + 1]:g} km")
                                                for q in range(len(D_BINS) - 1)]
            a3 = None
            for g, label in groups:
                if key + (f"tt|{g}",) not in acc:
                    continue
                ft, ff, tt = (acc[key + (f"{x}|{g}",)] for x in ("ft", "ff", "tt"))
                if tt <= 0:
                    continue
                rows.append((n, k * 10, v, "rel_rmse", label, np.sqrt(max(tt - 2 * ft + ff, 0) / tt)))
                rows.append((n, k * 10, v, "std_ratio", label, np.sqrt(ff / tt)))
                if n == "A1" and g == "> 3 km":
                    a3 = ft / ff
            if a3 is not None:  # A1 damped: one factor per lead and variable
                for b in BANDS:
                    ft, ff, tt = (acc[key + (f"{x}|{b}",)] for x in ("ft", "ff", "tt"))
                    if b != "< 3 km":
                        rows.append(("A1 damped", k * 10, v, "rel_rmse", b,
                                     np.sqrt(max(tt - 2 * a3 * ft + a3 * a3 * ff, 0) / tt)))
                        rows.append(("A1 damped", k * 10, v, "std_ratio", b, a3 * np.sqrt(ff / tt)))
                rows.append(("A1 damped", k * 10, v, "factor", "> 3 km", a3))
            if key + ("shift|0",) in acc:
                e = np.sqrt([acc[key + (f"shift|{js}",)] / nf for js in range(len(SHIFT_S))])
                for js, sc in enumerate(SHIFT_S):
                    rows.append((n, k * 10, v, "shift_rmse", f"s={sc:+.2f}", e[js]))
                rows.append((n, k * 10, v, "best_s", "known", SHIFT_S[e.argmin()]))
df = pd.DataFrame(rows, columns=["run", "lead_min", "var", "metric", "subset", "value"])
os.makedirs(os.path.dirname(out_csv) or ".", exist_ok=True)
df.to_csv(out_csv, index=False)

dm = np.array(d_mag)
print(f"\n{args.mode}: {len(starts)} forecasts, {len(tiles)} tiles; "
      f"{'median |d| per forecast' if args.mode == 'real' else '|d|'} (km / 10 min): "
      f"median {np.median(dm):.1f}, p10 {np.percentile(dm, 10):.1f}, p90 {np.percentile(dm, 90):.1f}")
order_runs = list(dict.fromkeys(["persistence", "A1", "A1 damped", "warp", "truth"] + names))
order_runs = [r for r in order_runs if r in set(df.run)]
show = [10, 30, 60] if L >= 6 else list(leads * 10)
pd.set_option("display.width", 200)
pd.set_option("display.max_columns", 30)


def table(metric, subsets, title):
    t = df[(df.metric == metric) & df.subset.isin(subsets) & df.lead_min.isin(show)]
    t = t.pivot_table(index="run", columns=["var", "lead_min", "subset"], values="value", sort=False)
    t = t.reindex([r for r in order_runs if r in t.index])
    t = t.reindex(columns=pd.MultiIndex.from_tuples(
        sorted(t.columns, key=lambda c: (VARS.index(c[0]), c[1], subsets.index(c[2])))))
    print(f"\n{title}")
    print(t.round(3).to_string())


table("rmse", ["all", "known"], "RMSE (training std), interior: all cells / known cells")
for b in ([b for b in BANDS if b != "< 3 km"] if args.mode == "synthetic" else BANDS):
    table("rel_rmse", [b], f"relative RMSE, band {b}")
    table("std_ratio", [b], f"std ratio, band {b}")
if args.mode == "synthetic":
    dl = [f"|d| {D_BINS[q]:g}-{D_BINS[q + 1]:g} km" for q in range(len(D_BINS) - 1)]
    table("rel_rmse", dl, "relative RMSE > 3 km by displacement magnitude")
table("best_s", ["known"], "best multiple s of the displacement: the forecast is closest "
      "to X_t > 3 km moved by s * k * d (synthetic 1: the target; 0: smoothed in place)")
table("shift_rmse", ["s=+0.00", "s=+0.50", "s=+1.00"],
      "RMSE to X_t > 3 km moved by s * k * d, s = 0, 0.5 and 1")
print(f"\nwritten {out_csv}")
