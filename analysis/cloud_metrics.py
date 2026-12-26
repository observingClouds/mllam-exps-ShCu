"""
Metrics for all-or-nothing fields (docs/l7d23_next_experiments.md, 2o): cloud water
tqc_dia and rain rate rain_gsp_rate, whose scheme gives either 0 or a value, never a
fraction. For rollout predictions on l7_domain23 and references made from X_t:

  persistence      X_t
  warp             X_t moved by k * d in one step (as coldpool_metrics.py)
  warp_iter        k successive moves by d, each from the previous warped state, with the
                   true boundary band at each step: what the model's raster warp
                   (--advect online) does to a field it does not change
  warp_iter_mask   as warp_iter, but the mask (x > threshold) and the amount are warped
                   separately: the mask is thresholded at 0.5 after each move, the amount
                   is the warped field divided by the warped mask (the mean in-cloud value)
  warp_iter_nn     as warp_iter with nearest-neighbour instead of linear interpolation
                   (the value of the cell nearest to the departure point)

d is estimated from X_{t-1} -> X_t as in score_phase2.py (DisplacementEstimator, from
qv_2m, u_10m, v_10m, t_2m). --no_refs skips the references.

Per run, lead and variable, on the interior cells (physical units):
  frac_neg, frac_zero, frac_small  fractions of cells < 0, exactly 0, and 0 < x <= threshold
  cover                            fraction of cells above the threshold; cover_bias = cover
                                   / the truth's cover at the same lead
  q50, q90, q99, max               quantiles of the values above the threshold, pooled over
                                   forecasts; max: mean over forecasts of the domain maximum
  hit, far                         cell hit rate and false-alarm ratio of the mask
  fss_<s>km                        fractions skill score of the mask in s x s km windows,
                                   on a nearest-cell raster (0.25 km; the mask stays 0/1),
                                   over pixels whose window lies inside the interior

usage:
  PYTHONPATH=<neural-lam> uv run python analysis/cloud_metrics.py \\
      logs/l7d23_phase2/pred_p2-ewi-ar4.test6.zarr [--stride 10] [--out ...]
  (no predictions: references only)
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
from scipy.spatial import cKDTree

from neural_lam.warp import DisplacementEstimator, GridRaster

DS_I = "data/experiment/data/datastore.interior.l7_domain23.zarr"
DS_B = "data/experiment/data/datastore.boundary.l7_domain23.zarr"
CVARS = {"tqc_dia": 1e-3, "rain_gsp_rate": 2.8e-5}  # thresholds: kg m-2; kg m-2 s-1 (0.1 mm/h)
EST_VARS = ["qv_2m", "u_10m", "v_10m", "t_2m"]
ALLVARS = list(CVARS) + EST_VARS
FSS_KM = [0.5, 2.0, 8.0]
QS = [50, 90, 99]
NBIN = 4000

p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
p.add_argument("preds", nargs="*", help="prediction zarrs (pred_<run>.<tag>.zarr)")
p.add_argument("--stride", type=int, default=10, help="every n-th common start")
p.add_argument("--leads", type=int, default=6, help="number of lead steps")
p.add_argument("--no_refs", action="store_true", help="skip the persistence and warp references")
p.add_argument("--out", default="logs/l7d23_phase2/cloud_metrics.csv")
p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
args = p.parse_args()
dev = args.device

di, db = xr.open_zarr(DS_I), xr.open_zarr(DS_B)
mean = torch.tensor(di.state__train__mean.sel(state_feature=ALLVARS).values, device=dev, dtype=torch.float32)
std = torch.tensor(di.state__train__std.sel(state_feature=ALLVARS).values, device=dev, dtype=torch.float32)
n_int = di.sizes["grid_index"]
ll_i = np.rad2deg(np.c_[di.clon.values, di.clat.values])
ll_b = np.rad2deg(np.c_[db.clon.values, db.clat.values])
t0 = time.perf_counter()
full = GridRaster(np.r_[ll_i, ll_b], n_int).to(dev)
est = DisplacementEstimator(full).to(dev)
est_ch = [ALLVARS.index(v) for v in EST_VARS]
cv = [ALLVARS.index(v) for v in CVARS]
thr = torch.tensor(list(CVARS.values()), device=dev)
node_xy = full.node_xy.cpu().numpy()
tree_all = cKDTree(node_xy)

# nearest-cell raster of the interior (for the FSS): pixel -> nearest interior cell
inner = GridRaster(ll_i, n_int)
ny, nx = inner.shape
dx = inner.dx_km
x0, y0 = inner.origin
px, py = np.meshgrid(x0 + dx * np.arange(nx), y0 + dx * np.arange(ny))
_, pix_cell = cKDTree(inner.node_xy.numpy()).query(np.c_[px.ravel(), py.ravel()])
pix_cell = torch.tensor(pix_cell, device=dev)
valid = inner.valid.to(dev) > 0.5
fss_k = [max(1, int(round(s / dx))) for s in FSS_KM]


def fss_region(k):
    """pixels whose k x k window (centred) lies inside the valid raster"""
    m = F.avg_pool2d(valid.float()[None, None], k, 1, k // 2, count_include_pad=True)[0, 0]
    return (m[:ny, :nx] > 0.999) & valid


fss_reg = [fss_region(k) for k in fss_k]
print(f"rasters built in {time.perf_counter() - t0:.0f} s; FSS windows {fss_k} px", flush=True)

# --- predictions --------------------------------------------------------------------------
preds, names = {}, []
for path in args.preds:
    name = re.sub(r"^pred_", "", os.path.basename(path).split(".")[0])
    preds[name] = xr.open_zarr(path)
    names.append(name)
times = set(di.time.values)
lead_td = np.timedelta64(600, "s")
L = args.leads
if names:
    common = sorted(set.intersection(*[set(preds[n].start_time.values) for n in names]))
else:
    test = di.splits.sel(split_name="test").values
    t_all = di.time.sel(time=slice(test[0], test[1])).values
    common = list(t_all[:: 1])
starts = [s for s in common
          if s - lead_td in times and all(s + k * lead_td in times for k in range(L + 1))][:: args.stride]
print(f"{len(names)} runs, {len(starts)} forecasts (stride {args.stride}), {L} leads", flush=True)


def state_full(t):
    a = di.state.sel(time=t, state_feature=ALLVARS).transpose("grid_index", "state_feature").values
    b = db.forcing.sel(time=t, forcing_feature=ALLVARS).transpose("grid_index", "forcing_feature").values
    return torch.tensor(np.r_[a, b], dtype=torch.float32, device=dev)[None]


def load_pred(n, s):
    a = preds[n].state.sel(start_time=s, state_feature=list(CVARS)).isel(elapsed_forecast_duration=slice(0, L))
    return torch.tensor(a.transpose("elapsed_forecast_duration", "grid_index", "state_feature").values,
                        dtype=torch.float32, device=dev)


# --- warps --------------------------------------------------------------------------------
def warp_lin(f_full, disp):
    """(1, N_all, C) -> (1, n_int, C), bilinear raster warp by disp (1, n_int, 2) km"""
    r = full.to_raster(f_full)
    return full.warp_raster(r, disp, f_full[:, :n_int])[0]


def warp_nn(f_full, disp):
    dep = node_xy[:n_int] - disp[0].cpu().numpy()
    _, idx = tree_all.query(dep)
    return f_full[:, torch.tensor(idx, device=dev)]


def warp_mask(f_full, disp):
    m = (f_full > thr).float()
    wf = warp_lin(f_full, disp)
    wm = warp_lin(m, disp)
    amount = wf / wm.clamp(min=1e-6)
    return torch.where(wm >= 0.5, amount, torch.zeros_like(wf))


# --- accumulation -------------------------------------------------------------------------
acc = {}
hists = {}
edges = {v: np.logspace(np.log10(t), np.log10(t) + 5, NBIN + 1) for v, t in CVARS.items()}


def add(key, val):
    acc[key] = acc.get(key, 0.0) + float(val)


def masks_raster(f):
    """(L+1, n_int, C) -> (L+1, C, ny, nx) 0/1 masks on the nearest-cell raster"""
    m = (f > thr).float()[:, pix_cell]  # (L+1, P, C)
    return m.permute(0, 2, 1).reshape(f.shape[0], len(CVARS), ny, nx)


def fractions(mr, k):
    out = F.avg_pool2d(mr, k, 1, k // 2, count_include_pad=False)
    return out[..., :ny, :nx]


truth_frac = {}


def score(name, f, truth=None):
    """f: (L+1, n_int, C) physical"""
    mask = f > thr
    mr = masks_raster(f)
    for ci, v in enumerate(CVARS):
        for k in range(f.shape[0]):
            x = f[k, :, ci]
            add((name, k, v, "frac_neg"), (x < 0).float().mean())
            add((name, k, v, "frac_zero"), (x == 0).float().mean())
            add((name, k, v, "frac_small"), ((x > 0) & (x <= thr[ci])).float().mean())
            add((name, k, v, "cover"), mask[k, :, ci].float().mean())
            add((name, k, v, "max"), x.max())
            h, _ = np.histogram(x[mask[k, :, ci]].cpu().numpy(), bins=edges[v])
            hists[(name, k, v)] = hists.get((name, k, v), 0) + h
            if truth is not None:
                mt = truth[k, :, ci] > thr[ci]
                mf = mask[k, :, ci]
                add((name, k, v, "hit_n"), (mf & mt).sum())
                add((name, k, v, "t_n"), mt.sum())
                add((name, k, v, "f_n"), mf.sum())
    for j, kk in enumerate(fss_k):
        fr = fractions(mr, kk)
        if truth is None:
            truth_frac[j] = fr
            continue
        ft = truth_frac[j]
        reg = fss_reg[j]
        for ci, v in enumerate(CVARS):
            for k in range(f.shape[0]):
                a, b = fr[k, ci][reg], ft[k, ci][reg]
                add((name, k, v, f"fss_num_{j}"), ((a - b) ** 2).sum())
                add((name, k, v, f"fss_den_{j}"), (a**2).sum() + (b**2).sum())
    add((name, 0, "-", "n"), 1)


t0 = time.perf_counter()
with torch.no_grad():
    for i, s in enumerate(starts):
        xs = [state_full(s + k * lead_td) for k in range(-1, L + 1)]
        xm1, x0_ = xs[0], xs[1]
        disp = est((xm1 - mean) / std, (x0_ - mean) / std, channels=est_ch)
        truth = torch.cat([x[:, :n_int][..., cv] for x in xs[1:]])  # (L+1, n_int, C)
        score("truth", truth)
        here = x0_[:, :n_int][..., cv]
        fields = {}
        if not args.no_refs:
            fields["persistence"] = here[0].expand(L + 1, -1, -1)
            fields["warp"] = torch.cat([here] + [warp_lin(x0_[..., cv], k * disp) for k in range(1, L + 1)])
            for nm, fn in [("warp_iter", warp_lin), ("warp_iter_mask", warp_mask), ("warp_iter_nn", warp_nn)]:
                cur, out = x0_[..., cv], [here]
                for k in range(1, L + 1):
                    w = fn(cur, disp)
                    out.append(w)
                    cur = torch.cat([w, xs[k + 1][:, n_int:][..., cv]], dim=1)  # true band at step k
                fields[nm] = torch.cat(out)
        for n in names:
            fields[n] = torch.cat([here, load_pred(n, s)])
        for n, f in fields.items():
            score(n, f, truth)
        if (i + 1) % 10 == 0 or i + 1 == len(starts):
            el = time.perf_counter() - t0
            print(f"  {i + 1}/{len(starts)} forecasts, {el / (i + 1):.1f} s each", flush=True)

# --- results ------------------------------------------------------------------------------
nf = acc[("truth", 0, "-", "n")]
runs = ["truth"] + ([] if args.no_refs else ["persistence", "warp", "warp_iter", "warp_iter_mask", "warp_iter_nn"]) + names
rows = []
for r in runs:
    for k in range(L + 1):
        for v in CVARS:
            g = lambda m: acc.get((r, k, v, m), np.nan)
            vals = {m: g(m) / nf for m in ["frac_neg", "frac_zero", "frac_small", "cover", "max"]}
            vals["cover_bias"] = g("cover") / acc[("truth", k, v, "cover")]
            h = hists[(r, k, v)]
            cdf = np.cumsum(h) / max(h.sum(), 1)
            for q in QS:
                vals[f"q{q}"] = float(edges[v][1:][np.searchsorted(cdf, q / 100)]) if h.sum() else np.nan
            if r != "truth":
                vals["hit"] = g("hit_n") / max(g("t_n"), 1)
                vals["far"] = 1 - g("hit_n") / max(g("f_n"), 1)
                for j, s in enumerate(FSS_KM):
                    vals[f"fss_{s:g}km"] = 1 - g(f"fss_num_{j}") / max(g(f"fss_den_{j}"), 1e-12)
            for m, val in vals.items():
                rows.append(dict(run=r, lead_min=10 * k, var=v, metric=m, value=val))
df = pd.DataFrame(rows)
os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
df.to_csv(args.out, index=False)
pd.set_option("display.width", 250)
for v in CVARS:
    for leads, metrics in [([10, 30, 60], ["frac_neg", "frac_zero", "frac_small", "cover_bias", "q50", "q99", "max"]),
                           ([10, 30, 60], ["hit", "far"] + [f"fss_{s:g}km" for s in FSS_KM])]:
        x = df[(df["var"] == v) & df.lead_min.isin(leads) & df.metric.isin(metrics)]
        t = x.pivot_table(index="run", columns=["metric", "lead_min"], values="value", sort=False)
        t = t.reindex(columns=metrics, level=0)
        print(f"\n{v} (threshold {CVARS[v]:g})")
        print(t.reindex(runs).to_string(float_format=lambda a: f"{a:.3g}"))
print(f"\nwritten {args.out}")
