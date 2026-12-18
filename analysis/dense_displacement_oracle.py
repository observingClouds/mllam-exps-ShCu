"""
Dense displacement oracle (docs/l7d23_next_experiments.md, phase 2, after A2): how much
of the forecast error could moving X_t remove if the displacement field were finer than
the 20 km tiles of the estimator of --advect?

A2 showed that the true tile-scale displacement d_k at every step gains only about 4 %
at +60 min over keeping d_0. That oracle can't represent motion below about 10 km, such
as the divergent outflow of a cold pool. Here the displacement of each step is fitted
to the truth with a finer field:

  For each truth pair X_{t+k-1} -> X_{t+k} (interior + band), a displacement field D_k
  is parameterized on a regular control grid of spacing c km (bilinear between control
  points) and fitted by gradient descent through the differentiable warp
  (GridRaster.warp_raster), minimizing the MSE of the warped X_{t+k-1} against X_{t+k}
  over the interior, on the --advect variables (qv_2m u_10m v_10m t_2m), both
  low-passed (3 km for c >= 10 km, 1.5 km below). It starts from the tile estimate d_k
  of A2 and refines coarse to fine: c = 20, 10, 5, 2.5 km, each stage starting from the
  previous.

The fitted D_k^c then drive forecasts made only by moving X_t step by step (unfiltered
fields, band from the boundary data at each step), as the "oracle d" chain of A2. With
c = 20 km this is close to that oracle; finer c shows what finer, divergent motion is
worth. These are upper bounds: D_k uses the truth, and a fine field can also deform
structures (stretch, squeeze) in ways that mimic growth and decay, so at c = 2.5 km part
of the gain may not be transport. Two checks:

- "dense c, fixed D_0": D_0^c fitted the same way to X_{t-1} -> X_t, which a forecast
  knows at its start, and kept over the rollout (the dense counterpart of
  --advect fixed; truth-free).
- --fit_vars: fit on a subset of the variables and score the others, e.g. without
  t_2m. A gain on a variable the fit did not see is motion that the variables share,
  not a deformation fitted to each.

Scores as analysis/displacement_steadiness.py: interior RMSE in training std, and
relative RMSE and std ratio of the > 6 km and 3-6 km bands on 20 km tiles. Also the
fit itself: the one-step RMSE of the low-passed fields the fit minimizes, and the RMS
of D_k^c - d_k (how much finer motion the fit finds).

usage: uv run python analysis/dense_displacement_oracle.py [--stride 10] [--leads 6]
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
p.add_argument("--stride", type=int, default=10, help="every n-th start (as A2)")
p.add_argument("--leads", type=int, default=6, help="K, steps of 10 min")
p.add_argument("--controls", type=float, nargs="+", default=[20.0, 10.0, 5.0, 2.5],
               help="control grid spacings in km, coarse to fine")
p.add_argument("--iters", type=int, default=150, help="Adam iterations per stage")
p.add_argument("--fit_vars", nargs="+", default=EST_VARS,
               help="variables the displacement is fitted on (default: the --advect ones)")
p.add_argument("--lr", type=float, default=0.05, help="Adam learning rate, km")
p.add_argument("--model", default="logs/l7d23_phase2/pred_p2-g4-ar4.test6.zarr",
               help="only for the start times (the A2 forecasts)")
p.add_argument("--out", default="logs/l7d23_phase2/dense_displacement_oracle.csv")
p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
args = p.parse_args()
dev, K = args.device, args.leads

di, db = xr.open_zarr(DS_I), xr.open_zarr(DS_B)
mean = di.state__train__mean.sel(state_feature=ALLVARS).values
std = di.state__train__std.sel(state_feature=ALLVARS).values
iv = [ALLVARS.index(v) for v in VARS]
est_ch = [ALLVARS.index(v) for v in EST_VARS]
assert set(args.fit_vars) <= set(ALLVARS), f"--fit_vars must be among {ALLVARS}"
fit_ch = [ALLVARS.index(v) for v in args.fit_vars]
n_int = di.sizes["grid_index"]
ll_i = np.rad2deg(np.c_[di.clon.values, di.clat.values])
ll_b = np.rad2deg(np.c_[db.clon.values, db.clat.values])
full = GridRaster(np.r_[ll_i, ll_b], n_int).to(dev)
inner = GridRaster(ll_i, n_int).to(dev)
est = DisplacementEstimator(full).to(dev)
xy_int = full.interior_xy  # (n_int, 2) km, frame of the full raster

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


# control grids over the interior bounding box, and where the interior nodes lie on them
lo, hi = xy_int.min(0).values, xy_int.max(0).values


def control_grid(c):
    n = [max(2, int(np.ceil(float(hi[a] - lo[a]) / c)) + 1) for a in (0, 1)]
    span = torch.tensor([(n[0] - 1) * c, (n[1] - 1) * c], device=dev)
    start = (lo + hi) / 2 - span / 2
    g = (xy_int - start) / span * 2 - 1  # [-1, 1], x then y as grid_sample wants
    return (n[1], n[0]), g[None, :, None]  # (Gy, Gx), (1, n_int, 1, 2)


grids = {c: control_grid(c) for c in args.controls}


def at_nodes(field, grid):
    """(B, 2, Gy, Gx) control values -> (B, n_int, 2) at the interior nodes."""
    out = F.grid_sample(field, grid.expand(field.shape[0], -1, -1, -1), mode="bilinear",
                        padding_mode="border", align_corners=True)
    return out[..., 0].permute(0, 2, 1)


def fit(prev_full, cur_int, d_init):
    """
    Displacement fields D^c (B, n_int, 2) for every control spacing c, fitted so that
    prev_full (B, N_all, C) warped by D^c matches cur_int (B, n_int, C), low-passed.
    Returns {c: D^c} and {c: one-step RMSE of the low-passed fields}.
    """
    r_prev = full.to_raster(prev_full)
    r_cur = full.to_raster(torch.cat([cur_int, prev_full[:, n_int:]], 1))
    targets, sources = {}, {}
    out, loss_at = {}, {}
    base = d_init.detach()
    for c in args.controls:
        lp = 3.0 if c >= 10 else 1.5
        if lp not in sources:
            sources[lp] = full.lowpass(r_prev, lp)
            targets[lp] = full.sample(full.lowpass(r_cur, lp),
                                      xy_int[None].expand(r_cur.shape[0], -1, -1))
        (gy, gx), grid = grids[c]
        delta = torch.zeros(base.shape[0], 2, gy, gx, device=dev, requires_grad=True)
        opt = torch.optim.Adam([delta], lr=args.lr)
        for _ in range(args.iters):
            disp = base + at_nodes(delta, grid)
            warped, _ = full.warp_raster(sources[lp], disp)
            loss = ((warped - targets[lp]) ** 2).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
        with torch.no_grad():
            base = base + at_nodes(delta, grid)
            warped, _ = full.warp_raster(sources[lp], base)
            loss_at[c] = ((warped - targets[lp]) ** 2).mean((1, 2)).sqrt()  # (B,)
        out[c] = base.detach().clone()
    return out, loss_at


step = np.timedelta64(10, "m")
starts_all = xr.open_zarr(args.model).start_time.values
t_last = di.time.values[-1] - K * step
starts = [s for s in starts_all[:: args.stride] if s <= t_last]
print(f"{len(starts)} forecasts, {K} leads, {len(tiles)} tiles, controls "
      f"{args.controls} km, {args.iters} iterations per stage, fitted on "
      f"{args.fit_vars}", flush=True)


def state_full(t):
    """(1, N_all, len(ALLVARS)) standardized interior + band state at time t."""
    a = di.state.sel(time=t, state_feature=ALLVARS).transpose("grid_index", "state_feature").values
    b = db.forcing.sel(time=t, forcing_feature=ALLVARS).transpose("grid_index", "forcing_feature").values
    return torch.tensor((np.r_[a, b] - mean) / std, dtype=torch.float32, device=dev)[None]


acc = {}


def add(key, val):
    acc[key] = acc.get(key, 0.0) + float(val)


t0 = time.perf_counter()
for i, s in enumerate(starts):
    with torch.no_grad():
        X = [state_full(s + j * step) for j in range(-1, K + 1)]  # X[j + 1] = X_{t+j}
        band = [x[:, n_int:] for x in X]
        d = [est(X[j], X[j + 1], channels=est_ch) for j in range(K + 1)]  # d[k] = d_k
    # fit all steps of this forecast in one batch: X_{t+k-1} -> X_{t+k}, k = 0..K
    # (k = 0 is X_{t-1} -> X_t, known at the start); dense[c][k] is D_k^c
    prev_a = torch.cat([X[k] for k in range(K + 1)])[..., fit_ch]
    cur_a = torch.cat([X[k + 1][:, :n_int] for k in range(K + 1)])[..., fit_ch]
    with torch.enable_grad():
        dense, loss_a = fit(prev_a, cur_a, torch.cat(d))
    # the fit diagnostics are for k = 1..K
    prev_b, cur_b, d_b = prev_a[1:], cur_a[1:], torch.cat(d[1:])
    loss_at = {c: v[1:] for c, v in loss_a.items()}
    with torch.no_grad():
        # the fit objective for the tile-scale d_k (the A2 oracle) and for no motion
        for name, disp in (("tile d_k", d_b), ("no motion", torch.zeros_like(d_b))):
            for lp in sorted({3.0 if c >= 10 else 1.5 for c in args.controls}):
                src = full.lowpass(full.to_raster(prev_b), lp)
                tgt = full.sample(full.lowpass(full.to_raster(torch.cat([cur_b, prev_b[:, n_int:]], 1)), lp),
                                  xy_int[None].expand(K, -1, -1))
                w, _ = full.warp_raster(src, disp)
                se = ((w - tgt) ** 2).mean((1, 2))
                for k in range(K):
                    add(("fit_se", name, lp, k + 1), se[k])
        for c in args.controls:
            lp = 3.0 if c >= 10 else 1.5
            for k in range(K):
                add(("fit_se", f"dense {c:g} km", lp, k + 1), loss_at[c][k] ** 2)
                diff = dense[c][k + 1] - d_b[k]
                add(("dd_sq", c, k + 1), (diff ** 2).sum(-1).mean())
        add(("d_sq",), (d_b ** 2).sum(-1).mean())

        def chain(disp_of):
            fields, cur = [], X[1][:, :n_int]
            for k in range(1, K + 1):
                cur_full = torch.cat([cur, band[k]], 1)  # state at t+k-1
                cur = full.warp(cur_full, disp_of(k))
                fields.append(cur)
            return torch.cat(fields)

        fc = {
            "persistence": X[1][:, :n_int].expand(K, -1, -1),
            "fixed d_0": chain(lambda k: d[0]),
            "tile d_k (A2 oracle)": chain(lambda k: d[k]),
        }
        for c in args.controls:
            fc[f"dense {c:g} km"] = chain(lambda k, c=c: dense[c][k : k + 1])
        for c in args.controls:
            fc[f"dense {c:g} km, fixed D_0"] = chain(lambda k, c=c: dense[c][:1])

        truth = torch.cat([X[k + 1][:, :n_int] for k in range(1, K + 1)])[..., iv]
        tb = bands(truth)
        for name, f in fc.items():
            f = f[..., iv]
            fb = bands(f)
            se = ((f - truth) ** 2).mean(1)  # (K, V)
            ft, ff, tt = ((fb * tb).sum((-1, -2)), (fb * fb).sum((-1, -2)),
                          (tb ** 2).sum((-1, -2)))  # (2, K, V)
            for k in range(K):
                for j, v in enumerate(VARS):
                    add(("se", name, k + 1, v), se[k, j])
                    for ib, b in enumerate(BANDS):
                        for x, arr in (("ft", ft), ("ff", ff), ("tt", tt)):
                            add((x, name, k + 1, v, b), arr[ib, k, j])
    if (i + 1) % 10 == 0 or i + 1 == len(starts):
        el = time.perf_counter() - t0
        print(f"  {i + 1}/{len(starts)} forecasts, {el / (i + 1):.1f} s each", flush=True)

# --- results --------------------------------------------------------------------------------
nf = len(starts)
rows = []
rms_d = np.sqrt(acc[("d_sq",)] / nf)
for key, val in acc.items():
    if key[0] == "fit_se":
        _, name, lp, k = key
        rows.append(("fit", name, k * 10, "", f"one-step rmse, low-passed {lp:g} km", np.sqrt(val / nf)))
    if key[0] == "dd_sq":
        _, c, k = key
        rows.append(("fit", f"dense {c:g} km", k * 10, "", "rms |D - d_k| (km/step)", np.sqrt(val / nf)))
    if key[0] == "se":
        _, name, k, v = key
        rows.append(("forecast", name, k * 10, v, "rmse", np.sqrt(val / nf)))
        for b in BANDS:
            ft, ff, tt = (acc[(x, name, k, v, b)] for x in ("ft", "ff", "tt"))
            rows.append(("forecast", name, k * 10, v, f"rel_rmse {b}", np.sqrt(max(tt - 2 * ft + ff, 0) / tt)))
            rows.append(("forecast", name, k * 10, v, f"std_ratio {b}", np.sqrt(ff / tt)))
df = pd.DataFrame(rows, columns=["part", "run", "lead_min", "var", "metric", "value"])
df.to_csv(args.out, index=False)

pd.set_option("display.width", 220)
pd.set_option("display.max_columns", 40)
print(f"\n{nf} forecasts; rms |d_k| = {rms_d:.2f} km per 10 min")
print(f"\n1. the fit: one-step RMSE of the low-passed {args.fit_vars} (std units), and how far "
      "the dense field is from the tile d_k")
t = df[df.part == "fit"].pivot_table(index=["metric", "run"], columns="lead_min", values="value", sort=False)
print(t.round(3).to_string())
order = (["persistence", "fixed d_0", "tile d_k (A2 oracle)"]
         + [f"dense {c:g} km" for c in args.controls]
         + [f"dense {c:g} km, fixed D_0" for c in args.controls])
for metric in ["rmse", "rel_rmse > 6 km", "std_ratio > 6 km", "rel_rmse 3-6 km", "std_ratio 3-6 km"]:
    t = df[(df.part == "forecast") & (df.metric == metric)]
    t = t.pivot_table(index="run", columns=["var", "lead_min"], values="value", sort=False)
    t = t.reindex(order).reindex(columns=sorted(t.columns, key=lambda c: (VARS.index(c[0]), c[1])))
    print(f"\n2. forecasts by moving X_t: {metric}")
    print(t.round(3).to_string())
print(f"\nwritten {args.out}")
